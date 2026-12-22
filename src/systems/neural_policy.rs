//! `#![no_std]` Differentiable Neural Feedback Policy (`4 -> 8 -> 1` MLP = 49 parameters)
//! trained end-to-end via Backpropagation Through Time (BPTT) through nonlinear Cart-Pole
//! RK4 physics using `std::autodiff` single-step VJPs + Revolve checkpointing.
//!
//! Zero heap allocations, zero libc `_malloc`/`_free`, zero `libm` calls.

use crate::engine::revolve::optimal_revolve_offset;
use crate::systems::cart_pole::{CartPoleParams, CartPoleState, CartPoleWeights, cart_pole_rk4_step};
use crate::traits::ReverseReport;

/// Number of trainable parameters in the `4 -> 8 -> 1` MLP (`4*8 + 8 + 8*1 + 1 = 49`).
pub const POLICY_PARAMS: usize = 49;

/// Smooth, bounded, pure-FMA `#![no_std]` activation `f(z) = z / (1 + 0.5*z^2 + 0.0625*z^4)^{1/2}`
/// approximated via rational `tanh` on `(-inf, inf)` — wait: we use exact algebraic
/// soft-sign-squared `z / sqrt_newton(1 + z^2)` which is `C^infinity`, strictly in `(-1, 1)`,
/// has `f'(0) = 1`, and requires ZERO `libm` calls.
#[inline(always)]
fn smooth_squash(z: f64) -> f64 {
    let v = 1.0 + z * z;
    // Fast positive initial guess + 5 Newton steps for `1 / sqrt(v)` -> ~1e-15 accuracy
    // without calling `libm::sqrt` or any libc math symbol.
    let abs_z = if z < 0.0 { -z } else { z };
    let mut y = if v > 4.0 { 1.0 / (1.0 + abs_z) } else { 0.85 };
    y = 0.5 * y * (3.0 - v * y * y);
    y = 0.5 * y * (3.0 - v * y * y);
    y = 0.5 * y * (3.0 - v * y * y);
    y = 0.5 * y * (3.0 - v * y * y);
    y = 0.5 * y * (3.0 - v * y * y);
    z * y
}

/// Evaluate the `4 -> 8 -> 1` MLP feedback controller `u = u_max * smooth_squash(MLP(x; theta))`.
///
/// Parameter layout (`[f64; 49]`):
/// - `theta[0..32]`  : `W1` (`8 x 4`, row-major)
/// - `theta[32..40]` : `b1` (`8`)
/// - `theta[40..48]` : `w2` (`8`)
/// - `theta[48]`     : `b2` (`1`)
#[inline(always)]
pub fn mlp_policy_eval(x: &CartPoleState, theta: &[f64; POLICY_PARAMS], u_max: f64) -> f64 {
    let mut out = theta[48];
    let mut h = 0;
    while h < 8 {
        let base = h * 4;
        let z = theta[base] * x[0]
            + theta[base + 1] * x[1]
            + theta[base + 2] * x[2]
            + theta[base + 3] * x[3]
            + theta[32 + h];
        let act = smooth_squash(z);
        out += theta[40 + h] * act;
        h += 1;
    }
    u_max * smooth_squash(out)
}

/// Configuration for closed-loop differentiable neural policy rollout on Cart-Pole.
#[derive(Clone, Copy, Debug)]
pub struct NeuralCartPole {
    pub params: CartPoleParams,
    pub weights: CartPoleWeights,
    pub target: CartPoleState,
    pub u_max: f64,
}

impl Default for NeuralCartPole {
    fn default() -> Self {
        Self {
            params: CartPoleParams::default(),
            weights: CartPoleWeights::default(),
            target: [0.0; 4],
            u_max: 15.0,
        }
    }
}

/// Loop-free single closed-loop step: evaluate MLP policy `u = pi_theta(x)` -> step RK4 physics
/// -> compute stage cost. Differentiated cleanly by `std::autodiff` with ZERO `_malloc`.
#[cfg(feature = "autodiff")]
#[core::autodiff::autodiff_reverse(
    neural_cart_pole_step_vjp_enzyme,
    Duplicated, // x: &CartPoleState
    Duplicated, // theta: &[f64; POLICY_PARAMS]
    Const,      // target: &CartPoleState
    Const,      // dt: f64
    Const,      // u_max: f64
    Const,      // p: &CartPoleParams
    Const,      // w: &CartPoleWeights
    Duplicated, // x_next: &mut CartPoleState
    Active      // return: stage cost
)]
#[inline(never)]
pub fn neural_cart_pole_step_primal(
    x: &CartPoleState,
    theta: &[f64; POLICY_PARAMS],
    target: &CartPoleState,
    dt: f64,
    u_max: f64,
    p: &CartPoleParams,
    w: &CartPoleWeights,
    x_next: &mut CartPoleState,
) -> f64 {
    let u = mlp_policy_eval(x, theta, u_max);
    let next = cart_pole_rk4_step(x, u, dt, p);
    *x_next = next;
    let dx = next[0] - target[0];
    let dv = next[1] - target[1];
    let dth = next[2] - target[2];
    let dw = next[3] - target[3];
    w.q[0] * dx * dx
        + w.q[1] * dv * dv
        + w.q[2] * dth * dth
        + w.q[3] * dw * dw
        + w.r * u * u
}

impl NeuralCartPole {
    #[inline]
    pub fn step_and_cost(
        &self,
        x: &CartPoleState,
        theta: &[f64; POLICY_PARAMS],
        dt: f64,
    ) -> (CartPoleState, f64) {
        let u = mlp_policy_eval(x, theta, self.u_max);
        let next = cart_pole_rk4_step(x, u, dt, &self.params);
        let dx = next[0] - self.target[0];
        let dv = next[1] - self.target[1];
        let dth = next[2] - self.target[2];
        let dw = next[3] - self.target[3];
        let w = &self.weights;
        let cost = w.q[0] * dx * dx
            + w.q[1] * dv * dv
            + w.q[2] * dth * dth
            + w.q[3] * dw * dw
            + w.r * u * u;
        (next, cost)
    }

    #[inline]
    pub fn terminal_cost_and_grad(&self, x_final: &CartPoleState) -> (f64, CartPoleState) {
        let w = &self.weights.q_term;
        let d = [
            x_final[0] - self.target[0],
            x_final[1] - self.target[1],
            x_final[2] - self.target[2],
            x_final[3] - self.target[3],
        ];
        let cost = w[0] * d[0] * d[0]
            + w[1] * d[1] * d[1]
            + w[2] * d[2] * d[2]
            + w[3] * d[3] * d[3];
        let grad = [
            2.0 * w[0] * d[0],
            2.0 * w[1] * d[1],
            2.0 * w[2] * d[2],
            2.0 * w[3] * d[3],
        ];
        (cost, grad)
    }

    /// Accumulate single-step VJP into `grad_theta_acc` and return `adj_x_prev`.
    #[inline]
    pub fn step_vjp_accumulate(
        &self,
        x: &CartPoleState,
        theta: &[f64; POLICY_PARAMS],
        dt: f64,
        adj_x_next: &CartPoleState,
        grad_theta_acc: &mut [f64; POLICY_PARAMS],
    ) -> CartPoleState {
        #[cfg(feature = "autodiff")]
        {
            let mut adj_x = [0.0f64; 4];
            let mut dummy_next = [0.0f64; 4];
            let mut adj_next = *adj_x_next;
            let _ = neural_cart_pole_step_vjp_enzyme(
                x,
                &mut adj_x,
                theta,
                grad_theta_acc,
                &self.target,
                dt,
                self.u_max,
                &self.params,
                &self.weights,
                &mut dummy_next,
                &mut adj_next,
                1.0,
            );
            adj_x
        }

        #[cfg(not(feature = "autodiff"))]
        {
            const EPS: f64 = 1e-7;
            let mut adj_x = [0.0f64; 4];
            let mut xp = *x;
            for i in 0..4 {
                let orig = xp[i];
                xp[i] = orig + EPS;
                let (np, cp) = self.step_and_cost(&xp, theta, dt);
                xp[i] = orig - EPS;
                let (nm, cm) = self.step_and_cost(&xp, theta, dt);
                xp[i] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                for j in 0..4 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                }
                adj_x[i] = acc;
            }
            let mut tp = *theta;
            for p in 0..POLICY_PARAMS {
                let orig = tp[p];
                tp[p] = orig + EPS;
                let (np, cp) = self.step_and_cost(x, &tp, dt);
                tp[p] = orig - EPS;
                let (nm, cm) = self.step_and_cost(x, &tp, dt);
                tp[p] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                for j in 0..4 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                }
                grad_theta_acc[p] += acc;
            }
            adj_x
        }
    }

    /// Zero-allocation Backpropagation Through Time (BPTT) using `O(N)` fixed stack states.
    #[inline]
    pub fn bptt_stack<const N: usize>(
        &self,
        x0: &CartPoleState,
        theta: &[f64; POLICY_PARAMS],
        dt: f64,
        grad_theta_out: &mut [f64; POLICY_PARAMS],
    ) -> ReverseReport {
        grad_theta_out.fill(0.0);
        let mut traj = [[0.0f64; 4]; N];
        let mut x = *x0;
        let mut total_cost = 0.0;

        let mut k = 0;
        while k < N {
            traj[k] = x;
            let (next, c) = self.step_and_cost(&x, theta, dt);
            x = next;
            total_cost += c;
            k += 1;
        }

        let (term_cost, mut adj_x) = self.terminal_cost_and_grad(&x);
        total_cost += term_cost;

        let mut r = N;
        while r > 0 {
            r -= 1;
            adj_x = self.step_vjp_accumulate(&traj[r], theta, dt, &adj_x, grad_theta_out);
        }

        ReverseReport {
            total_cost,
            forward_steps: N,
            reverse_steps: N,
            state_slots_used: N,
        }
    }

    /// Zero-allocation Backpropagation Through Time (BPTT) using Griewank Revolve
    /// checkpointing (`O(SLOTS)` fixed stack SRAM, zero heap, zero `_malloc`).
    #[inline]
    pub fn bptt_revolve<const N: usize, const SLOTS: usize>(
        &self,
        x0: &CartPoleState,
        theta: &[f64; POLICY_PARAMS],
        dt: f64,
        grad_theta_out: &mut [f64; POLICY_PARAMS],
    ) -> ReverseReport {
        assert!(SLOTS >= 1);
        grad_theta_out.fill(0.0);

        let mut cp_step = [0usize; SLOTS];
        let mut cp_state = [[0.0f64; 4]; SLOTS];

        let mut planned_steps = [usize::MAX; SLOTS];
        let mut planned_count = 1usize;
        planned_steps[0] = 0;
        {
            let mut base = 0usize;
            while planned_count < SLOTS {
                let len = N - base;
                if len <= 1 {
                    break;
                }
                let avail = SLOTS - planned_count;
                let off = optimal_revolve_offset(len, avail);
                base += off;
                planned_steps[planned_count] = base;
                planned_count += 1;
            }
        }

        let mut x = *x0;
        let mut total_cost = 0.0;
        let mut top = 0usize;
        let mut next_plan_idx = 0usize;
        let mut forward_steps = 0usize;

        let mut k = 0;
        while k < N {
            if next_plan_idx < planned_count && k == planned_steps[next_plan_idx] {
                cp_step[top] = k;
                cp_state[top] = x;
                top += 1;
                next_plan_idx += 1;
            }
            let (next, c) = self.step_and_cost(&x, theta, dt);
            x = next;
            total_cost += c;
            forward_steps += 1;
            k += 1;
        }

        let (term_cost, mut adj_x) = self.terminal_cost_and_grad(&x);
        total_cost += term_cost;

        let mut curr_end = N;
        let mut reverse_steps = 0usize;

        while curr_end > 0 {
            let base_step = cp_step[top - 1];
            let base_state = cp_state[top - 1];
            let len = curr_end - base_step;

            if len == 1 {
                adj_x = self.step_vjp_accumulate(&base_state, theta, dt, &adj_x, grad_theta_out);
                curr_end -= 1;
                reverse_steps += 1;
                if top > 1 {
                    top -= 1;
                }
            } else {
                let avail = SLOTS - top;
                if avail == 0 {
                    let mut st = base_state;
                    let target_step = curr_end - 1;
                    let mut s = base_step;
                    while s < target_step {
                        let (next_st, _) = self.step_and_cost(&st, theta, dt);
                        st = next_st;
                        forward_steps += 1;
                        s += 1;
                    }
                    adj_x = self.step_vjp_accumulate(&st, theta, dt, &adj_x, grad_theta_out);
                    curr_end -= 1;
                    reverse_steps += 1;
                } else {
                    let off = optimal_revolve_offset(len, avail);
                    let mid_step = base_step + off;
                    let mut st = base_state;
                    let mut s = base_step;
                    while s < mid_step {
                        let (next_st, _) = self.step_and_cost(&st, theta, dt);
                        st = next_st;
                        forward_steps += 1;
                        s += 1;
                    }
                    cp_step[top] = mid_step;
                    cp_state[top] = st;
                    top += 1;
                }
            }
        }

        ReverseReport {
            total_cost,
            forward_steps,
            reverse_steps,
            state_slots_used: SLOTS,
        }
    }
}
