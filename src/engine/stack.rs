//! Fixed-stack reverse-mode rollout engine (`O(N)` stack memory, 0 heap allocations).

use crate::traits::{DifferentiableSystem, ReverseReport};

/// Reverse-mode horizon engine backed by a compile-time fixed stack buffer `[[f64; S]; N]`.
///
/// Ideal for short-to-medium real-time control horizons (`N <= 128`) where storing all `N`
/// primal states fits comfortably in L1 cache and avoids any forward recomputation.
pub struct StackRolloutEngine<const S: usize, const U: usize, const N: usize>;

impl<const S: usize, const U: usize, const N: usize> StackRolloutEngine<S, U, N> {
    /// Exact stack bytes required for the primal state trajectory buffer.
    pub const fn trajectory_stack_bytes() -> usize {
        N * S * core::mem::size_of::<f64>()
    }

    /// Evaluate total rollout cost without computing gradients.
    #[inline]
    pub fn rollout_cost<Sys: DifferentiableSystem<S, U>>(
        sys: &Sys,
        x0: &[f64; S],
        controls: &[[f64; U]; N],
        dt: f64,
    ) -> f64 {
        let mut x = *x0;
        let mut total_cost = 0.0;
        let mut k = 0;
        while k < N {
            let (x_next, stage_cost) = sys.step_and_cost(&x, &controls[k], dt);
            x = x_next;
            total_cost += stage_cost;
            k += 1;
        }
        let (term_cost, _) = sys.terminal_cost_and_grad(&x);
        total_cost + term_cost
    }

    /// Compute total rollout cost and exact reverse-mode control gradient `dL / d u[0..N]`
    /// with **zero** heap allocations and **zero** libc `_malloc`/`_free` calls.
    ///
    /// Also returns the initial-state gradient `dL / d x0` in `grad_x0_out` if provided.
    #[inline]
    pub fn cost_and_grad<Sys: DifferentiableSystem<S, U>>(
        sys: &Sys,
        x0: &[f64; S],
        controls: &[[f64; U]; N],
        dt: f64,
        grad_u_out: &mut [[f64; U]; N],
        grad_x0_out: Option<&mut [f64; S]>,
    ) -> ReverseReport {
        let mut traj = [[0.0f64; S]; N];
        let mut x = *x0;
        let mut total_cost = 0.0;

        // 1. Forward pass: record primal states on the stack.
        let mut k = 0;
        while k < N {
            traj[k] = x;
            let (x_next, stage_cost) = sys.step_and_cost(&x, &controls[k], dt);
            x = x_next;
            total_cost += stage_cost;
            k += 1;
        }

        // 2. Terminal cost & seed adjoint dL / d x_N.
        let (term_cost, mut adj_x) = sys.terminal_cost_and_grad(&x);
        total_cost += term_cost;

        // 3. Reverse adjoint sweep using loop-free single-step VJP.
        let mut r = N;
        while r > 0 {
            r -= 1;
            let (adj_prev, adj_u) = sys.step_vjp(&traj[r], &controls[r], dt, &adj_x);
            grad_u_out[r] = adj_u;
            adj_x = adj_prev;
        }

        if let Some(gx0) = grad_x0_out {
            *gx0 = adj_x;
        }

        ReverseReport {
            total_cost,
            forward_steps: N,
            reverse_steps: N,
            state_slots_used: N,
        }
    }
}
