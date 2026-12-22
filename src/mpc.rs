//! Zero-allocation, `#![no_std]` Box-Constrained Receding-Horizon MPC solver.
//!
//! Uses Projected Gradient Descent with Spectral (Barzilai-Borwein) adaptive step sizing
//! and Armijo backtracking line search — all in fixed stack memory with **zero** heap
//! allocations and **zero** libc `_malloc` calls.

use crate::engine::{RevolveCheckpointEngine, StackRolloutEngine};
use crate::traits::DifferentiableSystem;

/// Configuration for the zero-allocation projected-gradient MPC solver.
#[derive(Clone, Copy, Debug)]
pub struct MpcConfig<const U: usize> {
    pub dt: f64,
    pub max_iters: usize,
    pub initial_step: f64,
    pub min_step: f64,
    pub armijo_c: f64,
    pub grad_tol: f64,
    pub u_min: [f64; U],
    pub u_max: [f64; U],
}

/// Summary of a single real-time MPC solve call.
#[derive(Clone, Copy, Debug)]
pub struct MpcSolveStats {
    pub iterations: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub projected_grad_norm_sq: f64,
}

#[inline(always)]
fn clamp_controls<const U: usize, const N: usize>(
    u: &mut [[f64; U]; N],
    u_min: &[f64; U],
    u_max: &[f64; U],
) {
    let mut k = 0;
    while k < N {
        let mut j = 0;
        while j < U {
            let v = u[k][j];
            u[k][j] = if v < u_min[j] {
                u_min[j]
            } else if v > u_max[j] {
                u_max[j]
            } else {
                v
            };
            j += 1;
        }
        k += 1;
    }
}

/// Shift warm-start control sequence left by one step for receding-horizon MPC.
#[inline]
pub fn warm_start_shift<const U: usize, const N: usize>(controls: &mut [[f64; U]; N]) {
    if N <= 1 {
        return;
    }
    let mut k = 0;
    while k + 1 < N {
        controls[k] = controls[k + 1];
        k += 1;
    }
}

/// Solve box-constrained MPC using [`StackRolloutEngine`] (zero heap, fixed stack).
pub fn solve_mpc_stack<Sys, const S: usize, const U: usize, const N: usize>(
    sys: &Sys,
    x0: &[f64; S],
    controls: &mut [[f64; U]; N],
    cfg: &MpcConfig<U>,
) -> MpcSolveStats
where
    Sys: DifferentiableSystem<S, U>,
{
    solve_mpc_with_grad(
        sys,
        x0,
        controls,
        cfg,
        |s, x, u, dt, g| StackRolloutEngine::<S, U, N>::cost_and_grad(s, x, u, dt, g, None).total_cost,
    )
}

/// Solve box-constrained MPC using [`RevolveCheckpointEngine`] (`O(SLOTS)` fixed SRAM, zero heap).
pub fn solve_mpc_revolve<Sys, const S: usize, const U: usize, const N: usize, const SLOTS: usize>(
    sys: &Sys,
    x0: &[f64; S],
    controls: &mut [[f64; U]; N],
    cfg: &MpcConfig<U>,
) -> MpcSolveStats
where
    Sys: DifferentiableSystem<S, U>,
{
    solve_mpc_with_grad(sys, x0, controls, cfg, |s, x, u, dt, g| {
        RevolveCheckpointEngine::<S, U, N, SLOTS>::cost_and_grad(s, x, u, dt, g, None).total_cost
    })
}

#[inline]
fn solve_mpc_with_grad<Sys, F, const S: usize, const U: usize, const N: usize>(
    sys: &Sys,
    x0: &[f64; S],
    controls: &mut [[f64; U]; N],
    cfg: &MpcConfig<U>,
    mut eval_cost_and_grad: F,
) -> MpcSolveStats
where
    Sys: DifferentiableSystem<S, U>,
    F: FnMut(&Sys, &[f64; S], &[[f64; U]; N], f64, &mut [[f64; U]; N]) -> f64,
{
    clamp_controls(controls, &cfg.u_min, &cfg.u_max);

    let mut grad = [[0.0f64; U]; N];
    let mut prev_u = [[0.0f64; U]; N];
    let mut prev_grad = [[0.0f64; U]; N];
    let mut cand = [[0.0f64; U]; N];

    let mut cost = eval_cost_and_grad(sys, x0, controls, cfg.dt, &mut grad);
    let initial_cost = cost;
    let mut step = cfg.initial_step;
    let mut iters_done = 0usize;
    let mut last_pg_norm_sq = 0.0;

    let mut iter = 0;
    while iter < cfg.max_iters {
        // Spectral Barzilai-Borwein step size estimate after first iteration
        if iter > 0 {
            let mut s_dot_s = 0.0;
            let mut s_dot_y = 0.0;
            let mut k = 0;
            while k < N {
                let mut j = 0;
                while j < U {
                    let sk = controls[k][j] - prev_u[k][j];
                    let yk = grad[k][j] - prev_grad[k][j];
                    s_dot_s += sk * sk;
                    s_dot_y += sk * yk;
                    j += 1;
                }
                k += 1;
            }
            if s_dot_y > 1e-12 && s_dot_s > 1e-18 {
                let bb = s_dot_s / s_dot_y;
                step = if bb < cfg.min_step {
                    cfg.min_step
                } else if bb > 10.0 * cfg.initial_step {
                    10.0 * cfg.initial_step
                } else {
                    bb
                };
            }
        }

        // Backtracking projected Armijo line search
        let mut accepted = false;
        let mut alpha = step;
        let mut ls = 0;
        while ls < 12 {
            let mut directional = 0.0;
            let mut pg_norm_sq = 0.0;
            let mut k = 0;
            while k < N {
                let mut j = 0;
                while j < U {
                    let raw = controls[k][j] - alpha * grad[k][j];
                    let proj = if raw < cfg.u_min[j] {
                        cfg.u_min[j]
                    } else if raw > cfg.u_max[j] {
                        cfg.u_max[j]
                    } else {
                        raw
                    };
                    cand[k][j] = proj;
                    let d = proj - controls[k][j];
                    directional += grad[k][j] * d;
                    pg_norm_sq += d * d;
                    j += 1;
                }
                k += 1;
            }

            last_pg_norm_sq = pg_norm_sq;
            if pg_norm_sq <= cfg.grad_tol * cfg.grad_tol {
                iters_done = iter + 1;
                return MpcSolveStats {
                    iterations: iters_done,
                    initial_cost,
                    final_cost: cost,
                    projected_grad_norm_sq: last_pg_norm_sq,
                };
            }

            let cand_cost = StackRolloutEngine::<S, U, N>::rollout_cost(sys, x0, &cand, cfg.dt);
            if cand_cost <= cost + cfg.armijo_c * directional {
                prev_u = *controls;
                prev_grad = grad;
                *controls = cand;
                cost = eval_cost_and_grad(sys, x0, controls, cfg.dt, &mut grad);
                accepted = true;
                break;
            }
            alpha *= 0.5;
            if alpha < cfg.min_step {
                break;
            }
            ls += 1;
        }

        iters_done = iter + 1;
        if !accepted {
            break;
        }
        iter += 1;
    }

    MpcSolveStats {
        iterations: iters_done,
        initial_cost,
        final_cost: cost,
        projected_grad_norm_sq: last_pg_norm_sq,
    }
}
