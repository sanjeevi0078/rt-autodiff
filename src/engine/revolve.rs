//! Iterative, `#![no_std]` Griewank Binomial (Revolve) Checkpointing reverse-mode engine.
//!
//! Enables differentiating long control horizons `N` (e.g., `N = 256..2048`) inside tiny
//! fixed stack/SRAM budgets (`SLOTS = 6..16`) with:
//! - **Zero** heap allocations (`GlobalAlloc` = 0, libc `_malloc` = 0)
//! - **Zero** recursion (fixed-depth iterative checkpoint stack of size `SLOTS`)
//! - **Optimal** Griewank-Walther binomial checkpoint placement (`O(log N)` recomputation).

use crate::traits::{DifferentiableSystem, ReverseReport};

/// Compute saturating binomial coefficient `beta(c, t) = C(c + t, c)`, representing the
/// maximum horizon length reversible with `c` free checkpoint slots and `t` forward sweeps.
#[inline]
pub const fn binomial_range(c: usize, t: usize) -> usize {
    if c == 0 || t == 0 {
        return 1;
    }
    let k = if c < t { c } else { t };
    let n = c + t;
    let mut acc: u128 = 1;
    let mut i: usize = 1;
    while i <= k {
        // Compute acc * (n - k + i) / i carefully without overflow.
        let num = (n - k + i) as u128;
        acc = match acc.checked_mul(num) {
            Some(v) => v / (i as u128),
            None => return usize::MAX,
        };
        if acc >= usize::MAX as u128 {
            return usize::MAX;
        }
        i += 1;
    }
    acc as usize
}

/// Optimal Revolve split offset `1 <= offset < len` given `avail >= 1` free checkpoint slots.
///
/// Finds the minimal sweep count `t >= 1` with `beta(avail, t) >= len`, and places the next
/// checkpoint so that:
/// - left sub-interval has length `offset <= beta(avail, t - 1)`
/// - right sub-interval has length `len - offset <= beta(avail - 1, t)`
#[inline]
pub const fn optimal_revolve_offset(len: usize, avail: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if avail == 0 {
        return 0;
    }
    let mut t: usize = 1;
    while binomial_range(avail, t) < len {
        t += 1;
        if t > 64 {
            // Practically unreachable for any horizon fitting in usize.
            break;
        }
    }
    let left_cap = binomial_range(avail, t - 1);
    let offset = if left_cap < len { left_cap } else { len - 1 };
    if offset == 0 { 1 } else { offset }
}

/// Pure `#![no_std]` binomial-checkpointing reverse-mode engine using at most `SLOTS`
/// stack-allocated state checkpoints (`SLOTS >= 1`).
pub struct RevolveCheckpointEngine<
    const S: usize,
    const U: usize,
    const N: usize,
    const SLOTS: usize,
>;

impl<const S: usize, const U: usize, const N: usize, const SLOTS: usize>
    RevolveCheckpointEngine<S, U, N, SLOTS>
{
    /// Exact stack bytes used by the fixed checkpoint table.
    pub const fn checkpoint_stack_bytes() -> usize {
        SLOTS * (S * core::mem::size_of::<f64>() + core::mem::size_of::<usize>())
    }

    /// Compute total rollout cost and exact reverse-mode control gradient `dL / d u[0..N]`
    /// using at most `SLOTS` fixed stack checkpoints (`SLOTS >= 1`).
    ///
    /// During the initial forward rollout (`0..N`), the descending right-spine of optimal
    /// Revolve checkpoints is populated on the fly so the first pass pays **zero** redundant
    /// forward steps.
    #[inline]
    pub fn cost_and_grad<Sys: DifferentiableSystem<S, U>>(
        sys: &Sys,
        x0: &[f64; S],
        controls: &[[f64; U]; N],
        dt: f64,
        grad_u_out: &mut [[f64; U]; N],
        grad_x0_out: Option<&mut [f64; S]>,
    ) -> ReverseReport {
        assert!(SLOTS >= 1, "RevolveCheckpointEngine requires SLOTS >= 1");

        if N == 0 {
            let (term_cost, adj_x) = sys.terminal_cost_and_grad(x0);
            if let Some(gx0) = grad_x0_out {
                *gx0 = adj_x;
            }
            return ReverseReport {
                total_cost: term_cost,
                forward_steps: 0,
                reverse_steps: 0,
                state_slots_used: 1,
            };
        }

        // Fixed-size iterative checkpoint stack on the stack (ZERO heap, ZERO recursion).
        let mut cp_step = [0usize; SLOTS];
        let mut cp_state = [[0.0f64; S]; SLOTS];

        // Pre-plan the initial right-spine checkpoints during the single initial forward pass
        // so we don't waste recomputation before the first reverse step.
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

        // 1. Initial forward pass: compute total_cost, x_N, and populate right-spine checkpoints.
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
            let (x_next, stage_cost) = sys.step_and_cost(&x, &controls[k], dt);
            x = x_next;
            total_cost += stage_cost;
            forward_steps += 1;
            k += 1;
        }

        // 2. Terminal cost & exact terminal adjoint seed dL / d x_N.
        let (term_cost, mut adj_x) = sys.terminal_cost_and_grad(&x);
        total_cost += term_cost;

        // 3. Iterative Revolve reverse sweep from `curr_end = N` down to `0`.
        let mut curr_end = N;
        let mut reverse_steps = 0usize;

        while curr_end > 0 {
            let base_step = cp_step[top - 1];
            let base_state = cp_state[top - 1];
            let len = curr_end - base_step;

            if len == 1 {
                // Exact state `x_{curr_end - 1}` is sitting on top of the checkpoint stack.
                let step_idx = curr_end - 1;
                let (adj_prev, adj_u) =
                    sys.step_vjp(&base_state, &controls[step_idx], dt, &adj_x);
                grad_u_out[step_idx] = adj_u;
                adj_x = adj_prev;
                curr_end -= 1;
                reverse_steps += 1;
                if top > 1 {
                    top -= 1;
                }
            } else {
                let avail = SLOTS - top;
                if avail == 0 {
                    // No free checkpoint slots left: advance locally to `curr_end - 1` and VJP.
                    let mut st = base_state;
                    let target_step = curr_end - 1;
                    let mut s = base_step;
                    while s < target_step {
                        let (next_st, _) = sys.step_and_cost(&st, &controls[s], dt);
                        st = next_st;
                        forward_steps += 1;
                        s += 1;
                    }
                    let (adj_prev, adj_u) = sys.step_vjp(&st, &controls[target_step], dt, &adj_x);
                    grad_u_out[target_step] = adj_u;
                    adj_x = adj_prev;
                    curr_end -= 1;
                    reverse_steps += 1;
                } else {
                    // Place an optimal binomial checkpoint inside `(base_step, curr_end)`.
                    let off = optimal_revolve_offset(len, avail);
                    let mid_step = base_step + off;
                    let mut st = base_state;
                    let mut s = base_step;
                    while s < mid_step {
                        let (next_st, _) = sys.step_and_cost(&st, &controls[s], dt);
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

        if let Some(gx0) = grad_x0_out {
            *gx0 = adj_x;
        }

        ReverseReport {
            total_cost,
            forward_steps,
            reverse_steps,
            state_slots_used: SLOTS,
        }
    }
}
