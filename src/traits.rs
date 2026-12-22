//! Core `#![no_std]` traits for zero-allocation differentiable dynamical systems.

/// A discrete-time dynamical system with state dimension `S` and control dimension `U`,
/// coupled with a scalar stage cost `l(x_k, u_k)` and terminal cost `phi(x_N)`.
///
/// The key architectural principle of `rt-autodiff` is that **only the loop-free single
/// step** (`step_and_cost` / `step_vjp`) is differentiated by `rustc`'s `std::autodiff`
/// (Enzyme), while the horizon rollout and reverse adjoint sweep are driven in pure
/// `#![no_std]` Rust with compile-time bounded stack memory — guaranteeing **zero**
/// Rust `GlobalAlloc` calls AND **zero** hidden libc `_malloc`/`_free` tape calls.
pub trait DifferentiableSystem<const S: usize, const U: usize> {
    /// Advance state `x_k` with control `u_k` over timestep `dt`, returning `(x_{k+1}, stage_cost)`.
    fn step_and_cost(&self, x: &[f64; S], u: &[f64; U], dt: f64) -> ([f64; S], f64);

    /// Compute terminal cost `phi(x_N)` and its exact gradient `d phi / d x_N`.
    fn terminal_cost_and_grad(&self, x_final: &[f64; S]) -> (f64, [f64; S]);

    /// Reverse-mode Vector-Jacobian Product (VJP) of a single loop-free step.
    ///
    /// Given primal `(x_k, u_k)` and incoming adjoint `adj_x_next = dL / d x_{k+1}`
    /// (with scalar stage-cost seed `1.0`), returns:
    /// - `adj_x_prev`: `dL / d x_k = (d f / d x_k)^T adj_x_next + (d l / d x_k)`
    /// - `adj_u`: `dL / d u_k = (d f / d u_k)^T adj_x_next + (d l / d u_k)`
    fn step_vjp(
        &self,
        x: &[f64; S],
        u: &[f64; U],
        dt: f64,
        adj_x_next: &[f64; S],
    ) -> ([f64; S], [f64; U]);
}

/// Statistics returned alongside a reverse-mode gradient evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReverseReport {
    /// Total rollout objective `sum_{k=0}^{N-1} l(x_k, u_k) + phi(x_N)`.
    pub total_cost: f64,
    /// Number of forward `step_and_cost` evaluations performed (for Revolve overhead analysis).
    pub forward_steps: usize,
    /// Number of reverse `step_vjp` evaluations performed (always `N`).
    pub reverse_steps: usize,
    /// Exact number of state slots stored on the stack (`N` for Stack, `SLOTS` for Revolve).
    pub state_slots_used: usize,
}
