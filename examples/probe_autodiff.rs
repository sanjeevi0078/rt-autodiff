#![feature(autodiff)]

use std::autodiff::autodiff_reverse;
use std::hint::black_box;

use rt_autodiff::audit::{CountingAllocator, measure_latency};
use rt_autodiff::dynamics::{
    CartPoleParams, CartPoleState, cart_pole_rk4_step, mpc_cost_dynamic, mpc_cost_fixed,
    mpc_grad_finite_diff,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

const HORIZON: usize = 32;

/// Naive Probe 1: Reverse autodiff across a compile-time fixed loop (`[f64; 32]`).
/// Result from disassembly: Enzyme STILL emits 4 raw libc `_malloc` + 4 `_free` calls!
#[autodiff_reverse(d_mpc_fixed, Const, Duplicated, Const, Const, Const, Active)]
#[inline(never)]
fn primal_mpc_fixed(
    x0: &CartPoleState,
    controls: &[f64; HORIZON],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    mpc_cost_fixed::<HORIZON>(x0, controls, target, dt, p)
}

/// Naive Probe 2: Reverse autodiff across a dynamic slice loop (`&[f64]`).
#[autodiff_reverse(d_mpc_dynamic, Const, Duplicated, Const, Const, Const, Active)]
#[inline(never)]
fn primal_mpc_dynamic(
    x0: &CartPoleState,
    controls: &[f64],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    mpc_cost_dynamic(x0, controls, target, dt, p)
}

/// Zero-Alloc Kernel: Loop-free single RK4 step + stage cost!
/// Because there is NO loop inside this primal, Enzyme should need ZERO tape `_malloc` calls.
#[autodiff_reverse(
    d_step_and_cost,
    Duplicated, // s: &CartPoleState
    Active,     // u: f64
    Const,      // target: &CartPoleState
    Const,      // dt: f64
    Const,      // p: &CartPoleParams
    Duplicated, // s_next: &mut CartPoleState (output state)
    Active      // return: stage cost
)]
#[inline(never)]
fn primal_step_and_cost(
    s: &CartPoleState,
    u: f64,
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
    s_next: &mut CartPoleState,
) -> f64 {
    let next = cart_pole_rk4_step(s, u, dt, p);
    *s_next = next;
    let dx = next[0] - target[0];
    let dv = next[1] - target[1];
    let dth = next[2] - target[2];
    let dw = next[3] - target[3];
    1.0 * dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u
}

/// Our provably zero-alloc, stack-buffered reverse-mode horizon engine using `std::autodiff`
/// strictly on the loop-free single-step dynamics kernel!
#[inline(never)]
fn rt_mpc_reverse_zero_alloc<const N: usize>(
    x0: &CartPoleState,
    controls: &[f64; N],
    grad_out: &mut [f64; N],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    // 1. Forward rollout into stack-allocated trajectory buffer (ZERO heap!)
    let mut traj = [[0.0f64; 4]; N];
    let mut state = *x0;
    let mut total_cost = 0.0;
    let mut i = 0;
    while i < N {
        traj[i] = state;
        let u = controls[i];
        state = cart_pole_rk4_step(&state, u, dt, p);
        let dx = state[0] - target[0];
        let dv = state[1] - target[1];
        let dth = state[2] - target[2];
        let dw = state[3] - target[3];
        total_cost += 1.0 * dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u;
        i += 1;
    }

    // Terminal cost and exact terminal adjoint seed dL/dx_N
    let dx = state[0] - target[0];
    let dv = state[1] - target[1];
    let dth = state[2] - target[2];
    let dw = state[3] - target[3];
    total_cost += 10.0 * dx * dx + 1.0 * dv * dv + 100.0 * dth * dth + 5.0 * dw * dw;

    let mut adj_next: CartPoleState = [20.0 * dx, 2.0 * dv, 200.0 * dth, 10.0 * dw];
    let mut dummy_next: CartPoleState = [0.0; 4];

    // 2. Reverse sweep using compiler-generated loop-free single-step VJP
    let mut k = N;
    while k > 0 {
        k -= 1;
        let mut adj_prev: CartPoleState = [0.0; 4];
        let (_stage_cost, du) = d_step_and_cost(
            &traj[k],
            &mut adj_prev,
            controls[k],
            target,
            dt,
            p,
            &mut dummy_next,
            &mut adj_next,
            1.0,
        );
        grad_out[k] = du;
        adj_next = adj_prev;
    }

    total_cost
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn main() {
    let x0: CartPoleState = [0.1, 0.0, 0.15, -0.05];
    let target: CartPoleState = [0.0, 0.0, 0.0, 0.0];
    let params = CartPoleParams::default();
    let dt = 0.02;

    let mut controls = [0.0f64; HORIZON];
    for (i, c) in controls.iter_mut().enumerate() {
        *c = 0.25 * ((i as f64) * 0.3).sin();
    }

    // 1. Finite-difference reference
    let mut grad_fd = [0.0f64; HORIZON];
    mpc_grad_finite_diff(&x0, &controls, &target, dt, &params, 1e-6, &mut grad_fd);

    // 2. Naive fixed-horizon Enzyme reverse AD
    let mut grad_fixed = [0.0f64; HORIZON];
    let cost_fixed = d_mpc_fixed(&x0, &controls, &mut grad_fixed, &target, dt, &params, 1.0);
    let err_fixed_fd = max_abs_diff(&grad_fixed, &grad_fd);

    // 3. Naive dynamic-horizon Enzyme reverse AD
    let mut grad_dyn = [0.0f64; HORIZON];
    let cost_dyn = d_mpc_dynamic(&x0, &controls, &mut grad_dyn, &target, dt, &params, 1.0);

    // 4. Our zero-alloc stack-buffered Enzyme step-VJP engine
    let mut grad_rt = [0.0f64; HORIZON];
    ALLOC.reset();
    let cost_rt = rt_mpc_reverse_zero_alloc::<HORIZON>(
        &x0,
        &controls,
        &mut grad_rt,
        &target,
        dt,
        &params,
    );
    let alloc_rt = ALLOC.snapshot();
    let err_rt_vs_enzyme = max_abs_diff(&grad_rt, &grad_fixed);
    let err_rt_vs_fd = max_abs_diff(&grad_rt, &grad_fd);

    println!("=== Correctness (N = {HORIZON}) ===");
    println!("Naive Fixed   cost={cost_fixed:.6}, max|grad - fd|={err_fixed_fd:.3e}");
    println!("Naive Dynamic cost={cost_dyn:.6}");
    println!(
        "Zero-Alloc RT cost={cost_rt:.6}, max|rt - enzyme|={err_rt_vs_enzyme:.3e}, max|rt - fd|={err_rt_vs_fd:.3e}, GlobalAlloc={alloc_rt:?}"
    );

    // 5. Latency / jitter probe
    let mut timings = vec![0u64; 20_000];

    let stats_fixed = measure_latency(1000, &mut timings, || {
        grad_fixed.fill(0.0);
        let c = d_mpc_fixed(
            black_box(&x0),
            black_box(&controls),
            black_box(&mut grad_fixed),
            black_box(&target),
            dt,
            &params,
            1.0,
        );
        black_box(c);
    });

    let stats_rt = measure_latency(1000, &mut timings, || {
        let c = rt_mpc_reverse_zero_alloc::<HORIZON>(
            black_box(&x0),
            black_box(&controls),
            black_box(&mut grad_rt),
            black_box(&target),
            dt,
            &params,
        );
        black_box(c);
    });

    println!("\n=== Latency / Jitter on Apple M2 (ns, 20,000 samples) ===");
    println!("Naive Fixed (4x _malloc + 4x _free): {stats_fixed:?}");
    println!("Zero-Alloc RT (step VJP + stack)   : {stats_rt:?}");
}
