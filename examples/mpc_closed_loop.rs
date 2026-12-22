//! Real-time 1 kHz closed-loop MPC simulation + automated binary `_malloc`/`_free` audit!
//!
//! Run with:
//! ```bash
//! RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example mpc_closed_loop
//! ```

#![cfg_attr(feature = "autodiff", feature(autodiff))]

use std::hint::black_box;

use rt_autodiff::audit::{CountingAllocator, audit_binary_symbols, measure_latency};
use rt_autodiff::{
    CartPole, DifferentiableSystem, MpcConfig, PlanarQuadrotor, RevolveCheckpointEngine,
    StackRolloutEngine, solve_mpc_revolve, solve_mpc_stack, warm_start_shift,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

#[cfg(feature = "autodiff")]
mod naive_enzyme_baseline {
    use rt_autodiff::systems::cart_pole::{CartPoleParams, CartPoleState, cart_pole_rk4_step};
    use std::autodiff::autodiff_reverse;

    /// Naive reverse-mode autodiff applied directly to a compile-time fixed `[f64; 32]` loop.
    /// Used to demonstrate the Enzyme blind spot: `GlobalAlloc == 0`, yet Mach-O disassembly
    /// catches 4x `_malloc` + 4x `_free` calls!
    #[autodiff_reverse(naive_cart_pole_loop_vjp, Const, Duplicated, Const, Const, Const, Active)]
    #[inline(never)]
    pub fn naive_cart_pole_loop_primal(
        x0: &CartPoleState,
        controls: &[f64; 32],
        target: &CartPoleState,
        dt: f64,
        p: &CartPoleParams,
    ) -> f64 {
        let mut s = *x0;
        let mut cost = 0.0;
        let mut i = 0;
        while i < 32 {
            let u = controls[i];
            s = cart_pole_rk4_step(&s, u, dt, p);
            let dx = s[0] - target[0];
            let dv = s[1] - target[1];
            let dth = s[2] - target[2];
            let dw = s[3] - target[3];
            cost += dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u;
            i += 1;
        }
        let dx = s[0] - target[0];
        let dv = s[1] - target[1];
        let dth = s[2] - target[2];
        let dw = s[3] - target[3];
        cost += 10.0 * dx * dx + dv * dv + 100.0 * dth * dth + 5.0 * dw * dw;
        cost
    }
}

fn main() {
    println!("=== rt-autodiff: Real-Time Zero-Alloc MPC + Binary Disassembly Audit ===\n");

    // 1. Closed-loop Planar Quadrotor (6-state, 2-control) MPC stabilization with GlobalAlloc FORBIDDEN.
    const N: usize = 32;
    let quad = PlanarQuadrotor::default();
    let mut state = [-0.6, 0.5, 0.18, 0.1, -0.15, 0.0];
    let hover = quad.weights.hover_thrust_per_rotor;
    let mut controls = [[hover; 2]; N];
    let cfg = MpcConfig {
        dt: 0.02,
        max_iters: 12,
        initial_step: 0.05,
        min_step: 1e-6,
        armijo_c: 1e-4,
        grad_tol: 1e-5,
        u_min: [0.0, 0.0],
        u_max: [15.0, 15.0],
    };

    let mut solve_times = vec![0u64; 100];
    ALLOC.reset();
    ALLOC.set_forbid(true); // Hard abort if ANY Rust GlobalAlloc happens inside the 100-step closed loop!
    let mut final_cost = 0.0;
    for step_slot in solve_times.iter_mut() {
        let t0 = std::time::Instant::now();
        let st = solve_mpc_stack(&quad, &state, &mut controls, &cfg);
        *step_slot = t0.elapsed().as_nanos() as u64;
        final_cost = st.final_cost;
        let (next_state, _) = quad.step_and_cost(&state, &controls[0], cfg.dt);
        state = next_state;
        warm_start_shift(&mut controls);
    }
    ALLOC.set_forbid(false);
    let closed_loop_alloc = ALLOC.snapshot();
    solve_times.sort_unstable();
    println!(
        "Closed-Loop Quadrotor MPC (100 steps, 12 iters/step): final_state=[{:.3}, {:.3}, {:.3}], final_cost={:.4}",
        state[0], state[1], state[2], final_cost
    );
    println!(
        "  Per-step MPC solve latency: min={} µs, p50={} µs, p99={} µs | GlobalAlloc={:?}",
        solve_times[0] / 1000,
        solve_times[50] / 1000,
        solve_times[99] / 1000,
        closed_loop_alloc
    );

    // 2. Compare Revolve (O(log N) SRAM) on long horizon N = 256 with only SLOTS = 8!
    const LONG_N: usize = 256;
    const SLOTS: usize = 8;
    let cart = CartPole::default();
    let x0_cp = [0.05, 0.0, 0.1, 0.0];
    let u_long = [[0.0]; LONG_N];
    let mut g_stack_long = [[0.0]; LONG_N];
    let mut g_rev_long = [[0.0]; LONG_N];

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let rep_stack = StackRolloutEngine::<4, 1, LONG_N>::cost_and_grad(
        &cart,
        &x0_cp,
        &u_long,
        0.01,
        &mut g_stack_long,
        None,
    );
    let rep_rev = RevolveCheckpointEngine::<4, 1, LONG_N, SLOTS>::cost_and_grad(
        &cart,
        &x0_cp,
        &u_long,
        0.01,
        &mut g_rev_long,
        None,
    );
    ALLOC.set_forbid(false);

    let max_err = g_stack_long
        .iter()
        .zip(g_rev_long.iter())
        .map(|(a, b)| (a[0] - b[0]).abs())
        .fold(0.0f64, f64::max);

    println!("\nLong-Horizon SRAM Savings (CartPole N={LONG_N}):");
    println!(
        "  StackRolloutEngine  : {} bytes trajectory stack, {} fwd steps, {} rev steps",
        StackRolloutEngine::<4, 1, LONG_N>::trajectory_stack_bytes(),
        rep_stack.forward_steps,
        rep_stack.reverse_steps
    );
    println!(
        "  Revolve(SLOTS={SLOTS:2})   : {} bytes checkpoint stack ({:.1}x smaller!), {} fwd steps, {} rev steps, max_err={max_err:.2e}",
        RevolveCheckpointEngine::<4, 1, LONG_N, SLOTS>::checkpoint_stack_bytes(),
        StackRolloutEngine::<4, 1, LONG_N>::trajectory_stack_bytes() as f64
            / RevolveCheckpointEngine::<4, 1, LONG_N, SLOTS>::checkpoint_stack_bytes() as f64,
        rep_rev.forward_steps,
        rep_rev.reverse_steps
    );

    // Keep solve_mpc_revolve & naive Enzyme live in the binary for disassembly audit
    let mut u_rev_demo = [[hover; 2]; N];
    let _ = black_box(solve_mpc_revolve::<_, 6, 2, N, 6>(
        &quad,
        &[-0.3, 0.8, 0.1, 0.0, 0.0, 0.0],
        &mut u_rev_demo,
        &cfg,
    ));

    #[cfg(feature = "autodiff")]
    {
        let mut g_naive = [0.0f64; 32];
        let u_naive = [0.0f64; 32];
        let mut timings = vec![0u64; 2000];
        let st_naive = measure_latency(200, &mut timings, || {
            g_naive.fill(0.0);
            let c = naive_enzyme_baseline::naive_cart_pole_loop_vjp(
                black_box(&x0_cp),
                black_box(&u_naive),
                black_box(&mut g_naive),
                black_box(&cart.target),
                0.02,
                &cart.params,
                1.0,
            );
            black_box(c);
        });
        let mut g_rt = [[0.0]; 32];
        let u_rt = [[0.0]; 32];
        let st_rt = measure_latency(200, &mut timings, || {
            let r = StackRolloutEngine::<4, 1, 32>::cost_and_grad(
                black_box(&cart),
                black_box(&x0_cp),
                black_box(&u_rt),
                0.02,
                black_box(&mut g_rt),
                None,
            );
            black_box(r);
        });
        println!("\nCartPole N=32 Gradient Latency (2000 samples):");
        println!("  Naive Enzyme loop : min={} ns, p50={} ns, p99={} ns", st_naive.min_ns, st_naive.p50_ns, st_naive.p99_ns);
        println!("  rt-autodiff Stack : min={} ns, p50={} ns, p99={} ns", st_rt.min_ns, st_rt.p50_ns, st_rt.p99_ns);

        // 3. Automated Layer-2 Binary Disassembly Audit on OUR OWN EXECUTABLE!
        let exe = std::env::current_exe().expect("current_exe");
        println!("\n=== Layer-2 Binary Machine-Code Heap Audit ({}) ===", exe.display());
        for pattern in [
            "naive_cart_pole_loop_primal",
            "cart_pole_step_primal",
            "quadrotor_step_primal",
        ] {
            match audit_binary_symbols(&exe, pattern) {
                Ok(audits) if !audits.is_empty() => {
                    for a in audits {
                        println!(
                            "  [{}] _malloc={}, _free={}, __rust_alloc={}, stack={:?} B -> heap_free={}",
                            a.symbol,
                            a.malloc_calls,
                            a.free_calls,
                            a.rust_alloc_calls,
                            a.stack_frame_bytes,
                            a.is_heap_free()
                        );
                    }
                }
                Ok(_) => println!("  (no symbol matching '{pattern}')"),
                Err(e) => println!("  audit error for '{pattern}': {e}"),
            }
        }
    }
}
