//! Head-to-head comparison of zero-allocation `#![no_std]` **iLQR** vs. Projected Gradient MPC
//! on Cart-Pole (`S=4, U=1`) and Planar Quadrotor (`S=6, U=2`), proving zero heap allocations.

use std::hint::black_box;

use rt_autodiff::audit::{CountingAllocator, measure_latency};
use rt_autodiff::{CartPole, IlqrConfig, MpcConfig, PlanarQuadrotor, solve_ilqr, solve_mpc_stack};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

fn main() {
    const N: usize = 32;
    let mut timings = vec![0u64; 200];

    // 1. Cart-Pole (S=4, U=1, N=32)
    let cp = CartPole::default();
    let x0_cp = [0.0, 0.0, 0.22, -0.05];
    let cp_ilqr_cfg = IlqrConfig::new(0.02, [-15.0], [15.0]);
    let cp_pgd_cfg = MpcConfig {
        dt: 0.02,
        max_iters: 25,
        initial_step: 0.05,
        min_step: 1e-6,
        armijo_c: 1e-4,
        grad_tol: 1e-5,
        u_min: [-15.0],
        u_max: [15.0],
    };

    let mut u_cp_ilqr = [[0.0]; N];
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res_cp_ilqr = solve_ilqr(&cp, &x0_cp, &mut u_cp_ilqr, &cp_ilqr_cfg);
    let mut u_cp_pgd = [[0.0]; N];
    let res_cp_pgd = solve_mpc_stack(&cp, &x0_cp, &mut u_cp_pgd, &cp_pgd_cfg);
    ALLOC.set_forbid(false);

    let st_cp_ilqr = measure_latency(20, &mut timings, || {
        let mut u = [[0.0]; N];
        let r = solve_ilqr(&cp, &x0_cp, &mut u, &cp_ilqr_cfg);
        black_box(r.final_cost);
    });
    let st_cp_pgd = measure_latency(20, &mut timings, || {
        let mut u = [[0.0]; N];
        let r = solve_mpc_stack(&cp, &x0_cp, &mut u, &cp_pgd_cfg);
        black_box(r.final_cost);
    });

    println!("=== Cart-Pole (S=4, U=1, N=32, initial_cost={:.3}) ===", res_cp_ilqr.initial_cost);
    println!(
        "  iLQR (zero-alloc) : final_cost={:>7.4} ({} iters) | p50={:>6.1} µs, p99={:>6.1} µs",
        res_cp_ilqr.final_cost,
        res_cp_ilqr.iterations,
        st_cp_ilqr.p50_ns as f64 / 1000.0,
        st_cp_ilqr.p99_ns as f64 / 1000.0
    );
    println!(
        "  PGD  (zero-alloc) : final_cost={:>7.4} ({} iters) | p50={:>6.1} µs, p99={:>6.1} µs",
        res_cp_pgd.final_cost,
        res_cp_pgd.iterations,
        st_cp_pgd.p50_ns as f64 / 1000.0,
        st_cp_pgd.p99_ns as f64 / 1000.0
    );

    // 2. Planar Quadrotor (S=6, U=2, N=32)
    let quad = PlanarQuadrotor::default();
    let x0_q = [-0.5, 0.6, 0.15, 0.1, -0.2, 0.0];
    let hover = quad.weights.hover_thrust_per_rotor;
    let q_ilqr_cfg = IlqrConfig::new(0.02, [0.0, 0.0], [15.0, 15.0]);
    let q_pgd_cfg = MpcConfig {
        dt: 0.02,
        max_iters: 25,
        initial_step: 0.05,
        min_step: 1e-6,
        armijo_c: 1e-4,
        grad_tol: 1e-5,
        u_min: [0.0, 0.0],
        u_max: [15.0, 15.0],
    };

    let mut u_q_ilqr = [[hover; 2]; N];
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res_q_ilqr = solve_ilqr(&quad, &x0_q, &mut u_q_ilqr, &q_ilqr_cfg);
    let mut u_q_pgd = [[hover; 2]; N];
    let res_q_pgd = solve_mpc_stack(&quad, &x0_q, &mut u_q_pgd, &q_pgd_cfg);
    ALLOC.set_forbid(false);

    let st_q_ilqr = measure_latency(20, &mut timings, || {
        let mut u = [[hover; 2]; N];
        let r = solve_ilqr(&quad, &x0_q, &mut u, &q_ilqr_cfg);
        black_box(r.final_cost);
    });
    let st_q_pgd = measure_latency(20, &mut timings, || {
        let mut u = [[hover; 2]; N];
        let r = solve_mpc_stack(&quad, &x0_q, &mut u, &q_pgd_cfg);
        black_box(r.final_cost);
    });

    println!("\n=== Planar Quadrotor (S=6, U=2, N=32, initial_cost={:.3}) ===", res_q_ilqr.initial_cost);
    println!(
        "  iLQR (zero-alloc) : final_cost={:>7.4} ({} iters) | p50={:>6.1} µs, p99={:>6.1} µs",
        res_q_ilqr.final_cost,
        res_q_ilqr.iterations,
        st_q_ilqr.p50_ns as f64 / 1000.0,
        st_q_ilqr.p99_ns as f64 / 1000.0
    );
    println!(
        "  PGD  (zero-alloc) : final_cost={:>7.4} ({} iters) | p50={:>6.1} µs, p99={:>6.1} µs",
        res_q_pgd.final_cost,
        res_q_pgd.iterations,
        st_q_pgd.p50_ns as f64 / 1000.0,
        st_q_pgd.p99_ns as f64 / 1000.0
    );
    println!("\nRust GlobalAlloc across all solves: {:?}", ALLOC.snapshot());
}
