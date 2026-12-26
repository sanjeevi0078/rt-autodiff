//! Benchmark for `v0.3.0`:
//! - 12-state, 4-control 3D Rigid-Body Quadrotor (`Quadrotor3D`) iLQR & ALTRO obstacle avoidance
//! - 6-state Planar Quadrotor ALTRO circular obstacle avoidance
//! Prints exact p50/p99 latency, constraint violation reduction, and binary `_malloc` audit.

use std::env;
use std::hint::black_box;

use rt_autodiff::audit::{CountingAllocator, audit_binary_symbols, measure_latency};
use rt_autodiff::{
    AltroConfig, CylinderObstacle, IlqrConfig, PlanarQuadrotor, Quadrotor3D, solve_altro,
    solve_ilqr,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

fn main() {
    let mut timings = vec![0u64; 100];

    // 1. 12-State 3D Quadrotor iLQR (N = 24)
    let sys3d = Quadrotor3D::default();
    let x0_3d = [
        -0.5, 0.35, 0.65, 0.08, -0.07, 0.1, 0.1, -0.1, 0.0, 0.0, 0.0, 0.0,
    ];
    let cfg_ilqr_3d = IlqrConfig::new(0.03, [0.0, -0.6, -0.6, -0.4], [22.0, 0.6, 0.6, 0.4]);
    let mut u_ilqr_3d = [[9.81, 0.0, 0.0, 0.0]; 24];
    ALLOC.reset();
    let res_ilqr_3d = solve_ilqr(&sys3d, &x0_3d, &mut u_ilqr_3d, &cfg_ilqr_3d);
    let a_ilqr_3d = ALLOC.snapshot();
    let st_ilqr_3d = measure_latency(10, &mut timings, || {
        let mut u = [[9.81, 0.0, 0.0, 0.0]; 24];
        let r = solve_ilqr(&sys3d, black_box(&x0_3d), &mut u, &cfg_ilqr_3d);
        black_box(r.final_cost);
    });
    println!(
        "Quadrotor3D (S=12, U=4, N=24) iLQR  : iters={:<2} | cost {:7.2} -> {:6.2} | p50={:7.1} us | p99={:7.1} us | heap={} B",
        res_ilqr_3d.iterations,
        res_ilqr_3d.initial_cost,
        res_ilqr_3d.final_cost,
        st_ilqr_3d.p50_ns as f64 / 1000.0,
        st_ilqr_3d.p99_ns as f64 / 1000.0,
        a_ilqr_3d.bytes_allocated
    );

    // 2. 6-State Planar Quadrotor ALTRO obstacle avoidance (N = 30)
    let mut sys2d = PlanarQuadrotor::default();
    sys2d.target = [0.8, 1.0, 0.0, 0.0, 0.0, 0.0];
    let x0_2d = [-0.8, 1.0, 0.0, 0.8, 0.0, 0.0];
    let obs2d = CylinderObstacle::<6, 2, 0, 1>::new(0.0, 0.95, 0.32);
    let mut u_warm_2d = [[4.905, 4.905]; 30];
    let _ = solve_ilqr(&sys2d, &x0_2d, &mut u_warm_2d, &IlqrConfig::new(0.04, [0.0, 0.0], [14.0, 14.0]));
    let mut cfg_altro_2d = AltroConfig::new(0.04, [0.0, 0.0], [14.0, 14.0]);
    cfg_altro_2d.max_outer_iters = 10;
    cfg_altro_2d.max_inner_iters = 15;
    cfg_altro_2d.constraint_tol = 1e-3;
    cfg_altro_2d.init_penalty = 20.0;
    let mut u_a2d = u_warm_2d;
    ALLOC.reset();
    let res_a2d = solve_altro(&sys2d, &obs2d, &x0_2d, &mut u_a2d, &cfg_altro_2d);
    let a_a2d = ALLOC.snapshot();
    let st_a2d = measure_latency(10, &mut timings, || {
        let mut u = u_warm_2d;
        let r = solve_altro(&sys2d, &obs2d, black_box(&x0_2d), &mut u, &cfg_altro_2d);
        black_box(r.final_max_violation);
    });
    println!(
        "PlanarQuad  (S=6,  U=2, N=30) ALTRO : outer={} inner={:<2} | viol {:.4} -> {:.5} | p50={:7.1} us | p99={:7.1} us | heap={} B",
        res_a2d.outer_iters,
        res_a2d.total_inner_iters,
        res_a2d.initial_max_violation,
        res_a2d.final_max_violation,
        st_a2d.p50_ns as f64 / 1000.0,
        st_a2d.p99_ns as f64 / 1000.0,
        a_a2d.bytes_allocated
    );

    // 3. 12-State 3D Quadrotor ALTRO cylinder avoidance (N = 24)
    let mut sys3d_obs = Quadrotor3D::default();
    sys3d_obs.target = [0.8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let x0_3d_obs = [-0.8, 0.04, 1.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0];
    let obs3d = CylinderObstacle::<12, 4, 0, 1>::new(0.0, 0.0, 0.30);
    let mut u_warm_3d = [[9.81, 0.0, 0.0, 0.0]; 24];
    let _ = solve_ilqr(
        &sys3d_obs,
        &x0_3d_obs,
        &mut u_warm_3d,
        &IlqrConfig::new(0.05, [0.0, -0.8, -0.8, -0.4], [24.0, 0.8, 0.8, 0.4]),
    );
    let mut cfg_altro_3d = AltroConfig::new(0.05, [0.0, -0.8, -0.8, -0.4], [24.0, 0.8, 0.8, 0.4]);
    cfg_altro_3d.max_outer_iters = 10;
    cfg_altro_3d.max_inner_iters = 15;
    cfg_altro_3d.constraint_tol = 1e-3;
    cfg_altro_3d.init_penalty = 25.0;
    let mut u_a3d = u_warm_3d;
    ALLOC.reset();
    let res_a3d = solve_altro(&sys3d_obs, &obs3d, &x0_3d_obs, &mut u_a3d, &cfg_altro_3d);
    let a_a3d = ALLOC.snapshot();
    let mut timings3d = vec![0u64; 40];
    let st_a3d = measure_latency(5, &mut timings3d, || {
        let mut u = u_warm_3d;
        let r = solve_altro(&sys3d_obs, &obs3d, black_box(&x0_3d_obs), &mut u, &cfg_altro_3d);
        black_box(r.final_max_violation);
    });
    println!(
        "Quadrotor3D (S=12, U=4, N=24) ALTRO : outer={} inner={:<2} | viol {:.4} -> {:.5} | p50={:7.1} us | p99={:7.1} us | heap={} B",
        res_a3d.outer_iters,
        res_a3d.total_inner_iters,
        res_a3d.initial_max_violation,
        res_a3d.final_max_violation,
        st_a3d.p50_ns as f64 / 1000.0,
        st_a3d.p99_ns as f64 / 1000.0,
        a_a3d.bytes_allocated
    );

    let exe = env::current_exe().unwrap();
    let reports = audit_binary_symbols(&exe, "quadrotor3d_step_primal").unwrap_or_default();
    let m: usize = reports.iter().map(|r| r.malloc_calls).sum();
    let f: usize = reports.iter().map(|r| r.free_calls).sum();
    println!("Binary audit (quadrotor3d_step_primal): syms={} | _malloc={} | _free={}", reports.len(), m, f);
}
