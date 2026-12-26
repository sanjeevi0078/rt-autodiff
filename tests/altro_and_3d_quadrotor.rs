//! Verification tests for `v0.3.0`:
//! - 12-state, 4-control 3D Rigid-Body Quadrotor (`Quadrotor3D`) step-VJP accuracy & Revolve parity
//! - Zero-allocation `#![no_std]` Gauss-Newton iLQR on 12-state `Quadrotor3D`
//! - Zero-allocation `#![no_std]` ALTRO (Augmented Lagrangian iLQR) obstacle avoidance on
//!   both 6-state `PlanarQuadrotor` and 12-state `Quadrotor3D`
//! - Generic `rk4_step` helper and optional `nalgebra` interop

use rt_autodiff::audit::CountingAllocator;
use rt_autodiff::{
    AltroConfig, CylinderObstacle, DifferentiableSystem, IlqrConfig, InequalityConstraint,
    PlanarQuadrotor, Quadrotor3D, RevolveCheckpointEngine, StackRolloutEngine, rk4_step,
    solve_altro, solve_ilqr,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

#[test]
fn quadrotor3d_vjp_and_revolve_zero_alloc() {
    let sys = Quadrotor3D::default();
    let x0 = [
        -0.6, 0.4, 0.7, 0.08, -0.06, 0.12, 0.2, -0.1, 0.05, 0.04, -0.03, 0.02,
    ];
    let dt = 0.02;
    let controls: [[f64; 4]; 24] = [[10.2, 0.02, -0.015, 0.01]; 24];

    let mut g_stack = [[0.0; 4]; 24];
    let mut g_rev = [[0.0; 4]; 24];

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let r_stack = StackRolloutEngine::<12, 4, 24>::cost_and_grad(
        &sys,
        &x0,
        &controls,
        dt,
        &mut g_stack,
        None,
    );
    let r_rev = RevolveCheckpointEngine::<12, 4, 24, 6>::cost_and_grad(
        &sys,
        &x0,
        &controls,
        dt,
        &mut g_rev,
        None,
    );
    ALLOC.set_forbid(false);
    let snap = ALLOC.snapshot();
    assert_eq!(snap.alloc_calls, 0, "Quadrotor3D must perform 0 heap allocs");

    assert!((r_stack.total_cost - r_rev.total_cost).abs() < 1e-12);
    let mut max_rev_err = 0.0f64;
    for k in 0..24 {
        for j in 0..4 {
            let e = (g_stack[k][j] - g_rev[k][j]).abs();
            if e > max_rev_err {
                max_rev_err = e;
            }
        }
    }
    assert!(
        max_rev_err < 1e-11,
        "Quadrotor3D Stack vs Revolve max diff = {max_rev_err:.3e}"
    );

    // Check against central finite differences on controls[0..4]
    let eps = 1e-6;
    let mut u_pert = controls;
    for k in [0usize, 5, 11, 23] {
        for j in 0..4 {
            let orig = u_pert[k][j];
            u_pert[k][j] = orig + eps;
            let mut tmp = [[0.0; 4]; 24];
            let cp = StackRolloutEngine::<12, 4, 24>::cost_and_grad(&sys, &x0, &u_pert, dt, &mut tmp, None).total_cost;
            u_pert[k][j] = orig - eps;
            let cm = StackRolloutEngine::<12, 4, 24>::cost_and_grad(&sys, &x0, &u_pert, dt, &mut tmp, None).total_cost;
            u_pert[k][j] = orig;
            let fd = (cp - cm) / (2.0 * eps);
            let rel = (g_stack[k][j] - fd).abs() / (1.0 + fd.abs());
            assert!(
                rel < 1e-5,
                "Quadrotor3D grad mismatch at k={k}, j={j}: ad={}, fd={fd}, rel={rel:.3e}",
                g_stack[k][j]
            );
        }
    }
}

#[test]
fn quadrotor3d_ilqr_zero_alloc_converges() {
    let sys = Quadrotor3D::default();
    let x0 = [
        -0.5, 0.35, 0.65, 0.08, -0.07, 0.1, 0.1, -0.1, 0.0, 0.0, 0.0, 0.0,
    ];
    let mut controls = [[9.81, 0.0, 0.0, 0.0]; 24];
    let cfg = IlqrConfig::new(0.03, [0.0, -0.6, -0.6, -0.4], [22.0, 0.6, 0.6, 0.4]);

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res = solve_ilqr(&sys, &x0, &mut controls, &cfg);
    ALLOC.set_forbid(false);
    let snap = ALLOC.snapshot();

    assert_eq!(snap.alloc_calls, 0, "Quadrotor3D iLQR must do 0 heap allocs");
    assert!(
        res.final_cost < res.initial_cost * 0.65,
        "Quadrotor3D iLQR did not reduce cost strongly: {} -> {}",
        res.initial_cost,
        res.final_cost
    );
}

#[test]
fn altro_planar_quadrotor_obstacle_avoidance_zero_alloc() {
    // Fly planar quadrotor from (-0.8, 1.0) to (0.8, 1.0) around a circular obstacle at (0.0, 0.95)
    let mut sys = PlanarQuadrotor::default();
    sys.target = [0.8, 1.0, 0.0, 0.0, 0.0, 0.0];
    let x0 = [-0.8, 1.0, 0.0, 0.8, 0.0, 0.0];
    let obstacle = CylinderObstacle::<6, 2, 0, 1>::new(0.0, 0.95, 0.32);

    // First solve unconstrained iLQR to verify it collides with the obstacle!
    let mut u_uncon = [[4.905, 4.905]; 30];
    let ilqr_cfg = IlqrConfig::new(0.04, [0.0, 0.0], [14.0, 14.0]);
    let _ = solve_ilqr(&sys, &x0, &mut u_uncon, &ilqr_cfg);
    let mut x = x0;
    let mut uncon_max_viol = 0.0f64;
    for u in &u_uncon {
        let v = obstacle.eval(&x, u)[0];
        if v > uncon_max_viol {
            uncon_max_viol = v;
        }
        x = sys.step_and_cost(&x, u, 0.04).0;
    }
    assert!(
        uncon_max_viol > 0.03,
        "Expected unconstrained trajectory to pass through obstacle, got {uncon_max_viol}"
    );

    // Now run zero-alloc ALTRO warm-started from the colliding trajectory!
    let mut u_altro = u_uncon;
    let mut cfg = AltroConfig::new(0.04, [0.0, 0.0], [14.0, 14.0]);
    cfg.max_outer_iters = 10;
    cfg.max_inner_iters = 15;
    cfg.constraint_tol = 1e-3;
    cfg.init_penalty = 20.0;

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res = solve_altro(&sys, &obstacle, &x0, &mut u_altro, &cfg);
    ALLOC.set_forbid(false);
    let snap = ALLOC.snapshot();

    assert_eq!(snap.alloc_calls, 0, "ALTRO must perform 0 heap allocs");
    assert!(
        res.initial_max_violation > 0.03,
        "Expected initial collision violation > 0.03, got {}",
        res.initial_max_violation
    );
    assert!(
        res.final_max_violation <= 2e-3,
        "ALTRO failed to clear obstacle: initial={} -> final={}",
        res.initial_max_violation,
        res.final_max_violation
    );
}

#[test]
fn altro_quadrotor3d_cylinder_avoidance_zero_alloc() {
    // 12-state 3D Quadrotor flying from (-0.8, 0.04, 1.0) to (0.8, 0.0, 1.0) around a 3D cylinder at (0, 0)
    let mut sys = Quadrotor3D::default();
    sys.target = [0.8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let x0 = [-0.8, 0.04, 1.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0];
    let obstacle = CylinderObstacle::<12, 4, 0, 1>::new(0.0, 0.0, 0.30);

    let mut u = [[9.81, 0.0, 0.0, 0.0]; 24];
    let ilqr_cfg = IlqrConfig::new(0.05, [0.0, -0.8, -0.8, -0.4], [24.0, 0.8, 0.8, 0.4]);
    let _ = solve_ilqr(&sys, &x0, &mut u, &ilqr_cfg);

    let mut cfg = AltroConfig::new(0.05, [0.0, -0.8, -0.8, -0.4], [24.0, 0.8, 0.8, 0.4]);
    cfg.max_outer_iters = 10;
    cfg.max_inner_iters = 15;
    cfg.constraint_tol = 1e-3;
    cfg.init_penalty = 25.0;

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res = solve_altro(&sys, &obstacle, &x0, &mut u, &cfg);
    ALLOC.set_forbid(false);
    let snap = ALLOC.snapshot();

    assert_eq!(snap.alloc_calls, 0, "3D ALTRO must perform 0 heap allocs");
    assert!(
        res.initial_max_violation > 0.02,
        "Expected initial 3D collision violation, got {}",
        res.initial_max_violation
    );
    assert!(
        res.final_max_violation <= 2e-3,
        "3D ALTRO failed to avoid cylinder: {} -> {}",
        res.initial_max_violation,
        res.final_max_violation
    );
}

#[test]
fn rk4_step_helper_matches_harmonic_oscillator() {
    // x_dot = v, v_dot = -x; after dt = 0.01 starting from [1, 0], exact x = cos(0.01)
    let x1 = rk4_step(&[1.0, 0.0], &[0.0], 0.01, |x, _u| [x[1], -x[0]]);
    assert!((x1[0] - 0.01f64.cos()).abs() < 1e-10);
    assert!((x1[1] + 0.01f64.sin()).abs() < 1e-10);
}

#[cfg(feature = "nalgebra")]
#[test]
fn nalgebra_interop_linearize_zero_alloc() {
    use rt_autodiff::interop::{array_to_svector, linearize_step_nalgebra};
    let sys = PlanarQuadrotor::default();
    let x = array_to_svector(&[0.1, 0.9, 0.05, 0.0, 0.0, 0.0]);
    let u = array_to_svector(&[5.0, 4.8]);
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let (a, b, lx, lu) = linearize_step_nalgebra(&sys, &x, &u, 0.02);
    ALLOC.set_forbid(false);
    assert_eq!(ALLOC.snapshot().alloc_calls, 0);
    assert!(a[(0, 3)] > 0.01);
    assert!(b[(4, 0)] > 0.01);
    assert!(lx.norm() > 0.0);
    assert!(lu.norm() > 0.0);
}
