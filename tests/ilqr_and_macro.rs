//! Tests for `rt-autodiff` v0.2.0 features:
//! 1. User-defined robotics system via `define_autodiff_step!` macro (zero manual autodiff boilerplate).
//! 2. Zero-allocation `#![no_std]` iLQR solver (`solve_ilqr`) on Cart-Pole (S=4, U=1)
//!    and Planar Quadrotor (S=6, U=2), verifying deeper/faster convergence than PGD and 0 allocs.

#![cfg_attr(feature = "autodiff", feature(autodiff))]

use rt_autodiff::audit::CountingAllocator;
use rt_autodiff::{
    CartPole, IlqrConfig, MpcConfig, PlanarQuadrotor, QuadraticCostHessian,
    RevolveCheckpointEngine, StackRolloutEngine, define_autodiff_step, solve_ilqr, solve_mpc_stack,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

/// Custom user-defined nonlinear damped pendulum (`S = 2`, `U = 1`) built solely with
/// `define_autodiff_step!` — zero manual `#[autodiff_reverse]` boilerplate!
#[derive(Clone, Copy, Debug)]
pub struct UserPendulum {
    pub g: f64,
    pub l: f64,
    pub damping: f64,
}

define_autodiff_step! {
    system: UserPendulum,
    state_dim: 2,
    ctrl_dim: 1,
    primal_fn: user_pendulum_primal,
    vjp_fn: user_pendulum_vjp,
    dynamics: |sys: &UserPendulum, x: &[f64; 2], u: &[f64; 1], dt: f64| -> [f64; 2] {
        // Midpoint (RK2) step of nonlinear pendulum
        let th = x[0];
        let om = x[1];
        let acc1 = -(sys.g / sys.l) * th.sin() - sys.damping * om + u[0];
        let th_mid = th + 0.5 * dt * om;
        let om_mid = om + 0.5 * dt * acc1;
        let acc2 = -(sys.g / sys.l) * th_mid.sin() - sys.damping * om_mid + u[0];
        [th + dt * om_mid, om + dt * acc2]
    },
    stage_cost: |_sys: &UserPendulum, x_next: &[f64; 2], u: &[f64; 1]| -> f64 {
        8.0 * x_next[0] * x_next[0] + 0.5 * x_next[1] * x_next[1] + 0.02 * u[0] * u[0]
    },
    terminal: |_sys: &UserPendulum, x_final: &[f64; 2]| -> (f64, [f64; 2]) {
        (
            40.0 * x_final[0] * x_final[0] + 2.0 * x_final[1] * x_final[1],
            [80.0 * x_final[0], 4.0 * x_final[1]],
        )
    },
}

impl QuadraticCostHessian<2, 1> for UserPendulum {
    fn stage_q_hess_diag(&self) -> [f64; 2] {
        [16.0, 1.0]
    }
    fn stage_r_hess_diag(&self) -> [f64; 1] {
        [0.04]
    }
    fn terminal_q_hess_diag(&self) -> [f64; 2] {
        [80.0, 4.0]
    }
}

#[test]
fn macro_defined_user_system_gradients_revolve_and_ilqr_zero_alloc() {
    const N: usize = 32;
    let pend = UserPendulum {
        g: 9.81,
        l: 1.0,
        damping: 0.1,
    };
    let x0 = [0.6, -0.2];
    let dt = 0.025;
    let mut u = [[0.0]; N];
    for (k, uk) in u.iter_mut().enumerate() {
        uk[0] = 0.3 * ((k as f64) * 0.2).cos();
    }

    // 1. Verify Stack vs Revolve(SLOTS=6) under hard zero-alloc guard
    let mut g_stack = [[0.0]; N];
    let mut g_rev = [[0.0]; N];
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let r_stack = StackRolloutEngine::<2, 1, N>::cost_and_grad(&pend, &x0, &u, dt, &mut g_stack, None);
    let r_rev = RevolveCheckpointEngine::<2, 1, N, 6>::cost_and_grad(&pend, &x0, &u, dt, &mut g_rev, None);
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());
    assert!((r_stack.total_cost - r_rev.total_cost).abs() < 1e-12);
    let max_diff = g_stack
        .iter()
        .zip(g_rev.iter())
        .map(|(a, b)| (a[0] - b[0]).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-13, "macro Revolve mismatch: {max_diff:e}");

    // 2. Verify finite-difference agreement on user macro system
    let eps = 1e-6;
    let mut u_buf = u;
    for k in 0..N {
        let orig = u_buf[k][0];
        u_buf[k][0] = orig + eps;
        let fp = StackRolloutEngine::<2, 1, N>::rollout_cost(&pend, &x0, &u_buf, dt);
        u_buf[k][0] = orig - eps;
        let fm = StackRolloutEngine::<2, 1, N>::rollout_cost(&pend, &x0, &u_buf, dt);
        u_buf[k][0] = orig;
        let fd = (fp - fm) / (2.0 * eps);
        assert!(
            (fd - g_stack[k][0]).abs() < 1e-5,
            "macro grad[{k}] mismatch vs FD: ad={} fd={}",
            g_stack[k][0],
            fd
        );
    }

    // 3. Solve with zero-alloc iLQR directly on the macro-defined system!
    let mut u_opt = [[0.0]; N];
    let cfg = IlqrConfig::new(dt, [-8.0], [8.0]);
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res = solve_ilqr(&pend, &x0, &mut u_opt, &cfg);
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());
    assert!(
        res.final_cost < res.initial_cost * 0.6,
        "iLQR on macro pendulum did not strongly reduce cost: {} -> {}",
        res.initial_cost,
        res.final_cost
    );
}

#[test]
fn ilqr_beats_or_matches_pgd_on_quadrotor_and_cart_pole_zero_alloc() {
    const N: usize = 32;
    let quad = PlanarQuadrotor::default();
    let x0 = [-0.5, 0.6, 0.15, 0.1, -0.2, 0.0];
    let hover = quad.weights.hover_thrust_per_rotor;
    let mut u_ilqr = [[hover; 2]; N];
    let mut u_pgd = u_ilqr;

    let ilqr_cfg = IlqrConfig::new(0.02, [0.0, 0.0], [15.0, 15.0]);
    let pgd_cfg = MpcConfig {
        dt: 0.02,
        max_iters: 20,
        initial_step: 0.05,
        min_step: 1e-6,
        armijo_c: 1e-4,
        grad_tol: 1e-5,
        u_min: [0.0, 0.0],
        u_max: [15.0, 15.0],
    };

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res_ilqr = solve_ilqr(&quad, &x0, &mut u_ilqr, &ilqr_cfg);
    let res_pgd = solve_mpc_stack(&quad, &x0, &mut u_pgd, &pgd_cfg);
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());

    assert!(
        res_ilqr.final_cost < res_pgd.final_cost,
        "Expected iLQR ({}) to beat 20-iter PGD ({}) on 6-state Quadrotor!",
        res_ilqr.final_cost,
        res_pgd.final_cost
    );
    // Verify non-zero feedback gain matrix K_0 was produced
    let k0_norm: f64 = res_ilqr.feedback_gains[0]
        .iter()
        .flatten()
        .map(|v| v * v)
        .sum();
    assert!(k0_norm > 1e-3 && k0_norm.is_finite());

    // Cart-Pole iLQR zero-alloc check
    let cp = CartPole::default();
    let x0_cp = [0.0, 0.0, 0.22, -0.05];
    let mut u_cp = [[0.0]; N];
    let cp_cfg = IlqrConfig::new(0.02, [-15.0], [15.0]);
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let res_cp = solve_ilqr(&cp, &x0_cp, &mut u_cp, &cp_cfg);
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());
    assert!(
        res_cp.final_cost < res_cp.initial_cost * 0.25,
        "CartPole iLQR failed to stabilize: {} -> {}",
        res_cp.initial_cost,
        res_cp.final_cost
    );
}
