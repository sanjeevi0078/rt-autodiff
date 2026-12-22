//! Integration tests verifying:
//! 1. Exact gradient accuracy vs. central finite differences for Cart-Pole (S=4, U=1)
//!    and Planar Quadrotor (S=6, U=2).
//! 2. Exact machine-precision equivalence (`< 1e-13`) between `StackRolloutEngine` and
//!    `RevolveCheckpointEngine` across slot budgets `SLOTS = 1, 2, 4, 6, 8, 16`.
//! 3. Strict zero Rust `GlobalAlloc` calls during gradient evaluation and full MPC solves.
//! 4. Closed-loop MPC cost reduction under box control constraints.

use rt_autodiff::audit::CountingAllocator;
use rt_autodiff::{
    CartPole, DifferentiableSystem, MpcConfig, PlanarQuadrotor, RevolveCheckpointEngine,
    StackRolloutEngine, solve_mpc_revolve, solve_mpc_stack,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

fn finite_diff_controls<Sys, const S: usize, const U: usize, const N: usize>(
    sys: &Sys,
    x0: &[f64; S],
    controls: &[[f64; U]; N],
    dt: f64,
    eps: f64,
) -> [[f64; U]; N]
where
    Sys: DifferentiableSystem<S, U>,
{
    let mut grad = [[0.0; U]; N];
    let mut buf = *controls;
    for k in 0..N {
        for j in 0..U {
            let orig = buf[k][j];
            buf[k][j] = orig + eps;
            let fp = StackRolloutEngine::<S, U, N>::rollout_cost(sys, x0, &buf, dt);
            buf[k][j] = orig - eps;
            let fm = StackRolloutEngine::<S, U, N>::rollout_cost(sys, x0, &buf, dt);
            buf[k][j] = orig;
            grad[k][j] = (fp - fm) / (2.0 * eps);
        }
    }
    grad
}

fn max_diff<const U: usize, const N: usize>(a: &[[f64; U]; N], b: &[[f64; U]; N]) -> f64 {
    let mut m = 0.0f64;
    for k in 0..N {
        for j in 0..U {
            m = m.max((a[k][j] - b[k][j]).abs());
        }
    }
    m
}

#[test]
fn cart_pole_stack_and_revolve_match_finite_diff_and_zero_alloc() {
    const N: usize = 32;
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.18, -0.04];
    let dt = 0.02;
    let mut u = [[0.0]; N];
    for (k, uk) in u.iter_mut().enumerate() {
        uk[0] = 0.4 * ((k as f64) * 0.25).sin();
    }

    let grad_fd = finite_diff_controls(&sys, &x0, &u, dt, 1e-6);

    let mut grad_stack = [[0.0]; N];
    let mut gx0_stack = [0.0; 4];
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let rep_stack = StackRolloutEngine::<4, 1, N>::cost_and_grad(
        &sys,
        &x0,
        &u,
        dt,
        &mut grad_stack,
        Some(&mut gx0_stack),
    );
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero(), "StackRolloutEngine allocated!");
    assert_eq!(rep_stack.forward_steps, N);
    assert_eq!(rep_stack.reverse_steps, N);

    let err_fd = max_diff(&grad_stack, &grad_fd);
    assert!(
        err_fd < 1e-5,
        "CartPole stack grad vs FD too large: {err_fd:e}"
    );

    // Verify Revolve across multiple tiny slot counts matches StackRollout to machine precision.
    macro_rules! check_revolve {
        ($slots:expr) => {{
            let mut grad_rev = [[0.0]; N];
            let mut gx0_rev = [0.0; 4];
            ALLOC.reset();
            ALLOC.set_forbid(true);
            let rep_rev = RevolveCheckpointEngine::<4, 1, N, $slots>::cost_and_grad(
                &sys,
                &x0,
                &u,
                dt,
                &mut grad_rev,
                Some(&mut gx0_rev),
            );
            ALLOC.set_forbid(false);
            assert!(
                ALLOC.snapshot().is_zero(),
                "Revolve(SLOTS={}) allocated!",
                $slots
            );
            assert_eq!(rep_rev.reverse_steps, N);
            assert!((rep_rev.total_cost - rep_stack.total_cost).abs() < 1e-12);
            let diff = max_diff(&grad_rev, &grad_stack);
            assert!(
                diff < 1e-13,
                "Revolve(SLOTS={}) control grad mismatch vs Stack: {diff:e}",
                $slots
            );
            for i in 0..4 {
                assert!(
                    (gx0_rev[i] - gx0_stack[i]).abs() < 1e-13,
                    "Revolve(SLOTS={}) gx0[{i}] mismatch",
                    $slots
                );
            }
        }};
    }

    check_revolve!(1);
    check_revolve!(2);
    check_revolve!(4);
    check_revolve!(6);
    check_revolve!(8);
    check_revolve!(16);
    check_revolve!(32);
}

#[test]
fn quadrotor_6state_2input_stack_and_revolve_exact_and_zero_alloc() {
    const N: usize = 40;
    let sys = PlanarQuadrotor::default();
    let x0 = [-0.4, 0.7, 0.12, 0.2, -0.1, 0.05];
    let dt = 0.02;
    let hover = sys.weights.hover_thrust_per_rotor;
    let mut u = [[hover; 2]; N];
    for (k, uk) in u.iter_mut().enumerate() {
        uk[0] = hover + 0.3 * ((k as f64) * 0.2).sin();
        uk[1] = hover - 0.2 * ((k as f64) * 0.17).cos();
    }

    let grad_fd = finite_diff_controls(&sys, &x0, &u, dt, 1e-6);

    let mut grad_stack = [[0.0; 2]; N];
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let rep_stack =
        StackRolloutEngine::<6, 2, N>::cost_and_grad(&sys, &x0, &u, dt, &mut grad_stack, None);
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());

    let err_fd = max_diff(&grad_stack, &grad_fd);
    assert!(
        err_fd < 1e-5,
        "Quadrotor stack grad vs FD too large: {err_fd:e}"
    );

    // Long-horizon tiny-SRAM Revolve check (`SLOTS = 6` -> 6x smaller stack than N=40!)
    let mut grad_rev = [[0.0; 2]; N];
    ALLOC.reset();
    ALLOC.set_forbid(true);
    let rep_rev = RevolveCheckpointEngine::<6, 2, N, 6>::cost_and_grad(
        &sys,
        &x0,
        &u,
        dt,
        &mut grad_rev,
        None,
    );
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());
    assert!((rep_rev.total_cost - rep_stack.total_cost).abs() < 1e-12);
    assert!(max_diff(&grad_rev, &grad_stack) < 1e-13);
}

#[test]
fn mpc_solver_reduces_cost_zero_alloc() {
    const N: usize = 32;
    let sys = PlanarQuadrotor::default();
    let x0 = [-0.5, 0.6, 0.15, 0.1, -0.2, 0.0];
    let hover = sys.weights.hover_thrust_per_rotor;
    let mut u_stack = [[hover; 2]; N];
    let mut u_rev = u_stack;

    let cfg = MpcConfig {
        dt: 0.02,
        max_iters: 40,
        initial_step: 0.08,
        min_step: 1e-6,
        armijo_c: 1e-4,
        grad_tol: 1e-5,
        u_min: [0.0, 0.0],
        u_max: [15.0, 15.0],
    };

    ALLOC.reset();
    ALLOC.set_forbid(true);
    let st_stack = solve_mpc_stack(&sys, &x0, &mut u_stack, &cfg);
    let st_rev = solve_mpc_revolve::<_, 6, 2, N, 6>(&sys, &x0, &mut u_rev, &cfg);
    ALLOC.set_forbid(false);
    assert!(ALLOC.snapshot().is_zero());

    assert!(
        st_stack.final_cost < st_stack.initial_cost * 0.6,
        "MPC did not significantly reduce cost: {} -> {}",
        st_stack.initial_cost,
        st_stack.final_cost
    );
    assert!(
        (st_stack.final_cost - st_rev.final_cost).abs() < 1e-10,
        "Stack vs Revolve MPC diverged: {} vs {}",
        st_stack.final_cost,
        st_rev.final_cost
    );
}
