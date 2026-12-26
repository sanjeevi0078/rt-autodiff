//! Automated Layer-2 Binary Disassembly Test (`--features autodiff --release`).
//!
//! Verifies directly against the compiled Mach-O/ELF binary that:
//! 1. Naive `#[autodiff_reverse]` over a compile-time fixed `[f64; 32]` loop STILL emits
//!    hidden libc `_malloc` and `_free` calls (reproducing the Enzyme blind spot).
//! 2. `rt-autodiff`'s loop-free single-step Enzyme kernels (`cart_pole_step_primal`,
//!    `quadrotor_step_primal`) contain **zero** `_malloc`, **zero** `_free`, and **zero**
//!    `__rust_alloc` calls in their compiled machine code.

#![cfg(feature = "autodiff")]
#![feature(autodiff)]

use std::autodiff::autodiff_reverse;
use std::hint::black_box;

use rt_autodiff::audit::audit_binary_symbols;
use rt_autodiff::systems::cart_pole::{CartPoleParams, CartPoleState, cart_pole_rk4_step};
use rt_autodiff::{
    CartPole, NeuralCartPole, POLICY_PARAMS, PlanarQuadrotor, Quadrotor3D, StackRolloutEngine,
};

#[autodiff_reverse(naive_loop_vjp, Const, Duplicated, Const, Const, Const, Active)]
#[inline(never)]
fn naive_dynamic_loop_primal(
    x0: &CartPoleState,
    controls: &[f64],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    let mut s = *x0;
    let mut cost = 0.0;
    let mut i = 0;
    while i < controls.len() {
        let u = controls[i];
        s = cart_pole_rk4_step(&s, u, dt, p);
        let dx = s[0] - target[0];
        let dth = s[2] - target[2];
        cost += dx * dx + 10.0 * dth * dth + 0.01 * u * u;
        i += 1;
    }
    cost
}

#[test]
fn binary_disassembly_proves_zero_malloc_in_rt_autodiff_kernels() {
    // Ensure all kernels are linked into the test binary.
    let cp = CartPole::default();
    let x0_cp = [0.1, 0.0, 0.15, 0.0];
    let u_cp = [[0.0]; 32];
    let mut g_cp = [[0.0]; 32];
    let _ = black_box(StackRolloutEngine::<4, 1, 32>::cost_and_grad(
        &cp,
        &x0_cp,
        &u_cp,
        0.02,
        &mut g_cp,
        None,
    ));

    let quad = PlanarQuadrotor::default();
    let x0_q = [-0.2, 0.9, 0.1, 0.0, 0.0, 0.0];
    let u_q = [[4.9; 2]; 16];
    let mut g_q = [[0.0; 2]; 16];
    let _ = black_box(StackRolloutEngine::<6, 2, 16>::cost_and_grad(
        &quad,
        &x0_q,
        &u_q,
        0.02,
        &mut g_q,
        None,
    ));

    let q3d = Quadrotor3D::default();
    let x0_3d = [0.0; 12];
    let u_3d = [[9.81, 0.0, 0.0, 0.0]; 8];
    let mut g_3d = [[0.0; 4]; 8];
    let _ = black_box(StackRolloutEngine::<12, 4, 8>::cost_and_grad(
        &q3d,
        &x0_3d,
        &u_3d,
        0.02,
        &mut g_3d,
        None,
    ));

    let ncp = NeuralCartPole::default();
    let theta = [0.05f64; POLICY_PARAMS];
    let mut g_theta = [0.0f64; POLICY_PARAMS];
    let _ = black_box(ncp.bptt_revolve::<32, 6>(&x0_cp, &theta, 0.02, &mut g_theta));

    let u_naive = [0.0f64; 64];
    let mut g_naive = [0.0f64; 64];
    let _ = black_box(naive_loop_vjp(
        &x0_cp,
        black_box(&u_naive[..]),
        black_box(&mut g_naive[..]),
        &cp.target,
        0.02,
        &cp.params,
        1.0,
    ));

    let exe = std::env::current_exe().expect("current_exe");

    // 1. Assert naive loop Enzyme reverse AD emits hidden libc malloc/free on all platforms.
    let naive_audits = audit_binary_symbols(&exe, "naive_dynamic_loop_primal")
        .expect("audit naive_dynamic_loop_primal");
    assert!(
        !naive_audits.is_empty(),
        "expected naive_dynamic_loop_primal diffe symbol in test binary"
    );
    let naive_diffe = naive_audits
        .iter()
        .find(|a| a.symbol.contains("diffe_"))
        .expect("expected _diffe_ symbol for naive_dynamic_loop_primal");
    println!("Naive Enzyme audit: {naive_diffe:?}");
    assert!(
        naive_diffe.malloc_calls > 0 && naive_diffe.free_calls > 0,
        "expected Enzyme to emit libc malloc/free on naive loop, got: {naive_diffe:?}"
    );

    // 2. Assert rt-autodiff step-VJP kernels have ZERO _malloc, ZERO _free, ZERO __rust_alloc!
    for sym_pat in [
        "cart_pole_step_primal",
        "quadrotor_step_primal",
        "quadrotor3d_step_primal",
        "neural_cart_pole_step_primal",
    ] {
        let audits = audit_binary_symbols(&exe, sym_pat).expect("audit rt-autodiff kernel");
        assert!(
            !audits.is_empty(),
            "expected symbol matching {sym_pat} in test binary"
        );
        for a in audits {
            println!("rt-autodiff audit: {a:?}");
            assert!(
                a.is_heap_free(),
                "rt-autodiff kernel {} MUST be 100% heap-free in machine code! Got: {:?}",
                a.symbol,
                a
            );
        }
    }
}
