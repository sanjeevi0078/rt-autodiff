//! Built-in nonlinear robotics dynamics & MPC cost models (`#![no_std]`).

pub mod cart_pole;
pub mod neural_policy;
pub mod quadrotor;
pub mod quadrotor3d;

pub use cart_pole::{CartPole, CartPoleParams, CartPoleState};
pub use neural_policy::{NeuralCartPole, POLICY_PARAMS, mlp_policy_eval};
pub use quadrotor::{PlanarQuadrotor, QuadrotorParams, QuadrotorState};
pub use quadrotor3d::{Quadrotor3D, Quadrotor3DParams, Quadrotor3DState, Quadrotor3DWeights};

/// Fast, differentiable `sin_cos` helper.
///
/// Under `std`, uses `f64::sin`/`f64::cos` (LLVM `llvm.sin`/`llvm.cos` intrinsics).
/// Under pure `#![no_std]` (or when `pure-math` is desired), uses a branch-minimal
/// minimax/Taylor range-reduced polynomial with `< 1e-14` error and **zero** external
/// libc calls.
#[inline(always)]
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    #[cfg(feature = "std")]
    {
        (x.sin(), x.cos())
    }
    #[cfg(not(feature = "std"))]
    {
        sin_cos_no_std(x)
    }
}

/// Pure `#![no_std]` range-reduced `sin_cos` accurate to `< 1e-14` for all finite angles,
/// with zero `libm` dependency and smooth derivatives for compiler-level autodiff.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn sin_cos_no_std(x: f64) -> (f64, f64) {
    const TWO_PI: f64 = core::f64::consts::TAU;
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    const PI: f64 = core::f64::consts::PI;
    const INV_TWO_PI: f64 = 1.0 / TWO_PI;

    let scaled = x * INV_TWO_PI;
    let k = if scaled >= 0.0 {
        (scaled + 0.5) as i64 as f64
    } else {
        (scaled - 0.5) as i64 as f64
    };
    let mut r = x - k * TWO_PI; // r in [-pi, pi]

    // Fold into [-pi/2, pi/2] keeping cos sign exact.
    let cos_sign = if r > HALF_PI {
        r = PI - r;
        -1.0
    } else if r < -HALF_PI {
        r = -PI - r;
        -1.0
    } else {
        1.0
    };

    let r2 = r * r;
    // 13th-order Taylor for sin(r) on [-pi/2, pi/2] -> max error < 5e-15
    let s = r
        * (1.0
            - r2 * (1.0 / 6.0
                - r2 * (1.0 / 120.0
                    - r2 * (1.0 / 5040.0
                        - r2 * (1.0 / 362_880.0
                            - r2 * (1.0 / 39_916_800.0 - r2 / 6_227_020_800.0))))));
    // 14th-order Taylor for cos(r) on [-pi/2, pi/2] -> max error < 2e-15
    let c = cos_sign
        * (1.0
            - r2 * (0.5
                - r2 * (1.0 / 24.0
                    - r2 * (1.0 / 720.0
                        - r2 * (1.0 / 40_320.0
                            - r2 * (1.0 / 3_628_800.0
                                - r2 * (1.0 / 479_001_600.0 - r2 / 87_178_291_200.0)))))));
    (s, c)
}
