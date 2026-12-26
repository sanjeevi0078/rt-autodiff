//! `rt-autodiff`: Zero-allocation, hard-real-time differentiable control & robotics kernels.
//!
//! Core library is `#![no_std]`-compatible by default (`--no-default-features`).
//!
//! ## Core Discovery & Architecture
//! On `rustc` nightly with `std::autodiff` (LLVM Enzyme), applying `#[autodiff_reverse]`
//! directly to a trajectory rollout loop — even a compile-time fixed `[f64; N]` loop —
//! causes Enzyme to emit raw libc `_malloc`/`_free` tape calls that completely bypass
//! Rust's `#[global_allocator]` and break strict `#![no_std]` linking.
//!
//! `rt-autodiff` eliminates 100% of those hidden allocations by restricting `#[autodiff_reverse]`
//! to loop-free single-step dynamics VJPs ([`traits::DifferentiableSystem`]) and driving the
//! horizon reverse sweep via:
//! - [`engine::StackRolloutEngine`] (`O(N)` fixed stack buffer, 0 heap, 0 `_malloc`)
//! - [`engine::RevolveCheckpointEngine`] (Griewank binomial checkpointing in `O(SLOTS)` fixed SRAM)

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(feature = "autodiff", feature(autodiff))]

pub mod altro;
pub mod dynamics;
pub mod engine;
pub mod ilqr;
pub mod macros;
pub mod mpc;
pub mod systems;
pub mod traits;

#[cfg(feature = "nalgebra")]
pub mod interop;

#[cfg(feature = "std")]
pub mod audit;

pub use altro::{AltroConfig, AltroResult, CylinderObstacle, InequalityConstraint, solve_altro};
pub use dynamics::rk4_step;
pub use engine::{RevolveCheckpointEngine, StackRolloutEngine};
pub use ilqr::{IlqrConfig, IlqrResult, QuadraticCostHessian, linearize_step, solve_ilqr};
pub use mpc::{MpcConfig, MpcSolveStats, solve_mpc_revolve, solve_mpc_stack, warm_start_shift};
pub use systems::{
    CartPole, NeuralCartPole, POLICY_PARAMS, PlanarQuadrotor, Quadrotor3D, Quadrotor3DParams,
    Quadrotor3DState, Quadrotor3DWeights,
};
pub use traits::{DifferentiableSystem, ReverseReport};
