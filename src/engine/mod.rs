//! Zero-allocation reverse-mode trajectory differentiation engines (`#![no_std]`).
//!
//! - [`stack::StackRolloutEngine`]: stores all `N` states on the stack (`O(N)` memory,
//!   minimum `N` forward steps, `0` heap / `0` `_malloc`).
//! - [`revolve::RevolveCheckpointEngine`]: Griewank's optimal binomial checkpointing
//!   in pure iterative `#![no_std]` Rust (`O(SLOTS)` fixed SRAM for arbitrarily long
//!   horizons `N`, `0` recursion, `0` heap / `0` `_malloc`).

pub mod revolve;
pub mod stack;

pub use revolve::RevolveCheckpointEngine;
pub use stack::StackRolloutEngine;
