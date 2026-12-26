# Changelog

All notable changes to `rt-autodiff` are documented in this file.

## [0.3.0] - 2026-12-26

### Added
- **Zero-Allocation `#![no_std]` ALTRO Solver (`src/altro.rs`):** Augmented Lagrangian iLQR (`solve_altro`, `AltroConfig`, `AltroResult`, `InequalityConstraint`, `CylinderObstacle`) supporting general nonlinear state and obstacle-avoidance constraints `g(x_k, u_k) <= 0` in compile-time bounded stack memory (`0` heap allocations).
- **12-State, 4-Control 3D Rigid-Body Quadrotor (`src/systems/quadrotor3d.rs`):** Full Newton-Euler 3D quadrotor (`Quadrotor3D`, `S=12, U=4`) with loop-free `std::autodiff` step-VJP (`0` `_malloc`/`_free`), `DifferentiableSystem<12, 4>`, and `QuadraticCostHessian<12, 4>`.
- **ARM Cortex-M7 (`thumbv7em-none-eabihf`) Bare-Metal Proof & `-Z emit-stack-sizes` Static Stack-Bound Verification:** Verified full v0.3.0 suite (all 4 systems + Revolve + iLQR + ALTRO) links cleanly on both `aarch64-unknown-none` (`77.3 KB` ELF, `26.4 KB` static worst-case stack) and `thumbv7em-none-eabihf` (`191.6 KB` flash, `0 B` `.bss`, `24.4 KB` static worst-case stack).
- **Empirical LLVM `attributor` (`heap-to-stack`) Audit (`examples/bench_attributor_vs_rt.rs`):** Benchmarked `-Zautodiff-post-passes=inferattrs,function(sroa),attributor -Cllvm-args=-max-heap-to-stack-size=4096` vs. `rt-autodiff` across `N = 16..512`, proving `attributor` still emits `4` libc `_malloc` calls on nonlinear Cart-Pole RK4 rollouts and fails bare-metal `aarch64-unknown-none` linking (`undefined symbol: malloc`).
- **Optional `#![no_std]` `nalgebra` Interop (`features = ["nalgebra"]`, `src/interop.rs`):** Zero-copy conversions (`array_to_svector`, `svector_to_array`, `rows_to_smatrix`, `linearize_step_nalgebra`) while keeping default `[dependencies]` empty.
- **Generic `#![no_std]` `rk4_step` Helper (`src/dynamics.rs`):** Reusable 4th-order Runge-Kutta integrator for custom user ODEs.

## [0.2.0] - 2026-12-23

### Added
- **Zero-Allocation `#![no_std]` Gauss-Newton iLQR Solver (`src/ilqr.rs`):** Exact Enzyme-derived `(A_k, B_k)` Jacobians via `linearize_step`, pure-`#![no_std]` Cholesky Riccati pass, Levenberg-Marquardt regularization, and time-varying feedback gains `K_k`.
- **Declarative `define_autodiff_step!` Macro (`src/macros.rs`):** Plug in arbitrary custom `#![no_std]` robotics systems with automatic zero-alloc stable-Rust finite-difference fallback.
- **Cross-Platform Linux x86_64 ELF PIE Binary Auditor (`src/audit.rs`):** Added `objdump -R` GOT-relocation and register-indirect/tail-call detection alongside macOS Mach-O `otool -Iv`.

## [0.1.0] - 2026-12-22

### Added
- Initial release with loop-free `std::autodiff` step-VJPs, `StackRolloutEngine`, iterative zero-recursion Griewank-Walther `RevolveCheckpointEngine`, `CartPole`, `PlanarQuadrotor`, `NeuralCartPole` (49-param MLP BPTT), `solve_mpc_stack` / `solve_mpc_revolve`, Mach-O binary `_malloc` auditor, and bare-metal `aarch64-unknown-none` linker proof.
