---
title: 'rt-autodiff: Zero-Allocation, no_std Compiler-Level Reverse-Mode Automatic Differentiation for Real-Time Robotics and Control in Rust'
tags:
  - Rust
  - automatic differentiation
  - robotics
  - model predictive control
  - embedded systems
  - no_std
  - Enzyme
authors:
  - name: Sanjeevi Uthchav
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 22 December 2026
bibliography: refs.bib
---

# Summary

`rt-autodiff` is a zero-dependency, `#![no_std]` Rust library for hard real-time, provably zero-allocation reverse-mode automatic differentiation, nonlinear Model Predictive Control (MPC), and differentiable neural policy optimization. Built around Rust's compiler-integrated `std::autodiff` (LLVM Enzyme) [@moses2020enzyme; @rust_autodiff_tracking], `rt-autodiff` isolates compiler differentiation to loop-free single-step dynamics vector-Jacobian products (VJPs) and orchestrates multi-step reverse sweeps in pure `#![no_std]` Rust via compile-time fixed stack buffers (`StackRolloutEngine`) and an iterative, zero-recursion Griewank binomial checkpointing engine (`RevolveCheckpointEngine`) [@griewank2000revolve].

# Statement of Need

Real-time optimal control, receding-horizon MPC, and differentiable policy learning in robotics require exact gradients within strict sub-millisecond deadlines ($1\text{ kHz}$) and bounded, allocation-free memory footprints. While operator-overloading Rust AD libraries such as `ad-trait` [@rakita2025adtrait] provide flexible differentiation over generic numeric traits, reverse-mode execution relies on dynamically allocated computation tapes and heavyweight `std` dependency graphs, making them unsuitable for bare-metal embedded targets or allocation-forbidden real-time control threads.

Compiler-level automatic differentiation in Rust (`#![feature(autodiff)]`) promises zero-overhead derivatives on idiomatic Rust code. However, binary-level inspection of `rustc 1.103.0-nightly` reveals that applying `#[autodiff_reverse]` directly to a trajectory rollout loop—even a compile-time fixed `[f64; 32]` loop containing zero heap types—causes Enzyme to emit raw libc `malloc` and `free` calls directly in LLVM IR [@uthchav2026rust168037]. These calls silently bypass Rust's `#[global_allocator]` (causing zero-allocation verifiers to report `0` allocations) and fail to link on bare-metal `#![no_std]` targets (`rust-lld: error: undefined symbol: malloc`).

`rt-autodiff` addresses this gap for robotics, embedded systems, and scientific Rust developers by providing:

1. **Guaranteed Heap-Free Reverse-Mode AD:** Restricting `#[autodiff_reverse]` to loop-free single-step dynamics kernels eliminates 100% of libc `_malloc`/`_free` and Rust `GlobalAlloc` calls, enabling clean bare-metal linking on `aarch64-unknown-none` ($29.1\text{ KB}$ `.text`, $0$ undefined symbols).
2. **Iterative `#![no_std]` Revolve Checkpointing:** `RevolveCheckpointEngine<S, U, N, SLOTS>` achieves Griewank-Walther optimal memory-recomputation trade-offs in fixed stack memory with zero recursion, compressing $N = 512$ trajectory SRAM by $51.2\times$ ($16{,}384\text{ B} \to 320\text{ B}$) while remaining under $400\ \mu\text{s}$.
3. **Dual-Layer Binary Allocation Verification:** `rt_autodiff::audit` combines a thread-scoped `#[global_allocator]` tripwire with an automated Mach-O/ELF disassembly auditor (`audit_binary_symbols`) that verifies compiled test binaries contain zero `_malloc`, `_free`, or `__rust_alloc` instructions.
4. **End-to-End Real-Time Robotics & AI Workloads:** Ships nonlinear Cart-Pole ($S=4, U=1$), Planar Quadrotor ($S=6, U=2$), a box-constrained Barzilai-Borwein MPC solver (`solve_mpc_stack`, `solve_mpc_revolve`), and a 49-parameter `#![no_std]` neural feedback policy (`NeuralCartPole`) trained via backpropagation through time (BPTT) through RK4 physics.

# Performance and Verification

Benchmarked on Apple M2 (`aarch64-apple-darwin`, `rustc 1.103.0-nightly`, `lto = "fat"`), `rt-autodiff` `StackRolloutEngine` achieves **6.4x–7.1x faster** reverse-mode gradients than `ad_trait v0.3.1` `ReverseAD` and **5.0x–46.7x faster** gradients than `ad_trait` `ForwardADMulti<adfn<4>>` across $N \in \{16, 32, 64, 128\}$, with `0` Rust allocations and `0` libc `_malloc`/`_free` calls (versus $40\text{ KB}$–$4.02\text{ MB}$ in `ad_trait`). Closed-loop 6-state Quadrotor MPC solves in $162\ \mu\text{s}$ median latency ($265\ \mu\text{s}$ $p_{99}$), and 49-parameter `#![no_std]` neural policy BPTT trains at $35.8\ \mu\text{s}$ per epoch with zero allocations. All gradients are automatically verified against central finite differences and between stack and Revolve engines to $< 10^{-13}$.

# References
