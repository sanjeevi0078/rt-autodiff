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
  - name: Sanjeevi Uthchav S
    orcid: "0009-0003-0222-5182"
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 22 December 2026
bibliography: paper.bib
---

# Summary

`rt-autodiff` is a zero-dependency, `#![no_std]` Rust library for hard real-time, provably zero-allocation reverse-mode automatic differentiation (AD), nonlinear Model Predictive Control (MPC), and differentiable neural policy optimization. Built around Rust's compiler-integrated `std::autodiff` (backed by LLVM Enzyme) [@moses2020enzyme; @rust_autodiff_tracking], `rt-autodiff` isolates compiler differentiation to loop-free single-step dynamics vector-Jacobian products (VJPs) and orchestrates multi-step horizon reverse sweeps in pure `#![no_std]` Rust using compile-time bounded stack buffers (`StackRolloutEngine`) and an iterative, zero-recursion Griewank binomial checkpointing engine (`RevolveCheckpointEngine`) [@griewank2000revolve]. To guarantee that no hidden dynamic allocations occur beneath Rust's runtime, the crate also includes a dual-layer allocation auditor combining a thread-scoped `#[global_allocator]` tripwire with automated Mach-O and ELF binary disassembly verification.

# Statement of need

Real-time trajectory optimization, receding-horizon MPC, and differentiable policy learning in robotics require exact gradients of nonlinear physics rollouts within strict sub-millisecond deadlines ($500\text{ Hz}$--$1\text{ kHz}$) and bounded, deterministic memory footprints. Deploying such controllers on flight hardware, embedded microcontrollers, or real-time control threads forbids garbage-collection pauses, dynamic heap fragmentation, allocator locks, and unbounded stack recursion.

Rust's memory safety, strict aliasing guarantees (`noalias`), const generics, and `#![no_std]` ecosystem make it well-suited for embedded robotics and scientific computing. However, binary-level inspection of `rustc 1.103.0-nightly` reveals a critical systems hazard when using `std::autodiff` directly for trajectory optimization: applying `#[autodiff_reverse]` to a rollout loop---even a compile-time fixed `[f64; 32]` loop containing zero heap types in Rust source---causes LLVM Enzyme to emit raw libc `malloc` and `free` calls directly in LLVM IR to allocate its reverse-mode loop cache [@uthchav2026rust168037]. These compiler-inserted calls silently bypass Rust's `#[global_allocator]` (causing zero-allocation verifiers to falsely report `0` allocations) and fail unconditionally at link time on bare-metal `#![no_std]` targets (`rust-lld: error: undefined symbol: malloc`). `rt-autodiff` solves this problem for robotics, embedded control, and differentiable-physics researchers by providing a verified, heap-free reverse-mode architecture that links cleanly on bare-metal ARM64 while retaining compiler-level AD speed.

# State of the field

In C++ robotics, symbolic code-generation frameworks such as CasADi [@andersson2019casadi] and analytical rigid-body derivative libraries such as Pinocchio [@carpentier2019pinocchio] achieve high throughput, but lack Rust's compile-time memory safety and require C++ toolchains or offline code generation.

Within Rust, operator-overloading AD libraries such as `ad-trait` [@rakita2025adtrait] provide ergonomic generic differentiation integrated with `nalgebra` and `ndarray`. However, reverse-mode execution in operator-overloading crates relies on dynamically allocated computation tapes and heavyweight `std` dependency graphs (`ad_trait v0.3.1` pulls 188 transitive crates and allocates $40\text{ KB}$--$4.02\text{ MB}$ per reverse-mode call on nonlinear Cart-Pole rollouts), making them incompatible with bare-metal `#![no_std]` or zero-allocation control loops. Conversely, using `rustc`'s native `#[autodiff_reverse]` [@moses2021enzyme_gpu; @rust_autodiff_tracking] directly over rollout loops injects hidden libc `malloc`/`free` calls. Rather than patching an existing `std`-bound operator-overloading crate, a standalone `#![no_std]`, zero-dependency crate built around loop-free compiler step-VJPs and compile-time bounded checkpointing was required to achieve strict zero-allocation and bare-metal linkability.

# Software design

`rt-autodiff` is structured around four modular components with zero external runtime dependencies:

1. **Loop-Free Step-VJP Isolation (`traits.rs`, `systems/`):** Users implement the const-generic `#![no_std]` trait `DifferentiableSystem<const S: usize, const U: usize>`, defining a single loop-free integration step (`step_and_cost`), terminal gradient (`terminal_cost_and_grad`), and single-step VJP (`step_vjp`). Because `#[autodiff_reverse]` is applied strictly to the loop-free single step, Enzyme synthesizes pure register/stack machine code with zero `malloc`/`free` calls. Built-in systems include nonlinear 4-state, 1-input Cart-Pole RK4 (`CartPole`), 6-state, 2-input Planar Quadrotor RK4 (`PlanarQuadrotor`), and a 49-parameter `#![no_std]` `4 -> 8 -> 1` neural feedback controller (`NeuralCartPole`) with zero-`libm` smooth activations and range-reduced minimax trigonometry.
2. **Compile-Time Bounded Reverse-Mode Engines (`engine/`):** `StackRolloutEngine<S, U, N>` stores all $N$ primal states in a fixed stack array (`[[f64; S]; N]`), requiring exact $N$ forward steps and zero heap allocations. For long horizons under tight SRAM limits, `RevolveCheckpointEngine<S, U, N, SLOTS>` implements Griewank and Walther's optimal binomial checkpointing [@griewank2000revolve] as a zero-recursion iterative stack machine of fixed capacity `SLOTS`, pre-populating the initial descending checkpoint spine during the first forward pass.
3. **Real-Time Control & Differentiable Policy Optimization (`mpc.rs`, `neural_policy.rs`):** Implements a zero-allocation box-constrained receding-horizon MPC solver (`solve_mpc_stack`, `solve_mpc_revolve`) using Barzilai-Borwein spectral step sizing with Armijo backtracking line search, alongside zero-allocation backpropagation through time (`bptt_stack`, `bptt_revolve`) for training closed-loop neural controllers through nonlinear physics.
4. **Dual-Layer Allocation Verifier (`audit.rs`):** Combines a thread-scoped `CountingAllocator` (`#[global_allocator]`) with `audit_binary_symbols`, which invokes `nm`, `otool -Iv` (macOS Mach-O), or `objdump -R` (Linux ELF GOT relocations) plus `objdump -d` inside automated integration tests (`tests/binary_symbol_audit.rs`) to prove zero `_malloc`, `_free`, and `__rust_alloc` instructions in compiled binaries across both macOS ARM64 and Linux x86_64.

![Cart-Pole RK4 MPC median gradient latency and speedup compared against `ad_trait` on Apple M2 ($N = 16\text{--}128$).](figures/fig1_baselines.png)

![Measured Revolve memory--latency Pareto frontier across horizons $N = 64\text{--}512$ with zero heap allocations.](figures/fig2_revolve_pareto.png)

# Research impact statement

`rt-autodiff` delivers immediate empirical, compiler, and systems-engineering impact for the Rust scientific computing and robotics communities:

* **Upstream Rust Compiler Contribution:** Our binary-level audit identified and reported the silent libc `malloc`/`free` bypass of `#[global_allocator]` and `#![no_std]` in `rustc` nightly `std::autodiff` as upstream issue `rust-lang/rust#168037` [@uthchav2026rust168037], providing a minimal reproducer linked to tracking issue `#124509`.
* **Bare-Metal Embedded Linkability:** Cross-compilation CI (`baremetal_proof/`) proves that naive `#[autodiff_reverse]` over `[f64; 32]` fails linking on `aarch64-unknown-none` (`undefined symbol: malloc`), whereas `rt-autodiff` (including all three nonlinear systems and Revolve) links cleanly into a $29.1\text{ KB}$ self-contained bare-metal ELF with zero undefined symbols.
* **Quantitative Performance & Memory Gains:** Benchmarked on Apple M2 (`rustc 1.103.0-nightly`, `lto = "fat"`), `rt-autodiff` `StackRolloutEngine` is **6.4x--7.1x faster** than `ad_trait v0.3.1` `ReverseAD` and **5.0x--46.7x faster** than `ad_trait` `ForwardADMulti<adfn<4>>` across $N \in \{16, 32, 64, 128\}$ while allocating `0` bytes. At $N = 512$, `RevolveCheckpointEngine` (`SLOTS = 8`) compresses fixed SRAM by **51.2x** ($16{,}384\text{ B} \to 320\text{ B}$, $371\ \mu\text{s}$), closed-loop 6-state Quadrotor MPC solves in $162\ \mu\text{s}$ median ($265\ \mu\text{s}$ $p_{99}$), and 49-parameter `#![no_std]` neural policy BPTT trains at $35.8\ \mu\text{s}$/epoch with zero heap allocations. The library is published on `crates.io` (`rt-autodiff` v0.1.0) with hosted documentation on `docs.rs` and continuous integration covering stable, `#![no_std]`, nightly Enzyme, Linux ELF binary audits, and bare-metal linking.

# AI usage disclosure

An AI coding assistant (Google Antigravity / Gemini) was used to assist with initial Rust module scaffolding, test/benchmark boilerplate, plotting scripts, and manuscript drafting. The human author directed the research investigation, selected the problem formulation and real-time robotics focus, ran and validated all local benchmarks, compiler diagnostics, Mach-O/ELF disassembly audits, and bare-metal cross-compilation experiments, published the crate on `crates.io`, filed the upstream compiler report (`rust-lang/rust#168037`), and takes full responsibility for all software functionality, empirical measurements, and scientific claims.

# References
