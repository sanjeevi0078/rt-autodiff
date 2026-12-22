# `rt-autodiff`

**Provably zero-allocation, `#![no_std]` compiler-level reverse-mode automatic differentiation and real-time MPC for robotics and control in Rust.**

* **Zero runtime dependencies** (`[dependencies]` is empty; pure `#![no_std]` core).
* **7.8× – 8.1× faster** than [`ad_trait`](https://crates.io/crates/ad_trait) ReverseAD and **11.8× – 46.5× faster** than `ad_trait` ForwardAD (`adfn<4>`) on nonlinear RK4 robotics MPC rollouts.
* **Zero Rust `GlobalAlloc` calls AND zero hidden libc `_malloc`/`_free` calls** — verified automatically via Mach-O/ELF binary disassembly (`tests/binary_symbol_audit.rs`).
* **Pure `#![no_std]` Griewank Binomial (Revolve) Checkpointing** (`RevolveCheckpointEngine`) — differentiates long horizons (`N = 128..256+`) inside **320 bytes of fixed stack SRAM** (`12.8× – 25.6×` less memory) with `0.00e0` gradient error and zero recursion.

---

## The Compiler Discovery That Motivated `rt-autodiff`

While auditing `rustc 1.103.0-nightly` + `std::autodiff` (LLVM Enzyme) for hard real-time robotics control (`1 kHz` deadlines), we uncovered a critical systems blind spot:

1. Apply `#[autodiff_reverse]` directly to a trajectory rollout loop — **even a compile-time fixed `[f64; 32]` loop with zero heap types in Rust source**.
2. Inspect Rust's `#[global_allocator]` (`CountingAllocator` / `assert_no_alloc`): it reports **`0` allocations, `0` bytes**.
3. **Disassemble the compiled ARM64 machine code (`objdump` + `otool -Iv`)**: LLVM Enzyme silently emits **4 raw libc `_malloc` calls at function entry and 4 raw libc `_free` calls at function exit** to allocate its reverse-mode loop cache — **completely bypassing Rust's `#[global_allocator]`**, defeating zero-allocation verifiers, and breaking bare-metal `#![no_std]` linking.

### How `rt-autodiff` Eliminates It

`rt-autodiff` restricts `#[autodiff_reverse]` strictly to **loop-free single-step dynamics VJPs** (`DifferentiableSystem::step_vjp`), where Enzyme needs no dynamic tape, and drives the horizon reverse sweep in pure `#![no_std]` Rust using compile-time bounded stack memory:

* **`StackRolloutEngine<S, U, N>`** — `O(N)` fixed stack buffer, exact `N` forward steps, `0` heap, `0` `_malloc`/`_free`.
* **`RevolveCheckpointEngine<S, U, N, SLOTS>`** — iterative, zero-recursion **Griewank-Walther binomial checkpointing** in `O(SLOTS)` fixed SRAM (`0` heap, `0` `_malloc`/`_free`).
* **`audit::audit_binary_symbols`** — Layer-2 binary disassembly verifier that inspects compiled Mach-O/ELF binaries to prove **zero `_malloc`/`_free` instructions** inside differentiable kernels.

---

## Benchmarks (Apple M2, `rustc 1.103.0-nightly`, `--release`, LTO = fat)

### Cart-Pole RK4 MPC (`S = 4, U = 1, N = 32`)

| Method | `p50` (µs) | `p99` (µs) | vs `rt-autodiff` | Rust `GlobalAlloc` | Binary C `_malloc`/`_free` | Max `|Err|` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`rt-autodiff` Stack (`1024 B` stack)** | **13.33** | **30.08** | **1.00×** | **0 (0 B)** | **0 / 0** | `0.00e0` |
| **`rt-autodiff` Revolve (`SLOTS=6`, `240 B`)** | **24.46** | **40.62** | **1.83×** | **0 (0 B)** | **0 / 0** | `0.00e0` |
| Naive `std::autodiff` loop | 10.67 | 13.08 | 0.80× | `0` *(blind!)* | **4 / 4 (breaks `no_std`)** | `8.88e-16` |
| `ad_trait` ReverseAD (`adr`) | 108.38 | 160.08 | **8.13× slower** | 6 (4.04 MB) | std heap | `8.88e-16` |
| `ad_trait` ForwardAD (`adfn<4>`) | 157.54 | 264.42 | **11.82× slower** | 26 (20 KB) | std heap | `4.00e-15` |

### Cart-Pole RK4 MPC (`S = 4, U = 1, N = 128`)

| Method | `p50` (µs) | `p99` (µs) | vs `rt-autodiff` | Rust `GlobalAlloc` | Binary C `_malloc`/`_free` | Max `|Err|` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`rt-autodiff` Stack (`4096 B` stack)** | **55.62** | **83.04** | **1.00×** | **0 (0 B)** | **0 / 0** | `0.00e0` |
| **`rt-autodiff` Revolve (`SLOTS=8`, `320 B`)** | **112.75** | **152.75** | **2.03×** | **0 (0 B)** | **0 / 0** | `0.00e0` |
| Naive `std::autodiff` loop | 45.96 | 68.75 | 0.83× | `0` *(blind!)* | **4 / 4 (breaks `no_std`)** | `5.68e-14` |
| `ad_trait` ReverseAD (`adr`) | 435.62 | 520.62 | **7.83× slower** | 5 (161 KB) | std heap | `2.84e-14` |
| `ad_trait` ForwardAD (`adfn<4>`) | 2,588.21 | 3,430.62 | **46.53× slower** | 98 (326 KB) | std heap | `1.36e-12` |

### Planar Quadrotor 6-State, 2-Control (`S = 6, U = 2, N = 32`)
* **`rt-autodiff` Stack gradient:** `p50 = 8.54 µs`, `p99 = 11.71 µs`, `0` Rust allocs, `0` `_malloc`/`_free`.
* **`rt-autodiff` Revolve (`SLOTS=6`) gradient:** `p50 = 14.42 µs`, `p99 = 28.46 µs`, `0` Rust allocs, `0` `_malloc`/`_free`.
* **Closed-loop 12-iteration box-constrained MPC solve:** `min = 133 µs`, `p50 = 162 µs`, `p99 = 265 µs` (**>3.7× headroom under a 1 kHz real-time deadline**), `0` heap allocations under hard-abort `GlobalAlloc` guard.

### Layer-2 Binary Machine-Code Audit Output
```text
naive_cp_32_primal      | _malloc=4 _free=4 __rust_alloc=0 | heap_free=false
naive_cp_128_primal     | _malloc=4 _free=4 __rust_alloc=0 | heap_free=false
cart_pole_step_primal   | _malloc=0 _free=0 __rust_alloc=0 | heap_free=true
quadrotor_step_primal   | _malloc=0 _free=0 __rust_alloc=0 | heap_free=true
```

---

## Quick Start

### 1. Toolchain Setup (Nightly + Enzyme)
```bash
rustup toolchain install nightly
rustup +nightly component add enzyme
```

### 2. Verify Pure `#![no_std]` Builds
```bash
cargo +nightly check --no-default-features
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly check --no-default-features --features autodiff
```

### 3. Run Full Verification Suite (Including Binary Disassembly `_malloc` Audit)
```bash
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test --release --features autodiff -- --nocapture
```

### 4. Run Closed-Loop 1 kHz Quadrotor MPC Demo & `ad_trait` Benchmark
```bash
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example mpc_closed_loop
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example bench_vs_ad_trait
```

---

## Crate Structure

* `src/traits.rs` — `#![no_std]` `DifferentiableSystem<S, U>` const-generic trait.
* `src/engine/stack.rs` — `StackRolloutEngine<S, U, N>` (`O(N)` fixed stack).
* `src/engine/revolve.rs` — `RevolveCheckpointEngine<S, U, N, SLOTS>` (iterative Griewank binomial checkpointing in `O(SLOTS)` SRAM).
* `src/systems/` — Nonlinear `CartPole` (`S=4, U=1`) and `PlanarQuadrotor` (`S=6, U=2`) RK4 systems with `#[autodiff_reverse]` single-step VJPs.
* `src/mpc.rs` — Zero-allocation Box-Constrained Barzilai-Borwein + Armijo Projected-Gradient MPC solver (`solve_mpc_stack`, `solve_mpc_revolve`).
* `src/audit.rs` — Thread-scoped `CountingAllocator` (`#[global_allocator]`) + Mach-O/ELF binary disassembly `_malloc`/`_free` auditor.
* `UPSTREAM_RUSTC_ISSUE.md` — Minimal reproducer & design note for `rust-lang/rust#124509`.

## License

Dual-licensed under MIT or Apache-2.0.
