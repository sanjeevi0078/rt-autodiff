# `rt-autodiff`

[![Crates.io](https://img.shields.io/crates/v/rt-autodiff.svg)](https://crates.io/crates/rt-autodiff)
[![Docs.rs](https://docs.rs/rt-autodiff/badge.svg)](https://docs.rs/rt-autodiff)
[![CI](https://github.com/sanjeevi0078/rt-autodiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjeevi0078/rt-autodiff/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-teal.svg)](#license)

**Provably zero-allocation, `#![no_std]` compiler-level reverse-mode automatic differentiation, real-time MPC, and differentiable neural policy optimization for robotics and embedded control in Rust.**

* **Upstream Rust compiler bug report:** [`rust-lang/rust#168037`](https://github.com/rust-lang/rust/issues/168037) (reproducing Enzyme's libc `malloc`/`free` bypass of `#[global_allocator]` and `#![no_std]`).
* **Zero runtime dependencies** (`[dependencies]` is empty; pure `#![no_std]` core).
* **Links cleanly on bare-metal `aarch64-unknown-none`** (`29.1 KB` `.text`, `640 B` `.rodata`, `0` undefined symbols — while naive `#[autodiff_reverse]` fails with `rust-lld: error: undefined symbol: malloc`).
* **6.4× – 7.1× faster** than [`ad_trait`](https://crates.io/crates/ad_trait) ReverseAD and **5.0× – 46.7× faster** than `ad_trait` ForwardAD (`adfn<4>`) across horizons `N = 16..128`.
* **Zero Rust `GlobalAlloc` calls AND zero hidden libc `_malloc`/`_free` calls** — verified automatically via Mach-O/ELF binary disassembly (`tests/binary_symbol_audit.rs`).
* **Iterative `#![no_std]` Griewank Binomial (Revolve) Checkpointing** — differentiates `N = 512` nonlinear RK4 steps inside **160–320 bytes of fixed stack SRAM** (`51× – 102×` smaller) with `0.00e0` gradient error and zero recursion.
* **End-to-End `#![no_std]` Differentiable Neural Policy (BPTT)** — trains a 49-parameter MLP feedback controller directly through nonlinear physics at **`35.8 µs`/epoch (~28,000 epochs/sec)** with `0` heap allocations.

---

## The Compiler Discovery That Motivated `rt-autodiff`

While auditing `rustc 1.103.0-nightly` + `std::autodiff` (LLVM Enzyme) for hard real-time robotics control (`1 kHz` deadlines), we uncovered a critical systems blind spot:

1. Apply `#[autodiff_reverse]` directly to a trajectory rollout loop — **even a compile-time fixed `[f64; 32]` loop with zero heap types in Rust source**.
2. Inspect Rust's `#[global_allocator]` (`CountingAllocator` / `assert_no_alloc`): it reports **`0` allocations, `0` bytes**.
3. **Disassemble the compiled machine code** (`objdump` + `otool -Iv`) or **cross-compile for bare-metal `aarch64-unknown-none`**: Enzyme silently emits **4 raw libc `_malloc` + 4 `_free` calls**, completely bypassing Rust's `#[global_allocator]` and failing bare-metal linking:

```text
rust-lld: error: undefined symbol: malloc
  >>> referenced by naive_fails.rcgu.o:(diffe_...naive_baremetal_primal)
rust-lld: error: undefined symbol: free
  >>> referenced by naive_fails.rcgu.o:(diffe_...naive_baremetal_primal)
```

### How `rt-autodiff` Eliminates It

`rt-autodiff` restricts `#[autodiff_reverse]` strictly to **loop-free single-step dynamics VJPs** (`DifferentiableSystem::step_vjp`), where Enzyme needs no dynamic tape, and drives the horizon reverse sweep in pure `#![no_std]` Rust using compile-time bounded stack memory:

* **`StackRolloutEngine<S, U, N>`** — `O(N)` fixed stack buffer, exact `N` forward steps, `0` heap, `0` `_malloc`/`_free`.
* **`RevolveCheckpointEngine<S, U, N, SLOTS>`** — iterative, zero-recursion **Griewank-Walther binomial checkpointing** in `O(SLOTS)` fixed SRAM (`0` heap, `0` `_malloc`/`_free`).
* **`audit::audit_binary_symbols`** — Layer-2 binary disassembly verifier that inspects compiled Mach-O/ELF binaries inside `cargo test` to prove **zero `_malloc`/`_free` instructions**.

---

## Benchmarks & Paper Figures (Apple M2, `rustc 1.103.0-nightly`, `lto = "fat"`)

### 1. Scaling vs. `ad_trait v0.3.1` (`N = 16..128`, Cart-Pole RK4 MPC)

![Scaling vs ad_trait](https://raw.githubusercontent.com/sanjeevi0078/rt-autodiff/main/paper/figures/fig1_baselines.png)

| Method | `N=16` (`p50`) | `N=32` (`p50`) | `N=64` (`p50`) | `N=128` (`p50`) | Rust Heap / Binary `_malloc` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`rt-autodiff` Stack** | **5.96 µs** | **9.67 µs** | **19.92 µs** | **40.71 µs** | **0 B / 0** |
| **`rt-autodiff` Revolve** | **8.50 µs** | **14.75 µs** | **30.54 µs** | **83.00 µs** | **0 B / 0** |
| `ad_trait` ReverseAD (`adr`) | 42.17 µs | 64.42 µs | 129.17 µs | 259.96 µs | 40 KB – 4.02 MB / std |
| `ad_trait` ForwardAD (`adfn<4>`) | 29.79 µs | 115.63 µs | 467.58 µs | 1,901.25 µs | 4.9 KB – 326 KB / std |

### 2. Revolve Memory–Latency Pareto Frontier (`N = 64..512`)

![Revolve Pareto Frontier](https://raw.githubusercontent.com/sanjeevi0078/rt-autodiff/main/paper/figures/fig2_revolve_pareto.png)

* At **`N = 512`**: `StackRolloutEngine` uses `16,384 B` (`162.0 µs`); **`Revolve(SLOTS=8)`** compresses SRAM by **51.2×** to **`320 B`** (`371.2 µs`), and **`Revolve(SLOTS=4)`** compresses SRAM by **102.4×** to **`160 B`** (`731.0 µs`, still under 1 kHz!).

### 3. `#![no_std]` Differentiable Neural Policy BPTT & 6-State Quadrotor MPC

![Neural Policy BPTT Training](https://raw.githubusercontent.com/sanjeevi0078/rt-autodiff/main/paper/figures/fig3_neural_bptt.png)

* **Neural Policy BPTT (`4 -> 8 -> 1` MLP = 49 weights through 32 RK4 steps via `Revolve(SLOTS=6)`):** trains from cost `130.95 -> 9.96` in 50 epochs at **`35.8 µs`/epoch**, `0` Rust allocs, `0` libc `_malloc`.
* **Planar Quadrotor (`S=6, U=2, N=32`):** gradient in **`8.54 µs` p50** (`11.71 µs` p99); full 12-iteration closed-loop box-constrained MPC solve in **`162 µs` p50** (`265 µs` p99, `>3.7×` headroom under 1 kHz), `0` heap allocations.

### 4. Bare-Metal `aarch64-unknown-none` & Mach-O Binary Disassembly Proof

| Target / Kernel | Bare-Metal `aarch64-unknown-none` Link | `.text` / `.rodata` | Binary `_malloc` / `_free` |
| :--- | :---: | :---: | :---: |
| Naive `#[autodiff_reverse]` loop | **FAIL (`undefined symbol: malloc`)** | N/A | **4 / 4** |
| **`rt-autodiff` (CartPole + Quadrotor + NeuralCartPole)** | **PASS (`0` undefined symbols)** | **29.1 KB / 640 B** | **0 / 0** |

---

## Quick Start

### 1. Toolchain Setup (Nightly + Enzyme)
```bash
rustup toolchain install nightly
rustup +nightly component add enzyme
rustup +nightly target add aarch64-unknown-none # optional, for bare-metal proof
```

### 2. Verify Pure `#![no_std]` & Full Test Suite (Including Binary `_malloc` Audit)
```bash
cargo +nightly check --no-default-features
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly check --no-default-features --features autodiff
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test --release --features autodiff -- --nocapture
```

### 3. Run Bare-Metal Proof, Closed-Loop MPC, and Paper Benchmarks
```bash
# Bare-metal ELF proof (rt_clean succeeds; naive_fails hits undefined symbol: malloc)
cd baremetal_proof
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly build --release --target aarch64-unknown-none --bin rt_clean

# Closed-loop 1 kHz Quadrotor MPC + binary audit
cd ..
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example mpc_closed_loop

# Head-to-head benchmark vs ad_trait
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example bench_vs_ad_trait
```

---

## Repository Layout

* `src/` — Zero-dependency `#![no_std]` core library (`traits`, `engine/{stack,revolve}`, `systems/{cart_pole,quadrotor,neural_policy}`, `mpc`, `audit`).
* `tests/` — Numerical gradient, Revolve equivalence (`< 1e-13`), zero-alloc guard, and automated Mach-O/ELF binary `_malloc` disassembly tests.
* `baremetal_proof/` — Standalone `#![no_std]` `#![no_main]` `aarch64-unknown-none` linker proof (`rt_clean` vs. `naive_fails`).
* `paper/` — arXiv-ready LaTeX paper (`main.tex`, `refs.bib`), JOSS manuscript (`paper.md`), measured CSV datasets (`data/`), plotting script (`plot_figures.py`), and publication figures (`figures/`).
* `UPSTREAM_RUSTC_ISSUE.md` — Minimal reproducer & design note for `rust-lang/rust#124509`.

## Contributing & Support

Contributions, bug reports, and new `#![no_std]` dynamical systems or solvers are welcome:
* **Report bugs or request features:** Open an issue at https://github.com/sanjeevi0078/rt-autodiff/issues.
* **Upstream `std::autodiff` compiler issue:** Tracked at https://github.com/rust-lang/rust/issues/168037 (related to `rust-lang/rust#124509`).
* **Pull requests:** Please ensure `cargo check --no-default-features`, `cargo test`, and `RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test --release --features autodiff` pass with zero warnings.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
