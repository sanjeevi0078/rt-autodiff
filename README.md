<img src="https://raw.githubusercontent.com/sanjeevi0078/rt-autodiff/main/docs/assets/hero.svg" width="100%" alt="Rust counted zero allocations. The binary had four mallocs. rt-autodiff has none, checked by disassembly.">

# rt-autodiff

**Exact gradients and trajectory optimisation for robot controllers, in `#![no_std]` Rust that never touches the heap.**

[![Crates.io](https://img.shields.io/crates/v/rt-autodiff.svg)](https://crates.io/crates/rt-autodiff)
[![Docs.rs](https://docs.rs/rt-autodiff/badge.svg)](https://docs.rs/rt-autodiff)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25525336.svg)](https://doi.org/10.5281/zenodo.25525336)
[![CI](https://github.com/sanjeevi0078/rt-autodiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjeevi0078/rt-autodiff/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-teal.svg)](#license)

A flight controller has about a millisecond to decide its next move, on a chip with no operating system and no heap. rt-autodiff computes the gradients it needs in fixed stack memory, and its tests disassemble the compiled binary to prove no `malloc` slipped in.

| | |
|---|---|
| **6.4× to 7.1×** faster | than `ad_trait` reverse mode, horizons 16 to 128 |
| **320 bytes** | to differentiate 512 nonlinear RK4 steps (51× less than storing them all) |
| **0** | heap allocations and 0 `malloc` calls in the final binary |
| **2** | bare-metal targets that link cleanly: `aarch64` and ARM Cortex-M7 |

<sub>Measured on an Apple M2 with nightly Rust. Full tables, percentiles and method are <a href="#benchmarks--paper-figures-apple-m2-rustc-11030-nightly-lto--fat">below</a>.</sub>

[The discovery](#the-compiler-discovery-that-motivated-rt-autodiff) · [Quick start](#quick-start) · [Bring your own robot](#bring-your-own-robot-define_autodiff_step--rk4_step) · [Blog post](https://github.com/sanjeevi0078/rt-autodiff/blob/main/BLOG_POST.md) · [Preprint](https://doi.org/10.5281/zenodo.25525336)

<details>
<summary><b>Everything it includes (v0.3.0)</b></summary>
<br>

* **Upstream Rust & LLVM Enzyme Impact:** [`rust-lang/rust#168037`](https://github.com/rust-lang/rust/issues/168037) → spawned [`EnzymeAD/Enzyme#4288`](https://github.com/EnzymeAD/Enzyme/issues/4288), [`#4289`](https://github.com/EnzymeAD/Enzyme/issues/4289), draft PR [`rust-lang/rust#168091`](https://github.com/rust-lang/rust/pull/168091), and the `#wg-autodiff > allocator` Zulip design thread.
* **Zero default runtime dependencies** (pure `#![no_std]` core; optional `nalgebra` interop via `--features nalgebra`).
* **Zero-Allocation `#![no_std]` ALTRO Solver (new in `v0.3.0`):** Augmented Lagrangian iLQR (`solve_altro`) for general nonlinear state and obstacle-avoidance constraints $g(x_k, u_k) \le 0$ — clears 2D & 3D cylindrical obstacles with `0 B` heap and `0` `_malloc`.
* **12-State, 4-Control 3D Rigid-Body Quadrotor (new in `v0.3.0`):** Full Newton-Euler `Quadrotor3D` (`S=12, U=4`) with loop-free `std::autodiff` step-VJPs (`0` `_malloc`), Revolve, iLQR (`1.59 ms` p50), and 3D ALTRO cylinder avoidance (`0 B` heap).
* **Dual-Architecture Bare-Metal & Static Stack-Bound Proof (new in `v0.3.0`):** Links cleanly on BOTH **`aarch64-unknown-none`** (`77.3 KB` ELF, `26.4 KB` static worst-case stack) and **ARM Cortex-M7 `thumbv7em-none-eabihf`** (`191.6 KB` flash, `0 B` `.bss`, `24.4 KB` static worst-case stack via `-Z emit-stack-sizes`), while naive fixed-loop `#[autodiff_reverse]` fails with `undefined symbol: malloc` even under LLVM `attributor` heap-to-stack!
* **Ergonomic `define_autodiff_step!` macro & `rk4_step` helper:** Define any custom `#![no_std]` dynamical system in ~15 lines of plain Rust and get zero-`_malloc` Enzyme step-VJPs, Revolve, iLQR, and ALTRO (with automatic stable-Rust fallback).
* **6.4× – 7.1× faster** than [`ad_trait`](https://crates.io/crates/ad_trait) ReverseAD and **5.0× – 46.7× faster** than `ad_trait` ForwardAD (`adfn<4>`) across horizons `N = 16..128`.
* **Iterative `#![no_std]` Griewank Binomial (Revolve) Checkpointing** — differentiates `N = 512` nonlinear RK4 steps inside **160–320 bytes of fixed stack SRAM** (`51× – 102×` smaller) with `< 1e-13` gradient agreement and zero recursion.

</details>

---

## The Compiler Discovery That Motivated `rt-autodiff`

While auditing `rustc 1.103.0-nightly` + `std::autodiff` (LLVM Enzyme) for hard real-time robotics control (`1 kHz` deadlines), we uncovered a critical systems blind spot:

1. Apply `#[autodiff_reverse]` directly to a trajectory rollout loop — **even a compile-time fixed `[f64; 32]` loop with zero heap types in Rust source**.
2. Inspect Rust's `#[global_allocator]` (`CountingAllocator` / `assert_no_alloc`): it reports **`0` allocations, `0` bytes**.
3. **Disassemble the compiled machine code** (`objdump` + `otool -Iv` / `objdump -R`) or **cross-compile for bare-metal `aarch64-unknown-none`**: Enzyme silently emits raw libc `_malloc`/`_free` calls, completely bypassing Rust's `#[global_allocator]` and failing bare-metal linking:

```text
rust-lld: error: undefined symbol: malloc
  >>> referenced by naive_fails.rcgu.o:(diffe_...naive_baremetal_primal)
rust-lld: error: undefined symbol: free
  >>> referenced by naive_fails.rcgu.o:(diffe_...naive_baremetal_primal)
```

Even enabling LLVM's post-Enzyme `attributor` heap-to-stack pass (`-Zautodiff-post-passes=inferattrs,function(sroa),attributor -Cllvm-args=-max-heap-to-stack-size=4096`) **still leaves `4` libc `_malloc` calls** on nonlinear Cart-Pole RK4 (`N = 16..512`, even when per-tape size is `128 B`) and **still fails bare-metal `aarch64-unknown-none` linking** (`3` unresolved `malloc` references).

### How `rt-autodiff` Eliminates It

`rt-autodiff` restricts `#[autodiff_reverse]` strictly to **loop-free single-step dynamics VJPs** (`DifferentiableSystem::step_vjp`), where Enzyme needs no dynamic tape, and drives the horizon reverse sweep in pure `#![no_std]` Rust using compile-time bounded stack memory:

* **`StackRolloutEngine<S, U, N>`** — `O(N)` fixed stack buffer, exact `N` forward steps, `0` heap, `0` `_malloc`/`_free`.
* **`RevolveCheckpointEngine<S, U, N, SLOTS>`** — iterative, zero-recursion **Griewank-Walther binomial checkpointing** in `O(SLOTS)` fixed SRAM (`0` heap, `0` `_malloc`/`_free`).
* **`solve_ilqr` & `solve_altro`** — fixed-stack Gauss-Newton iLQR and Augmented Lagrangian obstacle-avoidance trajectory optimization.
* **`audit::audit_binary_symbols`** — Layer-2 binary disassembly verifier inspecting compiled Mach-O and Linux ELF PIE binaries inside `cargo test` to prove **zero `_malloc`/`_free` instructions**.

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

### 2. LLVM `attributor` (`heap-to-stack`) vs. `rt-autodiff` (`N = 16..512`, Cart-Pole RK4)

| Strategy | `N=16` (`p50` / `p99`) | `N=32` (`p50`) | `N=128` (`p50`) | `N=512` (`p50`) | Binary `_malloc` / `_free` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Naive `-Zautodiff=Enable` | 6.29 / 55.08 µs | 7.71 µs | 33.50 µs | 134.71 µs | **4 / 4** (fails bare-metal) |
| Naive + `attributor` (`4 KB` cap) | 5.96 / 9.54 µs | 7.62 µs | 33.08 µs | 133.17 µs | **4 / 4** (fails bare-metal) |
| **`rt-autodiff` Stack** | **4.83 / 4.88 µs** | **9.67 µs** | **40.67 µs** | **163.50 µs** | **0 / 0** (bare-metal PASS) |
| **`rt-autodiff` Revolve (`SLOTS=8`)** | **7.00 / 19.21 µs** | **14.79 µs** | **83.04 µs** | **375.83 µs** | **0 / 0** (`320 B` SRAM!) |

### 3. Revolve Memory–Latency Pareto Frontier (`N = 64..512`)

![Revolve Pareto Frontier](https://raw.githubusercontent.com/sanjeevi0078/rt-autodiff/main/paper/figures/fig2_revolve_pareto.png)

* At **`N = 512`**: `StackRolloutEngine` uses `16,384 B` (`162.0 µs`); **`Revolve(SLOTS=8)`** compresses SRAM by **51.2×** to **`320 B`** (`371.2 µs`), and **`Revolve(SLOTS=4)`** compresses SRAM by **102.4×** to **`160 B`** (`731.0 µs`, still under 1 kHz!).

### 4. `#![no_std]` iLQR, 12-State 3D Quadrotor & ALTRO Obstacle Avoidance (`v0.3.0`)

| System & Solver | Problem Size | Convergence / Obstacle Clearance | `p50` | `p99` | Rust Heap / `_malloc` |
| :--- | :---: | :--- | ---: | ---: | :---: |
| **Cart-Pole `solve_ilqr`** | `S=4, U=1, N=32` | 5 iters (`441.25 → 12.47`, 2.4× faster than PGD) | **155.4 µs** | 370.3 µs | **0 B / 0** |
| **Planar Quadrotor `solve_ilqr`** | `S=6, U=2, N=32` | 6 iters (`135.38 → 66.73`, 3.0× under 1 kHz) | **210.8 µs** | 332.4 µs | **0 B / 0** |
| **3D Quadrotor `solve_ilqr`** | `S=12, U=4, N=24` | 14 iters (`90.20 → 52.10`, >600 Hz cold-start) | **1.59 ms** | 2.34 ms | **0 B / 0** |
| **Planar Quadrotor `solve_altro`** | `S=6, U=2, N=30` | Obstacle viol `0.0958 → 0.00003` (3,190× drop) | **3.16 ms** | 3.99 ms | **0 B / 0** |
| **3D Quadrotor `solve_altro`** | `S=12, U=4, N=24` | 3D cylinder viol `0.0892 → 0.00065` | **7.79 ms** | 8.72 ms | **0 B / 0** |
| **Neural Policy BPTT (`Revolve`)** | 49-param MLP, `N=32` | 50 epochs (`130.95 → 9.96`, ~28k ep/s) | **35.8 µs/ep** | — | **0 B / 0** |

![Neural Policy BPTT Training](https://raw.githubusercontent.com/sanjeevi0078/rt-autodiff/main/paper/figures/fig3_neural_bptt.png)

### 5. Bare-Metal Dual-Architecture & Static Worst-Case Stack Proof (`-Z emit-stack-sizes`)

| Bare-Metal Target (`rt_clean` v0.3.0 — all 4 systems + Revolve + iLQR + ALTRO) | Link Status | Flash (`.text`) / `.bss` | Static Worst-Case Stack Bound | Binary `_malloc` |
| :--- | :---: | :---: | :---: | :---: |
| Naive `#[autodiff_reverse]` (`aarch64-unknown-none`, default & `attributor`) | **FAIL** (`undef malloc`) | N/A | N/A | **3–4** |
| **`rt-autodiff` on `aarch64-unknown-none`** | **PASS (`0` undef)** | **77.3 KB / 0 B** | **26.4 KB** (`_start` + deepest leaf) | **0** |
| **`rt-autodiff` on ARM Cortex-M7 (`thumbv7em-none-eabihf`)** | **PASS (`0` undef)** | **191.6 KB / 0 B** | **24.4 KB** (`_start` + deepest leaf) | **0** |

---

## Bring Your Own Robot (`define_autodiff_step!` + `rk4_step`)

```rust
use rt_autodiff::{define_autodiff_step, rk4_step, IlqrConfig, solve_ilqr};

#[derive(Clone, Copy)]
pub struct Pendulum { pub g: f64, pub l: f64, pub damping: f64 }

define_autodiff_step! {
    system: Pendulum,
    state_dim: 2,
    ctrl_dim: 1,
    primal_fn: pendulum_step_primal,
    vjp_fn: pendulum_step_vjp,
    dynamics: |sys: &Pendulum, x: &[f64; 2], u: &[f64; 1], dt: f64| -> [f64; 2] {
        rk4_step(x, u, dt, |s, ctrl| {
            [s[1], -(sys.g / sys.l) * s[0].sin() - sys.damping * s[1] + ctrl[0]]
        })
    },
    stage_cost: |_sys: &Pendulum, xn: &[f64; 2], u: &[f64; 1]| -> f64 {
        8.0 * xn[0] * xn[0] + 0.5 * xn[1] * xn[1] + 0.02 * u[0] * u[0]
    },
    terminal: |_sys: &Pendulum, xf: &[f64; 2]| -> (f64, [f64; 2]) {
        (40.0 * xf[0] * xf[0] + 2.0 * xf[1] * xf[1], [80.0 * xf[0], 4.0 * xf[1]])
    },
}
```

Enable optional `#![no_std]` `nalgebra` interop with `rt-autodiff = { version = "0.3", default-features = false, features = ["nalgebra"] }`.

---

## Quick Start

```bash
# 1. Toolchain setup (nightly + Enzyme + bare-metal targets)
rustup toolchain install nightly
rustup +nightly component add enzyme llvm-tools
rustup +nightly target add aarch64-unknown-none thumbv7em-none-eabihf

# 2. Verify pure #![no_std] & full release Enzyme test suite (incl. 4-system _malloc audit)
cargo check --no-default-features
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test --release --features autodiff,nalgebra --lib --tests -- --nocapture

# 3. Bare-metal aarch64 & ARM Cortex-M7 ELF + static stack-size proof
cd baremetal_proof
RUSTFLAGS="-Zautodiff=Enable,NoTT -Z emit-stack-sizes" cargo +nightly build --release --target thumbv7em-none-eabihf --bin rt_clean

# 4. Run 12-state 3D Quadrotor & ALTRO obstacle-avoidance benchmark
cd ..
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example altro_3d_quadrotor
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
