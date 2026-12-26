# When `#[global_allocator]` Lies: Catching Hidden libc `malloc` in Rust's `std::autodiff`

*By Sanjeevi Uthchav S — December 2026*
*Code & benchmarks: [github.com/sanjeevi0078/rt-autodiff](https://github.com/sanjeevi0078/rt-autodiff) (`v0.3.0` on [crates.io](https://crates.io/crates/rt-autodiff)) | Upstream issue: [rust-lang/rust#168037](https://github.com/rust-lang/rust/issues/168037)*

---

If you write hard real-time Rust—flight controllers, robotic manipulators, audio DSP, or bare-metal firmware—you live by one rule: **no dynamic heap allocations in the hot loop**.

Usually, Rust makes enforcing that rule straightforward. Drop in a custom `#[global_allocator]` (like `assert_no_alloc`), or compile with `#![no_std]` without `extern crate alloc`, and if anything tries to hit the heap, your test aborts or your crate refuses to compile.

At least, that is what I assumed until I started benchmarking Rust's nightly compiler-level automatic differentiation (`#[feature(autodiff)]`, powered by LLVM Enzyme) for 1 kHz real-time robotics control.

Here is how `#[global_allocator]` told me **`0 allocations, 0 bytes`** while my compiled ARM64 binary was silently calling libc `malloc` four times per control step—what I found inside `Enzyme/CacheUtility.cpp`, why LLVM's `attributor` `heap-to-stack` pass still didn't save a nonlinear RK4 loop, and the `#![no_std]` architecture I built around it.

---

## 1. The Blind Spot: `0` Rust Allocations, `4` Hidden `bl _malloc` Calls

I took a pure-Rust nonlinear Cart-Pole RK4 trajectory rollout over a **compile-time fixed `[f64; 32]` array**—zero `Vec`, zero `Box`, zero `alloc` types anywhere in the source—and applied `#[autodiff_reverse]` on `rustc 1.103.0-nightly` (LLVM 23.1.8 + the official `enzyme` rustup component, `opt-level = 3`, `lto = "fat"`).

First, I ran it under a thread-scoped `CountingAllocator` registered as `#[global_allocator]`:

```text
Rust GlobalAlloc: alloc_calls = 0, bytes = 0
```

Zero bytes! Looks real-time safe, right?

Except when I disassembled the Enzyme-synthesized `_diffe_*` symbol (`objdump -d` + `otool -Iv` on macOS ARM64, and `objdump -R` + `objdump --disassemble` on Linux x86_64 PIE), I saw this sitting right at function entry and exit:

```asm
_diffe_...primal_mpc_fixed:
  bl 0x10003bde8  ; -> _malloc  (x4 at entry)
  ...
  bl 0x10003bdb8  ; -> _free    (x4 at exit)
```

Because Enzyme inserts LLVM IR calls directly to C `malloc` and `free` to cache loop-carried values for the reverse sweep, **Rust's `#[global_allocator]` never sees them**. Any developer relying on `assert_no_alloc` gets a false zero-allocation guarantee.

Even worse, cross-compiling that identical fixed-horizon `[f64; 32]` function as a `#![no_std]`, `#![no_main]` bare-metal binary for `aarch64-unknown-none` fails unconditionally at link time:

```text
rust-lld: error: undefined symbol: malloc
  >>> referenced by naive_fails.rcgu.o:(diffe_...naive_baremetal_primal)
rust-lld: error: undefined symbol: free
  >>> referenced by naive_fails.rcgu.o:(diffe_...naive_baremetal_primal)
```

---

## 2. Inside `Enzyme/CacheUtility.cpp` and Why `attributor` Wasn't Enough

I filed a minimal reproducer as [rust-lang/rust#168037](https://github.com/rust-lang/rust/issues/168037). Rust's `std::autodiff` lead (`@ZuseZ4`) validated it, opened two upstream Enzyme issues ([EnzymeAD/Enzyme#4288](https://github.com/EnzymeAD/Enzyme/issues/4288) and `#4289`), and opened draft PR [rust-lang/rust#168091](https://github.com/rust-lang/rust/pull/168091) to expose Enzyme's `-enzyme-max-cache` flag (`-Zautodiff=MaxCache`).

Curious whether `-enzyme-max-cache` would lower fixed loops onto the stack, I audited `Enzyme/CacheUtility.cpp` and `Utils.cpp`:

1. `EfficientMaxCache` (`-enzyme-max-cache`, `CacheUtility.cpp:51-54`) is only consulted in `CacheUtility::getContext` (`lines 1121-1138`) when `loopContexts[L].dynamic == true`. On statically bounded loops it is a no-op.
2. In `CacheUtility::createCacheForScope` (`lines 1260-1264`), even when a static upper bound is known, Enzyme still calls `CreateAllocation` (`Utils.cpp:967-1041`), which emits a `CustomAllocator` or libc `malloc` call—never an LLVM stack `AllocaInst`.

William Moses (`@wsmoses`, Enzyme's creator) confirmed this on `#168037` and opened an official `#wg-autodiff > allocator` thread on Rust Zulip, noting that Enzyme's reverse-mode allocations follow a **LIFO stack discipline** and could eventually be backed by a fixed-size stack/static allocator plugin.

Meanwhile, another contributor on `#168037` (`@agarret7`) shared a clever nightly workaround using LLVM's post-Enzyme `attributor` `heap-to-stack` pass:

```bash
RUSTFLAGS="-Zautodiff=Enable,NoTT \
  -Zautodiff-post-passes=inferattrs,function(sroa),attributor \
  -Cllvm-args=-max-heap-to-stack-size=4096"
```

I benchmarked it across `N = 16, 32, 64, 128, 256, 512` on our nonlinear Cart-Pole RK4 rollout:

| Strategy | `N=16` (`p50`) | `N=32` (`p50`) | `N=128` (`p50`) | `N=512` (`p50`) | Binary `_malloc` | Bare-Metal Link |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| Naive `-Zautodiff=Enable` | 6.29 µs | 7.71 µs | 33.50 µs | 134.71 µs | **4** | **FAIL** |
| Naive + `attributor` (`4 KB` cap) | 5.96 µs | 7.62 µs | 33.08 µs | 133.17 µs | **4** | **FAIL** |
| **`rt-autodiff` Stack** | **4.83 µs** | **9.67 µs** | **40.67 µs** | **163.50 µs** | **0** | **PASS** |
| **`rt-autodiff` Revolve (`SLOTS=8`)** | **7.00 µs** | **14.79 µs** | **83.04 µs** | **375.83 µs** | **0** | **PASS** |

Even at `N = 16` (`128 B` per tape—32× below the `4 KB` threshold), `attributor` left all **4 `_malloc`/`_free` calls** intact on host ARM64, and on pure `#![no_std]` bare-metal `aarch64-unknown-none` (`N = 32`, zero external `libm`) `rust-lld` still failed with 3 unresolved `malloc` references. Post-pass heap-to-stack promotion is simply too brittle to trust in hard real-time code.

---

## 3. The Architecture That Works Today: Loop-Isolated Step-VJPs + Iterative Revolve

Enzyme only needs a heap tape when differentiating **across a loop with loop-carried state**. If you restrict `#[autodiff_reverse]` strictly to a **loop-free single-step dynamics and cost kernel**, Enzyme lowers the entire reverse pass into pure registers and stack slots with **zero libc calls**.

That single architectural boundary is the core of **`rt-autodiff` v0.3.0** (zero default dependencies, pure `#![no_std]`):

1. **Loop-Free Compiler Step-VJPs (`define_autodiff_step!` + `rk4_step`):** Users write a single dynamics step (or continuous ODE via `rk4_step`), and the macro generates a loop-free `#[autodiff_reverse]` VJP on nightly (with an automatic zero-alloc central finite-difference fallback on stable Rust).
2. **Compile-Time Bounded Horizon Engines:**
   - `StackRolloutEngine<S, U, N>`: stores primal states in `[[f64; S]; N]` (`O(N)` fixed stack, `0` heap).
   - `RevolveCheckpointEngine<S, U, N, SLOTS>`: an **iterative, zero-recursion** Griewank-Walther binomial checkpointing state machine in `O(SLOTS)` fixed SRAM. At `N = 512`, `SLOTS = 8` compresses rollout memory **51.2×** (`16.4 KB → 320 B`) at `371 µs`, and `SLOTS = 4` fits inside **`160 B`** (`102.4×` smaller) at `731 µs`—still within a `1 kHz` control period.
3. **Zero-Allocation `#![no_std]` Solvers on Top:**
   - **Gauss-Newton iLQR (`solve_ilqr`):** extracts exact `(A_k, B_k)` Jacobians via `S + 1` calls to `step_vjp`, runs a pure-`#![no_std]` Cholesky Riccati pass with Levenberg-Marquardt regularization, and returns time-varying LQR feedback gains `K_k`.
   - **Augmented Lagrangian iLQR (`solve_altro`):** handles general nonlinear state and obstacle-avoidance constraints `g(x_k, u_k) <= 0` in fixed stack memory—clearing 2D and 3D cylindrical obstacles with `0 B` heap.
4. **Dual-Layer Verification in CI:**
   - Automated **Mach-O (`otool -Iv`) and Linux x86_64 ELF PIE (`objdump -R`)** disassembly tests inside `cargo test` verifying `0` `_malloc`, `0` `_free`, and `0` `__rust_alloc` across all four robotics systems (`CartPole`, `PlanarQuadrotor`, 12-state `Quadrotor3D`, and 49-param `NeuralCartPole` BPTT).
   - Dual bare-metal ELF cross-compilation with **`-Z emit-stack-sizes`** proving finite compile-time worst-case stack bounds!

---

## 4. Measured Results (`v0.3.0`, Apple M2 & Bare-Metal Cortex-M7)

* **6.4×–7.1× faster** than `ad_trait v0.3.1` ReverseAD (`5.96–40.71 µs` vs. `42.17–259.96 µs`) and **5.0×–46.7× faster** than `ad_trait` ForwardAD (`adfn<4>`), allocating `0 B` vs. `40 KB–4.02 MB`.
* **Control Solvers (`0 B` heap, `0` binary `_malloc`):**
  * Cart-Pole iLQR (`S=4, U=1, N=32`): **5 iters**, **`155.4 µs` p50** (2.4× faster & lower cost than 25-iter PGD).
  * Planar Quadrotor iLQR (`S=6, U=2, N=32`): **6 iters**, **`210.8 µs` p50** (`332.4 µs` p99).
  * 12-State 3D Rigid-Body Quadrotor iLQR (`S=12, U=4, N=24`): **`1.59 ms` p50** (`>600 Hz` cold-start).
  * `#![no_std]` ALTRO obstacle avoidance: drives collision violation `0.0958 → 0.00003` (2D, `3.16 ms`) and `0.0892 → 0.00065` (3D cylinder, `7.79 ms`).
* **Bare-Metal ELF & Static Stack Proof (`-Z emit-stack-sizes`, all 4 systems + Revolve + iLQR + ALTRO combined):**
  * **`aarch64-unknown-none`:** `77.3 KB` ELF, `0 B` `.bss`, `0` undefined symbols, **`26.4 KB` static worst-case stack**.
  * **ARM Cortex-M7 (`thumbv7em-none-eabihf`):** `191.6 KB` flash, `0 B` `.bss`, `0` undefined symbols, **`24.4 KB` static worst-case stack** (comfortably fits inside STM32H7's 512 KB–1 MB SRAM).

---

## What's Next

If you're using Rust in embedded control, robotics, or exploring `std::autodiff`, I'd love your feedback—especially testing on physical STM32H7 / Teensy 4 hardware or collaborating in `#wg-autodiff` on a native LIFO `no_std` allocator hook in `rustc`/Enzyme.

* **Repo:** https://github.com/sanjeevi0078/rt-autodiff
* **Crate:** https://crates.io/crates/rt-autodiff
* **Upstream Issue:** https://github.com/rust-lang/rust/issues/168037
* **Preprint DOI:** https://doi.org/10.5281/zenodo.25525336
