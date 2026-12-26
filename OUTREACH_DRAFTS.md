# Community Outreach Drafts (`rt-autodiff` v0.3.0)

Ready-to-post, developer-native drafts for **`r/rust`**, **LinkedIn**, and your **arXiv endorsement follow-up**. Zero hype, 100% backed by reproducible benchmarks, disassembly, and upstream compiler issues.

---

## 1. `r/rust` Showcase Post

**Title:**
> Auditing `std::autodiff` for `#![no_std]` robotics: how `#[autodiff_reverse]` silently calls libc `malloc`, testing LLVM `attributor` heap-to-stack, and `rt-autodiff` v0.3.0 (Revolve, iLQR, ALTRO, Cortex-M7)

**Flair:** `Show and Tell` (or `Embedded`)

**Body:**
```markdown
I have been benchmarking Rust's nightly `#[feature(autodiff)]` (`std::autodiff`, backed by LLVM Enzyme) for hard real-time nonlinear MPC/iLQR and bare-metal robotics (`#![no_std]`, zero heap, bounded stack).

While auditing the generated ARM64/x86_64 assembly on `rustc 1.103.0-nightly`, I ran into a systems pitfall that embedded and real-time Rust developers should know about:

### The Bug: `#[global_allocator]` says 0 bytes, but `objdump` shows `bl _malloc`

If you apply `#[autodiff_reverse]` directly to a pure-Rust trajectory rollout loop—even a compile-time fixed `[f64; 32]` loop with zero `Vec`/`Box`/alloc types—a custom `#[global_allocator]` (like `assert_no_alloc`) reports **0 allocations / 0 bytes**.

But disassembling the Enzyme-generated `_diffe_*` symbol (`otool -Iv` + `objdump -d` on macOS, or `objdump -R` + `objdump --disassemble` on Linux PIE) reveals raw calls straight to libc `malloc` and `free` (4× `_malloc` and 4× `_free` per rollout) for Enzyme's reverse-mode loop cache. Cross-compiling that exact fixed-horizon loop to bare-metal `aarch64-unknown-none` fails at link time:

```text
rust-lld: error: undefined symbol: malloc
rust-lld: error: undefined symbol: free
```

### Upstream Compiler Follow-Up (`rust-lang/rust#168037` & LLVM `attributor`)

I filed a minimal reproducer as [rust-lang/rust#168037](https://github.com/rust-lang/rust/issues/168037). `@ZuseZ4` validated it and opened `EnzymeAD/Enzyme#4288` & `#4289` plus draft PR `rust-lang/rust#168091`, and `@wsmoses` (Enzyme's creator) confirmed on the thread that `-enzyme-max-cache` still allocates on the heap and opened `#wg-autodiff > allocator` on Zulip around Enzyme's LIFO stack-disciplined allocations.

I also benchmarked the LLVM post-pass `attributor` `heap-to-stack` workaround suggested on the thread (`-Zautodiff-post-passes=inferattrs,function(sroa),attributor -Cllvm-args=-max-heap-to-stack-size=4096`) across `N = 16..512` on nonlinear Cart-Pole RK4:
- On host ARM64, all **4 libc `_malloc` / `_free` calls remain** even at `N = 16` (`128 B` per tape—32× under the `4 KB` cap).
- On pure `#![no_std]` bare-metal `aarch64-unknown-none` (`N = 32`, zero external `libm`), `rust-lld` still fails with 3 remaining unresolved `malloc`/`free` symbols.

### The Workaround & Crate: `rt-autodiff` v0.3.0

To make zero-allocation bare-metal `std::autodiff` usable today, I built **[rt-autodiff v0.3.0](https://crates.io/crates/rt-autodiff)** ([GitHub](https://github.com/sanjeevi0078/rt-autodiff) | [docs.rs](https://docs.rs/rt-autodiff) | [Preprint DOI](https://doi.org/10.5281/zenodo.25525336)).

Default `[dependencies]` is empty (pure `#![no_std]` core; optional `nalgebra` interop via `--features nalgebra`). Core architecture:
1. Restrict `#[autodiff_reverse]` strictly to **loop-free single-step dynamics + cost VJPs** (using a `define_autodiff_step!` macro + `rk4_step` helper, with an automatic zero-alloc finite-difference fallback on stable Rust).
2. Drive the time horizon in pure `#![no_std]` Rust using `StackRolloutEngine<S, U, N>` or `RevolveCheckpointEngine<S, U, N, SLOTS>` (iterative, zero-recursion Griewank-Walther binomial checkpointing in `O(log N)` fixed SRAM).
3. Enforce zero hidden libc allocations and bounded stack in CI via automated Mach-O / Linux ELF PIE disassembly tests (`tests/binary_symbol_audit.rs`) + bare-metal `aarch64-unknown-none` and ARM Cortex-M7 (`thumbv7em-none-eabihf`) builds with `-Z emit-stack-sizes`.

### Measured Numbers (Apple M2 ARM64, `rustc 1.103.0-nightly`, `lto = "fat"`)
- **Scaling vs `ad_trait v0.3.1`** (Cart-Pole RK4, `N = 16..128`): `5.96–40.71 µs` p50 (**6.4×–7.1× faster** than `ad_trait` ReverseAD, **5.0×–46.7× faster** than `adfn<4>` ForwardAD; `0 B` heap vs `40 KB–4.02 MB`).
- **Revolve SRAM compression** (`N = 512`): `16.4 KB` stack → `320 B` (`SLOTS=8`, **51.2× smaller**, `371 µs`) or `160 B` (`SLOTS=4`, **102.4× smaller**, `731 µs`).
- **`#![no_std]` Gauss-Newton iLQR & ALTRO obstacle avoidance**:
  - Cart-Pole iLQR (`S=4, U=1, N=32`): 5 iters, **`155 µs` p50** (`0 B` heap)
  - Planar Quadrotor iLQR (`S=6, U=2, N=32`): 6 iters, **`211 µs` p50** (`332 µs` p99)
  - 12-State 3D Rigid-Body Quadrotor iLQR (`S=12, U=4, N=24`): **`1.59 ms` p50** (`>600 Hz` cold-start)
  - `#![no_std]` ALTRO (Augmented Lagrangian iLQR): clears 2D & 3D cylindrical obstacles (`0.0958 -> 0.00003` 2D in `3.16 ms`; `0.0892 -> 0.00065` 3D in `7.79 ms`, `0 B` heap)
- **Dual-Architecture Bare-Metal ELF + Static Stack Bounds (`-Z emit-stack-sizes`):**
  - `aarch64-unknown-none`: `77.3 KB` ELF, `0 B` `.bss`, `0` undefined symbols, **`26.4 KB` static worst-case stack**
  - ARM Cortex-M7 (`thumbv7em-none-eabihf`): `191.6 KB` flash, `0 B` `.bss`, `0` undefined symbols, **`24.4 KB` static worst-case stack**

Would love feedback from anyone working on embedded Rust (`cortex-m` / `embassy` / `rtic`), robotics trajectory optimization, or `#wg-autodiff`—especially if you want to stress-test it on a physical STM32H7 / Teensy 4 board or custom dynamics model!
```

---

## 2. LinkedIn Post (`v0.3.0`)

```text
While benchmarking Rust's nightly compiler-level automatic differentiation (std::autodiff / LLVM Enzyme) for #![no_std] real-time robotics control, I audited the compiled ARM64 assembly and uncovered a subtle compiler blind spot:

Applying #[autodiff_reverse] to a pure-Rust trajectory rollout—even over a compile-time fixed [f64; 32] array with zero heap types—causes Enzyme to emit raw libc malloc/free calls. Because those calls bypass Rust's #[global_allocator], runtime guards like assert_no_alloc report 0 bytes, while bare-metal aarch64-unknown-none builds fail to link (undefined symbol: malloc).

What followed after filing rust-lang/rust#168037 has been an awesome open-source compiler journey:
• Rust's std::autodiff lead (@ZuseZ4) validated the issue, opened EnzymeAD/Enzyme#4288 & #4289, and opened draft PR rust-lang/rust#168091.
• Auditing Enzyme/CacheUtility.cpp showed that -enzyme-max-cache still lowers to heap allocation rather than stack alloca—which Enzyme's creator (@wsmoses) confirmed on the thread, kicking off a #wg-autodiff > allocator Zulip design thread around stack-disciplined no_std allocators.
• Follow-up testing showed that even LLVM's post-Enzyme attributor heap-to-stack pass leaves libc malloc calls intact on nonlinear RK4 rollouts.

To make zero-allocation, bare-metal compiler AD usable today, I built and published rt-autodiff v0.3.0 on crates.io—a zero-default-dependency #![no_std] Rust library combining loop-isolated step-VJPs, iterative Griewank-Walther Revolve checkpointing, Gauss-Newton iLQR, and Augmented Lagrangian obstacle-avoidance trajectory optimization (ALTRO):
• 6.4x–7.1x faster than tape-based ad_trait ReverseAD (0 B heap, 0 libc _malloc)
• 51.2x SRAM reduction on N=512 rollouts (16.4 KB → 320 B)
• 211 µs 6-state Quadrotor iLQR, 1.59 ms 12-state 3D Quadrotor iLQR, and collision-free 3D ALTRO obstacle avoidance (0 B heap)
• Links cleanly on BOTH bare-metal aarch64-unknown-none (77.3 KB, 26.4 KB static stack) AND ARM Cortex-M7 thumbv7em-none-eabihf (191.6 KB flash, 24.4 KB worst-case stack via -Z emit-stack-sizes)

Upstream Rust Issue: https://github.com/rust-lang/rust/issues/168037
Crate & Code (v0.3.0): https://github.com/sanjeevi0078/rt-autodiff
Crates.io: https://crates.io/crates/rt-autodiff
Preprint DOI: https://doi.org/10.5281/zenodo.25525336

#RustLang #LLVM #Robotics #EmbeddedSystems #Compilers #OpenSource
```

---

## 3. Quick Follow-Up Message for Your Professor (arXiv Endorsement `WVVD73`)

```text
Hi Ma'am/Sir, just a quick polite follow-up on the arXiv endorsement for my Rust real-time robotics paper (cs.PL / cs.RO). Here is the 1-click endorsement link and code in case it got buried:
Code: WVVD73
Link: https://arxiv.org/auth/endorse?x=WVVD73
The preprint is already archived on Zenodo (DOI: 10.5281/zenodo.25525336) and submitted to HAL, and the Rust compiler bug report from the paper is now being discussed by Rust's std::autodiff and LLVM Enzyme maintainers. Thank you so much for your help!
```


---

## 4. Hacker News — `Show HN` Draft

**URL:** `https://github.com/sanjeevi0078/rt-autodiff` (or your published blog post URL once posted on Dev.to / GitHub Pages!)

**Title:**
> Show HN: rt-autodiff – Zero-alloc no_std reverse-mode autodiff, iLQR, and ALTRO in Rust

**First Comment (post right after submitting):**
```text
Hi HN, I built rt-autodiff while benchmarking Rust's nightly compiler-level autodiff (`std::autodiff`, backed by LLVM Enzyme) for 1 kHz bare-metal robotics control.

While auditing the generated ARM64 assembly, I found a surprising pitfall: applying `#[autodiff_reverse]` to even a compile-time fixed `[f64; 32]` rollout loop with zero heap types makes `#[global_allocator]` / `assert_no_alloc` report 0 bytes, while `objdump` shows 4 raw libc `malloc`/`free` calls for Enzyme's loop tape—breaking bare-metal `aarch64-unknown-none` linking with `undefined symbol: malloc` (tracked in rust-lang/rust#168037, which led to EnzymeAD/Enzyme#4288/#4289 and `#wg-autodiff > allocator`). Testing LLVM's post-Enzyme `attributor` heap-to-stack pass (`-max-heap-to-stack-size=4096`) also still left libc `malloc` calls on nonlinear RK4 rollouts.

`rt-autodiff` (v0.3.0, zero default dependencies, pure `#![no_std]`) works around this by isolating `#[autodiff_reverse]` strictly to loop-free single-step dynamics VJPs and driving the horizon in safe `#![no_std]` Rust using either fixed-stack storage or an iterative, zero-recursion Griewank-Walther binomial checkpointing (`Revolve`) engine (compressing N=512 SRAM from 16.4 KB down to 160–320 B). On top of that, it includes fixed-stack Gauss-Newton iLQR, Augmented Lagrangian obstacle-avoidance trajectory optimization (ALTRO), a 12-state 3D quadrotor model, optional `nalgebra` interop, and automated Mach-O/ELF binary `_malloc` + `-Z emit-stack-sizes` Cortex-M7 CI proofs (191.6 KB flash, 24.4 KB static worst-case stack).

Happy to answer any questions about `std::autodiff`, LLVM Enzyme internals, Revolve checkpointing, or bare-metal embedded optimal control!
```

---

## 5. `r/embedded` Post Draft

**Title:**
> Zero-heap `#![no_std]` reverse-mode autodiff, iLQR, and 3D obstacle-avoidance ALTRO compiling cleanly to ARM Cortex-M7 (`24.4 KB` static worst-case stack via `-Z emit-stack-sizes`)

**Body:**
```markdown
Wanted to share an embedded Rust + compiler-level AD finding and library (`rt-autodiff` v0.3.0) for anyone doing real-time control or DSP on microcontrollers.

While testing Rust's nightly `std::autodiff` (LLVM Enzyme) for bare-metal robotics, I noticed that differentiating even a fixed `[f64; 32]` loop silently emits raw libc `malloc`/`free` calls that bypass Rust's `#[global_allocator]` and fail bare-metal linking (`rust-lld: error: undefined symbol: malloc`, tracked in `rust-lang/rust#168037`). Even enabling LLVM's `attributor` `heap-to-stack` post-pass still left unresolved `malloc` calls on nonlinear RK4 rollouts.

By restricting `#[autodiff_reverse]` strictly to **loop-free single-step dynamics VJPs** and driving the horizon with an iterative, zero-recursion Griewank-Walther binomial checkpointing (`Revolve`) state machine in `#![no_std]` Rust, **`rt-autodiff` v0.3.0** compiles and links cleanly with zero heap, zero libc, zero `libm`, and zero recursion:

- **ARM Cortex-M7 (`thumbv7em-none-eabihf`):** `191.6 KB` flash, `0 B` `.bss`, `0` undefined symbols, **`24.4 KB` compile-time worst-case stack bound** (verified via `-Z emit-stack-sizes` + `llvm-readobj --stack-sizes` for all 4 systems + Revolve + iLQR + ALTRO combined).
- **`aarch64-unknown-none`:** `77.3 KB` ELF, `0 B` `.bss`, `26.4 KB` worst-case stack.
- **SRAM compression (`N = 512`):** Revolve cuts rollout SRAM from `16.4 KB` down to **`160–320 B`**.
- **Zero default dependencies** (optional `#![no_std]` `nalgebra` feature, and automatic stable-Rust fallback).

Repo: https://github.com/sanjeevi0078/rt-autodiff | Crates.io: https://crates.io/crates/rt-autodiff

Curious if anyone here has an STM32H7 or Teensy 4 board and wants to run a DWT cycle-counter benchmark—and would also love feedback on `f32` hardware-FPU support for Cortex-M4F/M7!
```

---

## 6. `r/robotics` Post Draft

**Title:**
> [Project] `rt-autodiff` v0.3.0: Zero-allocation `#![no_std]` Rust iLQR & ALTRO obstacle avoidance (211 µs 2D quadrotor, 1.59 ms 12-state 3D quadrotor) powered by compiler-level `std::autodiff`

**Body:**
```markdown
I just released **v0.3.0** of **[rt-autodiff](https://github.com/sanjeevi0078/rt-autodiff)** ([crates.io](https://crates.io/crates/rt-autodiff)), a zero-dependency `#![no_std]` Rust library for real-time differentiable trajectory optimization powered by Rust's nightly compiler-level reverse-mode autodiff (`std::autodiff` / LLVM Enzyme).

### Why I built it
C++ stacks like CasADi, Pinocchio, and ALTRO are great for real-time MPC/trajectory optimization, while pure-Rust tape-based AD libraries tend to allocate megabytes on the heap per rollout. When testing Rust's new compiler-level `std::autodiff` directly on rollout loops, I found Enzyme silently inserts raw libc `malloc`/`free` calls (breaking bare-metal `#![no_std]` linking — tracked in `rust-lang/rust#168037`).

`rt-autodiff` eliminates 100% of hidden allocations by restricting compiler AD to loop-free single-step dynamics VJPs (`define_autodiff_step!` + `rk4_step`) beneath fixed-stack and iterative binomial checkpointing (`Revolve`) engines.

### Benchmarks (Apple M2 ARM64, `0 B` heap, `0` libc `_malloc`)
- **6.4×–7.1× faster** reverse-mode gradients than `ad_trait` ReverseAD (`5.96–40.71 µs` for `N=16..128`).
- **Cart-Pole iLQR (`S=4, U=1, N=32`):** 5 iters, **`155 µs` p50**.
- **Planar Quadrotor iLQR (`S=6, U=2, N=32`):** 6 iters, **`211 µs` p50** (`332 µs` p99).
- **12-State 3D Rigid-Body Quadrotor iLQR (`S=12, U=4, N=24`):** **`1.59 ms` p50** (`>600 Hz` cold-start).
- **`#![no_std]` ALTRO (Augmented Lagrangian iLQR):** clears 2D circular (`0.0958 -> 0.00003` in `3.16 ms`) and 3D cylindrical (`0.0892 -> 0.00065` in `7.79 ms`) obstacles with `0 B` heap.
- **Revolve SRAM compression (`N=512`):** `16.4 KB → 160–320 B` (`51×–102×` smaller).
- **Bare-metal ready:** links cleanly on both `aarch64-unknown-none` and ARM Cortex-M7 (`thumbv7em-none-eabihf`, `24.4 KB` static worst-case stack), with optional `#![no_std]` `nalgebra` interop.

Preprint DOI: https://doi.org/10.5281/zenodo.25525336
Feedback, custom robot models, and benchmark comparisons (e.g. vs TinyMPC / acados) are very welcome!
```

---

## 7. Rust Users Forum (`users.rust-lang.org`) + TWiR "Crate of the Week"

**Category:** `Announcements`
**Title:** `[ANN] rt-autodiff v0.3.0 — Zero-allocation #![no_std] std::autodiff, Revolve checkpointing, iLQR, and ALTRO (with Cortex-M7 stack-size proofs)`
**Body:** Use the `r/rust` body above + link to [BLOG_POST.md](https://github.com/sanjeevi0078/rt-autodiff/blob/main/BLOG_POST.md).

**TWiR "Crate of the Week" Nomination Comment (on `users.rust-lang.org`):**
> Self-nomination: **[rt-autodiff](https://crates.io/crates/rt-autodiff)** (`v0.3.0`) — zero-dependency `#![no_std]` compiler-level reverse-mode autodiff (`std::autodiff` / LLVM Enzyme), iterative Griewank-Walther Revolve checkpointing, Gauss-Newton iLQR, and Augmented Lagrangian obstacle avoidance (ALTRO) for real-time robotics, verified heap-free via automated Mach-O/ELF binary `_malloc` disassembly and bare-metal ARM Cortex-M7 `-Z emit-stack-sizes` proofs.
