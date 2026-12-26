# EuroLLVM 2027 Proposal Draft

- **Event:** 2027 European LLVM Developers' Meeting (EuroLLVM 2027), Porto, Portugal (April 26–28, 2027)
- **Submission Portal:** `https://hotcrp.llvm.org`
- **Deadlines:** **January 17, 2027 (AoE)** for Talk Proposals AND Student Travel Grant Applications
- **Recommended Category:** **Student Technical Talk (15 minutes)** *(also check Poster as fallback option if HotCRP allows)*

---

## Title
**When `#[autodiff_reverse]` Silently Calls `malloc`: Auditing LLVM Enzyme for Bare-Metal `#![no_std]` Real-Time Rust**

---

## Short Abstract (for Program Schedule — ~120 words)
Rust's experimental `std::autodiff` integrates LLVM Enzyme directly into `rustc`, promising zero-overhead gradients on idiomatic Rust. However, auditing `rustc` nightly ARM64/x86_64 binaries reveals that applying `#[autodiff_reverse]` to even a compile-time fixed `[f64; 32]` loop causes Enzyme to emit raw libc `malloc`/`free` calls for its reverse-mode loop cache—silently bypassing Rust's `#[global_allocator]` and failing bare-metal `aarch64-unknown-none` linking with `undefined symbol: malloc`. This talk presents our binary-level audit, traces the root cause in `Enzyme/CacheUtility.cpp` (including why `-enzyme-max-cache` does not yield stack allocations), shares the resulting upstream `rust-lang/rust` and `EnzymeAD/Enzyme` work, and demonstrates `rt-autodiff`, a zero-dependency `#![no_std]` library achieving sub-millisecond real-time iLQR/MPC with zero heap allocations.

---

## Detailed Proposal / Abstract (~320 words — for HotCRP Review)
Real-time robotics, flight controllers, and embedded control loops operating at 1 kHz require exact reverse-mode gradients with strict compile-time memory bounds and zero dynamic heap allocation. Rust's `#[feature(autodiff)]` (`std::autodiff`), powered by LLVM Enzyme, is uniquely positioned to replace C++ symbolic code-generation stacks because LLVM differentiates optimized IR while preserving Rust's memory safety and `#![no_std]` portability.

Before deploying `std::autodiff` on bare-metal targets, we audited `rustc 1.103.0-nightly` (LLVM 23 + `enzyme` component) across macOS ARM64 Mach-O, Linux x86_64 PIE ELF, and bare-metal `aarch64-unknown-none`. We discovered a subtle systems pitfall: differentiating a pure-Rust nonlinear RK4 rollout over a compile-time fixed `[f64; 32]` array with zero heap types causes Enzyme to emit direct calls to libc `malloc`/`free`. Because these calls bypass Rust's `#[global_allocator]`, standard zero-allocation guards (`assert_no_alloc`) falsely report `0 bytes / 0 calls`, while bare-metal linking fails with `rust-lld: error: undefined symbol: malloc`.

Following our bug report (`rust-lang/rust#168037`), upstream discussions (`EnzymeAD/Enzyme#4288`, `#4289`, draft PR `rust-lang/rust#168091`, and the `#wg-autodiff > allocator` Zulip thread) explored both `-enzyme-max-cache` (`EfficientMaxCache`) and LLVM's post-Enzyme `attributor` `heap-to-stack` pass (`-Zautodiff-post-passes=inferattrs,function(sroa),attributor -Cllvm-args=-max-heap-to-stack-size=4096`). By tracing `Enzyme/CacheUtility.cpp` (`getContext` and `createCacheForScope`) and `Utils.cpp` (`CreateAllocation`), we show why `EfficientMaxCache` only optimizes dynamic loops into a single `malloc` rather than stack `AllocaInst`s—and empirically demonstrate that even `attributor` with a `4 KB` threshold leaves all 4 libc `malloc`/`free` calls intact on real `N=16..512` nonlinear RK4 Cart-Pole rollouts and still fails bare-metal `aarch64-unknown-none` linking (`undefined symbol: malloc`).

Finally, we present `rt-autodiff` v0.3.0, an open-source `#![no_std]` Rust library that eliminates 100% of hidden allocator calls today by isolating `#[autodiff_reverse]` to loop-free single-step dynamics VJPs beneath an iterative, zero-recursion Griewank-Walther binomial checkpointing (`Revolve`) engine, a `#![no_std]` Gauss-Newton iLQR solver, and an Augmented Lagrangian obstacle-avoidance solver (ALTRO). On Apple M2, `rt-autodiff` runs 6.4×–7.1× faster than tape-based `ad_trait`, compresses 512-step SRAM by 51.2× (`16.4 KB → 320 B`), solves 6-state quadrotor iLQR in `211 µs` and 12-state 3D quadrotor iLQR in `1.59 ms`, clears 3D cylindrical obstacles via `#![no_std]` ALTRO with `0 B` heap, and links cleanly on both `aarch64-unknown-none` (`77.3 KB`, `26.4 KB` static stack via `-Z emit-stack-sizes`) and ARM Cortex-M7 `thumbv7em-none-eabihf` (`191.6 KB`, `24.4 KB` static stack) with zero undefined symbols.

---

## Talk Outline (15 Minutes — Student Technical Talk)
1. **Motivation (2 min):** Why hard real-time robotics (1 kHz MPC / iLQR / embedded neural control) wants `rustc` + LLVM Enzyme instead of runtime AD tapes.
2. **The Hidden `malloc` Pitfall (3 min):** Live walkthrough of the `#[global_allocator]` blind spot (`0 B` reported vs. `otool`/`objdump` showing `bl _malloc` and Linux PIE GOT-hoisted `mov`/`call *%r15`), plus bare-metal `aarch64-unknown-none` `rust-lld` failure.
3. **Inside `Enzyme/CacheUtility.cpp` (4 min):** Upstream journey (`rust-lang/rust#168037` → `EnzymeAD/Enzyme#4288`/`#4289` → `rust-lang/rust#168091`). Exact IR/C++ trace of `EfficientMaxCache` vs. `createCacheForScope` → `CreateAllocation`, and what LLVM/Enzyme would need for genuine stack-only cache lowering (`AllocaInst` threshold / post-Enzyme `HeapToStack`).
4. **Loop-Isolated Architecture & Iterative Revolve (4 min):** How `rt-autodiff` restricts Enzyme to loop-free step-VJPs (`define_autodiff_step!`), drives the horizon with zero-recursion binomial checkpointing (`Revolve`), and solves `#![no_std]` iLQR in `155–211 µs` with a `38.6 KB` bare-metal ELF.
5. **Takeaways & Q&A (2 min):** Automated Mach-O/ELF binary symbol auditing in CI, open questions for Enzyme/LLVM contributors, and next steps for `no_std` autodiff.

---

## Key Takeaways for the LLVM Community
- **Compiler-inserted libc calls break language-level allocator audits:** Frontends like `rustc` need either allocator registration (`CustomAllocator`) or a compile-time diagnostic/stack-lowering mode when targeting `no_std` / no-alloc environments.
- **Clarifying `-enzyme-max-cache`:** `EfficientMaxCache` optimizes dynamic-loop `realloc` overhead into a single heap `malloc`; it does not eliminate heap allocation for fixed-bound loops.
- **Practical pattern today:** Isolating Enzyme to loop-free step-VJPs and pairing it with compile-time bounded iterative Revolve checkpointing delivers zero-allocation, bare-metal, sub-millisecond reverse-mode AD immediately.

---

## Student Travel Grant Statement (Ready to Paste into EuroLLVM Travel Grant Form)
> I am a final-year undergraduate student in Artificial Intelligence & Data Science (PSNA College of Engineering and Technology, India) conducting independent systems and compiler research at the intersection of Rust, LLVM Enzyme (`std::autodiff`), and real-time embedded robotics. My work uncovered a silent libc `malloc`/`free` emission bug in `rustc`'s Enzyme integration (`rust-lang/rust#168037`), which led to upstream issues in `EnzymeAD/Enzyme` (`#4288`, `#4289`) and a draft `rustc` PR (`rust-lang/rust#168091`), as well as the open-source `#![no_std]` crate `rt-autodiff`. Attending EuroLLVM 2027 would allow me to present my Student Technical Talk, collaborate directly with LLVM Enzyme and Rust compiler contributors on stack-allocated caching for `no_std` targets, and deepen my contribution to the LLVM ecosystem. As an undergraduate student without institutional travel funding, the LLVM Foundation Student Travel Grant is essential for me to attend in person.
