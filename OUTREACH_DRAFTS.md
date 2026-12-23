# Community Outreach Drafts (`rt-autodiff` v0.2.0)

Ready-to-post, developer-native drafts for **`r/rust`** and **This Week in Rust (TWiR)**. Zero hype, strictly backed by reproducible benchmarks, disassembly, and upstream compiler issues.

---

## 1. `r/rust` Showcase Post

**Suggested Title:**
> Auditing `std::autodiff` for `#![no_std]` robotics: how `#[autodiff_reverse]` silently bypassed `#[global_allocator]` with libc `malloc`, what happened upstream in rustc/Enzyme, and the zero-alloc `rt-autodiff` crate I built around it

**Flair:** `Show and Tell` (or `Blog Post` / `Embedded`)

**Body:**
```markdown
I have been exploring Rust's nightly `#[feature(autodiff)]` (`std::autodiff`, backed by LLVM Enzyme) for hard real-time nonlinear MPC and embedded robotics (`#![no_std]`, 1 kHz control loops, zero heap).

While auditing the generated ARM64 assembly on `rustc 1.103.0-nightly`, I ran into something surprising that I think embedded / real-time Rust devs should know about:

### The Bug: `#[global_allocator]` says 0 bytes, but `objdump` shows `bl _malloc`

If you apply `#[autodiff_reverse]` directly to a pure-Rust trajectory rollout loop—even a compile-time fixed `[f64; 32]` loop with zero `Vec`/`Box`/alloc types—a custom `#[global_allocator]` (like `assert_no_alloc`) reports **0 allocations / 0 bytes**.

But disassembling the Enzyme-generated `_diffe_*` symbol (`otool -Iv` + `objdump -d` on macOS, or `objdump -R` + `objdump --disassemble` on Linux PIE) shows raw calls straight to libc `malloc` and `free` (4× `_malloc` and 4× `_free` per rollout) for Enzyme's reverse-mode loop cache. Cross-compiling the exact same fixed-horizon loop to bare-metal `aarch64-unknown-none` fails at link time:

```text
rust-lld: error: undefined symbol: malloc
rust-lld: error: undefined symbol: free
```

### Upstream Compiler Follow-Up

I filed a minimal reproducer as [rust-lang/rust#168037](https://github.com/rust-lang/rust/issues/168037). `@ZuseZ4` (Rust's `std::autodiff` lead) confirmed it and opened two upstream issues in `EnzymeAD/Enzyme` (`#4288` for routing Enzyme allocations through Rust's allocator, and `#4289` for no-alloc `no_std`), followed by draft PR [rust-lang/rust#168091](https://github.com/rust-lang/rust/pull/168091) exposing `-Zautodiff=MaxCache`.

Checking `Enzyme/CacheUtility.cpp` directly revealed a nuance worth sharing: `-enzyme-max-cache` (`EfficientMaxCache`) only triggers on dynamic loops (`loopContexts[L].dynamic == true`) to convert `realloc` chains into a single `malloc`—it does not emit stack `AllocaInst`s (`CacheUtility::createCacheForScope` still lowers to `CreateAllocation`). So right now, if you need guaranteed zero-heap / bare-metal `std::autodiff`, you have to avoid differentiating across loops in Enzyme.

### The Workaround & Crate: `rt-autodiff` v0.2.0

I packaged the loop-isolation architecture into a zero-dependency `#![no_std]` crate: **[rt-autodiff](https://crates.io/crates/rt-autodiff)** ([GitHub](https://github.com/sanjeevi0078/rt-autodiff) | [docs.rs](https://docs.rs/rt-autodiff)).

The core idea is simple:
1. Restrict `#[autodiff_reverse]` strictly to **loop-free single-step dynamics + cost VJPs** (using a `define_autodiff_step!` macro so any user system works, with a zero-alloc finite-difference fallback on stable Rust).
2. Drive the time horizon in pure `#![no_std]` Rust using either:
   - `StackRolloutEngine<S, U, N>` (`O(N)` fixed stack), or
   - `RevolveCheckpointEngine<S, U, N, SLOTS>` — an iterative, zero-recursion Griewank-Walther binomial checkpointing state machine (`O(log N)` fixed SRAM).
3. Enforce zero hidden libc allocations in CI via a Mach-O / Linux ELF PIE disassembly test (`tests/binary_symbol_audit.rs`) plus a bare-metal `aarch64-unknown-none` link test.

### Numbers (Apple M2 ARM64, `rustc 1.103.0-nightly`, `lto = "fat"`)
- **Scaling vs `ad_trait v0.3.1`** (Cart-Pole RK4, `N = 16..128`): `5.96–40.71 µs` p50 (**6.4×–7.1× faster** than `ad_trait` ReverseAD, **5.0×–46.7× faster** than `adfn<4>` ForwardAD; `0 B` heap vs `40 KB–4.02 MB`).
- **Revolve SRAM compression** (`N = 512`): `16.4 KB` stack → `320 B` (`SLOTS=8`, **51.2× smaller**, `371 µs`) or `160 B` (`SLOTS=4`, **102.4× smaller**, `731 µs`).
- **`#![no_std]` Gauss-Newton iLQR** (added in `v0.2.0`): Cart-Pole converges in 5 iters (`155 µs` p50); 6-state Planar Quadrotor converges in 6 iters (`211 µs` p50, `332 µs` p99) — 0 heap.
- **Bare-metal `aarch64-unknown-none` ELF**: links cleanly at **38.6 KB `.text` / 704 B `.rodata` / 0 B `.bss`** containing Cart-Pole, Quadrotor, 49-param Neural Policy BPTT, Revolve, and iLQR with **0 undefined symbols**.

Would love feedback from anyone working on embedded Rust, real-time robotics/control, or `std::autodiff`—especially if you have a real microcontroller (`thumbv7em-none-eabihf` / `riscv32imac`) or custom dynamics model you'd want to stress-test!
```

---

## 2. This Week in Rust (TWiR) PR Entry

**Target repo:** `https://github.com/rust-lang/this-week-in-rust`
**Target section in the upcoming `draft/*.md`:** `### Project/Tooling Updates`

**Exact 1-line Markdown entry:**
```markdown
* [rt-autodiff v0.2.0 — zero-allocation `#![no_std]` compiler-level reverse-mode autodiff, Revolve checkpointing, and iLQR for real-time robotics](https://github.com/sanjeevi0078/rt-autodiff)
```

*(Note: TWiR also has a "Crate of the Week" nomination thread on users.rust-lang.org, or we can keep the PR clean and focused under `### Project/Tooling Updates`.)*
