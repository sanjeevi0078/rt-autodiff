# Draft Upstream Issue for `rust-lang/rust` (Tracking Issue `#124509`)

> **Suggested Title:** `[autodiff] #[autodiff_reverse] over compile-time fixed loops emits raw libc malloc/free, bypassing #[global_allocator] and breaking #![no_std]`
>
> **Suggested Labels:** `F-autodiff`, `A-autodiff`, `C-bug` (or `C-enhancement` / discussion under `#124509`)

---

## Summary

When applying `#[autodiff_reverse]` to a pure-Rust function containing a **compile-time fixed loop** (e.g., `while i < 32` over `[f64; 32]`, with zero heap types in Rust source), LLVM Enzyme emits raw libc `malloc` and `free` calls directly in the generated derivative (`_diffe_*`) to allocate its reverse-mode loop cache.

This causes three concrete problems for Rust systems, embedded, audio/DSP, and robotics users:

1. **Silent bypass of `#[global_allocator]`:** Custom allocators (and zero-allocation real-time verifiers such as `assert_no_alloc`) report **`0` allocations / `0` bytes**, while the compiled binary silently calls libc `_malloc` and `_free` on every invocation.
2. **Breaks `#![no_std]` / bare-metal targets:** Targets without a C `malloc`/`free` symbol fail at link time (or pull in unintended libc allocation) even when the primal function is strictly `#![no_std]` and uses only fixed-size stack arrays.
3. **No compiler diagnostic or opt-out:** There is currently no `-Z autodiff=...` flag or lint to either (a) route Enzyme's cache allocations through Rust's `__rust_alloc` / `#[global_allocator]`, (b) prefer stack `alloca` below a byte threshold for small constant trip-count loops, or (c) emit a compile-time error when a `#![no_std]` / zero-alloc function requires heap tape allocation.

---

## Minimal Reproducer

Tested on:
* **Compiler:** `rustc 1.103.0-nightly (bd0fb336e 2026-12-21)` + `rustup +nightly component add enzyme`
* **Target:** `aarch64-apple-darwin` (Apple M2)
* **Flags:** `RUSTFLAGS="-Zautodiff=Enable" cargo +nightly build --release` with `lto = "fat"`

```rust
#![feature(autodiff)]
use std::alloc::{GlobalAlloc, Layout, System};
use std::autodiff::autodiff_reverse;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc(AtomicUsize);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.0.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc(AtomicUsize::new(0));

#[autodiff_reverse(d_rollout, Const, Duplicated, Active)]
#[inline(never)]
fn rollout_fixed(x0: &[f64; 4], controls: &[f64; 32]) -> f64 {
    let mut s = *x0;
    let mut cost = 0.0;
    let mut i = 0;
    while i < 32 {
        let u = controls[i];
        let (st, ct) = (s[2].sin(), s[2].cos());
        let acc = (u + 0.05 * s[3] * s[3] * st) / 1.1;
        s[0] += 0.02 * s[1];
        s[1] += 0.02 * acc;
        s[2] += 0.02 * s[3];
        s[3] += 0.02 * (9.81 * st - ct * acc);
        cost += s[0] * s[0] + 10.0 * s[2] * s[2] + 0.01 * u * u;
        i += 1;
    }
    cost
}

fn main() {
    let x0 = [0.1, 0.0, 0.15, -0.05];
    let controls = [0.1; 32];
    let mut grad = [0.0; 32];

    ALLOC.0.store(0, Ordering::SeqCst);
    let cost = d_rollout(&x0, &controls, &mut grad, 1.0);
    let rust_allocs = ALLOC.0.load(Ordering::SeqCst);
    println!("cost={cost:.6}, GlobalAlloc calls={rust_allocs}, grad[0]={:.6}", grad[0]);
}
```

### Observed Output

1. Runtime output reports **`GlobalAlloc calls=0`**.
2. Inspecting the compiled binary (`objdump -d` + `otool -Iv` on `aarch64-apple-darwin`) shows Enzyme emitted **raw libc `_malloc` and `_free` calls** inside `_diffe_*rollout_fixed`:

```text
00000001000342c8 <_diffe_...rollout_fixed>:
  bl 0x10003b4e8   ; -> _malloc (x4 at function entry)
  ...
  bl 0x10003b4b8   ; -> _free   (x4 at function exit)
```

---

## Expected / Proposed Directions

For Rust's `std::autodiff` (`#124509`), three concrete improvements would make reverse-mode AD sound and predictable for real-time and `#![no_std]` Rust:

1. **Route Enzyme heap allocations through Rust's allocator (`__rust_alloc` / `__rust_dealloc`)** (or expose an allocator hook) when `alloc` is available, so `#[global_allocator]` and zero-alloc verifiers are never silently bypassed.
2. **Stack-allocate small constant-trip-count loop caches** (using LLVM `alloca` when the statically known tape size is below a configurable threshold, e.g., a few KB), avoiding heap calls entirely for fixed-size arrays like `[f64; 32]`.
3. **Diagnostic / `#![no_std]` guarantee:** Provide a lint or attribute/flag option (e.g., `-Z autodiff=NoHeap` or compile-time error in `#![no_std]` without `alloc`) when Enzyme cannot differentiate a function without emitting dynamic heap allocations.

*(Reference implementation & automated Mach-O/ELF binary disassembly test demonstrating both the libc `_malloc` bypass and a zero-malloc step-VJP + `#![no_std]` Revolve checkpointing workaround: https://github.com/sanjeevi0078/rt-autodiff)*
