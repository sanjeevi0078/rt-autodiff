//! Dual-layer real-time allocation verification and tail-latency jitter measurement.
//!
//! - **Layer 1 (`CountingAllocator`)**: `#[global_allocator]` wrapper catching Rust heap allocations.
//! - **Layer 2 (`audit_binary_symbols`)**: Mach-O/ELF binary disassembly auditor that resolves
//!   libc `_malloc`/`_calloc`/`_realloc`/`_free` stubs and verifies whether compiler-generated
//!   `std::autodiff` (Enzyme) kernels silently bypass Rust's `#[global_allocator]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

thread_local! {
    /// Per-thread guard so parallel `cargo test` threads never trip each other's
    /// hard real-time zero-allocation assertions.
    static THREAD_FORBID_ALLOC: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_DEALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES_ALLOCATED: Cell<usize> = const { Cell::new(0) };
}

/// Drop-in `#[global_allocator]` that counts every Rust heap allocation (both process-wide
/// and per-thread) and can optionally abort immediately if any allocation occurs on the
/// current thread inside a hard real-time critical section.
pub struct CountingAllocator {
    alloc_calls: AtomicUsize,
    dealloc_calls: AtomicUsize,
    realloc_calls: AtomicUsize,
    bytes_allocated: AtomicUsize,
}

impl CountingAllocator {
    pub const fn new() -> Self {
        Self {
            alloc_calls: AtomicUsize::new(0),
            dealloc_calls: AtomicUsize::new(0),
            realloc_calls: AtomicUsize::new(0),
            bytes_allocated: AtomicUsize::new(0),
        }
    }

    /// Reset **current thread's** allocation counters (also initializes TLS before RT section).
    pub fn reset(&self) {
        THREAD_ALLOC_CALLS.with(|c| c.set(0));
        THREAD_DEALLOC_CALLS.with(|c| c.set(0));
        THREAD_REALLOC_CALLS.with(|c| c.set(0));
        THREAD_BYTES_ALLOCATED.with(|c| c.set(0));
    }

    /// Snapshot **current thread's** allocation counters.
    pub fn snapshot(&self) -> AllocSnapshot {
        AllocSnapshot {
            alloc_calls: THREAD_ALLOC_CALLS.with(|c| c.get()),
            dealloc_calls: THREAD_DEALLOC_CALLS.with(|c| c.get()),
            realloc_calls: THREAD_REALLOC_CALLS.with(|c| c.get()),
            bytes_allocated: THREAD_BYTES_ALLOCATED.with(|c| c.get()),
        }
    }

    /// Snapshot process-wide allocation counters across all threads.
    pub fn global_snapshot(&self) -> AllocSnapshot {
        AllocSnapshot {
            alloc_calls: self.alloc_calls.load(Ordering::SeqCst),
            dealloc_calls: self.dealloc_calls.load(Ordering::SeqCst),
            realloc_calls: self.realloc_calls.load(Ordering::SeqCst),
            bytes_allocated: self.bytes_allocated.load(Ordering::SeqCst),
        }
    }

    /// Enable or disable hard abort on any Rust heap allocation on the **current thread**.
    pub fn set_forbid(&self, forbid: bool) {
        THREAD_FORBID_ALLOC.with(|c| c.set(forbid));
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocSnapshot {
    pub alloc_calls: usize,
    pub dealloc_calls: usize,
    pub realloc_calls: usize,
    pub bytes_allocated: usize,
}

impl AllocSnapshot {
    pub const fn is_zero(&self) -> bool {
        self.alloc_calls == 0
            && self.dealloc_calls == 0
            && self.realloc_calls == 0
            && self.bytes_allocated == 0
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let forbidden = THREAD_FORBID_ALLOC.try_with(|c| c.get()).unwrap_or(false);
        if forbidden {
            std::process::abort();
        }
        let _ = THREAD_ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
        let _ = THREAD_BYTES_ALLOCATED.try_with(|c| c.set(c.get() + layout.size()));
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        self.bytes_allocated
            .fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = THREAD_DEALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
        self.dealloc_calls.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let forbidden = THREAD_FORBID_ALLOC.try_with(|c| c.get()).unwrap_or(false);
        if forbidden {
            std::process::abort();
        }
        let _ = THREAD_REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
        let _ = THREAD_BYTES_ALLOCATED.try_with(|c| c.set(c.get() + new_size));
        self.realloc_calls.fetch_add(1, Ordering::Relaxed);
        self.bytes_allocated.fetch_add(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Tail-latency statistics in nanoseconds.
#[derive(Clone, Copy, Debug)]
pub struct LatencyStats {
    pub samples: usize,
    pub min_ns: u64,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub p99_9_ns: u64,
    pub max_ns: u64,
}

/// Measure `buf.len()` iterations of `f` after `warmup` iterations using a pre-allocated buffer.
pub fn measure_latency<F: FnMut()>(warmup: usize, buf: &mut [u64], mut f: F) -> LatencyStats {
    for _ in 0..warmup {
        f();
    }
    for slot in buf.iter_mut() {
        let t0 = Instant::now();
        f();
        *slot = t0.elapsed().as_nanos() as u64;
    }
    buf.sort_unstable();
    let n = buf.len();
    let pct = |p: f64| -> u64 {
        let idx = ((n as f64) * p).min((n - 1) as f64) as usize;
        buf[idx]
    };
    LatencyStats {
        samples: n,
        min_ns: buf[0],
        p50_ns: pct(0.50),
        p95_ns: pct(0.95),
        p99_ns: pct(0.99),
        p99_9_ns: pct(0.999),
        max_ns: buf[n - 1],
    }
}

/// Result of inspecting a single compiled function's machine code for hidden allocator calls.
#[derive(Clone, Debug)]
pub struct SymbolHeapAudit {
    pub symbol: String,
    pub malloc_calls: usize,
    pub free_calls: usize,
    pub rust_alloc_calls: usize,
    pub stack_frame_bytes: Option<u64>,
    pub called_targets: Vec<String>,
}

impl SymbolHeapAudit {
    /// True iff zero libc heap calls (`malloc`/`calloc`/`realloc`/`free`) and zero Rust alloc calls.
    pub fn is_heap_free(&self) -> bool {
        self.malloc_calls == 0 && self.free_calls == 0 && self.rust_alloc_calls == 0
    }
}

/// Inspect a compiled binary (`Mach-O` on macOS, `ELF` on Linux) for any symbols matching
/// `symbol_substring`, counting every call to libc `_malloc`/`_calloc`/`_realloc`/`_free`
/// or Rust `__rust_alloc` inside their disassembled machine code.
pub fn audit_binary_symbols(
    binary_path: &Path,
    symbol_substring: &str,
) -> Result<Vec<SymbolHeapAudit>, String> {
    // 1. Collect matching symbol names from `nm`.
    let nm_out = Command::new("nm")
        .arg(binary_path)
        .output()
        .map_err(|e| format!("failed to run nm: {e}"))?;
    if !nm_out.status.success() {
        return Err(format!(
            "nm failed: {}",
            String::from_utf8_lossy(&nm_out.stderr)
        ));
    }
    let nm_str = String::from_utf8_lossy(&nm_out.stdout);
    let mut matched_syms = Vec::new();
    for line in nm_str.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 && (parts[1] == "t" || parts[1] == "T") {
            let sym = parts[2];
            if sym.contains(symbol_substring) {
                matched_syms.push(sym.to_string());
            }
        }
    }

    if matched_syms.is_empty() {
        return Ok(Vec::new());
    }

    // 2. Build dynamic stub / GOT address -> symbol name map:
    //    - macOS Mach-O: `otool -Iv` indirect symbol table
    //    - Linux ELF (PIE / -fno-plt GOT-indirect calls): `objdump -R` dynamic relocations
    let mut stub_map: HashMap<u64, String> = HashMap::new();
    if cfg!(target_os = "macos") {
        let otool_out = Command::new("otool")
            .arg("-Iv")
            .arg(binary_path)
            .output()
            .map_err(|e| format!("failed to run otool: {e}"))?;
        let otool_str = String::from_utf8_lossy(&otool_out.stdout);
        for line in otool_str.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 && parts[0].starts_with("0x") {
                if let Ok(addr) = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16) {
                    stub_map.insert(addr, parts[2].to_string());
                }
            }
        }
    } else {
        if let Ok(rel_out) = Command::new("objdump").arg("-R").arg(binary_path).output() {
            let rel_str = String::from_utf8_lossy(&rel_out.stdout);
            for line in rel_str.lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    if let Ok(addr) = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16) {
                        stub_map.insert(addr, parts[2].to_string());
                    }
                }
            }
        }
    }

    // 3. Disassemble each matched symbol and classify every `bl`/`call` instruction.
    //    Apple/LLVM `objdump` uses `--disassemble-symbols=<sym>`, whereas GNU binutils
    //    `objdump` on Linux uses `--disassemble=<sym>`.
    let mut reports = Vec::with_capacity(matched_syms.len());
    for sym in matched_syms {
        let disasm_flag = if cfg!(target_os = "macos") {
            format!("--disassemble-symbols={sym}")
        } else {
            format!("--disassemble={sym}")
        };
        let obj_out = Command::new("objdump")
            .arg("-d")
            .arg(&disasm_flag)
            .arg(binary_path)
            .output()
            .map_err(|e| format!("failed to run objdump: {e}"))?;
        if !obj_out.status.success() {
            return Err(format!(
                "objdump failed for {sym}: {}",
                String::from_utf8_lossy(&obj_out.stderr)
            ));
        }
        let disasm = String::from_utf8_lossy(&obj_out.stdout);

        let mut malloc_calls = 0usize;
        let mut free_calls = 0usize;
        let mut rust_alloc_calls = 0usize;
        let mut stack_frame_bytes = None;
        let mut called_targets = Vec::new();

        for line in disasm.lines() {
            let trimmed = line.trim();
            // Capture ARM64 (`sub sp, sp, #0x...`) or x86_64 (`sub $0x...,%rsp`) stack frames
            if stack_frame_bytes.is_none() && trimmed.contains("sub") && trimmed.contains("sp,") {
                if let Some(imm) = trimmed.split('#').nth(1) {
                    let imm = imm.split_whitespace().next().unwrap_or("");
                    if let Some(hex) = imm.strip_prefix("0x") {
                        stack_frame_bytes = u64::from_str_radix(hex, 16).ok();
                    } else {
                        stack_frame_bytes = imm.parse::<u64>().ok();
                    }
                }
            } else if stack_frame_bytes.is_none() && trimmed.contains("sub") && trimmed.contains("%rsp") {
                if let Some(imm) = trimmed.split('$').nth(1) {
                    let imm = imm.split(',').next().unwrap_or("");
                    if let Some(hex) = imm.strip_prefix("0x") {
                        stack_frame_bytes = u64::from_str_radix(hex, 16).ok();
                    }
                }
            }

            // Skip the function header line (`0000000000001234 <symbol_name>:`)
            if trimmed.ends_with(">:") {
                continue;
            }

            // On ARM64 Mach-O, allocator references appear on `bl` lines; on x86_64 Linux PIE
            // (`-fno-plt`), LLVM hoists `malloc@GOTPCREL` into a register (`mov 0x...(%rip), %r15`)
            // and calls `call *%r15`. Inspecting every instruction line for stub/GOT/symbol
            // references catches both direct calls and GOT-hoisted indirect calls!
            let is_call_or_got_load = trimmed.split_whitespace().any(|tok| {
                tok == "bl"
                    || tok == "call"
                    || tok == "callq"
                    || tok == "jmp"
                    || tok == "jmpq"
                    || tok == "b"
                    || tok == "mov"
                    || tok == "movq"
                    || tok == "lea"
                    || tok == "leaq"
            });
            if !is_call_or_got_load {
                continue;
            }

            // Extract target hex address (including GNU objdump `# <hex>` GOT target comments)
            // and/or `<symbol>` label.
            let mut resolved = None;
            for tok in trimmed.split_whitespace() {
                let clean = tok.trim_start_matches("0x").trim_end_matches(':');
                if clean.len() >= 4 && clean.chars().all(|c| c.is_ascii_hexdigit()) {
                    if let Ok(addr) = u64::from_str_radix(clean, 16) {
                        if let Some(name) = stub_map.get(&addr) {
                            resolved = Some(name.clone());
                            break;
                        }
                    }
                }
            }
            if resolved.is_none() {
                if let (Some(start), Some(end)) = (trimmed.find('<'), trimmed.rfind('>')) {
                    if end > start + 1 {
                        resolved = Some(trimmed[start + 1..end].to_string());
                    }
                }
            }

            if let Some(target) = resolved {
                let lower = target.to_ascii_lowercase();
                // Strip optional version/PLT/offset suffixes like `@GLIBC_2.2.5`, `@plt`, `+0x...`
                let base = lower
                    .split('@')
                    .next()
                    .unwrap_or(&lower)
                    .split('+')
                    .next()
                    .unwrap_or(&lower);
                if base == "_malloc"
                    || base == "malloc"
                    || base == "_calloc"
                    || base == "calloc"
                    || base == "_realloc"
                    || base == "realloc"
                {
                    malloc_calls += 1;
                } else if base == "_free" || base == "free" {
                    free_calls += 1;
                } else if lower.contains("__rust_alloc")
                    || lower.contains("__rust_dealloc")
                    || lower.contains("__rust_realloc")
                {
                    rust_alloc_calls += 1;
                }
                called_targets.push(target);
            }
        }

        reports.push(SymbolHeapAudit {
            symbol: sym,
            malloc_calls,
            free_calls,
            rust_alloc_calls,
            stack_frame_bytes,
            called_targets,
        });
    }

    Ok(reports)
}
