//! Empirical comparison of:
//!   1. Naive `#[autodiff_reverse]` over fixed-size loops `N = 16, 32, 64, 128, 256, 512`
//!      (compiled under default `-Zautodiff=Enable` vs `@agarret7`'s LLVM `attributor`
//!      `-Zautodiff-post-passes=inferattrs,function(sroa),attributor -Cllvm-args=-max-heap-to-stack-size=4096`)
//!   2. `rt-autodiff` `StackRolloutEngine` and `RevolveCheckpointEngine` (`SLOTS=8`)
//!
//! Runs automated binary disassembly (`audit_binary_symbols`) on EVERY horizon kernel
//! to measure the exact horizon where LLVM `attributor` silently spills back to libc `malloc`!

#![cfg_attr(feature = "autodiff", feature(autodiff))]

use std::env;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;

use rt_autodiff::audit::{CountingAllocator, audit_binary_symbols, measure_latency};
use rt_autodiff::systems::cart_pole::{CartPoleParams, CartPoleState, cart_pole_rk4_step};
use rt_autodiff::{CartPole, RevolveCheckpointEngine, StackRolloutEngine};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

#[inline(always)]
fn fixed_rollout_body<const N: usize>(
    x0: &CartPoleState,
    controls: &[f64; N],
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    let mut s = *x0;
    let mut cost = 0.0;
    let mut i = 0;
    while i < N {
        s = cart_pole_rk4_step(&s, controls[i], dt, p);
        cost += s[0] * s[0]
            + 0.1 * s[1] * s[1]
            + 10.0 * s[2] * s[2]
            + 0.5 * s[3] * s[3]
            + 0.01 * controls[i] * controls[i];
        i += 1;
    }
    cost + 10.0 * s[0] * s[0] + s[1] * s[1] + 100.0 * s[2] * s[2] + 5.0 * s[3] * s[3]
}

macro_rules! define_naive_horizon {
    ($primal:ident, $diffe:ident, $n:literal) => {
        #[cfg(feature = "autodiff")]
        #[std::autodiff::autodiff_reverse($diffe, Const, Duplicated, Const, Const, Active)]
        #[inline(never)]
        fn $primal(
            x0: &CartPoleState,
            controls: &[f64; $n],
            dt: f64,
            p: &CartPoleParams,
        ) -> f64 {
            fixed_rollout_body::<$n>(x0, controls, dt, p)
        }
    };
}

define_naive_horizon!(naive_fixed_rollout_16, diffe_naive_fixed_16, 16);
define_naive_horizon!(naive_fixed_rollout_32, diffe_naive_fixed_32, 32);
define_naive_horizon!(naive_fixed_rollout_64, diffe_naive_fixed_64, 64);
define_naive_horizon!(naive_fixed_rollout_128, diffe_naive_fixed_128, 128);
define_naive_horizon!(naive_fixed_rollout_256, diffe_naive_fixed_256, 256);
define_naive_horizon!(naive_fixed_rollout_512, diffe_naive_fixed_512, 512);

#[cfg(feature = "autodiff")]
fn audit_and_bench_naive<const N: usize, F>(
    mode: &str,
    sym_substr: &str,
    mut f: F,
    samples: usize,
    out: &mut Option<std::fs::File>,
) where
    F: FnMut(&CartPoleState, &[f64; N], &mut [f64; N], f64, &CartPoleParams) -> f64,
{
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.15, -0.04];
    let dt = 0.015;
    let u = [0.15f64; N];
    let mut grad = [0.0f64; N];

    ALLOC.reset();
    let cost = f(&x0, &u, &mut grad, dt, &sys.params);
    let alloc = ALLOC.snapshot();
    black_box(cost);
    black_box(grad[0]);

    let mut timings = vec![0u64; samples];
    let st = measure_latency(30, &mut timings, || {
        let mut g = [0.0f64; N];
        let c = f(black_box(&x0), black_box(&u), &mut g, dt, &sys.params);
        black_box(c);
        black_box(g[0]);
    });

    let exe = env::current_exe().expect("current_exe");
    let reports = audit_binary_symbols(&exe, sym_substr).expect("audit_binary_symbols");
    let total_malloc: usize = reports.iter().map(|r| r.malloc_calls).sum();
    let total_free: usize = reports.iter().map(|r| r.free_calls).sum();
    let total_rust_alloc: usize = reports.iter().map(|r| r.rust_alloc_calls).sum();

    println!(
        "{mode:<16} | N={N:<3} | syms={} | p50={:7.2} us | p99={:7.2} us | rust_alloc={} | bin_malloc={} | bin_free={}",
        reports.len(),
        st.p50_ns as f64 / 1000.0,
        st.p99_ns as f64 / 1000.0,
        alloc.alloc_calls + total_rust_alloc,
        total_malloc,
        total_free
    );

    if let Some(file) = out.as_mut() {
        writeln!(
            file,
            "{mode},{N},{:.3},{:.3},{},{},{}",
            st.p50_ns as f64 / 1000.0,
            st.p99_ns as f64 / 1000.0,
            alloc.alloc_calls,
            total_malloc,
            total_free
        )
        .unwrap();
    }
}

fn bench_rt<const N: usize, const SLOTS: usize>(
    samples: usize,
    out: &mut Option<std::fs::File>,
) {
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.15, -0.04];
    let dt = 0.015;
    let u = [[0.15]; N];
    let mut g_stack = [[0.0]; N];
    let mut g_rev = [[0.0]; N];

    let mut timings = vec![0u64; samples];
    ALLOC.reset();
    let r = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u, dt, &mut g_stack, None);
    let a_s = ALLOC.snapshot();
    black_box(r.total_cost);
    let st_s = measure_latency(30, &mut timings, || {
        let r = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u, dt, &mut g_stack, None);
        black_box(r.total_cost);
        black_box(g_stack[0][0]);
    });

    ALLOC.reset();
    let r2 = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
        &sys, &x0, &u, dt, &mut g_rev, None,
    );
    let a_r = ALLOC.snapshot();
    black_box(r2.total_cost);
    let st_r = measure_latency(30, &mut timings, || {
        let r = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
            &sys, &x0, &u, dt, &mut g_rev, None,
        );
        black_box(r.total_cost);
        black_box(g_rev[0][0]);
    });

    let exe = env::current_exe().expect("current_exe");
    let reports = audit_binary_symbols(&exe, "cart_pole_step_primal").unwrap_or_default();
    let bin_malloc: usize = reports.iter().map(|r| r.malloc_calls).sum();
    let bin_free: usize = reports.iter().map(|r| r.free_calls).sum();

    println!(
        "{:<16} | N={N:<3} | syms={} | p50={:7.2} us | p99={:7.2} us | rust_alloc={} | bin_malloc={} | bin_free={}",
        "rt_stack",
        reports.len(),
        st_s.p50_ns as f64 / 1000.0,
        st_s.p99_ns as f64 / 1000.0,
        a_s.alloc_calls,
        bin_malloc,
        bin_free
    );
    println!(
        "{:<16} | N={N:<3} | syms={} | p50={:7.2} us | p99={:7.2} us | rust_alloc={} | bin_malloc={} | bin_free={}",
        "rt_revolve_s8",
        reports.len(),
        st_r.p50_ns as f64 / 1000.0,
        st_r.p99_ns as f64 / 1000.0,
        a_r.alloc_calls,
        bin_malloc,
        bin_free
    );

    if let Some(file) = out.as_mut() {
        writeln!(
            file,
            "rt_stack,{N},{:.3},{:.3},{},{},{}",
            st_s.p50_ns as f64 / 1000.0,
            st_s.p99_ns as f64 / 1000.0,
            a_s.alloc_calls,
            bin_malloc,
            bin_free
        )
        .unwrap();
        writeln!(
            file,
            "rt_revolve_s8,{N},{:.3},{:.3},{},{},{}",
            st_r.p50_ns as f64 / 1000.0,
            st_r.p99_ns as f64 / 1000.0,
            a_r.alloc_calls,
            bin_malloc,
            bin_free
        )
        .unwrap();
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("naive_default");
    let append = args.iter().any(|a| a == "--append");
    let include_rt = args.iter().any(|a| a == "--include-rt");

    fs::create_dir_all("paper/data").expect("create paper/data");
    let csv_path = "paper/data/attributor_vs_rt.csv";
    let mut file = if append {
        Some(OpenOptions::new().create(true).append(true).open(csv_path).unwrap())
    } else {
        let mut f = OpenOptions::new().create(true).write(true).truncate(true).open(csv_path).unwrap();
        writeln!(f, "mode,horizon,p50_us,p99_us,rust_alloc_calls,bin_malloc_calls,bin_free_calls").unwrap();
        Some(f)
    };

    println!("=== Enzyme attributor heap-to-stack vs rt-autodiff ({mode}) ===");
    #[cfg(feature = "autodiff")]
    {
        audit_and_bench_naive::<16, _>(mode, "naive_fixed_rollout_16", |x, u, g, dt, p| diffe_naive_fixed_16(x, u, g, dt, p, 1.0), 300, &mut file);
        audit_and_bench_naive::<32, _>(mode, "naive_fixed_rollout_32", |x, u, g, dt, p| diffe_naive_fixed_32(x, u, g, dt, p, 1.0), 300, &mut file);
        audit_and_bench_naive::<64, _>(mode, "naive_fixed_rollout_64", |x, u, g, dt, p| diffe_naive_fixed_64(x, u, g, dt, p, 1.0), 200, &mut file);
        audit_and_bench_naive::<128, _>(mode, "naive_fixed_rollout_128", |x, u, g, dt, p| diffe_naive_fixed_128(x, u, g, dt, p, 1.0), 150, &mut file);
        audit_and_bench_naive::<256, _>(mode, "naive_fixed_rollout_256", |x, u, g, dt, p| diffe_naive_fixed_256(x, u, g, dt, p, 1.0), 100, &mut file);
        audit_and_bench_naive::<512, _>(mode, "naive_fixed_rollout_512", |x, u, g, dt, p| diffe_naive_fixed_512(x, u, g, dt, p, 1.0), 80, &mut file);
    }

    if include_rt {
        bench_rt::<16, 4>(300, &mut file);
        bench_rt::<32, 6>(300, &mut file);
        bench_rt::<64, 8>(200, &mut file);
        bench_rt::<128, 8>(150, &mut file);
        bench_rt::<256, 8>(100, &mut file);
        bench_rt::<512, 8>(80, &mut file);
    }
}
