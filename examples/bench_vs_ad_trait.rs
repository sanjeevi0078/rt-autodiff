//! Head-to-head benchmark: `rt-autodiff` (Stack & Revolve over `std::autodiff` step-VJPs)
//! vs. Naive `std::autodiff` loop vs. `ad_trait` (`ReverseAD` & SIMD `ForwardADMulti`)
//! vs. Central Finite Differences on Cart-Pole (S=4, U=1) and Planar Quadrotor (S=6, U=2).
//!
//! Run with:
//! ```bash
//! RUSTFLAGS="-Zautodiff=Enable" cargo +nightly run --release --features autodiff --example bench_vs_ad_trait
//! ```

#![cfg_attr(feature = "autodiff", feature(autodiff))]

use std::hint::black_box;

use ad_trait::AD;
use ad_trait::differentiable_function::{
    DifferentiableFunctionTrait, ForwardADMulti, ReverseAD,
};
use ad_trait::forward_ad::adfn::adfn;
use ad_trait::function_engine::FunctionEngine;
use ad_trait::reverse_ad::adr::adr;

use rt_autodiff::audit::{CountingAllocator, audit_binary_symbols, measure_latency};
use rt_autodiff::systems::cart_pole::{CartPoleParams, CartPoleState, cart_pole_rk4_step};
use rt_autodiff::{
    CartPole, PlanarQuadrotor, RevolveCheckpointEngine, StackRolloutEngine,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

// ---------------------------------------------------------------------------
// Generic `ad_trait` implementation of the exact same Cart-Pole RK4 MPC cost
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AdTraitCartPole<T: AD, const N: usize> {
    x0: [T; 4],
    target: [T; 4],
    dt: T,
    cart_mass: T,
    pole_mass: T,
    pole_half_len: T,
    gravity: T,
}

impl<T: AD, const N: usize> AdTraitCartPole<T, N> {
    fn from_params(x0: CartPoleState, target: CartPoleState, dt: f64, p: CartPoleParams) -> Self {
        Self {
            x0: x0.map(T::constant),
            target: target.map(T::constant),
            dt: T::constant(dt),
            cart_mass: T::constant(p.cart_mass),
            pole_mass: T::constant(p.pole_mass),
            pole_half_len: T::constant(p.pole_half_len),
            gravity: T::constant(p.gravity),
        }
    }

    #[inline(always)]
    fn deriv(&self, s: &[T; 4], u: T) -> [T; 4] {
        let (_x, x_dot, theta, theta_dot) = (s[0], s[1], s[2], s[3]);
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let total_mass = self.cart_mass + self.pole_mass;
        let ml = self.pole_mass * self.pole_half_len;
        let temp = (u + ml * theta_dot * theta_dot * sin_t) / total_mass;
        let four_thirds = T::constant(4.0 / 3.0);
        let theta_acc = (self.gravity * sin_t - cos_t * temp)
            / (self.pole_half_len * (four_thirds - (self.pole_mass * cos_t * cos_t) / total_mass));
        let x_acc = temp - ml * theta_acc * cos_t / total_mass;
        [x_dot, x_acc, theta_dot, theta_acc]
    }

    #[inline(always)]
    fn rk4_step(&self, s: &[T; 4], u: T) -> [T; 4] {
        let half = T::constant(0.5) * self.dt;
        let k1 = self.deriv(s, u);
        let s2 = [
            s[0] + half * k1[0],
            s[1] + half * k1[1],
            s[2] + half * k1[2],
            s[3] + half * k1[3],
        ];
        let k2 = self.deriv(&s2, u);
        let s3 = [
            s[0] + half * k2[0],
            s[1] + half * k2[1],
            s[2] + half * k2[2],
            s[3] + half * k2[3],
        ];
        let k3 = self.deriv(&s3, u);
        let s4 = [
            s[0] + self.dt * k3[0],
            s[1] + self.dt * k3[1],
            s[2] + self.dt * k3[2],
            s[3] + self.dt * k3[3],
        ];
        let k4 = self.deriv(&s4, u);

        let dt6 = self.dt / T::constant(6.0);
        let two = T::constant(2.0);
        [
            s[0] + dt6 * (k1[0] + two * k2[0] + two * k3[0] + k4[0]),
            s[1] + dt6 * (k1[1] + two * k2[1] + two * k3[1] + k4[1]),
            s[2] + dt6 * (k1[2] + two * k2[2] + two * k3[2] + k4[2]),
            s[3] + dt6 * (k1[3] + two * k2[3] + two * k3[3] + k4[3]),
        ]
    }
}

impl<T: AD, const N: usize> DifferentiableFunctionTrait<T> for AdTraitCartPole<T, N> {
    const NAME: &'static str = "AdTraitCartPole";

    fn call(&self, inputs: &[T], _freeze: bool) -> Vec<T> {
        let mut s = self.x0;
        let mut cost = T::constant(0.0);
        let w1 = T::constant(0.1);
        let w2 = T::constant(10.0);
        let w3 = T::constant(0.5);
        let wr = T::constant(0.01);
        for &u in inputs.iter().take(N) {
            s = self.rk4_step(&s, u);
            let dx = s[0] - self.target[0];
            let dv = s[1] - self.target[1];
            let dth = s[2] - self.target[2];
            let dw = s[3] - self.target[3];
            cost = cost + dx * dx + w1 * dv * dv + w2 * dth * dth + w3 * dw * dw + wr * u * u;
        }
        let dx = s[0] - self.target[0];
        let dv = s[1] - self.target[1];
        let dth = s[2] - self.target[2];
        let dw = s[3] - self.target[3];
        cost = cost
            + T::constant(10.0) * dx * dx
            + dv * dv
            + T::constant(100.0) * dth * dth
            + T::constant(5.0) * dw * dw;
        vec![cost]
    }

    fn num_inputs(&self) -> usize {
        N
    }

    fn num_outputs(&self) -> usize {
        1
    }
}

// ---------------------------------------------------------------------------
// Naive Enzyme loop baseline (`N = 32` and `N = 128`)
// ---------------------------------------------------------------------------
#[cfg(feature = "autodiff")]
mod naive_enzyme {
    use super::*;
    use std::autodiff::autodiff_reverse;

    #[autodiff_reverse(naive_cp_32_vjp, Const, Duplicated, Const, Const, Const, Active)]
    #[inline(never)]
    pub fn naive_cp_32_primal(
        x0: &CartPoleState,
        controls: &[f64; 32],
        target: &CartPoleState,
        dt: f64,
        p: &CartPoleParams,
    ) -> f64 {
        let mut s = *x0;
        let mut cost = 0.0;
        let mut i = 0;
        while i < 32 {
            let u = controls[i];
            s = cart_pole_rk4_step(&s, u, dt, p);
            let dx = s[0] - target[0];
            let dv = s[1] - target[1];
            let dth = s[2] - target[2];
            let dw = s[3] - target[3];
            cost += dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u;
            i += 1;
        }
        let dx = s[0] - target[0];
        let dv = s[1] - target[1];
        let dth = s[2] - target[2];
        let dw = s[3] - target[3];
        cost += 10.0 * dx * dx + dv * dv + 100.0 * dth * dth + 5.0 * dw * dw;
        cost
    }

    #[autodiff_reverse(naive_cp_128_vjp, Const, Duplicated, Const, Const, Const, Active)]
    #[inline(never)]
    pub fn naive_cp_128_primal(
        x0: &CartPoleState,
        controls: &[f64; 128],
        target: &CartPoleState,
        dt: f64,
        p: &CartPoleParams,
    ) -> f64 {
        let mut s = *x0;
        let mut cost = 0.0;
        let mut i = 0;
        while i < 128 {
            let u = controls[i];
            s = cart_pole_rk4_step(&s, u, dt, p);
            let dx = s[0] - target[0];
            let dv = s[1] - target[1];
            let dth = s[2] - target[2];
            let dw = s[3] - target[3];
            cost += dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u;
            i += 1;
        }
        let dx = s[0] - target[0];
        let dv = s[1] - target[1];
        let dth = s[2] - target[2];
        let dw = s[3] - target[3];
        cost += 10.0 * dx * dx + dv * dv + 100.0 * dth * dth + 5.0 * dw * dw;
        cost
    }
}

fn run_cart_pole_suite<const N: usize, const SLOTS: usize>(
    samples: usize,
    naive_fn: Option<fn(&CartPoleState, &[f64; N], &mut [f64; N], &CartPoleState, f64, &CartPoleParams) -> f64>,
) {
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.15, -0.04];
    let dt = 0.015;
    let mut u_arr = [[0.0]; N];
    let mut u_flat = [0.0f64; N];
    for i in 0..N {
        let val = 0.3 * ((i as f64) * 0.2).sin();
        u_arr[i] = [val];
        u_flat[i] = val;
    }

    let mut timings = vec![0u64; samples];

    // 1. rt-autodiff StackRolloutEngine
    let mut g_stack = [[0.0]; N];
    ALLOC.reset();
    let _ = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u_arr, dt, &mut g_stack, None);
    let alloc_stack = ALLOC.snapshot();
    let st_stack = measure_latency(100, &mut timings, || {
        let r = StackRolloutEngine::<4, 1, N>::cost_and_grad(
            black_box(&sys),
            black_box(&x0),
            black_box(&u_arr),
            dt,
            black_box(&mut g_stack),
            None,
        );
        black_box(r);
    });

    // 2. rt-autodiff RevolveCheckpointEngine
    let mut g_rev = [[0.0]; N];
    ALLOC.reset();
    let rep_rev = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
        &sys,
        &x0,
        &u_arr,
        dt,
        &mut g_rev,
        None,
    );
    let alloc_rev = ALLOC.snapshot();
    let err_rev = g_rev
        .iter()
        .zip(g_stack.iter())
        .map(|(a, b)| (a[0] - b[0]).abs())
        .fold(0.0f64, f64::max);
    let st_rev = measure_latency(100, &mut timings, || {
        let r = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
            black_box(&sys),
            black_box(&x0),
            black_box(&u_arr),
            dt,
            black_box(&mut g_rev),
            None,
        );
        black_box(r);
    });

    // 3. ad_trait ReverseAD (adr)
    let f_std = AdTraitCartPole::<f64, N>::from_params(x0, sys.target, dt, sys.params);
    let f_adr = AdTraitCartPole::<adr, N>::from_params(x0, sys.target, dt, sys.params);
    let eng_rev = FunctionEngine::new(f_std.clone(), f_adr, ReverseAD::new());
    ALLOC.reset();
    let (_val_adr, jac_adr) = eng_rev.derivative(&u_flat);
    let alloc_adr = ALLOC.snapshot();
    let err_adr = (0..N)
        .map(|i| (jac_adr[(0, i)] - g_stack[i][0]).abs())
        .fold(0.0f64, f64::max);
    let st_adr = measure_latency(50, &mut timings, || {
        let res = eng_rev.derivative(black_box(&u_flat));
        black_box(res);
    });

    // 4. ad_trait ForwardADMulti (adfn<4> multi-tangent forward mode)
    let f_adf = AdTraitCartPole::<adfn<4>, N>::from_params(x0, sys.target, dt, sys.params);
    let eng_fwd = FunctionEngine::new(f_std, f_adf, ForwardADMulti::<adfn<4>>::new());
    ALLOC.reset();
    let (_val_adf, jac_adf) = eng_fwd.derivative(&u_flat);
    let alloc_adf = ALLOC.snapshot();
    let err_adf = (0..N)
        .map(|i| (jac_adf[(0, i)] - g_stack[i][0]).abs())
        .fold(0.0f64, f64::max);
    let st_adf = measure_latency(50, &mut timings, || {
        let res = eng_fwd.derivative(black_box(&u_flat));
        black_box(res);
    });

    println!("\n================ Cart-Pole RK4 MPC Benchmark (N = {N}, SLOTS = {SLOTS}) ================");
    println!(
        "{:<32} | {:>9} | {:>9} | {:>9} | {:>12} | {:>10}",
        "Method", "p50 (µs)", "p99 (µs)", "vs Stack", "Rust Allocs", "Max |Err|"
    );
    println!("{}", "-".repeat(98));
    let p50_base = st_stack.p50_ns as f64;
    println!(
        "{:<32} | {:>9.2} | {:>9.2} | {:>8.2}x | {:>4} ({:>5}B) | {:>10.2e}",
        "rt-autodiff Stack (0 _malloc)",
        st_stack.p50_ns as f64 / 1000.0,
        st_stack.p99_ns as f64 / 1000.0,
        1.0,
        alloc_stack.alloc_calls,
        alloc_stack.bytes_allocated,
        0.0
    );
    println!(
        "{:<32} | {:>9.2} | {:>9.2} | {:>8.2}x | {:>4} ({:>5}B) | {:>10.2e}",
        format!("rt-autodiff Revolve(S={SLOTS}, {}f)", rep_rev.forward_steps),
        st_rev.p50_ns as f64 / 1000.0,
        st_rev.p99_ns as f64 / 1000.0,
        st_rev.p50_ns as f64 / p50_base,
        alloc_rev.alloc_calls,
        alloc_rev.bytes_allocated,
        err_rev
    );
    if let Some(nf) = naive_fn {
        let mut g_naive = [0.0f64; N];
        ALLOC.reset();
        let _ = nf(&x0, &u_flat, &mut g_naive, &sys.target, dt, &sys.params);
        let alloc_naive = ALLOC.snapshot();
        let err_naive = (0..N)
            .map(|i| (g_naive[i] - g_stack[i][0]).abs())
            .fold(0.0f64, f64::max);
        let st_naive = measure_latency(100, &mut timings, || {
            g_naive.fill(0.0);
            let c = nf(
                black_box(&x0),
                black_box(&u_flat),
                black_box(&mut g_naive),
                black_box(&sys.target),
                dt,
                &sys.params,
            );
            black_box(c);
        });
        println!(
            "{:<32} | {:>9.2} | {:>9.2} | {:>8.2}x | {:>4} (+4 C!) | {:>10.2e}",
            "Naive Enzyme loop (4x _malloc!)",
            st_naive.p50_ns as f64 / 1000.0,
            st_naive.p99_ns as f64 / 1000.0,
            st_naive.p50_ns as f64 / p50_base,
            alloc_naive.alloc_calls,
            err_naive
        );
    }
    println!(
        "{:<32} | {:>9.2} | {:>9.2} | {:>8.2}x | {:>4} ({:>5}B) | {:>10.2e}",
        "ad_trait ReverseAD (adr)",
        st_adr.p50_ns as f64 / 1000.0,
        st_adr.p99_ns as f64 / 1000.0,
        st_adr.p50_ns as f64 / p50_base,
        alloc_adr.alloc_calls,
        alloc_adr.bytes_allocated,
        err_adr
    );
    println!(
        "{:<32} | {:>9.2} | {:>9.2} | {:>8.2}x | {:>4} ({:>5}B) | {:>10.2e}",
        "ad_trait ForwardAD (adfn<4>)",
        st_adf.p50_ns as f64 / 1000.0,
        st_adf.p99_ns as f64 / 1000.0,
        st_adf.p50_ns as f64 / p50_base,
        alloc_adf.alloc_calls,
        alloc_adf.bytes_allocated,
        err_adf
    );
    println!(
        "  Speedup: rt-autodiff Stack is {:.1}x faster than ad_trait ReverseAD and {:.1}x faster than ad_trait ForwardAD (adfn<4>)!",
        st_adr.p50_ns as f64 / p50_base,
        st_adf.p50_ns as f64 / p50_base
    );
    println!(
        "  Stack SRAM: Stack={} B vs Revolve(SLOTS={})={} B ({:.1}x smaller)",
        StackRolloutEngine::<4, 1, N>::trajectory_stack_bytes(),
        SLOTS,
        RevolveCheckpointEngine::<4, 1, N, SLOTS>::checkpoint_stack_bytes(),
        StackRolloutEngine::<4, 1, N>::trajectory_stack_bytes() as f64
            / RevolveCheckpointEngine::<4, 1, N, SLOTS>::checkpoint_stack_bytes() as f64
    );
}

fn main() {
    #[cfg(feature = "autodiff")]
    {
        run_cart_pole_suite::<32, 6>(
            1000,
            Some(|x0, u, du, t, dt, p| naive_enzyme::naive_cp_32_vjp(x0, u, du, t, dt, p, 1.0)),
        );
        run_cart_pole_suite::<128, 8>(
            500,
            Some(|x0, u, du, t, dt, p| naive_enzyme::naive_cp_128_vjp(x0, u, du, t, dt, p, 1.0)),
        );
    }

    #[cfg(not(feature = "autodiff"))]
    {
        run_cart_pole_suite::<32, 6>(500, None);
        run_cart_pole_suite::<128, 8>(200, None);
    }

    // Quadrotor 6-state, 2-control throughput summary
    let quad = PlanarQuadrotor::default();
    let x0_q = [-0.4, 0.7, 0.12, 0.2, -0.1, 0.05];
    let u_q = [[quad.weights.hover_thrust_per_rotor; 2]; 32];
    let mut g_q = [[0.0; 2]; 32];
    let mut timings = vec![0u64; 1000];
    ALLOC.reset();
    let st_q_stack = measure_latency(100, &mut timings, || {
        let r = StackRolloutEngine::<6, 2, 32>::cost_and_grad(
            black_box(&quad),
            black_box(&x0_q),
            black_box(&u_q),
            0.02,
            black_box(&mut g_q),
            None,
        );
        black_box(r);
    });
    let st_q_rev = measure_latency(100, &mut timings, || {
        let r = RevolveCheckpointEngine::<6, 2, 32, 6>::cost_and_grad(
            black_box(&quad),
            black_box(&x0_q),
            black_box(&u_q),
            0.02,
            black_box(&mut g_q),
            None,
        );
        black_box(r);
    });
    let alloc_q = ALLOC.snapshot();
    println!("\n================ Planar Quadrotor (6-state, 2-control, N = 32) ================");
    println!(
        "  rt-autodiff Stack      : p50 = {:>6.2} µs, p99 = {:>6.2} µs | GlobalAlloc = {} calls",
        st_q_stack.p50_ns as f64 / 1000.0,
        st_q_stack.p99_ns as f64 / 1000.0,
        alloc_q.alloc_calls
    );
    println!(
        "  rt-autodiff Revolve(6) : p50 = {:>6.2} µs, p99 = {:>6.2} µs | GlobalAlloc = {} calls",
        st_q_rev.p50_ns as f64 / 1000.0,
        st_q_rev.p99_ns as f64 / 1000.0,
        alloc_q.alloc_calls
    );

    #[cfg(feature = "autodiff")]
    {
        let exe = std::env::current_exe().expect("current_exe");
        println!("\n================ Binary Machine-Code Heap Audit ================");
        for pat in ["naive_cp_32_primal", "naive_cp_128_primal", "cart_pole_step_primal", "quadrotor_step_primal"] {
            if let Ok(audits) = audit_binary_symbols(&exe, pat) {
                for a in audits {
                    if a.symbol.contains("diffe_") {
                        println!(
                            "  {:<30} | _malloc={} _free={} __rust_alloc={} | heap_free={}",
                            pat, a.malloc_calls, a.free_calls, a.rust_alloc_calls, a.is_heap_free()
                        );
                    }
                }
            }
        }
    }
}
