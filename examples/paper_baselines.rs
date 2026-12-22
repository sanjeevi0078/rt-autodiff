//! Head-to-head scaling baselines generating `paper/data/baselines.csv` (N = 16, 32, 64, 128).

use std::fs::{self, File};
use std::hint::black_box;
use std::io::Write;

use ad_trait::AD;
use ad_trait::differentiable_function::{DifferentiableFunctionTrait, ForwardADMulti, ReverseAD};
use ad_trait::forward_ad::adfn::adfn;
use ad_trait::function_engine::FunctionEngine;
use ad_trait::reverse_ad::adr::adr;

use rt_autodiff::audit::{CountingAllocator, measure_latency};
use rt_autodiff::systems::cart_pole::{CartPoleParams, CartPoleState};
use rt_autodiff::{CartPole, RevolveCheckpointEngine, StackRolloutEngine};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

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

fn baseline_suite<const N: usize, const SLOTS: usize>(out: &mut File, samples: usize) {
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.15, -0.04];
    let dt = 0.015;
    let u_arr = [[0.15]; N];
    let u_flat = [0.15f64; N];
    let mut timings = vec![0u64; samples];

    let mut g_stack = [[0.0]; N];
    ALLOC.reset();
    let _ = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u_arr, dt, &mut g_stack, None);
    let a_stack = ALLOC.snapshot();
    let st_stack = measure_latency(50, &mut timings, || {
        let r = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u_arr, dt, &mut g_stack, None);
        black_box(r.total_cost);
        black_box(g_stack[0][0]);
    });
    writeln!(
        out,
        "{N},rt_autodiff_stack,{:.3},{:.3},{},{},0",
        st_stack.p50_ns as f64 / 1000.0,
        st_stack.p99_ns as f64 / 1000.0,
        a_stack.alloc_calls,
        a_stack.bytes_allocated
    )
    .unwrap();

    let mut g_rev = [[0.0]; N];
    ALLOC.reset();
    let _ = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
        &sys, &x0, &u_arr, dt, &mut g_rev, None,
    );
    let a_rev = ALLOC.snapshot();
    let st_rev = measure_latency(50, &mut timings, || {
        let r = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
            &sys, &x0, &u_arr, dt, &mut g_rev, None,
        );
        black_box(r.total_cost);
        black_box(g_rev[0][0]);
    });
    writeln!(
        out,
        "{N},rt_autodiff_revolve,{:.3},{:.3},{},{},0",
        st_rev.p50_ns as f64 / 1000.0,
        st_rev.p99_ns as f64 / 1000.0,
        a_rev.alloc_calls,
        a_rev.bytes_allocated
    )
    .unwrap();

    let f_std = AdTraitCartPole::<f64, N>::from_params(x0, sys.target, dt, sys.params);
    let f_adr = AdTraitCartPole::<adr, N>::from_params(x0, sys.target, dt, sys.params);
    let eng_rev = FunctionEngine::new(f_std.clone(), f_adr, ReverseAD::new());
    ALLOC.reset();
    let _ = eng_rev.derivative(&u_flat);
    let a_adr = ALLOC.snapshot();
    let st_adr = measure_latency(20, &mut timings, || {
        black_box(eng_rev.derivative(black_box(&u_flat)));
    });
    writeln!(
        out,
        "{N},ad_trait_reverse,{:.3},{:.3},{},{},0",
        st_adr.p50_ns as f64 / 1000.0,
        st_adr.p99_ns as f64 / 1000.0,
        a_adr.alloc_calls,
        a_adr.bytes_allocated
    )
    .unwrap();

    let f_adf = AdTraitCartPole::<adfn<4>, N>::from_params(x0, sys.target, dt, sys.params);
    let eng_fwd = FunctionEngine::new(f_std, f_adf, ForwardADMulti::<adfn<4>>::new());
    ALLOC.reset();
    let _ = eng_fwd.derivative(&u_flat);
    let a_adf = ALLOC.snapshot();
    let st_adf = measure_latency(20, &mut timings, || {
        black_box(eng_fwd.derivative(black_box(&u_flat)));
    });
    writeln!(
        out,
        "{N},ad_trait_forward4,{:.3},{:.3},{},{},0",
        st_adf.p50_ns as f64 / 1000.0,
        st_adf.p99_ns as f64 / 1000.0,
        a_adf.alloc_calls,
        a_adf.bytes_allocated
    )
    .unwrap();
}

fn main() {
    fs::create_dir_all("paper/data").expect("create paper/data");
    let mut f = File::create("paper/data/baselines.csv").unwrap();
    writeln!(
        f,
        "horizon,method,p50_us,p99_us,rust_allocs,rust_alloc_bytes,libc_malloc_calls"
    )
    .unwrap();
    baseline_suite::<16, 4>(&mut f, 400);
    baseline_suite::<32, 6>(&mut f, 400);
    baseline_suite::<64, 8>(&mut f, 250);
    baseline_suite::<128, 8>(&mut f, 150);
    println!("Generated paper/data/baselines.csv!");
}
