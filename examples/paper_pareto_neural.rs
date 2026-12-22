//! Zero-dependency paper experiment suite generating:
//! - `paper/data/pareto.csv`          (Revolve Memory vs Latency Pareto frontier, N=32..512)
//! - `paper/data/neural_training.csv` (49-param `#![no_std]` MLP BPTT training curve, 0 allocs)

use std::fs::{self, File};
use std::hint::black_box;
use std::io::Write;

use rt_autodiff::audit::{CountingAllocator, measure_latency};
use rt_autodiff::{
    CartPole, NeuralCartPole, POLICY_PARAMS, RevolveCheckpointEngine, StackRolloutEngine,
};

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator::new();

fn pareto_row_stack<const N: usize>(out: &mut File, samples: usize) {
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.15, -0.04];
    let u = [[0.1]; N];
    let mut g = [[0.0]; N];
    let mut timings = vec![0u64; samples];
    let rep = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u, 0.01, &mut g, None);
    let st = measure_latency(50, &mut timings, || {
        let r = StackRolloutEngine::<4, 1, N>::cost_and_grad(&sys, &x0, &u, 0.01, &mut g, None);
        black_box(r.total_cost);
        black_box(g[0][0]);
    });
    writeln!(
        out,
        "{N},stack,{N},{},{},{:.3},{:.3}",
        StackRolloutEngine::<4, 1, N>::trajectory_stack_bytes(),
        rep.forward_steps,
        st.p50_ns as f64 / 1000.0,
        st.p99_ns as f64 / 1000.0
    )
    .unwrap();
}

fn pareto_row_revolve<const N: usize, const SLOTS: usize>(out: &mut File, samples: usize) {
    let sys = CartPole::default();
    let x0 = [0.1, -0.05, 0.15, -0.04];
    let u = [[0.1]; N];
    let mut g = [[0.0]; N];
    let mut timings = vec![0u64; samples];
    let rep = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
        &sys, &x0, &u, 0.01, &mut g, None,
    );
    let st = measure_latency(50, &mut timings, || {
        let r = RevolveCheckpointEngine::<4, 1, N, SLOTS>::cost_and_grad(
            &sys, &x0, &u, 0.01, &mut g, None,
        );
        black_box(r.total_cost);
        black_box(g[0][0]);
    });
    writeln!(
        out,
        "{N},revolve,{SLOTS},{},{},{:.3},{:.3}",
        RevolveCheckpointEngine::<4, 1, N, SLOTS>::checkpoint_stack_bytes(),
        rep.forward_steps,
        st.p50_ns as f64 / 1000.0,
        st.p99_ns as f64 / 1000.0
    )
    .unwrap();
}

fn main() {
    fs::create_dir_all("paper/data").expect("create paper/data");

    // 1. Revolve Pareto Sweep (N = 32..512, SLOTS = 2..16)
    {
        let mut f = File::create("paper/data/pareto.csv").unwrap();
        writeln!(
            f,
            "horizon,engine,slots,stack_bytes,forward_steps,p50_us,p99_us"
        )
        .unwrap();
        macro_rules! sweep {
            ($n:expr, $samples:expr) => {
                pareto_row_stack::<$n>(&mut f, $samples);
                pareto_row_revolve::<$n, 2>(&mut f, $samples);
                pareto_row_revolve::<$n, 4>(&mut f, $samples);
                pareto_row_revolve::<$n, 6>(&mut f, $samples);
                pareto_row_revolve::<$n, 8>(&mut f, $samples);
                pareto_row_revolve::<$n, 12>(&mut f, $samples);
                pareto_row_revolve::<$n, 16>(&mut f, $samples);
            };
        }
        sweep!(32, 400);
        sweep!(64, 300);
        sweep!(128, 250);
        sweep!(256, 150);
        sweep!(512, 100);
    }

    // 2. Neural Policy BPTT Training Curve (50 epochs, 0 allocs!)
    {
        let mut f = File::create("paper/data/neural_training.csv").unwrap();
        writeln!(f, "epoch,cost,grad_norm,epoch_us,rust_allocs").unwrap();
        let ncp = NeuralCartPole::default();
        let x0 = [0.05, 0.0, 0.14, -0.02];
        let dt = 0.02;
        let mut theta = [0.0f64; POLICY_PARAMS];
        for (i, w) in theta.iter_mut().enumerate() {
            *w = 0.12 * (((i as f64) * 1.7).sin());
        }
        let mut grad = [0.0f64; POLICY_PARAMS];
        let mut history = [(0.0f64, 0.0f64, 0.0f64, 0usize); 50];

        ALLOC.reset();
        ALLOC.set_forbid(true);
        for (epoch, slot) in history.iter_mut().enumerate() {
            let t0 = std::time::Instant::now();
            let rep = ncp.bptt_revolve::<32, 6>(&x0, &theta, dt, &mut grad);
            let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            let decay = 1.0 / (1.0 + 0.12 * (epoch as f64));
            let lr = 0.07 * decay / gnorm.max(1.0);
            for p in 0..POLICY_PARAMS {
                theta[p] -= lr * grad[p];
            }
            let elapsed_us = t0.elapsed().as_nanos() as f64 / 1000.0;
            *slot = (rep.total_cost, gnorm, elapsed_us, epoch);
        }
        ALLOC.set_forbid(false);
        let allocs = ALLOC.snapshot().alloc_calls;
        for (cost, gnorm, us, epoch) in history {
            writeln!(f, "{epoch},{cost:.6},{gnorm:.6},{us:.3},{allocs}").unwrap();
        }
    }

    println!("Generated paper/data/pareto.csv and paper/data/neural_training.csv!");
}
