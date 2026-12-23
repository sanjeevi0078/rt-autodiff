//! Bare-metal `#![no_std]` `#![no_main]` proof: `rt-autodiff` links cleanly on
//! `aarch64-unknown-none` with ZERO libc, ZERO `malloc`, ZERO `free`, ZERO `libm`!

#![no_std]
#![no_main]

use core::panic::PanicInfo;
use rt_autodiff::{
    CartPole, IlqrConfig, NeuralCartPole, POLICY_PARAMS, PlanarQuadrotor, RevolveCheckpointEngine,
    StackRolloutEngine, solve_ilqr,
};

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
pub extern "C" fn _start(
    x0_cp: &[f64; 4],
    u_cp: &mut [[f64; 1]; 32],
    g_cp: &mut [[f64; 1]; 32],
    x0_q: &[f64; 6],
    u_q: &[[f64; 2]; 32],
    g_q: &mut [[f64; 2]; 32],
    theta: &[f64; POLICY_PARAMS],
    g_theta: &mut [f64; POLICY_PARAMS],
) -> f64 {
    let cp = CartPole::default();
    let r1 = StackRolloutEngine::<4, 1, 32>::cost_and_grad(&cp, x0_cp, u_cp, 0.02, g_cp, None);
    let r2 = RevolveCheckpointEngine::<4, 1, 32, 6>::cost_and_grad(&cp, x0_cp, u_cp, 0.02, g_cp, None);
    let r_ilqr = solve_ilqr(&cp, x0_cp, u_cp, &IlqrConfig::new(0.02, [-15.0], [15.0]));
    let quad = PlanarQuadrotor::default();
    let r3 = RevolveCheckpointEngine::<6, 2, 32, 6>::cost_and_grad(&quad, x0_q, u_q, 0.02, g_q, None);
    let ncp = NeuralCartPole::default();
    let r4 = ncp.bptt_revolve::<32, 6>(x0_cp, theta, 0.02, g_theta);
    r1.total_cost + r2.total_cost + r3.total_cost + r4.total_cost + r_ilqr.final_cost
}
