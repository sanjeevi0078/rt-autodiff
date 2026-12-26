//! Bare-metal `#![no_std]` `#![no_main]` proof: `rt-autodiff` v0.3.0 links cleanly on
//! BOTH `aarch64-unknown-none` AND ARM Cortex-M7 (`thumbv7em-none-eabihf`) with
//! ZERO libc, ZERO `malloc`, ZERO `free`, ZERO `libm` — containing Cart-Pole,
//! Planar Quadrotor, 12-state 3D Quadrotor, Neural Policy BPTT, Revolve, iLQR, and ALTRO!

#![no_std]
#![no_main]

use core::panic::PanicInfo;
use rt_autodiff::{
    AltroConfig, CartPole, CylinderObstacle, IlqrConfig, NeuralCartPole, POLICY_PARAMS,
    PlanarQuadrotor, Quadrotor3D, RevolveCheckpointEngine, StackRolloutEngine, solve_altro,
    solve_ilqr,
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
    u_q: &mut [[f64; 2]; 24],
    g_q: &mut [[f64; 2]; 24],
    x0_3d: &[f64; 12],
    u_3d: &[[f64; 4]; 16],
    g_3d: &mut [[f64; 4]; 16],
    theta: &[f64; POLICY_PARAMS],
    g_theta: &mut [f64; POLICY_PARAMS],
) -> f64 {
    let cp = CartPole::default();
    let r1 = StackRolloutEngine::<4, 1, 32>::cost_and_grad(&cp, x0_cp, u_cp, 0.02, g_cp, None);
    let r2 = RevolveCheckpointEngine::<4, 1, 32, 6>::cost_and_grad(&cp, x0_cp, u_cp, 0.02, g_cp, None);
    let r_ilqr = solve_ilqr(&cp, x0_cp, u_cp, &IlqrConfig::new(0.02, [-15.0], [15.0]));

    let quad = PlanarQuadrotor::default();
    let r3 = RevolveCheckpointEngine::<6, 2, 24, 6>::cost_and_grad(&quad, x0_q, u_q, 0.02, g_q, None);
    let obs = CylinderObstacle::<6, 2, 0, 1>::new(0.0, 0.95, 0.30);
    let r_altro = solve_altro(&quad, &obs, x0_q, u_q, &AltroConfig::new(0.04, [0.0, 0.0], [14.0, 14.0]));

    let q3d = Quadrotor3D::default();
    let r3d = RevolveCheckpointEngine::<12, 4, 16, 6>::cost_and_grad(&q3d, x0_3d, u_3d, 0.02, g_3d, None);

    let ncp = NeuralCartPole::default();
    let r4 = ncp.bptt_revolve::<32, 6>(x0_cp, theta, 0.02, g_theta);

    r1.total_cost + r2.total_cost + r3.total_cost + r3d.total_cost + r4.total_cost + r_ilqr.final_cost + r_altro.final_cost
}
