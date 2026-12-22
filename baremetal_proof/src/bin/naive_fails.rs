//! Bare-metal `#![no_std]` `#![no_main]` counterexample: naive `#[autodiff_reverse]`
//! over a compile-time fixed `[f64; 32]` loop FAILS TO LINK on `aarch64-unknown-none`
//! because Enzyme emits unresolved references to libc `malloc` and `free`!

#![no_std]
#![no_main]
#![feature(autodiff)]

use core::autodiff::autodiff_reverse;
use core::panic::PanicInfo;
use rt_autodiff::systems::cart_pole::{CartPoleParams, CartPoleState, cart_pole_rk4_step};

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[autodiff_reverse(naive_baremetal_vjp, Const, Duplicated, Const, Const, Const, Active)]
#[inline(never)]
fn naive_baremetal_primal(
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
        let dth = s[2] - target[2];
        cost += dx * dx + 10.0 * dth * dth + 0.01 * u * u;
        i += 1;
    }
    cost
}

#[unsafe(no_mangle)]
pub extern "C" fn _start(
    x0: &CartPoleState,
    controls: &[f64; 32],
    grad_out: &mut [f64; 32],
) -> f64 {
    let p = CartPoleParams::default();
    let target = [0.0; 4];
    naive_baremetal_vjp(x0, controls, grad_out, &target, 0.02, &p, 1.0)
}
