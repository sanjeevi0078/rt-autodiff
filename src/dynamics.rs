//! Real-time robotics dynamics and MPC rollout kernels (`no_std`, zero-allocation).
//!
//! Includes:
//! - Cart-pole / inverted pendulum nonlinear RK4 integration and MPC trajectory cost
//! - Planar 3-DOF robotic manipulator forward kinematics and end-effector tracking cost
//! - Both fixed-horizon (const-generic) and dynamic-horizon (slice) variants so we can
//!   audit whether compiler-level `std::autodiff` (Enzyme) emits hidden `@malloc` tape calls.

/// Generic zero-allocation `#![no_std]` 4th-order Runge-Kutta (RK4) step for any
/// continuous-time ODE `x_dot = f(x, u)`.
///
/// Designed for use inside [`crate::define_autodiff_step!`] so users only need to write
/// the continuous dynamics `f(x, u)` without hand-coding RK4 boilerplate.
#[inline(always)]
pub fn rk4_step<const S: usize, const U: usize, F>(
    x: &[f64; S],
    u: &[f64; U],
    dt: f64,
    deriv: F,
) -> [f64; S]
where
    F: Fn(&[f64; S], &[f64; U]) -> [f64; S],
{
    let k1 = deriv(x, u);
    let mut s2 = [0.0f64; S];
    let mut i = 0;
    while i < S {
        s2[i] = x[i] + 0.5 * dt * k1[i];
        i += 1;
    }
    let k2 = deriv(&s2, u);
    let mut s3 = [0.0f64; S];
    let mut i = 0;
    while i < S {
        s3[i] = x[i] + 0.5 * dt * k2[i];
        i += 1;
    }
    let k3 = deriv(&s3, u);
    let mut s4 = [0.0f64; S];
    let mut i = 0;
    while i < S {
        s4[i] = x[i] + dt * k3[i];
        i += 1;
    }
    let k4 = deriv(&s4, u);
    let dt6 = dt / 6.0;
    let mut out = [0.0f64; S];
    let mut i = 0;
    while i < S {
        out[i] = x[i] + dt6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        i += 1;
    }
    out
}

/// State of a nonlinear cart-pole system: `[x, x_dot, theta, theta_dot]`.
pub type CartPoleState = [f64; 4];

/// Physical parameters for the cart-pole system.
#[derive(Clone, Copy, Debug)]
pub struct CartPoleParams {
    pub cart_mass: f64,
    pub pole_mass: f64,
    pub pole_half_len: f64,
    pub gravity: f64,
}

impl Default for CartPoleParams {
    fn default() -> Self {
        Self {
            cart_mass: 1.0,
            pole_mass: 0.1,
            pole_half_len: 0.5,
            gravity: 9.81,
        }
    }
}

/// Pure `no_std` sine/cosine helpers using `core` libm-free fallback or `std` intrinsics.
/// When `std` is enabled we call `f64::sin_cos` directly (maps to LLVM `llvm.sin`/`llvm.cos`
/// which Enzyme has native derivative rules for).
#[inline(always)]
fn sin_cos(x: f64) -> (f64, f64) {
    #[cfg(feature = "std")]
    {
        (x.sin(), x.cos())
    }
    #[cfg(not(feature = "std"))]
    {
        // High-accuracy range-reduced minimax/Taylor approximation for pure `no_std`
        // (no libm dependency required).
        const TWO_PI: f64 = 6.28318530717958647692;
        const INV_TWO_PI: f64 = 0.15915494309189533577;
        let k = (x * INV_TWO_PI + 0.5) as i64 as f64;
        let r = x - k * TWO_PI;
        let r2 = r * r;
        let s = r * (1.0 - r2 * (1.0 / 6.0 - r2 * (1.0 / 120.0 - r2 * (1.0 / 5040.0 - r2 / 362880.0))));
        let c = 1.0 - r2 * (0.5 - r2 * (1.0 / 24.0 - r2 * (1.0 / 720.0 - r2 / 40320.0)));
        (s, c)
    }
}

/// Continuous-time nonlinear cart-pole dynamics `x_dot = f(x, u)`.
#[inline(always)]
pub fn cart_pole_deriv(s: &CartPoleState, u: f64, p: &CartPoleParams) -> CartPoleState {
    let (_x, x_dot, theta, theta_dot) = (s[0], s[1], s[2], s[3]);
    let (sin_t, cos_t) = sin_cos(theta);
    let total_mass = p.cart_mass + p.pole_mass;
    let ml = p.pole_mass * p.pole_half_len;

    let temp = (u + ml * theta_dot * theta_dot * sin_t) / total_mass;
    let theta_acc = (p.gravity * sin_t - cos_t * temp)
        / (p.pole_half_len * (4.0 / 3.0 - (p.pole_mass * cos_t * cos_t) / total_mass));
    let x_acc = temp - ml * theta_acc * cos_t / total_mass;

    [x_dot, x_acc, theta_dot, theta_acc]
}

/// Single 4th-order Runge-Kutta (RK4) integration step.
#[inline(always)]
pub fn cart_pole_rk4_step(
    s: &CartPoleState,
    u: f64,
    dt: f64,
    p: &CartPoleParams,
) -> CartPoleState {
    let k1 = cart_pole_deriv(s, u, p);
    let s2 = [
        s[0] + 0.5 * dt * k1[0],
        s[1] + 0.5 * dt * k1[1],
        s[2] + 0.5 * dt * k1[2],
        s[3] + 0.5 * dt * k1[3],
    ];
    let k2 = cart_pole_deriv(&s2, u, p);
    let s3 = [
        s[0] + 0.5 * dt * k2[0],
        s[1] + 0.5 * dt * k2[1],
        s[2] + 0.5 * dt * k2[2],
        s[3] + 0.5 * dt * k2[3],
    ];
    let k3 = cart_pole_deriv(&s3, u, p);
    let s4 = [
        s[0] + dt * k3[0],
        s[1] + dt * k3[1],
        s[2] + dt * k3[2],
        s[3] + dt * k3[3],
    ];
    let k4 = cart_pole_deriv(&s4, u, p);

    let dt6 = dt / 6.0;
    [
        s[0] + dt6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        s[1] + dt6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        s[2] + dt6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        s[3] + dt6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
    ]
}

/// Fixed-horizon MPC quadratic trajectory rollout cost (compile-time known horizon `N`).
#[inline]
pub fn mpc_cost_fixed<const N: usize>(
    x0: &CartPoleState,
    controls: &[f64; N],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    let mut state = *x0;
    let mut cost = 0.0;
    let mut i = 0;
    while i < N {
        let u = controls[i];
        state = cart_pole_rk4_step(&state, u, dt, p);
        let dx = state[0] - target[0];
        let dv = state[1] - target[1];
        let dth = state[2] - target[2];
        let dw = state[3] - target[3];
        cost += 1.0 * dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u;
        i += 1;
    }
    // Terminal state penalty
    let dx = state[0] - target[0];
    let dv = state[1] - target[1];
    let dth = state[2] - target[2];
    let dw = state[3] - target[3];
    cost += 10.0 * dx * dx + 1.0 * dv * dv + 100.0 * dth * dth + 5.0 * dw * dw;
    cost
}

/// Dynamic-horizon MPC quadratic trajectory rollout cost (runtime-length slice).
/// Crucial probe target: in LLVM IR, dynamic loop trip counts often force Enzyme to emit
/// dynamic heap allocations (`@malloc`) for the reverse-mode tape!
#[inline]
pub fn mpc_cost_dynamic(
    x0: &CartPoleState,
    controls: &[f64],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
) -> f64 {
    let mut state = *x0;
    let mut cost = 0.0;
    let n = controls.len();
    let mut i = 0;
    while i < n {
        let u = controls[i];
        state = cart_pole_rk4_step(&state, u, dt, p);
        let dx = state[0] - target[0];
        let dv = state[1] - target[1];
        let dth = state[2] - target[2];
        let dw = state[3] - target[3];
        cost += 1.0 * dx * dx + 0.1 * dv * dv + 10.0 * dth * dth + 0.5 * dw * dw + 0.01 * u * u;
        i += 1;
    }
    let dx = state[0] - target[0];
    let dv = state[1] - target[1];
    let dth = state[2] - target[2];
    let dw = state[3] - target[3];
    cost += 10.0 * dx * dx + 1.0 * dv * dv + 100.0 * dth * dth + 5.0 * dw * dw;
    cost
}

/// Central finite-difference gradient of `mpc_cost_dynamic` for numerical verification.
pub fn mpc_grad_finite_diff(
    x0: &CartPoleState,
    controls: &[f64],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
    eps: f64,
    grad_out: &mut [f64],
) {
    assert_eq!(controls.len(), grad_out.len());
    // Stack scratchpad up to 256 horizon steps — zero heap allocation!
    assert!(controls.len() <= 256);
    let mut buf = [0.0f64; 256];
    let n = controls.len();
    buf[..n].copy_from_slice(controls);

    for i in 0..n {
        let orig = buf[i];
        buf[i] = orig + eps;
        let f_plus = mpc_cost_dynamic(x0, &buf[..n], target, dt, p);
        buf[i] = orig - eps;
        let f_minus = mpc_cost_dynamic(x0, &buf[..n], target, dt, p);
        buf[i] = orig;
        grad_out[i] = (f_plus - f_minus) / (2.0 * eps);
    }
}
