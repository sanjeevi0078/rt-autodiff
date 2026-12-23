//! Nonlinear Cart-Pole (4-state, 1-control) RK4 robotics benchmark system.

use crate::ilqr::QuadraticCostHessian;
use crate::systems::sin_cos;
use crate::traits::DifferentiableSystem;

/// Cart-pole state vector: `[x, x_dot, theta, theta_dot]`.
pub type CartPoleState = [f64; 4];

/// Physical parameters for the nonlinear cart-pole.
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

/// Quadratic MPC cost weights for Cart-Pole regulation.
#[derive(Clone, Copy, Debug)]
pub struct CartPoleWeights {
    pub q: [f64; 4],
    pub q_term: [f64; 4],
    pub r: f64,
}

impl Default for CartPoleWeights {
    fn default() -> Self {
        Self {
            q: [1.0, 0.1, 10.0, 0.5],
            q_term: [10.0, 1.0, 100.0, 5.0],
            r: 0.01,
        }
    }
}

/// Nonlinear Cart-Pole MPC system (`S = 4`, `U = 1`).
#[derive(Clone, Copy, Debug)]
pub struct CartPole {
    pub params: CartPoleParams,
    pub weights: CartPoleWeights,
    pub target: CartPoleState,
}

impl Default for CartPole {
    fn default() -> Self {
        Self {
            params: CartPoleParams::default(),
            weights: CartPoleWeights::default(),
            target: [0.0; 4],
        }
    }
}

/// Continuous-time cart-pole dynamics `x_dot = f(x, u)`.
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

/// Single loop-free 4th-order Runge-Kutta (RK4) step for cart-pole dynamics.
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

/// Loop-free single-step primal + stage cost function differentiated by `std::autodiff`.
#[cfg(feature = "autodiff")]
#[core::autodiff::autodiff_reverse(
    cart_pole_step_vjp_enzyme,
    Duplicated, // s: &CartPoleState
    Duplicated, // u: &[f64; 1]
    Const,      // target: &CartPoleState
    Const,      // dt: f64
    Const,      // p: &CartPoleParams
    Const,      // w: &CartPoleWeights
    Duplicated, // s_next: &mut CartPoleState
    Active      // return: stage cost
)]
#[inline(never)]
pub fn cart_pole_step_primal(
    s: &CartPoleState,
    u: &[f64; 1],
    target: &CartPoleState,
    dt: f64,
    p: &CartPoleParams,
    w: &CartPoleWeights,
    s_next: &mut CartPoleState,
) -> f64 {
    let next = cart_pole_rk4_step(s, u[0], dt, p);
    *s_next = next;
    let dx = next[0] - target[0];
    let dv = next[1] - target[1];
    let dth = next[2] - target[2];
    let dw = next[3] - target[3];
    w.q[0] * dx * dx
        + w.q[1] * dv * dv
        + w.q[2] * dth * dth
        + w.q[3] * dw * dw
        + w.r * u[0] * u[0]
}

impl DifferentiableSystem<4, 1> for CartPole {
    #[inline]
    fn step_and_cost(&self, x: &[f64; 4], u: &[f64; 1], dt: f64) -> ([f64; 4], f64) {
        let next = cart_pole_rk4_step(x, u[0], dt, &self.params);
        let dx = next[0] - self.target[0];
        let dv = next[1] - self.target[1];
        let dth = next[2] - self.target[2];
        let dw = next[3] - self.target[3];
        let w = &self.weights;
        let cost = w.q[0] * dx * dx
            + w.q[1] * dv * dv
            + w.q[2] * dth * dth
            + w.q[3] * dw * dw
            + w.r * u[0] * u[0];
        (next, cost)
    }

    #[inline]
    fn terminal_cost_and_grad(&self, x_final: &[f64; 4]) -> (f64, [f64; 4]) {
        let w = &self.weights.q_term;
        let d = [
            x_final[0] - self.target[0],
            x_final[1] - self.target[1],
            x_final[2] - self.target[2],
            x_final[3] - self.target[3],
        ];
        let cost = w[0] * d[0] * d[0]
            + w[1] * d[1] * d[1]
            + w[2] * d[2] * d[2]
            + w[3] * d[3] * d[3];
        let grad = [
            2.0 * w[0] * d[0],
            2.0 * w[1] * d[1],
            2.0 * w[2] * d[2],
            2.0 * w[3] * d[3],
        ];
        (cost, grad)
    }

    #[inline]
    fn step_vjp(
        &self,
        x: &[f64; 4],
        u: &[f64; 1],
        dt: f64,
        adj_x_next: &[f64; 4],
    ) -> ([f64; 4], [f64; 1]) {
        #[cfg(feature = "autodiff")]
        {
            let mut adj_x = [0.0f64; 4];
            let mut adj_u = [0.0f64; 1];
            let mut dummy_next = [0.0f64; 4];
            let mut adj_next = *adj_x_next;
            let _ = cart_pole_step_vjp_enzyme(
                x,
                &mut adj_x,
                u,
                &mut adj_u,
                &self.target,
                dt,
                &self.params,
                &self.weights,
                &mut dummy_next,
                &mut adj_next,
                1.0,
            );
            (adj_x, adj_u)
        }

        #[cfg(not(feature = "autodiff"))]
        {
            // Zero-alloc central finite-difference VJP fallback for stable Rust builds.
            const EPS: f64 = 1e-7;
            let mut adj_x = [0.0f64; 4];
            let mut xp = *x;
            for i in 0..4 {
                let orig = xp[i];
                xp[i] = orig + EPS;
                let (np, cp) = self.step_and_cost(&xp, u, dt);
                xp[i] = orig - EPS;
                let (nm, cm) = self.step_and_cost(&xp, u, dt);
                xp[i] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                for j in 0..4 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                }
                adj_x[i] = acc;
            }
            let up = [u[0] + EPS];
            let um = [u[0] - EPS];
            let (np, cp) = self.step_and_cost(x, &up, dt);
            let (nm, cm) = self.step_and_cost(x, &um, dt);
            let mut acc = (cp - cm) / (2.0 * EPS);
            for j in 0..4 {
                acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
            }
            (adj_x, [acc])
        }
    }
}

impl QuadraticCostHessian<4, 1> for CartPole {
    #[inline]
    fn stage_q_hess_diag(&self) -> [f64; 4] {
        let q = self.weights.q;
        [2.0 * q[0], 2.0 * q[1], 2.0 * q[2], 2.0 * q[3]]
    }

    #[inline]
    fn stage_r_hess_diag(&self) -> [f64; 1] {
        [2.0 * self.weights.r]
    }

    #[inline]
    fn terminal_q_hess_diag(&self) -> [f64; 4] {
        let qt = self.weights.q_term;
        [2.0 * qt[0], 2.0 * qt[1], 2.0 * qt[2], 2.0 * qt[3]]
    }
}
