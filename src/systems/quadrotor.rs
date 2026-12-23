//! Nonlinear Planar Quadrotor (6-state, 2-control) RK4 robotics benchmark system.
//!
//! State:   `[x, z, theta, vx, vz, omega]` (horizontal pos, altitude, pitch angle, velocities)
//! Control: `[thrust_left, thrust_right]` (two rotor thrusts in Newtons)

use crate::ilqr::QuadraticCostHessian;
use crate::systems::sin_cos;
use crate::traits::DifferentiableSystem;

/// Planar quadrotor state: `[x, z, theta, vx, vz, omega]`.
pub type QuadrotorState = [f64; 6];

/// Physical parameters of a planar quadrotor.
#[derive(Clone, Copy, Debug)]
pub struct QuadrotorParams {
    pub mass: f64,
    pub inertia: f64,
    pub arm_len: f64,
    pub gravity: f64,
    pub drag_linear: f64,
    pub drag_angular: f64,
}

impl Default for QuadrotorParams {
    fn default() -> Self {
        Self {
            mass: 1.0,
            inertia: 0.025,
            arm_len: 0.25,
            gravity: 9.81,
            drag_linear: 0.05,
            drag_angular: 0.02,
        }
    }
}

/// Quadratic MPC tracking weights for Planar Quadrotor.
#[derive(Clone, Copy, Debug)]
pub struct QuadrotorWeights {
    pub q: [f64; 6],
    pub q_term: [f64; 6],
    pub r: [f64; 2],
    pub hover_thrust_per_rotor: f64,
}

impl Default for QuadrotorWeights {
    fn default() -> Self {
        Self {
            q: [4.0, 6.0, 2.0, 0.5, 0.5, 0.2],
            q_term: [40.0, 60.0, 20.0, 5.0, 5.0, 2.0],
            r: [0.05, 0.05],
            hover_thrust_per_rotor: 0.5 * 9.81,
        }
    }
}

/// Nonlinear Planar Quadrotor MPC system (`S = 6`, `U = 2`).
#[derive(Clone, Copy, Debug)]
pub struct PlanarQuadrotor {
    pub params: QuadrotorParams,
    pub weights: QuadrotorWeights,
    pub target: QuadrotorState,
}

impl Default for PlanarQuadrotor {
    fn default() -> Self {
        Self {
            params: QuadrotorParams::default(),
            weights: QuadrotorWeights::default(),
            target: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Continuous-time nonlinear planar quadrotor dynamics `x_dot = f(x, u)`.
#[inline(always)]
pub fn quadrotor_deriv(
    s: &QuadrotorState,
    u: &[f64; 2],
    p: &QuadrotorParams,
) -> QuadrotorState {
    let (_x, _z, theta, vx, vz, omega) = (s[0], s[1], s[2], s[3], s[4], s[5]);
    let (sin_t, cos_t) = sin_cos(theta);
    let total_thrust = u[0] + u[1];
    let torque = p.arm_len * (u[1] - u[0]);

    let ax = (-total_thrust * sin_t - p.drag_linear * vx) / p.mass;
    let az = (total_thrust * cos_t - p.drag_linear * vz) / p.mass - p.gravity;
    let alpha = (torque - p.drag_angular * omega) / p.inertia;

    [vx, vz, omega, ax, az, alpha]
}

/// Single loop-free RK4 integration step for planar quadrotor.
#[inline(always)]
pub fn quadrotor_rk4_step(
    s: &QuadrotorState,
    u: &[f64; 2],
    dt: f64,
    p: &QuadrotorParams,
) -> QuadrotorState {
    let k1 = quadrotor_deriv(s, u, p);
    let mut s2 = [0.0; 6];
    let mut i = 0;
    while i < 6 {
        s2[i] = s[i] + 0.5 * dt * k1[i];
        i += 1;
    }
    let k2 = quadrotor_deriv(&s2, u, p);
    let mut s3 = [0.0; 6];
    i = 0;
    while i < 6 {
        s3[i] = s[i] + 0.5 * dt * k2[i];
        i += 1;
    }
    let k3 = quadrotor_deriv(&s3, u, p);
    let mut s4 = [0.0; 6];
    i = 0;
    while i < 6 {
        s4[i] = s[i] + dt * k3[i];
        i += 1;
    }
    let k4 = quadrotor_deriv(&s4, u, p);

    let dt6 = dt / 6.0;
    [
        s[0] + dt6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        s[1] + dt6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        s[2] + dt6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        s[3] + dt6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
        s[4] + dt6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]),
        s[5] + dt6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5]),
    ]
}

/// Loop-free single-step primal + stage cost differentiated by `std::autodiff`.
#[cfg(feature = "autodiff")]
#[core::autodiff::autodiff_reverse(
    quadrotor_step_vjp_enzyme,
    Duplicated, // s: &QuadrotorState
    Duplicated, // u: &[f64; 2]
    Const,      // target: &QuadrotorState
    Const,      // dt: f64
    Const,      // p: &QuadrotorParams
    Const,      // w: &QuadrotorWeights
    Duplicated, // s_next: &mut QuadrotorState
    Active      // return: stage cost
)]
#[inline(never)]
pub fn quadrotor_step_primal(
    s: &QuadrotorState,
    u: &[f64; 2],
    target: &QuadrotorState,
    dt: f64,
    p: &QuadrotorParams,
    w: &QuadrotorWeights,
    s_next: &mut QuadrotorState,
) -> f64 {
    let next = quadrotor_rk4_step(s, u, dt, p);
    *s_next = next;
    let d0 = next[0] - target[0];
    let d1 = next[1] - target[1];
    let d2 = next[2] - target[2];
    let d3 = next[3] - target[3];
    let d4 = next[4] - target[4];
    let d5 = next[5] - target[5];
    let du0 = u[0] - w.hover_thrust_per_rotor;
    let du1 = u[1] - w.hover_thrust_per_rotor;
    w.q[0] * d0 * d0
        + w.q[1] * d1 * d1
        + w.q[2] * d2 * d2
        + w.q[3] * d3 * d3
        + w.q[4] * d4 * d4
        + w.q[5] * d5 * d5
        + w.r[0] * du0 * du0
        + w.r[1] * du1 * du1
}

impl DifferentiableSystem<6, 2> for PlanarQuadrotor {
    #[inline]
    fn step_and_cost(&self, x: &[f64; 6], u: &[f64; 2], dt: f64) -> ([f64; 6], f64) {
        let next = quadrotor_rk4_step(x, u, dt, &self.params);
        let w = &self.weights;
        let mut cost = 0.0;
        let mut i = 0;
        while i < 6 {
            let d = next[i] - self.target[i];
            cost += w.q[i] * d * d;
            i += 1;
        }
        let du0 = u[0] - w.hover_thrust_per_rotor;
        let du1 = u[1] - w.hover_thrust_per_rotor;
        cost += w.r[0] * du0 * du0 + w.r[1] * du1 * du1;
        (next, cost)
    }

    #[inline]
    fn terminal_cost_and_grad(&self, x_final: &[f64; 6]) -> (f64, [f64; 6]) {
        let w = &self.weights.q_term;
        let mut cost = 0.0;
        let mut grad = [0.0; 6];
        let mut i = 0;
        while i < 6 {
            let d = x_final[i] - self.target[i];
            cost += w[i] * d * d;
            grad[i] = 2.0 * w[i] * d;
            i += 1;
        }
        (cost, grad)
    }

    #[inline]
    fn step_vjp(
        &self,
        x: &[f64; 6],
        u: &[f64; 2],
        dt: f64,
        adj_x_next: &[f64; 6],
    ) -> ([f64; 6], [f64; 2]) {
        #[cfg(feature = "autodiff")]
        {
            let mut adj_x = [0.0f64; 6];
            let mut adj_u = [0.0f64; 2];
            let mut dummy_next = [0.0f64; 6];
            let mut adj_next = *adj_x_next;
            let _ = quadrotor_step_vjp_enzyme(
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
            const EPS: f64 = 1e-7;
            let mut adj_x = [0.0f64; 6];
            let mut xp = *x;
            for i in 0..6 {
                let orig = xp[i];
                xp[i] = orig + EPS;
                let (np, cp) = self.step_and_cost(&xp, u, dt);
                xp[i] = orig - EPS;
                let (nm, cm) = self.step_and_cost(&xp, u, dt);
                xp[i] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                for j in 0..6 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                }
                adj_x[i] = acc;
            }
            let mut adj_u = [0.0f64; 2];
            let mut up = *u;
            for i in 0..2 {
                let orig = up[i];
                up[i] = orig + EPS;
                let (np, cp) = self.step_and_cost(x, &up, dt);
                up[i] = orig - EPS;
                let (nm, cm) = self.step_and_cost(x, &um_copy(&up, i, orig - EPS), dt);
                up[i] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                for j in 0..6 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                }
                adj_u[i] = acc;
            }
            (adj_x, adj_u)
        }
    }
}

impl QuadraticCostHessian<6, 2> for PlanarQuadrotor {
    #[inline]
    fn stage_q_hess_diag(&self) -> [f64; 6] {
        let q = self.weights.q;
        [
            2.0 * q[0],
            2.0 * q[1],
            2.0 * q[2],
            2.0 * q[3],
            2.0 * q[4],
            2.0 * q[5],
        ]
    }

    #[inline]
    fn stage_r_hess_diag(&self) -> [f64; 2] {
        let r = self.weights.r;
        [2.0 * r[0], 2.0 * r[1]]
    }

    #[inline]
    fn terminal_q_hess_diag(&self) -> [f64; 6] {
        let qt = self.weights.q_term;
        [
            2.0 * qt[0],
            2.0 * qt[1],
            2.0 * qt[2],
            2.0 * qt[3],
            2.0 * qt[4],
            2.0 * qt[5],
        ]
    }
}

#[cfg(not(feature = "autodiff"))]
#[inline(always)]
fn um_copy(u: &[f64; 2], idx: usize, val: f64) -> [f64; 2] {
    let mut out = *u;
    out[idx] = val;
    out
}
