//! Full 12-state, 4-control 3D Rigid-Body Quadrotor (`S = 12, U = 4`, `#![no_std]`).
//!
//! Matches the state/control dimensionality of modern flight-controller MPC/ALTRO benchmarks
//! (e.g., Crazyflie / 3D agile quadrotor trajectory optimization):
//! - State (12):   `[px, py, pz, phi, theta, psi, vx, vy, vz, p, q, r]`
//!   (3D world position, ZYX roll/pitch/yaw Euler angles, 3D linear velocity, body angular rates)
//! - Control (4):  `[thrust, tau_x, tau_y, tau_z]`
//!   (collective thrust in Newtons + 3 body-frame torques in N*m)
//!
//! Zero heap allocations, zero `libm` dependency in `#![no_std]`, and loop-free
//! `#[core::autodiff::autodiff_reverse]` single-step VJP (zero hidden libc `_malloc`/`_free`).

use crate::ilqr::QuadraticCostHessian;
use crate::systems::sin_cos;
use crate::traits::DifferentiableSystem;

/// 12-element 3D quadrotor state: `[px, py, pz, phi, theta, psi, vx, vy, vz, p, q, r]`.
pub type Quadrotor3DState = [f64; 12];

/// Physical parameters of a 3D rigid-body quadrotor.
#[derive(Clone, Copy, Debug)]
pub struct Quadrotor3DParams {
    pub mass: f64,
    pub jxx: f64,
    pub jyy: f64,
    pub jzz: f64,
    pub gravity: f64,
    pub drag_linear: f64,
    pub drag_angular: f64,
}

impl Default for Quadrotor3DParams {
    fn default() -> Self {
        Self {
            mass: 1.0,
            jxx: 0.02,
            jyy: 0.02,
            jzz: 0.04,
            gravity: 9.81,
            drag_linear: 0.05,
            drag_angular: 0.01,
        }
    }
}

/// Quadratic tracking weights for 3D Quadrotor MPC / iLQR / ALTRO.
#[derive(Clone, Copy, Debug)]
pub struct Quadrotor3DWeights {
    pub q: [f64; 12],
    pub q_term: [f64; 12],
    pub r: [f64; 4],
    pub hover_thrust: f64,
}

impl Default for Quadrotor3DWeights {
    fn default() -> Self {
        Self {
            q: [5.0, 5.0, 6.0, 2.0, 2.0, 1.5, 0.5, 0.5, 0.5, 0.2, 0.2, 0.2],
            q_term: [50.0, 50.0, 60.0, 20.0, 20.0, 15.0, 5.0, 5.0, 5.0, 2.0, 2.0, 2.0],
            r: [0.04, 0.2, 0.2, 0.2],
            hover_thrust: 9.81,
        }
    }
}

/// Nonlinear 12-state, 4-control 3D Rigid-Body Quadrotor (`S = 12, U = 4`).
#[derive(Clone, Copy, Debug)]
pub struct Quadrotor3D {
    pub params: Quadrotor3DParams,
    pub weights: Quadrotor3DWeights,
    pub target: Quadrotor3DState,
}

impl Default for Quadrotor3D {
    fn default() -> Self {
        Self {
            params: Quadrotor3DParams::default(),
            weights: Quadrotor3DWeights::default(),
            target: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Continuous-time nonlinear 3D Newton-Euler quadrotor dynamics `x_dot = f(x, u)`.
#[inline(always)]
pub fn quadrotor3d_deriv(
    s: &Quadrotor3DState,
    u: &[f64; 4],
    prm: &Quadrotor3DParams,
) -> Quadrotor3DState {
    let phi = s[3];
    let theta = s[4];
    let psi = s[5];
    let vx = s[6];
    let vy = s[7];
    let vz = s[8];
    let p = s[9];
    let q = s[10];
    let r = s[11];

    let (s_phi, c_phi) = sin_cos(phi);
    let (s_th, c_th) = sin_cos(theta);
    let (s_psi, c_psi) = sin_cos(psi);

    // Body-to-world Z-axis column of ZYX rotation matrix R(psi, theta, phi) * [0, 0, 1]^T
    let r13 = c_psi * s_th * c_phi + s_psi * s_phi;
    let r23 = s_psi * s_th * c_phi - c_psi * s_phi;
    let r33 = c_th * c_phi;

    let thrust = u[0];
    let inv_m = 1.0 / prm.mass;
    let ax = (thrust * r13 - prm.drag_linear * vx) * inv_m;
    let ay = (thrust * r23 - prm.drag_linear * vy) * inv_m;
    let az = (thrust * r33 - prm.drag_linear * vz) * inv_m - prm.gravity;

    // ZYX Euler angle kinematics (clamp cos(theta) away from singularity smoothly)
    let c_th_safe = if c_th >= 0.0 {
        if c_th < 1e-3 { 1e-3 } else { c_th }
    } else if c_th > -1e-3 {
        -1e-3
    } else {
        c_th
    };
    let inv_c_th = 1.0 / c_th_safe;
    let t_th = s_th * inv_c_th;

    let d_phi = p + (q * s_phi + r * c_phi) * t_th;
    let d_theta = q * c_phi - r * s_phi;
    let d_psi = (q * s_phi + r * c_phi) * inv_c_th;

    // Rigid-body rotational dynamics: J * omega_dot = tau - omega x (J * omega) - drag * omega
    let dp = ((prm.jyy - prm.jzz) * q * r + u[1] - prm.drag_angular * p) / prm.jxx;
    let dq = ((prm.jzz - prm.jxx) * p * r + u[2] - prm.drag_angular * q) / prm.jyy;
    let dr = ((prm.jxx - prm.jyy) * p * q + u[3] - prm.drag_angular * r) / prm.jzz;

    [vx, vy, vz, d_phi, d_theta, d_psi, ax, ay, az, dp, dq, dr]
}

/// Loop-free RK4 integration step for the 12-state 3D quadrotor.
#[inline(always)]
pub fn quadrotor3d_rk4_step(
    s: &Quadrotor3DState,
    u: &[f64; 4],
    dt: f64,
    prm: &Quadrotor3DParams,
) -> Quadrotor3DState {
    let k1 = quadrotor3d_deriv(s, u, prm);
    let h = 0.5 * dt;
    let s2 = [
        s[0] + h * k1[0],
        s[1] + h * k1[1],
        s[2] + h * k1[2],
        s[3] + h * k1[3],
        s[4] + h * k1[4],
        s[5] + h * k1[5],
        s[6] + h * k1[6],
        s[7] + h * k1[7],
        s[8] + h * k1[8],
        s[9] + h * k1[9],
        s[10] + h * k1[10],
        s[11] + h * k1[11],
    ];
    let k2 = quadrotor3d_deriv(&s2, u, prm);
    let s3 = [
        s[0] + h * k2[0],
        s[1] + h * k2[1],
        s[2] + h * k2[2],
        s[3] + h * k2[3],
        s[4] + h * k2[4],
        s[5] + h * k2[5],
        s[6] + h * k2[6],
        s[7] + h * k2[7],
        s[8] + h * k2[8],
        s[9] + h * k2[9],
        s[10] + h * k2[10],
        s[11] + h * k2[11],
    ];
    let k3 = quadrotor3d_deriv(&s3, u, prm);
    let s4 = [
        s[0] + dt * k3[0],
        s[1] + dt * k3[1],
        s[2] + dt * k3[2],
        s[3] + dt * k3[3],
        s[4] + dt * k3[4],
        s[5] + dt * k3[5],
        s[6] + dt * k3[6],
        s[7] + dt * k3[7],
        s[8] + dt * k3[8],
        s[9] + dt * k3[9],
        s[10] + dt * k3[10],
        s[11] + dt * k3[11],
    ];
    let k4 = quadrotor3d_deriv(&s4, u, prm);

    let dt6 = dt / 6.0;
    [
        s[0] + dt6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        s[1] + dt6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        s[2] + dt6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        s[3] + dt6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
        s[4] + dt6 * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]),
        s[5] + dt6 * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5]),
        s[6] + dt6 * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6]),
        s[7] + dt6 * (k1[7] + 2.0 * k2[7] + 2.0 * k3[7] + k4[7]),
        s[8] + dt6 * (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8]),
        s[9] + dt6 * (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9]),
        s[10] + dt6 * (k1[10] + 2.0 * k2[10] + 2.0 * k3[10] + k4[10]),
        s[11] + dt6 * (k1[11] + 2.0 * k2[11] + 2.0 * k3[11] + k4[11]),
    ]
}

#[inline(always)]
fn stage_cost_3d(next: &Quadrotor3DState, u: &[f64; 4], target: &Quadrotor3DState, w: &Quadrotor3DWeights) -> f64 {
    let d0 = next[0] - target[0];
    let d1 = next[1] - target[1];
    let d2 = next[2] - target[2];
    let d3 = next[3] - target[3];
    let d4 = next[4] - target[4];
    let d5 = next[5] - target[5];
    let d6 = next[6] - target[6];
    let d7 = next[7] - target[7];
    let d8 = next[8] - target[8];
    let d9 = next[9] - target[9];
    let d10 = next[10] - target[10];
    let d11 = next[11] - target[11];
    let du0 = u[0] - w.hover_thrust;
    w.q[0] * d0 * d0
        + w.q[1] * d1 * d1
        + w.q[2] * d2 * d2
        + w.q[3] * d3 * d3
        + w.q[4] * d4 * d4
        + w.q[5] * d5 * d5
        + w.q[6] * d6 * d6
        + w.q[7] * d7 * d7
        + w.q[8] * d8 * d8
        + w.q[9] * d9 * d9
        + w.q[10] * d10 * d10
        + w.q[11] * d11 * d11
        + w.r[0] * du0 * du0
        + w.r[1] * u[1] * u[1]
        + w.r[2] * u[2] * u[2]
        + w.r[3] * u[3] * u[3]
}

/// Loop-free single-step primal + stage cost differentiated by `std::autodiff`.
#[cfg(feature = "autodiff")]
#[core::autodiff::autodiff_reverse(
    quadrotor3d_step_vjp_enzyme,
    Duplicated, // s: &Quadrotor3DState
    Duplicated, // u: &[f64; 4]
    Const,      // target: &Quadrotor3DState
    Const,      // dt: f64
    Const,      // prm: &Quadrotor3DParams
    Const,      // w: &Quadrotor3DWeights
    Duplicated, // s_next: &mut Quadrotor3DState
    Active      // return: stage cost
)]
#[inline(never)]
pub fn quadrotor3d_step_primal(
    s: &Quadrotor3DState,
    u: &[f64; 4],
    target: &Quadrotor3DState,
    dt: f64,
    prm: &Quadrotor3DParams,
    w: &Quadrotor3DWeights,
    s_next: &mut Quadrotor3DState,
) -> f64 {
    let next = quadrotor3d_rk4_step(s, u, dt, prm);
    *s_next = next;
    stage_cost_3d(&next, u, target, w)
}

impl DifferentiableSystem<12, 4> for Quadrotor3D {
    #[inline]
    fn step_and_cost(&self, x: &[f64; 12], u: &[f64; 4], dt: f64) -> ([f64; 12], f64) {
        let next = quadrotor3d_rk4_step(x, u, dt, &self.params);
        let cost = stage_cost_3d(&next, u, &self.target, &self.weights);
        (next, cost)
    }

    #[inline]
    fn terminal_cost_and_grad(&self, x_final: &[f64; 12]) -> (f64, [f64; 12]) {
        let w = &self.weights.q_term;
        let mut cost = 0.0;
        let mut grad = [0.0; 12];
        let mut i = 0;
        while i < 12 {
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
        x: &[f64; 12],
        u: &[f64; 4],
        dt: f64,
        adj_x_next: &[f64; 12],
    ) -> ([f64; 12], [f64; 4]) {
        #[cfg(feature = "autodiff")]
        {
            let mut adj_x = [0.0f64; 12];
            let mut adj_u = [0.0f64; 4];
            let mut dummy_next = [0.0f64; 12];
            let mut adj_next = *adj_x_next;
            let _ = quadrotor3d_step_vjp_enzyme(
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
            let mut adj_x = [0.0f64; 12];
            let mut xp = *x;
            let mut i = 0;
            while i < 12 {
                let orig = xp[i];
                xp[i] = orig + EPS;
                let (np, cp) = self.step_and_cost(&xp, u, dt);
                xp[i] = orig - EPS;
                let (nm, cm) = self.step_and_cost(&xp, u, dt);
                xp[i] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                let mut j = 0;
                while j < 12 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                    j += 1;
                }
                adj_x[i] = acc;
                i += 1;
            }
            let mut adj_u = [0.0f64; 4];
            let mut up = *u;
            let mut k = 0;
            while k < 4 {
                let orig = up[k];
                up[k] = orig + EPS;
                let (np, cp) = self.step_and_cost(x, &up, dt);
                up[k] = orig - EPS;
                let (nm, cm) = self.step_and_cost(x, &up, dt);
                up[k] = orig;
                let mut acc = (cp - cm) / (2.0 * EPS);
                let mut j = 0;
                while j < 12 {
                    acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                    j += 1;
                }
                adj_u[k] = acc;
                k += 1;
            }
            (adj_x, adj_u)
        }
    }
}

impl QuadraticCostHessian<12, 4> for Quadrotor3D {
    #[inline]
    fn stage_q_hess_diag(&self) -> [f64; 12] {
        let q = self.weights.q;
        [
            2.0 * q[0],
            2.0 * q[1],
            2.0 * q[2],
            2.0 * q[3],
            2.0 * q[4],
            2.0 * q[5],
            2.0 * q[6],
            2.0 * q[7],
            2.0 * q[8],
            2.0 * q[9],
            2.0 * q[10],
            2.0 * q[11],
        ]
    }

    #[inline]
    fn stage_r_hess_diag(&self) -> [f64; 4] {
        let r = self.weights.r;
        [2.0 * r[0], 2.0 * r[1], 2.0 * r[2], 2.0 * r[3]]
    }

    #[inline]
    fn terminal_q_hess_diag(&self) -> [f64; 12] {
        let qt = self.weights.q_term;
        [
            2.0 * qt[0],
            2.0 * qt[1],
            2.0 * qt[2],
            2.0 * qt[3],
            2.0 * qt[4],
            2.0 * qt[5],
            2.0 * qt[6],
            2.0 * qt[7],
            2.0 * qt[8],
            2.0 * qt[9],
            2.0 * qt[10],
            2.0 * qt[11],
        ]
    }
}
