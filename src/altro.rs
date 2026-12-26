//! Zero-allocation `#![no_std]` **ALTRO** (Augmented Lagrangian Trajectory Optimizer)
//! built on top of compiler-differentiated single-step dynamics VJPs (`std::autodiff`)
//! and fixed-stack Gauss-Newton iLQR.
//!
//! Solves nonlinear optimal control problems with **general nonlinear inequality state
//! and obstacle-avoidance constraints** `g(x_k, u_k) <= 0` in addition to box control
//! limits `u_min <= u_k <= u_max`, using strictly compile-time bounded stack memory
//! (zero heap allocations, zero external linear-algebra dependencies, zero libc `_malloc`).

use crate::ilqr::{QuadraticCostHessian, linearize_step};

/// General nonlinear inequality constraint `g(x, u) <= 0` (`M` scalar constraints)
/// for zero-allocation `#![no_std]` Augmented Lagrangian iLQR ([`solve_altro`]).
///
/// Feasible region is `g_i(x, u) <= 0`; violation is `max(0, g_i(x, u))`.
pub trait InequalityConstraint<const S: usize, const U: usize, const M: usize> {
    /// Evaluate the `M` inequality constraints `g(x, u)` at `(x, u)`.
    fn eval(&self, x: &[f64; S], u: &[f64; U]) -> [f64; M];

    /// Evaluate exact Jacobians `(dg/dx [M][S], dg/du [M][U])` at `(x, u)`.
    fn jacobian(&self, x: &[f64; S], u: &[f64; U]) -> ([[f64; S]; M], [[f64; U]; M]);
}

/// Smooth circular / vertical-cylindrical obstacle avoidance constraint (`M = 1`)
/// acting on state coordinates `(x[PX], x[PY])`:
///
/// `g(x) = r^2 - ((x[PX] - cx)^2 + (x[PY] - cy)^2) <= 0`.
///
/// Feasible whenever the robot stays outside radius `radius` from `(cx, cy)`.
/// Polynomial formulation avoids `sqrt` singularities at the center.
#[derive(Clone, Copy, Debug)]
pub struct CylinderObstacle<const S: usize, const U: usize, const PX: usize, const PY: usize> {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
}

impl<const S: usize, const U: usize, const PX: usize, const PY: usize>
    CylinderObstacle<S, U, PX, PY>
{
    pub const fn new(cx: f64, cy: f64, radius: f64) -> Self {
        Self { cx, cy, radius }
    }
}

impl<const S: usize, const U: usize, const PX: usize, const PY: usize>
    InequalityConstraint<S, U, 1> for CylinderObstacle<S, U, PX, PY>
{
    #[inline]
    fn eval(&self, x: &[f64; S], _u: &[f64; U]) -> [f64; 1] {
        let dx = x[PX] - self.cx;
        let dy = x[PY] - self.cy;
        [self.radius * self.radius - (dx * dx + dy * dy)]
    }

    #[inline]
    fn jacobian(&self, x: &[f64; S], _u: &[f64; U]) -> ([[f64; S]; 1], [[f64; U]; 1]) {
        let mut gx = [[0.0f64; S]; 1];
        let gu = [[0.0f64; U]; 1];
        gx[0][PX] = -2.0 * (x[PX] - self.cx);
        gx[0][PY] = -2.0 * (x[PY] - self.cy);
        (gx, gu)
    }
}

/// Configuration for the zero-allocation `#![no_std]` ALTRO solver.
#[derive(Clone, Copy, Debug)]
pub struct AltroConfig<const U: usize> {
    pub dt: f64,
    pub max_outer_iters: usize,
    pub max_inner_iters: usize,
    pub cost_tol: f64,
    pub constraint_tol: f64,
    pub init_penalty: f64,
    pub penalty_scaling: f64,
    pub max_penalty: f64,
    pub init_reg: f64,
    pub min_reg: f64,
    pub max_reg: f64,
    pub reg_factor: f64,
    pub u_min: [f64; U],
    pub u_max: [f64; U],
}

impl<const U: usize> AltroConfig<U> {
    pub const fn new(dt: f64, u_min: [f64; U], u_max: [f64; U]) -> Self {
        Self {
            dt,
            max_outer_iters: 8,
            max_inner_iters: 12,
            cost_tol: 1e-5,
            constraint_tol: 1e-3,
            init_penalty: 10.0,
            penalty_scaling: 5.0,
            max_penalty: 1e6,
            init_reg: 1e-3,
            min_reg: 1e-7,
            max_reg: 1e6,
            reg_factor: 5.0,
            u_min,
            u_max,
        }
    }
}

/// Result returned by [`solve_altro`], including constraint satisfaction metrics and
/// closed-loop time-varying LQR feedback gains `K_k`.
#[derive(Clone, Copy, Debug)]
pub struct AltroResult<const S: usize, const U: usize, const N: usize> {
    pub outer_iters: usize,
    pub total_inner_iters: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub initial_max_violation: f64,
    pub final_max_violation: f64,
    pub feedback_gains: [[[f64; S]; U]; N],
}

#[inline(always)]
fn sqrt_no_std(v: f64) -> f64 {
    if v <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "std")]
    {
        v.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        let bits = v.to_bits();
        let guess_bits = (bits >> 1) + (0x3ff0_0000_0000_0000 >> 1);
        let mut y = f64::from_bits(guess_bits);
        y = 0.5 * (y + v / y);
        y = 0.5 * (y + v / y);
        y = 0.5 * (y + v / y);
        y = 0.5 * (y + v / y);
        y = 0.5 * (y + v / y);
        y = 0.5 * (y + v / y);
        y
    }
}

#[inline]
fn cholesky<const U: usize>(m: &[[f64; U]; U]) -> Option<[[f64; U]; U]> {
    let mut l = [[0.0f64; U]; U];
    let mut i = 0;
    while i < U {
        let mut j = 0;
        while j <= i {
            let mut sum = m[i][j];
            let mut k = 0;
            while k < j {
                sum -= l[i][k] * l[j][k];
                k += 1;
            }
            if i == j {
                if sum <= 1e-12 || !sum.is_finite() {
                    return None;
                }
                l[i][j] = sqrt_no_std(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
            j += 1;
        }
        i += 1;
    }
    Some(l)
}

#[inline]
fn cholesky_solve<const U: usize>(l: &[[f64; U]; U], rhs: &[f64; U]) -> [f64; U] {
    let mut y = [0.0f64; U];
    let mut i = 0;
    while i < U {
        let mut sum = rhs[i];
        let mut k = 0;
        while k < i {
            sum -= l[i][k] * y[k];
            k += 1;
        }
        y[i] = sum / l[i][i];
        i += 1;
    }
    let mut x = [0.0f64; U];
    let mut i = U;
    while i > 0 {
        i -= 1;
        let mut sum = y[i];
        let mut k = i + 1;
        while k < U {
            sum -= l[k][i] * x[k];
            k += 1;
        }
        x[i] = sum / l[i][i];
    }
    x
}

#[inline(always)]
fn clamp_u<const U: usize>(u: &mut [f64; U], u_min: &[f64; U], u_max: &[f64; U]) {
    let mut j = 0;
    while j < U {
        if u[j] < u_min[j] {
            u[j] = u_min[j];
        } else if u[j] > u_max[j] {
            u[j] = u_max[j];
        }
        j += 1;
    }
}

#[inline(always)]
fn al_term(g: f64, lam: f64, rho: f64) -> (f64, f64, f64) {
    // Active-set Augmented Lagrangian for inequality g <= 0:
    // If g > 0 or lam > 0 -> active: penalty = lam*g + 0.5*rho*g^2, deriv = lam + rho*g, hess = rho.
    // Otherwise inactive -> (0, 0, 0).
    if g > 0.0 || lam > 0.0 {
        let cost = lam * g + 0.5 * rho * g * g;
        let d = (lam + rho * g).max(0.0);
        (cost, d, rho)
    } else {
        (0.0, 0.0, 0.0)
    }
}

/// Solve a constrained nonlinear trajectory optimization problem using zero-allocation
/// `#![no_std]` **ALTRO** (Augmented Lagrangian iLQR).
///
/// Minimizes `J(X, U)` subject to `x_{k+1} = f(x_k, u_k)`, `u_min <= u_k <= u_max`,
/// and general nonlinear inequality constraints `g(x_k, u_k) <= 0` for all `k = 0..N`
/// (and terminal state `x_N`).
pub fn solve_altro<Sys, Con, const S: usize, const U: usize, const N: usize, const M: usize>(
    sys: &Sys,
    constraint: &Con,
    x0: &[f64; S],
    controls: &mut [[f64; U]; N],
    cfg: &AltroConfig<U>,
) -> AltroResult<S, U, N>
where
    Sys: QuadraticCostHessian<S, U>,
    Con: InequalityConstraint<S, U, M>,
{
    let mut k = 0;
    while k < N {
        clamp_u(&mut controls[k], &cfg.u_min, &cfg.u_max);
        k += 1;
    }

    let q_diag = sys.stage_q_hess_diag();
    let r_diag = sys.stage_r_hess_diag();
    let q_term_diag = sys.terminal_q_hess_diag();
    let zero_u = [0.0f64; U];

    // Fixed-stack dual variables (lambda) and penalty weights (rho) for k = 0..N and terminal step N
    let mut lambda = [[0.0f64; M]; N];
    let mut lambda_term = [0.0f64; M];
    let mut rho = cfg.init_penalty;

    // Roll out initial nominal trajectory
    let mut x_traj = [[0.0f64; S]; N];
    let mut x_final;
    let mut base_cost = 0.0;
    let mut max_viol = 0.0f64;
    {
        let mut x = *x0;
        let mut i = 0;
        while i < N {
            x_traj[i] = x;
            let gv = constraint.eval(&x, &controls[i]);
            let mut m = 0;
            while m < M {
                if gv[m] > max_viol {
                    max_viol = gv[m];
                }
                m += 1;
            }
            let (xn, c) = sys.step_and_cost(&x, &controls[i], cfg.dt);
            x = xn;
            base_cost += c;
            i += 1;
        }
        x_final = x;
        base_cost += sys.terminal_cost_and_grad(&x_final).0;
        let g_term = constraint.eval(&x_final, &zero_u);
        let mut m = 0;
        while m < M {
            if g_term[m] > max_viol {
                max_viol = g_term[m];
            }
            m += 1;
        }
    }
    let initial_cost = base_cost;
    let initial_max_violation = max_viol;

    let mut k_ff = [[0.0f64; U]; N];
    let mut k_fb = [[[0.0f64; S]; U]; N];
    let mut x_cand = [[0.0f64; S]; N];
    let mut u_cand = [[0.0f64; U]; N];
    let mut a_all = [[[0.0f64; S]; S]; N];
    let mut b_all = [[[0.0f64; U]; S]; N];
    let mut lx_all = [[0.0f64; S]; N];
    let mut lu_all = [[0.0f64; U]; N];

    let mut total_inner_iters = 0usize;
    let mut outer_done = 0usize;

    let mut outer = 0;
    while outer < cfg.max_outer_iters {
        outer_done = outer + 1;

        // Compute current Augmented Lagrangian cost at nominal trajectory
        let mut al_cost = base_cost;
        {
            let mut i = 0;
            while i < N {
                let gv = constraint.eval(&x_traj[i], &controls[i]);
                let mut m = 0;
                while m < M {
                    let (ac, _, _) = al_term(gv[m], lambda[i][m], rho);
                    al_cost += ac;
                    m += 1;
                }
                i += 1;
            }
            let gt = constraint.eval(&x_final, &zero_u);
            let mut m = 0;
            while m < M {
                let (ac, _, _) = al_term(gt[m], lambda_term[m], rho);
                al_cost += ac;
                m += 1;
            }
        }

        let mut reg = cfg.init_reg;
        let mut need_linearize = true;

        let mut inner = 0;
        while inner < cfg.max_inner_iters {
            if need_linearize {
                let mut i = 0;
                while i < N {
                    let (a, b, lx, lu) = linearize_step(sys, &x_traj[i], &controls[i], cfg.dt);
                    a_all[i] = a;
                    b_all[i] = b;
                    lx_all[i] = lx;
                    lu_all[i] = lu;
                    i += 1;
                }
                need_linearize = false;
            }

            // Terminal value function + active AL constraint terms
            let (_, mut vx) = sys.terminal_cost_and_grad(&x_final);
            let mut vxx = [[0.0f64; S]; S];
            {
                let mut d = 0;
                while d < S {
                    vxx[d][d] = q_term_diag[d];
                    d += 1;
                }
                let gt = constraint.eval(&x_final, &zero_u);
                let (gxt, _) = constraint.jacobian(&x_final, &zero_u);
                let mut m = 0;
                while m < M {
                    let (_, dw, hw) = al_term(gt[m], lambda_term[m], rho);
                    if dw != 0.0 || hw != 0.0 {
                        let mut i = 0;
                        while i < S {
                            vx[i] += dw * gxt[m][i];
                            let mut j = 0;
                            while j < S {
                                vxx[i][j] += hw * gxt[m][i] * gxt[m][j];
                                j += 1;
                            }
                            i += 1;
                        }
                    }
                    m += 1;
                }
            }

            // --- Backward Riccati pass with AL active-set gradients & Gauss-Newton Hessians ---
            let mut backward_ok = true;
            let mut t = N;
            while t > 0 {
                t -= 1;
                let a = &a_all[t];
                let b = &b_all[t];
                let mut qx = lx_all[t];
                let mut qu = lu_all[t];

                // Active-set AL stage constraint contribution
                let gv = constraint.eval(&x_traj[t], &controls[t]);
                let (gx_c, gu_c) = constraint.jacobian(&x_traj[t], &controls[t]);

                let mut lxx = [[0.0f64; S]; S];
                let mut d = 0;
                while d < S {
                    lxx[d][d] = q_diag[d];
                    d += 1;
                }
                let mut luu = [[0.0f64; U]; U];
                let mut d = 0;
                while d < U {
                    luu[d][d] = r_diag[d];
                    d += 1;
                }
                let mut lux = [[0.0f64; S]; U];

                let mut m_idx = 0;
                while m_idx < M {
                    let (_, dw, hw) = al_term(gv[m_idx], lambda[t][m_idx], rho);
                    if dw != 0.0 || hw != 0.0 {
                        let mut i = 0;
                        while i < S {
                            qx[i] += dw * gx_c[m_idx][i];
                            let mut j = 0;
                            while j < S {
                                lxx[i][j] += hw * gx_c[m_idx][i] * gx_c[m_idx][j];
                                j += 1;
                            }
                            i += 1;
                        }
                        let mut u_i = 0;
                        while u_i < U {
                            qu[u_i] += dw * gu_c[m_idx][u_i];
                            let mut u_j = 0;
                            while u_j < U {
                                luu[u_i][u_j] += hw * gu_c[m_idx][u_i] * gu_c[m_idx][u_j];
                                u_j += 1;
                            }
                            let mut s_j = 0;
                            while s_j < S {
                                lux[u_i][s_j] += hw * gu_c[m_idx][u_i] * gx_c[m_idx][s_j];
                                s_j += 1;
                            }
                            u_i += 1;
                        }
                    }
                    m_idx += 1;
                }

                // Q_x += A^T V_x
                let mut i = 0;
                while i < S {
                    let mut acc = 0.0;
                    let mut r = 0;
                    while r < S {
                        acc += a[r][i] * vx[r];
                        r += 1;
                    }
                    qx[i] += acc;
                    i += 1;
                }

                // Q_u += B^T V_x
                let mut u_i = 0;
                while u_i < U {
                    let mut acc = 0.0;
                    let mut r = 0;
                    while r < S {
                        acc += b[r][u_i] * vx[r];
                        r += 1;
                    }
                    qu[u_i] += acc;
                    u_i += 1;
                }

                // V_xx_reg * A and V_xx_reg * B
                let mut vxx_a = [[0.0f64; S]; S];
                let mut r = 0;
                while r < S {
                    let mut c = 0;
                    while c < S {
                        let mut acc = 0.0;
                        let mut p = 0;
                        while p < S {
                            let v_rp = vxx[r][p] + if r == p { reg } else { 0.0 };
                            acc += v_rp * a[p][c];
                            p += 1;
                        }
                        vxx_a[r][c] = acc;
                        c += 1;
                    }
                    r += 1;
                }

                let mut vxx_b = [[0.0f64; U]; S];
                let mut r = 0;
                while r < S {
                    let mut c = 0;
                    while c < U {
                        let mut acc = 0.0;
                        let mut p = 0;
                        while p < S {
                            let v_rp = vxx[r][p] + if r == p { reg } else { 0.0 };
                            acc += v_rp * b[p][c];
                            p += 1;
                        }
                        vxx_b[r][c] = acc;
                        c += 1;
                    }
                    r += 1;
                }

                // Q_xx = l_xx + A^T V_xx A
                let mut qxx = lxx;
                let mut i = 0;
                while i < S {
                    let mut j = 0;
                    while j < S {
                        let mut acc = 0.0;
                        let mut r = 0;
                        while r < S {
                            acc += a[r][i] * vxx_a[r][j];
                            r += 1;
                        }
                        qxx[i][j] += acc;
                        j += 1;
                    }
                    i += 1;
                }

                // Q_ux = l_ux + B^T V_xx A
                let mut qux = lux;
                let mut u_i = 0;
                while u_i < U {
                    let mut j = 0;
                    while j < S {
                        let mut acc = 0.0;
                        let mut r = 0;
                        while r < S {
                            acc += b[r][u_i] * vxx_a[r][j];
                            r += 1;
                        }
                        qux[u_i][j] += acc;
                        j += 1;
                    }
                    u_i += 1;
                }

                // Q_uu = l_uu + B^T V_xx B + reg * I
                let mut quu = luu;
                let mut u_i = 0;
                while u_i < U {
                    let mut u_j = 0;
                    while u_j < U {
                        let mut acc = if u_i == u_j { reg } else { 0.0 };
                        let mut r = 0;
                        while r < S {
                            acc += b[r][u_i] * vxx_b[r][u_j];
                            r += 1;
                        }
                        quu[u_i][u_j] += acc;
                        u_j += 1;
                    }
                    u_i += 1;
                }

                let Some(chol) = cholesky(&quu) else {
                    backward_ok = false;
                    break;
                };

                let mut neg_qu = [0.0f64; U];
                let mut u_i = 0;
                while u_i < U {
                    neg_qu[u_i] = -qu[u_i];
                    u_i += 1;
                }
                let kt = cholesky_solve(&chol, &neg_qu);
                k_ff[t] = kt;

                let mut kmat = [[0.0f64; S]; U];
                let mut col = 0;
                while col < S {
                    let mut rhs = [0.0f64; U];
                    let mut u_i = 0;
                    while u_i < U {
                        rhs[u_i] = -qux[u_i][col];
                        u_i += 1;
                    }
                    let sol = cholesky_solve(&chol, &rhs);
                    let mut u_i = 0;
                    while u_i < U {
                        kmat[u_i][col] = sol[u_i];
                        u_i += 1;
                    }
                    col += 1;
                }
                k_fb[t] = kmat;

                // Update V_x and V_xx
                let mut quu_k = [0.0f64; U];
                let mut u_i = 0;
                while u_i < U {
                    let mut acc = 0.0;
                    let mut u_j = 0;
                    while u_j < U {
                        acc += quu[u_i][u_j] * kt[u_j];
                        u_j += 1;
                    }
                    quu_k[u_i] = acc;
                    u_i += 1;
                }

                let mut new_vx = qx;
                let mut i = 0;
                while i < S {
                    let mut acc = 0.0;
                    let mut u_i = 0;
                    while u_i < U {
                        acc += kmat[u_i][i] * (quu_k[u_i] + qu[u_i]) + qux[u_i][i] * kt[u_i];
                        u_i += 1;
                    }
                    new_vx[i] += acc;
                    i += 1;
                }
                vx = new_vx;

                let mut quu_kmat = [[0.0f64; S]; U];
                let mut u_i = 0;
                while u_i < U {
                    let mut j = 0;
                    while j < S {
                        let mut acc = 0.0;
                        let mut u_j = 0;
                        while u_j < U {
                            acc += quu[u_i][u_j] * kmat[u_j][j];
                            u_j += 1;
                        }
                        quu_kmat[u_i][j] = acc;
                        j += 1;
                    }
                    u_i += 1;
                }

                let mut new_vxx = qxx;
                let mut i = 0;
                while i < S {
                    let mut j = 0;
                    while j < S {
                        let mut acc = 0.0;
                        let mut u_i = 0;
                        while u_i < U {
                            acc += kmat[u_i][i] * (quu_kmat[u_i][j] + qux[u_i][j])
                                + qux[u_i][i] * kmat[u_i][j];
                            u_i += 1;
                        }
                        new_vxx[i][j] += acc;
                        j += 1;
                    }
                    i += 1;
                }
                let mut i = 0;
                while i < S {
                    let mut j = i;
                    while j < S {
                        let sym = 0.5 * (new_vxx[i][j] + new_vxx[j][i]);
                        vxx[i][j] = sym;
                        vxx[j][i] = sym;
                        j += 1;
                    }
                    i += 1;
                }
            }

            if !backward_ok {
                reg = (reg * cfg.reg_factor).min(cfg.max_reg);
                if reg >= cfg.max_reg {
                    break;
                }
                inner += 1;
                continue;
            }

            // --- Forward line search on Augmented Lagrangian cost ---
            let mut accepted = false;
            let mut alpha = 1.0;
            let mut ls = 0;
            while ls < 10 {
                let mut x = *x0;
                let mut cand_base = 0.0;
                let mut cand_al = 0.0;
                let mut valid = true;
                let mut t = 0;
                while t < N {
                    x_cand[t] = x;
                    let mut u_new = controls[t];
                    let mut u_i = 0;
                    while u_i < U {
                        let mut du = alpha * k_ff[t][u_i];
                        let mut j = 0;
                        while j < S {
                            du += k_fb[t][u_i][j] * (x[j] - x_traj[t][j]);
                            j += 1;
                        }
                        u_new[u_i] += du;
                        u_i += 1;
                    }
                    clamp_u(&mut u_new, &cfg.u_min, &cfg.u_max);
                    u_cand[t] = u_new;

                    let gv = constraint.eval(&x, &u_new);
                    let mut m_idx = 0;
                    while m_idx < M {
                        let (ac, _, _) = al_term(gv[m_idx], lambda[t][m_idx], rho);
                        cand_al += ac;
                        m_idx += 1;
                    }

                    let (xn, c) = sys.step_and_cost(&x, &u_new, cfg.dt);
                    if !c.is_finite() {
                        valid = false;
                        break;
                    }
                    x = xn;
                    cand_base += c;
                    t += 1;
                }
                if valid {
                    cand_base += sys.terminal_cost_and_grad(&x).0;
                    let gt = constraint.eval(&x, &zero_u);
                    let mut m_idx = 0;
                    while m_idx < M {
                        let (ac, _, _) = al_term(gt[m_idx], lambda_term[m_idx], rho);
                        cand_al += ac;
                        m_idx += 1;
                    }
                    let total_cand_al = cand_base + cand_al;
                    if total_cand_al.is_finite() && total_cand_al < al_cost {
                        let improvement = al_cost - total_cand_al;
                        x_traj = x_cand;
                        x_final = x;
                        *controls = u_cand;
                        base_cost = cand_base;
                        al_cost = total_cand_al;
                        need_linearize = true;
                        reg = (reg / cfg.reg_factor).max(cfg.min_reg);
                        accepted = true;
                        total_inner_iters += 1;
                        if improvement < cfg.cost_tol {
                            inner = cfg.max_inner_iters; // break inner loop cleanly
                        }
                        break;
                    }
                }
                alpha *= 0.5;
                ls += 1;
            }

            if !accepted {
                reg = (reg * cfg.reg_factor).min(cfg.max_reg);
                if reg >= cfg.max_reg {
                    break;
                }
            }
            inner += 1;
        }

        // --- Outer Dual Ascent & Penalty Update ---
        max_viol = 0.0;
        let mut i = 0;
        while i < N {
            let gv = constraint.eval(&x_traj[i], &controls[i]);
            let mut m_idx = 0;
            while m_idx < M {
                if gv[m_idx] > max_viol {
                    max_viol = gv[m_idx];
                }
                let updated = lambda[i][m_idx] + rho * gv[m_idx];
                lambda[i][m_idx] = if updated > 0.0 { updated } else { 0.0 };
                m_idx += 1;
            }
            i += 1;
        }
        let gt = constraint.eval(&x_final, &zero_u);
        let mut m_idx = 0;
        while m_idx < M {
            if gt[m_idx] > max_viol {
                max_viol = gt[m_idx];
            }
            let updated = lambda_term[m_idx] + rho * gt[m_idx];
            lambda_term[m_idx] = if updated > 0.0 { updated } else { 0.0 };
            m_idx += 1;
        }

        if max_viol <= cfg.constraint_tol {
            break;
        }

        rho = (rho * cfg.penalty_scaling).min(cfg.max_penalty);
        outer += 1;
    }

    AltroResult {
        outer_iters: outer_done,
        total_inner_iters,
        initial_cost,
        final_cost: base_cost,
        initial_max_violation,
        final_max_violation: max_viol,
        feedback_gains: k_fb,
    }
}
