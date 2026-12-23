//! Zero-allocation, `#![no_std]` Iterative Linear Quadratic Regulator (**iLQR**) solver
//! using compiler-differentiated single-step dynamics Jacobians `(A_k, B_k)`, pure-Rust
//! fixed-stack Cholesky factorization, Levenberg-Marquardt regularization, and backtracking
//! closed-loop line search.
//!
//! Zero external linear-algebra crates, zero heap allocations, and zero libc `_malloc`/`_free`.

use crate::traits::DifferentiableSystem;

/// Supplies stage and terminal quadratic cost Hessians `(l_xx, l_uu, phi_xx)` for Gauss-Newton iLQR.
///
/// Exact dynamics Jacobians `(A_k, B_k)` and cost gradients `(l_x, l_u)` are derived
/// automatically from [`DifferentiableSystem::step_vjp`] with zero extra `#[autodiff]` code!
pub trait QuadraticCostHessian<const S: usize, const U: usize>: DifferentiableSystem<S, U> {
    /// Diagonal of the stage state Hessian `d^2 l / d x^2` (or Gauss-Newton weight `2 * Q`).
    fn stage_q_hess_diag(&self) -> [f64; S];
    /// Diagonal of the stage control Hessian `d^2 l / d u^2` (or Gauss-Newton weight `2 * R`).
    fn stage_r_hess_diag(&self) -> [f64; U];
    /// Diagonal of the terminal state Hessian `d^2 phi / d x_N^2` (`2 * Q_term`).
    fn terminal_q_hess_diag(&self) -> [f64; S];
}

/// Configuration for the zero-allocation `#![no_std]` iLQR trajectory optimizer.
#[derive(Clone, Copy, Debug)]
pub struct IlqrConfig<const U: usize> {
    pub dt: f64,
    pub max_iters: usize,
    pub cost_tol: f64,
    pub init_reg: f64,
    pub min_reg: f64,
    pub max_reg: f64,
    pub reg_factor: f64,
    pub u_min: [f64; U],
    pub u_max: [f64; U],
}

impl<const U: usize> IlqrConfig<U> {
    pub const fn new(dt: f64, u_min: [f64; U], u_max: [f64; U]) -> Self {
        Self {
            dt,
            max_iters: 15,
            cost_tol: 1e-6,
            init_reg: 1e-4,
            min_reg: 1e-7,
            max_reg: 1e6,
            reg_factor: 5.0,
            u_min,
            u_max,
        }
    }
}

/// Result returned by [`solve_ilqr`], including the optimal cost reduction and the
/// time-varying LQR feedback gain matrices `k_fb[0..N]` (`K_k` of shape `U x S`).
#[derive(Clone, Copy, Debug)]
pub struct IlqrResult<const S: usize, const U: usize, const N: usize> {
    pub iterations: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub final_reg: f64,
    /// Feedback gain matrices `K_k` (`[U][S]`) at every horizon step `k = 0..N` for
    /// closed-loop tracking `u(t) = u*_k + K_k (x - x*_k)`.
    pub feedback_gains: [[[f64; S]; U]; N],
}

/// Exact single-step dynamics Jacobians `(A_k, B_k)` and stage-cost gradients `(l_x, l_u)`
/// extracted purely via `S + 1` zero-allocation calls to [`DifferentiableSystem::step_vjp`].
#[inline]
pub fn linearize_step<Sys, const S: usize, const U: usize>(
    sys: &Sys,
    x: &[f64; S],
    u: &[f64; U],
    dt: f64,
) -> ([[f64; S]; S], [[f64; U]; S], [f64; S], [f64; U])
where
    Sys: DifferentiableSystem<S, U>,
{
    // 1. Seed adj_x_next = 0 -> exact stage cost gradients (lx, lu).
    let zero_seed = [0.0f64; S];
    let (lx, lu) = sys.step_vjp(x, u, dt, &zero_seed);

    // 2. Seed unit basis vectors e_r -> row r of A = df/dx and row r of B = df/du.
    let mut a = [[0.0f64; S]; S];
    let mut b = [[0.0f64; U]; S];
    let mut r = 0;
    while r < S {
        let mut seed = [0.0f64; S];
        seed[r] = 1.0;
        let (gx, gu) = sys.step_vjp(x, u, dt, &seed);
        let mut c = 0;
        while c < S {
            a[r][c] = gx[c] - lx[c];
            c += 1;
        }
        let mut m = 0;
        while m < U {
            b[r][m] = gu[m] - lu[m];
            m += 1;
        }
        r += 1;
    }

    (a, b, lx, lu)
}

/// Pure `#![no_std]` Newton-Raphson `sqrt` for positive `f64` (zero `libm` dependency).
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
        // IEEE-754 half-exponent initial seed + 6 Newton steps -> full 53-bit precision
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

/// Lower-triangular Cholesky factorization `M = L L^T` in fixed stack memory.
/// Returns `None` if `M` is not strictly positive definite.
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

/// Solve `L L^T x = rhs` given lower-triangular Cholesky factor `L`.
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

/// Solve a finite-horizon nonlinear optimal control problem using zero-allocation `#![no_std]`
/// **iLQR** (Gauss-Newton DDP) powered by `std::autodiff` single-step VJPs.
///
/// Updates `controls` in-place to the optimized open-loop trajectory and returns the
/// time-varying feedback gain matrices `K_k` in [`IlqrResult::feedback_gains`].
pub fn solve_ilqr<Sys, const S: usize, const U: usize, const N: usize>(
    sys: &Sys,
    x0: &[f64; S],
    controls: &mut [[f64; U]; N],
    cfg: &IlqrConfig<U>,
) -> IlqrResult<S, U, N>
where
    Sys: QuadraticCostHessian<S, U>,
{
    let mut k = 0;
    while k < N {
        clamp_u(&mut controls[k], &cfg.u_min, &cfg.u_max);
        k += 1;
    }

    let q_diag = sys.stage_q_hess_diag();
    let r_diag = sys.stage_r_hess_diag();
    let q_term_diag = sys.terminal_q_hess_diag();

    // Fixed-stack trajectory, candidate, and gain arrays (ZERO heap allocations!).
    let mut x_traj = [[0.0f64; S]; N];
    let mut x_final;
    let mut cost = 0.0;
    {
        let mut x = *x0;
        let mut i = 0;
        while i < N {
            x_traj[i] = x;
            let (xn, c) = sys.step_and_cost(&x, &controls[i], cfg.dt);
            x = xn;
            cost += c;
            i += 1;
        }
        x_final = x;
        cost += sys.terminal_cost_and_grad(&x_final).0;
    }
    let initial_cost = cost;

    let mut k_ff = [[0.0f64; U]; N];
    let mut k_fb = [[[0.0f64; S]; U]; N];
    let mut x_cand = [[0.0f64; S]; N];
    let mut u_cand = [[0.0f64; U]; N];

    // Linearization cache along nominal trajectory (recomputed only when nominal trajectory changes)
    let mut a_all = [[[0.0f64; S]; S]; N];
    let mut b_all = [[[0.0f64; U]; S]; N];
    let mut lx_all = [[0.0f64; S]; N];
    let mut lu_all = [[0.0f64; U]; N];

    let mut reg = cfg.init_reg;
    let mut need_linearize = true;
    let mut iters_done = 0usize;

    let mut iter = 0;
    while iter < cfg.max_iters {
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

        // --- Backward Riccati pass ---
        let (_, mut vx) = sys.terminal_cost_and_grad(&x_final);
        let mut vxx = [[0.0f64; S]; S];
        {
            let mut d = 0;
            while d < S {
                vxx[d][d] = q_term_diag[d];
                d += 1;
            }
        }

        let mut backward_ok = true;
        let mut t = N;
        while t > 0 {
            t -= 1;
            let a = &a_all[t];
            let b = &b_all[t];
            let lx = &lx_all[t];
            let lu = &lu_all[t];

            // Q_x = l_x + A^T V_x
            let mut qx = *lx;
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

            // Q_u = l_u + B^T V_x
            let mut qu = *lu;
            let mut m = 0;
            while m < U {
                let mut acc = 0.0;
                let mut r = 0;
                while r < S {
                    acc += b[r][m] * vx[r];
                    r += 1;
                }
                qu[m] += acc;
                m += 1;
            }

            // Regularized V_xx_reg = V_xx + reg * I (state regularization for stability)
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
            let mut qxx = [[0.0f64; S]; S];
            let mut i = 0;
            while i < S {
                let mut j = 0;
                while j < S {
                    let mut acc = if i == j { q_diag[i] } else { 0.0 };
                    let mut r = 0;
                    while r < S {
                        acc += a[r][i] * vxx_a[r][j];
                        r += 1;
                    }
                    qxx[i][j] = acc;
                    j += 1;
                }
                i += 1;
            }

            // Q_ux = B^T V_xx A  (shape U x S)
            let mut qux = [[0.0f64; S]; U];
            let mut m = 0;
            while m < U {
                let mut j = 0;
                while j < S {
                    let mut acc = 0.0;
                    let mut r = 0;
                    while r < S {
                        acc += b[r][m] * vxx_a[r][j];
                        r += 1;
                    }
                    qux[m][j] = acc;
                    j += 1;
                }
                m += 1;
            }

            // Q_uu = l_uu + B^T V_xx B + reg * I  (shape U x U)
            let mut quu = [[0.0f64; U]; U];
            let mut m = 0;
            while m < U {
                let mut n = 0;
                while n < U {
                    let mut acc = if m == n { r_diag[m] + reg } else { 0.0 };
                    let mut r = 0;
                    while r < S {
                        acc += b[r][m] * vxx_b[r][n];
                        r += 1;
                    }
                    quu[m][n] = acc;
                    n += 1;
                }
                m += 1;
            }

            let Some(chol) = cholesky(&quu) else {
                backward_ok = false;
                break;
            };

            // Feedforward gain k_t = -Q_uu^{-1} Q_u
            let mut neg_qu = [0.0f64; U];
            let mut m = 0;
            while m < U {
                neg_qu[m] = -qu[m];
                m += 1;
            }
            let kt = cholesky_solve(&chol, &neg_qu);
            k_ff[t] = kt;

            // Feedback gain K_t = -Q_uu^{-1} Q_ux (solve column-by-column)
            let mut kmat = [[0.0f64; S]; U];
            let mut col = 0;
            while col < S {
                let mut rhs = [0.0f64; U];
                let mut m = 0;
                while m < U {
                    rhs[m] = -qux[m][col];
                    m += 1;
                }
                let sol = cholesky_solve(&chol, &rhs);
                let mut m = 0;
                while m < U {
                    kmat[m][col] = sol[m];
                    m += 1;
                }
                col += 1;
            }
            k_fb[t] = kmat;

            // Value function update:
            // V_x  = Q_x + K^T Q_uu k + K^T Q_u + Q_ux^T k
            // V_xx = Q_xx + K^T Q_uu K + K^T Q_ux + Q_ux^T K
            let mut quu_k = [0.0f64; U];
            let mut m = 0;
            while m < U {
                let mut acc = 0.0;
                let mut n = 0;
                while n < U {
                    acc += quu[m][n] * kt[n];
                    n += 1;
                }
                quu_k[m] = acc;
                m += 1;
            }

            let mut new_vx = qx;
            let mut i = 0;
            while i < S {
                let mut acc = 0.0;
                let mut m = 0;
                while m < U {
                    acc += kmat[m][i] * (quu_k[m] + qu[m]) + qux[m][i] * kt[m];
                    m += 1;
                }
                new_vx[i] += acc;
                i += 1;
            }
            vx = new_vx;

            // Q_uu * K  (U x S)
            let mut quu_kmat = [[0.0f64; S]; U];
            let mut m = 0;
            while m < U {
                let mut j = 0;
                while j < S {
                    let mut acc = 0.0;
                    let mut n = 0;
                    while n < U {
                        acc += quu[m][n] * kmat[n][j];
                        n += 1;
                    }
                    quu_kmat[m][j] = acc;
                    j += 1;
                }
                m += 1;
            }

            let mut new_vxx = qxx;
            let mut i = 0;
            while i < S {
                let mut j = 0;
                while j < S {
                    let mut acc = 0.0;
                    let mut m = 0;
                    while m < U {
                        acc += kmat[m][i] * (quu_kmat[m][j] + qux[m][j]) + qux[m][i] * kmat[m][j];
                        m += 1;
                    }
                    new_vxx[i][j] += acc;
                    j += 1;
                }
                i += 1;
            }
            // Symmetrize V_xx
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
            iter += 1;
            continue;
        }

        // --- Forward nonlinear rollout with backtracking line search ---
        let mut accepted = false;
        let mut alpha = 1.0;
        let mut ls = 0;
        while ls < 10 {
            let mut x = *x0;
            let mut cand_cost = 0.0;
            let mut valid = true;
            let mut t = 0;
            while t < N {
                x_cand[t] = x;
                let mut u_new = controls[t];
                let mut m = 0;
                while m < U {
                    let mut du = alpha * k_ff[t][m];
                    let mut j = 0;
                    while j < S {
                        du += k_fb[t][m][j] * (x[j] - x_traj[t][j]);
                        j += 1;
                    }
                    u_new[m] += du;
                    m += 1;
                }
                clamp_u(&mut u_new, &cfg.u_min, &cfg.u_max);
                u_cand[t] = u_new;
                let (xn, c) = sys.step_and_cost(&x, &u_new, cfg.dt);
                if !c.is_finite() {
                    valid = false;
                    break;
                }
                x = xn;
                cand_cost += c;
                t += 1;
            }
            if valid {
                cand_cost += sys.terminal_cost_and_grad(&x).0;
                if cand_cost.is_finite() && cand_cost < cost {
                    let improvement = cost - cand_cost;
                    x_traj = x_cand;
                    x_final = x;
                    *controls = u_cand;
                    cost = cand_cost;
                    need_linearize = true;
                    reg = (reg / cfg.reg_factor).max(cfg.min_reg);
                    accepted = true;
                    iters_done = iter + 1;
                    if improvement < cfg.cost_tol {
                        return IlqrResult {
                            iterations: iters_done,
                            initial_cost,
                            final_cost: cost,
                            final_reg: reg,
                            feedback_gains: k_fb,
                        };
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
        iter += 1;
    }

    IlqrResult {
        iterations: iters_done,
        initial_cost,
        final_cost: cost,
        final_reg: reg,
        feedback_gains: k_fb,
    }
}
