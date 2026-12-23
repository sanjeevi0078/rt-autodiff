//! Ergonomic `#![no_std]` macro for generating zero-`_malloc` `std::autodiff` single-step
//! VJPs and [`crate::traits::DifferentiableSystem`] implementations for arbitrary user systems.

/// Define a zero-allocation, `#![no_std]` [`crate::traits::DifferentiableSystem`] backed by
/// `#[core::autodiff::autodiff_reverse]` on a loop-free single-step kernel (with an automatic
/// zero-allocation central finite-difference fallback when `--features autodiff` is disabled).
///
/// # Example
/// ```rust
/// use rt_autodiff::{define_autodiff_step, StackRolloutEngine};
///
/// #[derive(Clone, Copy)]
/// pub struct Pendulum { pub g: f64, pub l: f64, pub b: f64 }
///
/// define_autodiff_step! {
///     system: Pendulum,
///     state_dim: 2,
///     ctrl_dim: 1,
///     primal_fn: pendulum_step_primal,
///     vjp_fn: pendulum_step_vjp,
///     dynamics: |sys: &Pendulum, x: &[f64; 2], u: &[f64; 1], dt: f64| -> [f64; 2] {
///         let theta = x[0];
///         let omega = x[1];
///         let acc = -(sys.g / sys.l) * theta.sin() - sys.b * omega + u[0];
///         [theta + dt * omega, omega + dt * acc]
///     },
///     stage_cost: |_sys: &Pendulum, x_next: &[f64; 2], u: &[f64; 1]| -> f64 {
///         10.0 * x_next[0] * x_next[0] + 0.5 * x_next[1] * x_next[1] + 0.01 * u[0] * u[0]
///     },
///     terminal: |_sys: &Pendulum, x_final: &[f64; 2]| -> (f64, [f64; 2]) {
///         (
///             50.0 * x_final[0] * x_final[0] + 2.0 * x_final[1] * x_final[1],
///             [100.0 * x_final[0], 4.0 * x_final[1]],
///         )
///     },
/// }
/// ```
#[macro_export]
macro_rules! define_autodiff_step {
    (
        system: $sys_ty:ty,
        state_dim: $S:expr,
        ctrl_dim: $U:expr,
        primal_fn: $primal:ident,
        vjp_fn: $vjp:ident,
        dynamics: |$d_sys:ident : &$d_sys_ty:ty, $d_x:ident : &[f64; $d_S:expr], $d_u:ident : &[f64; $d_U:expr], $d_dt:ident : f64| -> [f64; $d_ret_S:expr] $dyn_body:block,
        stage_cost: |$c_sys:ident : &$c_sys_ty:ty, $c_xn:ident : &[f64; $c_S:expr], $c_u:ident : &[f64; $c_U:expr]| -> f64 $cost_body:block,
        terminal: |$t_sys:ident : &$t_sys_ty:ty, $t_xf:ident : &[f64; $t_S:expr]| -> (f64, [f64; $t_ret_S:expr]) $term_body:block $(,)?
    ) => {
        #[cfg(feature = "autodiff")]
        #[core::autodiff::autodiff_reverse(
            $vjp,
            Duplicated, // x: &[f64; S]
            Duplicated, // u: &[f64; U]
            Const,      // dt: f64
            Const,      // sys: &Sys
            Duplicated, // x_next: &mut [f64; S]
            Active      // return: stage cost
        )]
        #[inline(never)]
        pub fn $primal(
            x: &[f64; $S],
            u: &[f64; $U],
            dt: f64,
            sys: &$sys_ty,
            x_next: &mut [f64; $S],
        ) -> f64 {
            let next: [f64; $S] = {
                let $d_sys: &$d_sys_ty = sys;
                let $d_x: &[f64; $d_S] = x;
                let $d_u: &[f64; $d_U] = u;
                let $d_dt: f64 = dt;
                $dyn_body
            };
            *x_next = next;
            let $c_sys: &$c_sys_ty = sys;
            let $c_xn: &[f64; $c_S] = &next;
            let $c_u: &[f64; $c_U] = u;
            $cost_body
        }

        impl $crate::traits::DifferentiableSystem<$S, $U> for $sys_ty {
            #[inline]
            fn step_and_cost(&self, x: &[f64; $S], u: &[f64; $U], dt: f64) -> ([f64; $S], f64) {
                let next: [f64; $S] = {
                    let $d_sys: &$d_sys_ty = self;
                    let $d_x: &[f64; $d_S] = x;
                    let $d_u: &[f64; $d_U] = u;
                    let $d_dt: f64 = dt;
                    $dyn_body
                };
                let cost: f64 = {
                    let $c_sys: &$c_sys_ty = self;
                    let $c_xn: &[f64; $c_S] = &next;
                    let $c_u: &[f64; $c_U] = u;
                    $cost_body
                };
                (next, cost)
            }

            #[inline]
            fn terminal_cost_and_grad(&self, x_final: &[f64; $S]) -> (f64, [f64; $S]) {
                let $t_sys: &$t_sys_ty = self;
                let $t_xf: &[f64; $t_S] = x_final;
                $term_body
            }

            #[inline]
            fn step_vjp(
                &self,
                x: &[f64; $S],
                u: &[f64; $U],
                dt: f64,
                adj_x_next: &[f64; $S],
            ) -> ([f64; $S], [f64; $U]) {
                #[cfg(feature = "autodiff")]
                {
                    let mut adj_x = [0.0f64; $S];
                    let mut adj_u = [0.0f64; $U];
                    let mut dummy_next = [0.0f64; $S];
                    let mut adj_next = *adj_x_next;
                    let _ = $vjp(
                        x,
                        &mut adj_x,
                        u,
                        &mut adj_u,
                        dt,
                        self,
                        &mut dummy_next,
                        &mut adj_next,
                        1.0,
                    );
                    (adj_x, adj_u)
                }

                #[cfg(not(feature = "autodiff"))]
                {
                    const EPS: f64 = 1e-7;
                    let mut adj_x = [0.0f64; $S];
                    let mut xp = *x;
                    let mut i = 0;
                    while i < $S {
                        let orig = xp[i];
                        xp[i] = orig + EPS;
                        let (np, cp) = self.step_and_cost(&xp, u, dt);
                        xp[i] = orig - EPS;
                        let (nm, cm) = self.step_and_cost(&xp, u, dt);
                        xp[i] = orig;
                        let mut acc = (cp - cm) / (2.0 * EPS);
                        let mut j = 0;
                        while j < $S {
                            acc += adj_x_next[j] * (np[j] - nm[j]) / (2.0 * EPS);
                            j += 1;
                        }
                        adj_x[i] = acc;
                        i += 1;
                    }
                    let mut adj_u = [0.0f64; $U];
                    let mut up = *u;
                    let mut k = 0;
                    while k < $U {
                        let orig = up[k];
                        up[k] = orig + EPS;
                        let (np, cp) = self.step_and_cost(x, &up, dt);
                        up[k] = orig - EPS;
                        let (nm, cm) = self.step_and_cost(x, &up, dt);
                        up[k] = orig;
                        let mut acc = (cp - cm) / (2.0 * EPS);
                        let mut j = 0;
                        while j < $S {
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
    };
}
