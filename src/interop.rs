//! Optional zero-allocation `#![no_std]` interoperability with [`nalgebra`].
//!
//! Enabled via `features = ["nalgebra"]` while keeping default `[dependencies]` empty.

use nalgebra::{SMatrix, SVector};

use crate::ilqr::linearize_step;
use crate::traits::DifferentiableSystem;

/// Convert a fixed-size Rust array state/control into a [`nalgebra::SVector`].
#[inline(always)]
pub fn array_to_svector<const D: usize>(a: &[f64; D]) -> SVector<f64, D> {
    SVector::<f64, D>::from_column_slice(a)
}

/// Convert a [`nalgebra::SVector`] into a fixed-size Rust array.
#[inline(always)]
pub fn svector_to_array<const D: usize>(v: &SVector<f64, D>) -> [f64; D] {
    let mut out = [0.0f64; D];
    let mut i = 0;
    while i < D {
        out[i] = v[i];
        i += 1;
    }
    out
}

/// Convert a row-major `[[f64; C]; R]` matrix (such as an iLQR feedback gain `K_k` or
/// linearized Jacobian `A_k`/`B_k`) into a [`nalgebra::SMatrix<f64, R, C>`].
#[inline]
pub fn rows_to_smatrix<const R: usize, const C: usize>(m: &[[f64; C]; R]) -> SMatrix<f64, R, C> {
    SMatrix::<f64, R, C>::from_fn(|r, c| m[r][c])
}

/// Linearize a [`DifferentiableSystem`] at `(x, u)` and return `(A_k, B_k, l_x, l_u)` directly
/// as `#![no_std]` fixed-size [`nalgebra`] matrices and vectors.
#[inline]
pub fn linearize_step_nalgebra<Sys, const S: usize, const U: usize>(
    sys: &Sys,
    x: &SVector<f64, S>,
    u: &SVector<f64, U>,
    dt: f64,
) -> (
    SMatrix<f64, S, S>,
    SMatrix<f64, S, U>,
    SVector<f64, S>,
    SVector<f64, U>,
)
where
    Sys: DifferentiableSystem<S, U>,
{
    let xa = svector_to_array(x);
    let ua = svector_to_array(u);
    let (a, b, lx, lu) = linearize_step(sys, &xa, &ua, dt);
    (
        rows_to_smatrix(&a),
        rows_to_smatrix(&b),
        array_to_svector(&lx),
        array_to_svector(&lu),
    )
}
