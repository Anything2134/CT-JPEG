//! Parseval-orthonormal 8x8 f32 Type-II FDCT and IDCT (Invariant II).
//!
//! Includes safe token-gated AVX2/NEON SIMD dispatch (`archmage` + `magetypes`)
//! continuously verified against the mandatory scalar reference oracle (`fdct_8x8_scalar`).

use archmage::prelude::*;

const C0: f32 = 0.353_553_38;
const C1: f32 = 0.490_392_63;
const C2: f32 = 0.461_939_75;
const C3: f32 = 0.415_734_8;
const C4: f32 = 0.353_553_38;
const C5: f32 = 0.277_785_12;
const C6: f32 = 0.191_341_71;
const C7: f32 = 0.097_545_16;

const DCT_MATRIX: [[f32; 8]; 8] = [
    [C0, C0, C0, C0, C0, C0, C0, C0],
    [C1, C3, C5, C7, -C7, -C5, -C3, -C1],
    [C2, C6, -C6, -C2, -C2, -C6, C6, C2],
    [C3, -C7, -C1, -C5, C5, C1, C7, -C3],
    [C4, -C4, -C4, C4, C4, -C4, -C4, C4],
    [C5, -C1, C7, C3, -C3, -C7, C1, -C5],
    [C6, -C2, C2, -C6, -C6, C2, -C2, C6],
    [C7, -C5, C3, -C1, C1, -C3, C5, -C7],
];

#[inline]
fn fdct_1d(x: [f32; 8]) -> [f32; 8] {
    let e0 = x[0] + x[7];
    let e1 = x[1] + x[6];
    let e2 = x[2] + x[5];
    let e3 = x[3] + x[4];

    let o0 = x[0] - x[7];
    let o1 = x[1] - x[6];
    let o2 = x[2] - x[5];
    let o3 = x[3] - x[4];

    let ee0 = e0 + e3;
    let ee1 = e1 + e2;
    let eo0 = e0 - e3;
    let eo1 = e1 - e2;

    [
        C0 * (ee0 + ee1),
        C1 * o0 + C3 * o1 + C5 * o2 + C7 * o3,
        C2 * eo0 + C6 * eo1,
        C3 * o0 - C7 * o1 - C1 * o2 - C5 * o3,
        C4 * (ee0 - ee1),
        C5 * o0 - C1 * o1 + C7 * o2 + C3 * o3,
        C6 * eo0 - C2 * eo1,
        C7 * o0 - C5 * o1 + C3 * o2 - C1 * o3,
    ]
}

/// Mandatory scalar reference oracle for forward 2D 8x8 orthonormal Type-II DCT.
#[must_use]
pub fn fdct_8x8_scalar(spatial: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        let base = r * 8;
        let row_out = fdct_1d([
            spatial[base],
            spatial[base + 1],
            spatial[base + 2],
            spatial[base + 3],
            spatial[base + 4],
            spatial[base + 5],
            spatial[base + 6],
            spatial[base + 7],
        ]);
        tmp[base..base + 8].copy_from_slice(&row_out);
    }

    let mut out = [0.0f32; 64];
    for c in 0..8 {
        let col_out = fdct_1d([
            tmp[c],
            tmp[8 + c],
            tmp[16 + c],
            tmp[24 + c],
            tmp[32 + c],
            tmp[40 + c],
            tmp[48 + c],
            tmp[56 + c],
        ]);
        for (r, &val) in col_out.iter().enumerate() {
            out[r * 8 + c] = val;
        }
    }
    out
}

#[inline]
fn transpose_8x8_inplace(m: &mut [f32; 64]) {
    for r in 0..8 {
        for c in (r + 1)..8 {
            m.swap(r * 8 + c, c * 8 + r);
        }
    }
}

#[attune(_*_t, define(f32x8))]
fn fdct_cols_simd(token: Token, b: &mut [f32; 64]) {
    let (rows, _) = b.as_chunks_mut::<8>();
    let r0 = f32x8::load_t(token, &rows[0]);
    let r1 = f32x8::load_t(token, &rows[1]);
    let r2 = f32x8::load_t(token, &rows[2]);
    let r3 = f32x8::load_t(token, &rows[3]);
    let r4 = f32x8::load_t(token, &rows[4]);
    let r5 = f32x8::load_t(token, &rows[5]);
    let r6 = f32x8::load_t(token, &rows[6]);
    let r7 = f32x8::load_t(token, &rows[7]);

    let e0 = r0 + r7;
    let e1 = r1 + r6;
    let e2 = r2 + r5;
    let e3 = r3 + r4;

    let o0 = r0 - r7;
    let o1 = r1 - r6;
    let o2 = r2 - r5;
    let o3 = r3 - r4;

    let ee0 = e0 + e3;
    let ee1 = e1 + e2;
    let eo0 = e0 - e3;
    let eo1 = e1 - e2;

    let c0 = f32x8::splat_t(token, C0);
    let c1 = f32x8::splat_t(token, C1);
    let c2 = f32x8::splat_t(token, C2);
    let c3 = f32x8::splat_t(token, C3);
    let c4 = f32x8::splat_t(token, C4);
    let c5 = f32x8::splat_t(token, C5);
    let c6 = f32x8::splat_t(token, C6);
    let c7 = f32x8::splat_t(token, C7);

    (c0 * (ee0 + ee1)).store(&mut rows[0]);
    (c1 * o0 + c3 * o1 + c5 * o2 + c7 * o3).store(&mut rows[1]);
    (c2 * eo0 + c6 * eo1).store(&mut rows[2]);
    (c3 * o0 - c7 * o1 - c1 * o2 - c5 * o3).store(&mut rows[3]);
    (c4 * (ee0 - ee1)).store(&mut rows[4]);
    (c5 * o0 - c1 * o1 + c7 * o2 + c3 * o3).store(&mut rows[5]);
    (c6 * eo0 - c2 * eo1).store(&mut rows[6]);
    (c7 * o0 - c5 * o1 + c3 * o2 - c1 * o3).store(&mut rows[7]);
}

/// Computes forward 2D 8x8 orthonormal Type-II DCT using AVX2/NEON SIMD with scalar fallback.
#[must_use]
pub fn fdct_8x8(spatial: &[f32; 64]) -> [f32; 64] {
    let mut work = *spatial;
    transpose_8x8_inplace(&mut work);
    attuned!(fdct_cols_simd(&mut work));
    transpose_8x8_inplace(&mut work);
    attuned!(fdct_cols_simd(&mut work));
    work
}

/// Computes inverse 2D 8x8 orthonormal Type-II DCT (exact transpose of `fdct_8x8_scalar`).
#[must_use]
pub fn idct_8x8(coeffs: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        let base = r * 8;
        for (x, out_val) in tmp[base..base + 8].iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (u, row_t) in DCT_MATRIX.iter().enumerate() {
                sum += coeffs[base + u] * row_t[x];
            }
            *out_val = sum;
        }
    }

    let mut out = [0.0f32; 64];
    for c in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            for (v, row_t) in DCT_MATRIX.iter().enumerate() {
                sum += tmp[v * 8 + c] * row_t[y];
            }
            out[y * 8 + c] = sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    #[test]
    fn orthonormal_basis_satisfies_parseval_and_roundtrip() {
        let mut a = [0.0f32; 64];
        let mut b = [0.0f32; 64];
        for (i, (va, vb)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            *va = ((i * 19 + 7) % 256) as f32 - 128.0;
            *vb = ((i * 37 + 13) % 256) as f32 - 128.0;
        }

        let ca = fdct_8x8(&a);
        let cb = fdct_8x8(&b);

        let sse_spatial: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
        let sse_dct: f32 = ca.iter().zip(cb.iter()).map(|(x, y)| (x - y).powi(2)).sum();
        assert!(
            (sse_spatial - sse_dct).abs() < 1e-1,
            "Parseval mismatch: spatial={sse_spatial} vs dct={sse_dct}"
        );

        let recon = idct_8x8(&ca);
        for (orig, rec) in a.iter().zip(recon.iter()) {
            assert!(
                (orig - rec).abs() < 1e-3,
                "IDCT roundtrip mismatch: orig={orig} rec={rec}"
            );
        }
    }

    #[test]
    fn check_simd_fdct_matches_scalar_oracle_across_all_tiers() {
        let mut block = [0.0f32; 64];
        for (i, slot) in block.iter_mut().enumerate() {
            *slot = ((i * 29 + 11) % 256) as f32 - 128.0;
        }
        let scalar_ref = fdct_8x8_scalar(&block);
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let simd_out = fdct_8x8(&block);
            for (k, (&s, &v)) in scalar_ref.iter().zip(simd_out.iter()).enumerate() {
                assert!(
                    (s - v).abs() < 1e-3,
                    "SIMD FDCT mismatch at k={k} ({perm}): scalar={s} simd={v}"
                );
            }
        });
        eprintln!("FDCT SIMD permutation report: {report}");
    }
}
