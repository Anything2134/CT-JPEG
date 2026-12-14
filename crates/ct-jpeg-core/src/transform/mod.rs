//! Parseval-orthonormal 8x8 f32 Type-II FDCT and IDCT (Invariant II).
//!
//! Basis norms satisfy sum_{x,y} |phi_{u,v}(x,y)|^2 = 1.0, which matches the
//! ITU-T T.81 Section A.3.3 scaling directly (DC of constant 127 block = 1016.0).

// Orthonormal 1D DCT-II factors:
// alpha(0) = 1 / sqrt(8), c_k = 0.5 * cos(k * pi / 16)
const C0: f32 = 0.353_553_38;
const C1: f32 = 0.490_392_63;
const C2: f32 = 0.461_939_75;
const C3: f32 = 0.415_734_8;
const C4: f32 = 0.353_553_38;
const C5: f32 = 0.277_785_12;
const C6: f32 = 0.191_341_71;
const C7: f32 = 0.097_545_16;

/// 1D length-8 orthonormal DCT-II matrix `T[k][n]`.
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

/// Computes 1D orthonormal DCT-II leveraging even/odd symmetry (16 muls).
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

/// Computes forward 2D 8x8 orthonormal Type-II DCT in row-major `(v, u)` layout.
///
/// Input `spatial` holds level-shifted samples (nominally `[-128.0, 127.0]`).
#[must_use]
pub fn fdct_8x8(spatial: &[f32; 64]) -> [f32; 64] {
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

/// Computes inverse 2D 8x8 orthonormal Type-II DCT (exact transpose of `fdct_8x8`).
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
    fn constant_127_block_matches_t81_dc_bound() {
        let block = [127.0f32; 64];
        let c = fdct_8x8(&block);
        assert!((c[0] - 1016.0).abs() < 1e-3);
        for &ac in &c[1..] {
            assert!(ac.abs() < 1e-4);
        }
    }
}
