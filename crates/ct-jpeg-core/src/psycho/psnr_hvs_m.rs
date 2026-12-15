//! Parseval-aligned PSNR-HVS-M CSF weighting, Ponomarenko intra-block contrast masking,
//! and symmetric `contrast_var_dist_8x8` texture conservation metric (Invariants II & III).

use crate::analyze::BlockAnalysis;

/// Parseval-orthonormal CSF sensitivity weights `W_CSF[v * 8 + u]` in natural 8x8 order.
///
/// Anchored to 1.0 at low-frequency luma transitions and tapering at high spatial frequencies.
#[rustfmt::skip]
pub const W_CSF_LUMA: [f32; 64] = [
    1.00, 1.04, 1.00, 0.90, 0.78, 0.65, 0.54, 0.45,
    1.04, 1.02, 0.96, 0.86, 0.74, 0.62, 0.52, 0.43,
    1.00, 0.96, 0.88, 0.78, 0.66, 0.56, 0.46, 0.39,
    0.90, 0.86, 0.78, 0.68, 0.58, 0.48, 0.40, 0.35,
    0.78, 0.74, 0.66, 0.58, 0.50, 0.42, 0.36, 0.31,
    0.65, 0.62, 0.56, 0.48, 0.42, 0.36, 0.31, 0.27,
    0.54, 0.52, 0.46, 0.40, 0.36, 0.31, 0.27, 0.24,
    0.45, 0.43, 0.39, 0.35, 0.31, 0.27, 0.24, 0.22,
];

/// Chroma CSF weighting matrix (`Cb`/`Cr`), attenuated more steeply at high frequencies.
#[rustfmt::skip]
pub const W_CSF_CHROMA: [f32; 64] = [
    0.85, 0.78, 0.66, 0.52, 0.40, 0.32, 0.26, 0.22,
    0.78, 0.72, 0.60, 0.48, 0.37, 0.29, 0.24, 0.20,
    0.66, 0.60, 0.50, 0.40, 0.32, 0.25, 0.21, 0.18,
    0.52, 0.48, 0.40, 0.32, 0.26, 0.21, 0.18, 0.16,
    0.40, 0.37, 0.32, 0.26, 0.21, 0.18, 0.15, 0.14,
    0.32, 0.29, 0.25, 0.21, 0.18, 0.15, 0.13, 0.12,
    0.26, 0.24, 0.21, 0.18, 0.15, 0.13, 0.12, 0.11,
    0.22, 0.20, 0.18, 0.16, 0.14, 0.12, 0.11, 0.10,
];

/// Computes Ponomarenko-style intra-block contrast masking thresholds `delta_mask` (natural order).
///
/// Strictly zeroed on edge-protected and gradient blocks (Invariant III).
#[must_use]
pub fn compute_hvs_masking(
    dct_natural: &[f32; 64],
    analysis: &BlockAnalysis,
    is_chroma: bool,
) -> [f32; 64] {
    let mut delta = [0.0f32; 64];
    if analysis.is_edge_protected || analysis.is_gradient || analysis.var_min_4x4 < 4.0 {
        return delta;
    }

    let w_csf = if is_chroma {
        &W_CSF_CHROMA
    } else {
        &W_CSF_LUMA
    };

    // Weighted mid/high AC energy captures block texture masking potential
    let mut ac_energy = 0.0f32;
    for i in 1..64 {
        let weighted = dct_natural[i] * w_csf[i];
        ac_energy += weighted * weighted;
    }
    let block_mask_base = (ac_energy * (1.0 / 63.0)).sqrt() * 0.28;
    let activity_scale = ((analysis.activity_mult - 0.85).max(0.0) * 0.65).min(1.0);

    for i in 1..64 {
        let v = i / 8;
        let u = i % 8;
        let mut local_e = 0.0f32;
        let mut cnt = 0.0f32;
        for dv in -1isize..=1 {
            for du in -1isize..=1 {
                let nv = (v as isize) + dv;
                let nu = (u as isize) + du;
                if (0..8).contains(&nv) && (0..8).contains(&nu) && (nv != 0 || nu != 0) {
                    let idx = (nv as usize) * 8 + (nu as usize);
                    let w = dct_natural[idx] * w_csf[idx];
                    local_e += w * w;
                    cnt += 1.0;
                }
            }
        }
        let local_rms = if cnt > 0.0 {
            (local_e / cnt).sqrt() * 0.22
        } else {
            0.0
        };
        let raw_mask = (0.5 * block_mask_base + 0.5 * local_rms) * activity_scale;
        // Never allow masking threshold to exceed 32% of the coefficient magnitude
        delta[i] = raw_mask.min(dct_natural[i].abs() * 0.32);
    }
    delta
}

/// Symmetric contrast-variance distortion metric for 8x8 blocks (Section 4.2.3).
///
/// Reduces identically to `SSE(orig, rec)` in flat blocks (`var_s = var_r = 0`).
#[must_use]
pub fn contrast_var_dist_8x8(orig: &[f32; 64], rec: &[f32; 64]) -> f32 {
    const C1: f32 = 4.0;
    const C2: f32 = 4.0; // (C1 / 2)^2

    let mut sse = 0.0f32;
    let mut sum_s = 0.0f32;
    let mut sum_s2 = 0.0f32;
    let mut sum_r = 0.0f32;
    let mut sum_r2 = 0.0f32;

    for (&s, &r) in orig.iter().zip(rec.iter()) {
        let d = s - r;
        sse += d * d;
        sum_s += s;
        sum_s2 += s * s;
        sum_r += r;
        sum_r2 += r * r;
    }

    let inv64 = 1.0 / 64.0;
    let mean_s = sum_s * inv64;
    let mean_r = sum_r * inv64;
    let var_s = (sum_s2 * inv64 - mean_s * mean_s).max(0.0);
    let var_r = (sum_r2 * inv64 - mean_r * mean_r).max(0.0);

    let contrast_ratio = (var_s + var_r + C1) / (2.0 * (var_s * var_r + C2).sqrt());
    sse * contrast_ratio
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrast_var_dist_equals_sse_on_flat_and_penalizes_variance_collapse() {
        let flat_a = [10.0f32; 64];
        let flat_b = [12.0f32; 64];
        let d_flat = contrast_var_dist_8x8(&flat_a, &flat_b);
        let sse_flat = 64.0 * 4.0;
        assert!((d_flat - sse_flat).abs() < 1e-4);

        let mut tex = [0.0f32; 64];
        for (i, slot) in tex.iter_mut().enumerate() {
            *slot = if i.is_multiple_of(2) { 12.0 } else { -12.0 };
        }
        let smoothed = [0.0f32; 64];
        let d_tex = contrast_var_dist_8x8(&tex, &smoothed);
        let sse_tex = 64.0 * 144.0;
        assert!(
            d_tex > sse_tex * 2.0,
            "expected variance collapse penalty: d_tex={d_tex} vs sse={sse_tex}"
        );
    }
}
