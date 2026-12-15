//! Perceptual Adaptive Zero-Bias quantizer (Phase 2 / Tier 1 Fast Path).
//!
//! Modulates per-coefficient rounding dead-zones z_{u,v}(M(b)) in [0.42, 0.74]
//! driven by the Daala activity multiplier M(b), edge/gradient guards, and frequency band.

use crate::TuneProfile;
use crate::analyze::BlockAnalysis;
use crate::quantize::ZIGZAG_TO_NATURAL;
use archmage::prelude::*;

/// Computes per-coefficient dead-zone thresholds `z` in natural 8x8 order (`0.5` = round).
#[must_use]
pub fn compute_deadzone_bias(
    analysis: &BlockAnalysis,
    is_chroma: bool,
    tune: TuneProfile,
) -> [f32; 64] {
    let mut dz = [0.5f32; 64];
    let m = analysis.activity_mult;
    let max_dz = if is_chroma { 0.66 } else { 0.74 };

    for (k, &nat_idx) in ZIGZAG_TO_NATURAL.iter().enumerate() {
        if k == 0 {
            // Never bias DC coefficient
            dz[nat_idx] = 0.5;
            continue;
        }
        let band_scale: f32 = if k <= 9 {
            0.45
        } else if k <= 27 {
            0.85
        } else {
            1.0
        };

        let z = if analysis.is_gradient {
            (0.47 + 0.02 * band_scale).clamp(0.46, 0.49)
        } else if analysis.is_edge_protected {
            let edge_floor = if analysis.is_edge_protected {
                0.25
            } else {
                0.0
            };
            let protect = (1.0 - m.min(1.0)).max(edge_floor);
            let gain = if matches!(tune, TuneProfile::Text) {
                0.12
            } else {
                0.09
            };
            (0.5 - protect * gain * band_scale).clamp(0.46, 0.50)
        } else if analysis.var_min_4x4 < 1.5 {
            // Suppress stray 1-LSB AC noise in truly flat regions
            0.54 + 0.04 * band_scale
        } else if m < 1.0 {
            0.50
        } else {
            (0.5 + (m - 1.0) * 0.22 * band_scale).clamp(0.50, max_dz)
        };
        dz[nat_idx] = z;
    }
    dz
}

/// Mandatory scalar reference oracle for Adaptive Zero-Bias quantization (zigzag output).
#[must_use]
pub fn quantize_block_deadzone_scalar(
    dct: &[f32; 64],
    qtable_natural: &[u16; 64],
    deadzone_natural: &[f32; 64],
) -> [i16; 64] {
    let mut zz = [0i16; 64];
    for (k, (&nat_idx, out)) in ZIGZAG_TO_NATURAL.iter().zip(zz.iter_mut()).enumerate() {
        let c = dct[nat_idx];
        let q = f32::from(qtable_natural[nat_idx].max(1));
        if k == 0 {
            *out = (c / q).round().clamp(-1024.0, 1023.0) as i16;
            continue;
        }
        let bias = 1.0 - deadzone_natural[nat_idx];
        let mag = (c.abs() / q + bias).max(0.0).floor().min(1023.0) as i16;
        *out = if c < 0.0 { -mag } else { mag };
    }
    zz
}

#[attune(_*_t, define(f32x8))]
fn deadzone_natural_simd(
    token: Token,
    dct: &[f32; 64],
    q_f32: &[f32; 64],
    bias_add: &[f32; 64],
    out_mag: &mut [f32; 64],
) {
    let (dc_chunks, _) = dct.as_chunks::<8>();
    let (q_chunks, _) = q_f32.as_chunks::<8>();
    let (b_chunks, _) = bias_add.as_chunks::<8>();
    let (o_chunks, _) = out_mag.as_chunks_mut::<8>();

    let zero = f32x8::splat_t(token, 0.0);
    let max_ac = f32x8::splat_t(token, 1023.0);

    for i in 0..8 {
        let cv = f32x8::load_t(token, &dc_chunks[i]);
        let qv = f32x8::load_t(token, &q_chunks[i]);
        let bv = f32x8::load_t(token, &b_chunks[i]);
        let mag = (cv.abs() / qv + bv).max(zero).floor().min(max_ac);
        mag.store(&mut o_chunks[i]);
    }
}

/// Quantizes an 8x8 f32 DCT block using SIMD Adaptive Zero-Bias into zigzag `i16` coefficients.
#[must_use]
pub fn quantize_block_deadzone(
    dct: &[f32; 64],
    qtable_natural: &[u16; 64],
    deadzone_natural: &[f32; 64],
) -> [i16; 64] {
    let mut q_f32 = [1.0f32; 64];
    let mut bias_add = [0.5f32; 64];
    for i in 0..64 {
        q_f32[i] = f32::from(qtable_natural[i].max(1));
        bias_add[i] = 1.0 - deadzone_natural[i];
    }

    let mut mag_nat = [0.0f32; 64];
    attuned!(deadzone_natural_simd(dct, &q_f32, &bias_add, &mut mag_nat));

    let mut zz = [0i16; 64];
    for (k, (&nat_idx, out)) in ZIGZAG_TO_NATURAL.iter().zip(zz.iter_mut()).enumerate() {
        if k == 0 {
            *out = (dct[0] / q_f32[0]).round().clamp(-1024.0, 1023.0) as i16;
        } else {
            let mag = mag_nat[nat_idx] as i16;
            *out = if dct[nat_idx] < 0.0 { -mag } else { mag };
        }
    }
    zz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::build_quant_tables;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    #[test]
    fn check_simd_deadzone_matches_scalar_oracle() {
        let mut dct = [0.0f32; 64];
        for (i, slot) in dct.iter_mut().enumerate() {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            *slot = sign * ((i as f32) * 3.17 + 0.43);
        }
        dct[0] = -423.2;

        let qt = build_quant_tables(1.4).y;
        let analysis = BlockAnalysis {
            activity_mult: 1.55,
            ..Default::default()
        };
        let dz = compute_deadzone_bias(&analysis, false, TuneProfile::Photo);
        let scalar = quantize_block_deadzone_scalar(&dct, &qt, &dz);

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let simd = quantize_block_deadzone(&dct, &qt, &dz);
            assert_eq!(scalar, simd, "deadzone SIMD mismatch ({perm})");
        });
        eprintln!("Deadzone SIMD permutation report: {report}");
    }
}
