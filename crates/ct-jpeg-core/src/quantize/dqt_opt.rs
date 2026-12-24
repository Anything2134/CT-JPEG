//! Per-image coordinate-descent DQT refinement (`--speed 0..2`, Section 4.5.2).
//!
//! Uses a deterministic 15%-stratified subset of cached f32 DCT blocks and a calibrated
//! Trellis-shrinkage rate-distortion proxy to tune per-band multipliers before final RDOQ.

use crate::psycho::psnr_hvs_m::{W_CSF_CHROMA, W_CSF_LUMA};
use crate::quantize::ZIGZAG_TO_NATURAL;

/// Refines a natural-order quantization matrix in-place over a 15%-stratified DCT block subset.
pub fn refine_dqt_coordinate_descent(
    base_qt: &[u16; 64],
    dcts: &[[f32; 64]],
    lambda_base: f32,
    is_chroma: bool,
) -> [u16; 64] {
    if dcts.len() < 16 {
        return *base_qt;
    }

    let w_csf = if is_chroma {
        &W_CSF_CHROMA
    } else {
        &W_CSF_LUMA
    };

    // Deterministic 16.7% stratified sample (`idx % 6 == 0`)
    let sample_step = 6usize;
    let mut qt = *base_qt;
    let multipliers = [0.85f32, 0.93, 1.0, 1.08, 1.18];

    // Refine low & mid frequency AC bands (`zigzag 1..=27`) where 90%+ of perceptual energy sits
    for &nat_idx in ZIGZAG_TO_NATURAL.iter().take(28).skip(1) {
        let base_q = f32::from(base_qt[nat_idx].max(1));
        let w2 = w_csf[nat_idx] * w_csf[nat_idx];
        let mut best_q = qt[nat_idx];
        let mut best_cost = f32::INFINITY;

        for &mult in &multipliers {
            let cand_q_u16 = (base_q * mult).round().clamp(1.0, 255.0) as u16;
            let q = f32::from(cand_q_u16);
            let mut cost = 0.0f32;

            for dct in dcts.iter().step_by(sample_step) {
                let c = dct[nat_idx];
                let abs_scaled = c.abs() / q;
                // Trellis shrinkage proxy: coefficients below ~0.58 Q tend to prune to zero
                let q_level: i16 = if abs_scaled < 0.58 {
                    0
                } else {
                    (c / q).round().clamp(-1023.0, 1023.0) as i16
                };
                let err = c - f32::from(q_level) * q;
                let dist = err * err * w2;
                let rate_bits = if q_level == 0 {
                    0.0
                } else {
                    let ssss = (u16::BITS - q_level.unsigned_abs().leading_zeros()) as f32;
                    2.0 + ssss * 1.15
                };
                cost += dist + lambda_base * rate_bits;
            }

            if cost < best_cost {
                best_cost = cost;
                best_q = cand_q_u16;
            }
        }
        qt[nat_idx] = best_q;
    }

    qt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::build_quant_tables;

    #[test]
    fn dqt_refinement_preserves_valid_8bit_bounds_and_dc() {
        let base = build_quant_tables(1.3).y;
        let mut dcts = vec![[0.0f32; 64]; 64];
        for (i, blk) in dcts.iter_mut().enumerate() {
            blk[0] = 200.0;
            blk[1] = if i.is_multiple_of(2) { 18.0 } else { -14.0 };
            blk[8] = 12.0;
        }
        let refined = refine_dqt_coordinate_descent(&base, &dcts, 1.5, false);
        assert_eq!(refined[0], base[0]);
        assert!(refined.iter().all(|&q| (1..=255).contains(&q)));
    }
}
