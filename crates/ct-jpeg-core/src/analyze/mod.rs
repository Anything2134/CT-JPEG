//! Daala spatial psychovisual analyzer and clean-room 2x2 Gradient Structure Tensor.
//!
//! Computes per-8x8-block activity sensitivity multipliers M(b) in [0.25, 2.50] enforcing:
//! - 4x4 sub-block min-variance pooling (edge protection against mosquito noise)
//! - Classical 2x2 Scharr Gradient Structure Tensor directional coherency (no CDEF patents)
//! - Weber dark-shadow sensitivity and smooth gradient ramp protection (Invariant III)

pub mod source_jpeg;

use crate::color::{PlaneF32, ResolvedSubsampling};
use crate::{EncoderConfig, TuneProfile};
use rayon::prelude::*;

/// Psychovisual metadata computed for an 8x8 luma (or co-located chroma) block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockAnalysis {
    /// Local sensitivity multiplier M(b): `< 1.0` protects detail/edges, `> 1.0` masks texture.
    pub activity_mult: f32,
    /// Minimum variance across the five 4x4 sub-windows of the 8x8 block.
    pub var_min_4x4: f32,
    /// Continuous directional coherency in `[0.0, 1.0]` from the 2x2 Structure Tensor.
    pub dir_coherency: f32,
    /// Mean block luminance in `[0.0, 255.0]`.
    pub mean_luma: f32,
    /// Mean Scharr gradient magnitude across the block.
    pub mean_grad: f32,
    /// True if block represents a smooth low-slope tonal ramp (anti-banding guard).
    pub is_gradient: bool,
    /// True if block straddles a hard edge or strong coherent linear stroke.
    pub is_edge_protected: bool,
    /// True if block contains saturated values (`<= 0.5` or `>= 254.5`) with sharp contrast.
    pub is_overshoot_candidate: bool,
}

impl Default for BlockAnalysis {
    fn default() -> Self {
        Self {
            activity_mult: 1.0,
            var_min_4x4: 0.0,
            dir_coherency: 0.0,
            mean_luma: 128.0,
            mean_grad: 0.0,
            is_gradient: false,
            is_edge_protected: false,
            is_overshoot_candidate: false,
        }
    }
}

#[inline]
fn sample_clamped(plane: &PlaneF32, x: isize, y: isize) -> f32 {
    let cx = x.clamp(0, (plane.padded_width as isize) - 1) as usize;
    let cy = y.clamp(0, (plane.padded_height as isize) - 1) as usize;
    plane.data[cy * plane.padded_width + cx]
}

#[inline]
fn variance_4x4(block: &[f32; 64], x0: usize, y0: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    for dy in 0..4 {
        let row = (y0 + dy) * 8;
        for dx in 0..4 {
            let v = block[row + x0 + dx];
            sum += v;
            sum_sq += v * v;
        }
    }
    let mean = sum * (1.0 / 16.0);
    (sum_sq * (1.0 / 16.0) - mean * mean).max(0.0)
}

/// Analyzes a single 8x8 block at `(bx, by)` deterministically.
#[must_use]
pub fn analyze_block(
    y_plane: &PlaneF32,
    bx: usize,
    by: usize,
    config: &EncoderConfig,
) -> BlockAnalysis {
    let x0 = bx * 8;
    let y0 = by * 8;
    let mut block = [0.0f32; 64];
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    let mut min_v = f32::MAX;
    let mut max_v = f32::MIN;

    for row in 0..8 {
        let src_row = (y0 + row) * y_plane.padded_width + x0;
        let dst_row = row * 8;
        for col in 0..8 {
            let v = y_plane.data[src_row + col];
            block[dst_row + col] = v;
            sum += v;
            sum_sq += v * v;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }

    let mean_luma = sum * (1.0 / 64.0);
    let var_full = (sum_sq * (1.0 / 64.0) - mean_luma * mean_luma).max(0.0);

    // 4x4 quadrant + centered-overlap min-variance pooling (Daala edge protection)
    let v00 = variance_4x4(&block, 0, 0);
    let v10 = variance_4x4(&block, 4, 0);
    let v01 = variance_4x4(&block, 0, 4);
    let v11 = variance_4x4(&block, 4, 4);
    let vcc = variance_4x4(&block, 2, 2);
    let var_min = v00.min(v10).min(v01).min(v11).min(vcc);
    let var_max = v00.max(v10).max(v01).max(v11).max(vcc);

    // 2x2 Gradient Structure Tensor over 3x3 Scharr derivatives
    let mut j_xx = 0.0f32;
    let mut j_yy = 0.0f32;
    let mut j_xy = 0.0f32;
    let mut grad_sum = 0.0f32;
    let mut grad_max = 0.0f32;
    let inv32 = 1.0 / 32.0;

    for dy in 0..8isize {
        let py = (y0 as isize) + dy;
        for dx in 0..8isize {
            let px = (x0 as isize) + dx;
            let p00 = sample_clamped(y_plane, px - 1, py - 1);
            let p10 = sample_clamped(y_plane, px, py - 1);
            let p20 = sample_clamped(y_plane, px + 1, py - 1);
            let p01 = sample_clamped(y_plane, px - 1, py);
            let p21 = sample_clamped(y_plane, px + 1, py);
            let p02 = sample_clamped(y_plane, px - 1, py + 1);
            let p12 = sample_clamped(y_plane, px, py + 1);
            let p22 = sample_clamped(y_plane, px + 1, py + 1);

            let gx =
                (-3.0 * p00 + 3.0 * p20 - 10.0 * p01 + 10.0 * p21 - 3.0 * p02 + 3.0 * p22) * inv32;
            let gy =
                (-3.0 * p00 - 10.0 * p10 - 3.0 * p20 + 3.0 * p02 + 10.0 * p12 + 3.0 * p22) * inv32;

            j_xx += gx * gx;
            j_yy += gy * gy;
            j_xy += gx * gy;
            let mag = (gx * gx + gy * gy).sqrt();
            grad_sum += mag;
            grad_max = grad_max.max(mag);
        }
    }

    let mean_grad = grad_sum * (1.0 / 64.0);
    let trace = j_xx + j_yy;
    let diff = j_xx - j_yy;
    let dir_coherency = if trace > 1e-3 {
        let denom = (trace + 1e-3) * (trace + 1e-3);
        ((diff * diff + 4.0 * j_xy * j_xy) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Detect asymmetric sharp edges (flat quadrant next to busy edge) and coherent linear strokes
    let quadrant_asymmetry = var_max > 5.0 * var_min + 36.0 && var_min < 18.0;
    let strong_line = dir_coherency > 0.55 && (grad_max > 9.0 || mean_grad > 5.0);
    let is_edge_protected = quadrant_asymmetry || strong_line;

    // Detect smooth low-slope tonal ramps (sky/shadow gradients prone to CAMBI banding)
    let is_gradient = !is_edge_protected
        && (0.08..=4.5).contains(&mean_grad)
        && grad_max <= 8.5
        && var_min <= 28.0
        && var_full <= 140.0;

    let is_overshoot_candidate =
        (min_v <= 0.5 && max_v >= 20.0) || (max_v >= 254.5 && min_v <= 235.0);

    // Daala log-activity sensitivity curve anchored around 1.0
    let mut m = 0.90 + 0.32 * (1.0 + var_min * 0.06).ln();

    // Weber dark-shadow sensitivity guard (shadow blotches are highly visible)
    if mean_luma < 48.0 {
        let shadow_guard = 0.72 + 0.28 * (mean_luma / 48.0);
        m *= shadow_guard;
    }

    // Invariant III clamping for edges, lines, and smooth gradients
    if is_edge_protected {
        let cap = match config.tune {
            TuneProfile::Text => 0.82,
            TuneProfile::Art => 0.88,
            _ => 0.96,
        };
        m = m.min(cap);
    } else if is_gradient {
        m = m.min(0.86);
    }

    let tune_aq = match config.tune {
        TuneProfile::Text => 0.70,
        TuneProfile::Art => 0.82,
        TuneProfile::Clean => 0.75,
        TuneProfile::Auto | TuneProfile::Photo => 1.0,
    };
    let effective_aq = config.aq_strength * tune_aq;
    m = 1.0 + (m - 1.0) * effective_aq;

    if matches!(config.tune, TuneProfile::Clean) {
        m = m.min(1.60);
    }

    BlockAnalysis {
        activity_mult: m.clamp(0.25, 2.50),
        var_min_4x4: var_min,
        dir_coherency,
        mean_luma,
        mean_grad,
        is_gradient,
        is_edge_protected,
        is_overshoot_candidate,
    }
}

/// Computes deterministic Daala block analysis across the entire luma plane in parallel.
#[must_use]
pub fn analyze_plane_blocks(y_plane: &PlaneF32, config: &EncoderConfig) -> Vec<BlockAnalysis> {
    let bx_count = y_plane.padded_width / 8;
    let by_count = y_plane.padded_height / 8;
    let mut out = vec![BlockAnalysis::default(); bx_count * by_count];

    out.par_chunks_mut(bx_count)
        .enumerate()
        .for_each(|(by, row_out)| {
            for (bx, slot) in row_out.iter_mut().enumerate() {
                *slot = analyze_block(y_plane, bx, by, config);
            }
        });
    out
}

/// Maps co-located luma block analysis onto a chroma block (`Cb`/`Cr`) conservatively.
#[must_use]
pub fn chroma_block_analysis(
    y_analysis: &[BlockAnalysis],
    y_stride_blocks: usize,
    cbx: usize,
    cby: usize,
    subsampling: ResolvedSubsampling,
) -> BlockAnalysis {
    let (yh, yv) = subsampling.luma_factors();
    let yh = usize::from(yh);
    let yv = usize::from(yv);

    let mut min_act = f32::MAX;
    let mut min_var = f32::MAX;
    let mut max_dir = 0.0f32;
    let mut sum_luma = 0.0f32;
    let mut sum_grad = 0.0f32;
    let mut any_edge = false;
    let mut any_grad = false;
    let mut count = 0usize;

    for dy in 0..yv {
        for dx in 0..yh {
            let ybx = cbx * yh + dx;
            let yby = cby * yv + dy;
            let idx = yby * y_stride_blocks + ybx;
            if let Some(a) = y_analysis.get(idx) {
                min_act = min_act.min(a.activity_mult);
                min_var = min_var.min(a.var_min_4x4);
                max_dir = max_dir.max(a.dir_coherency);
                sum_luma += a.mean_luma;
                sum_grad += a.mean_grad;
                any_edge |= a.is_edge_protected;
                any_grad |= a.is_gradient;
                count += 1;
            }
        }
    }

    if count == 0 {
        return BlockAnalysis::default();
    }

    BlockAnalysis {
        activity_mult: min_act.clamp(0.25, 2.0),
        var_min_4x4: min_var,
        dir_coherency: max_dir,
        mean_luma: sum_luma / (count as f32),
        mean_grad: sum_grad / (count as f32),
        is_gradient: any_grad && !any_edge,
        is_edge_protected: any_edge,
        is_overshoot_candidate: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_block_triggers_4x4_protection_and_clamps_activity() {
        let mut data = vec![20.0f32; 64];
        // Half-flat dark sky (20.0) abutting bright edge (240.0) in right half
        for y in 0..8 {
            for x in 4..8 {
                data[y * 8 + x] = 240.0;
            }
        }
        let plane = PlaneF32 {
            data,
            width: 8,
            height: 8,
            padded_width: 8,
            padded_height: 8,
        };
        let cfg = EncoderConfig::default();
        let res = analyze_block(&plane, 0, 0, &cfg);
        assert!(res.is_edge_protected);
        assert!(res.activity_mult <= 1.0);
        assert!(res.is_overshoot_candidate || res.dir_coherency > 0.8);
    }

    #[test]
    fn smooth_ramp_detected_as_gradient_not_edge() {
        let mut data = vec![0.0f32; 64];
        for y in 0..8 {
            for x in 0..8 {
                data[y * 8 + x] = 12.0 + (x as f32) * 1.5 + (y as f32) * 0.75;
            }
        }
        let plane = PlaneF32 {
            data,
            width: 8,
            height: 8,
            padded_width: 8,
            padded_height: 8,
        };
        let cfg = EncoderConfig::default();
        let res = analyze_block(&plane, 0, 0, &cfg);
        assert!(res.is_gradient);
        assert!(!res.is_edge_protected);
        assert!(res.activity_mult < 1.0);
    }
}
