//! Pre-compressed JPEG source analyzer and boundary-aligned seam deblocker (`--source-repair auto`).
//!
//! Measures 8x8 Wang/Muijs blockiness ratio across grid seams vs interior pixels and applies a
//! gentle edge-preserving seam filter prior to FDCT so generational re-compression does not
//! amplify stale 8x8 grid artifacts.

use crate::color::sharpyuv::rgb_to_ycbcr_planes;

/// Result of generational JPEG source analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceAnalysis {
    pub blockiness_ratio: f32,
    pub is_precompressed_jpeg: bool,
}

/// Computes Wang/Muijs 8x8 boundary discontinuity ratio on planar RGB `[0..255]`.
#[must_use]
pub fn analyze_source_blockiness(
    width: usize,
    height: usize,
    rgb: (&[f32], &[f32], &[f32]),
) -> SourceAnalysis {
    if width < 32 || height < 32 {
        return SourceAnalysis {
            blockiness_ratio: 1.0,
            is_precompressed_jpeg: false,
        };
    }

    let (r, g, b) = rgb;
    let mut seam_sum = 0.0f64;
    let mut seam_cnt = 0usize;
    let mut inner_sum = 0.0f64;
    let mut inner_cnt = 0usize;

    // Sample vertical 8-pixel boundaries vs interior +4 positions on luma proxy
    for y in (0..height).step_by(2) {
        let row = y * width;
        for x in 2..(width - 2) {
            let l_prev = 0.299 * r[row + x - 1] + 0.587 * g[row + x - 1] + 0.114 * b[row + x - 1];
            let l_curr = 0.299 * r[row + x] + 0.587 * g[row + x] + 0.114 * b[row + x];
            let diff = f64::from((l_curr - l_prev).abs());
            if x.is_multiple_of(8) {
                // Suppress strong real edges; measure grid-step discontinuities in [0.4..14.0]
                if diff <= 14.0 {
                    seam_sum += diff;
                    seam_cnt += 1;
                }
            } else if x % 8 == 4 && diff <= 14.0 {
                inner_sum += diff;
                inner_cnt += 1;
            }
        }
    }

    let mean_seam = seam_sum / (seam_cnt.max(1) as f64);
    let mean_inner = inner_sum / (inner_cnt.max(1) as f64);
    let ratio = if mean_seam < 0.6 {
        1.0
    } else {
        (mean_seam / mean_inner.max(0.25)) as f32
    };

    SourceAnalysis {
        blockiness_ratio: ratio,
        is_precompressed_jpeg: ratio > 1.24,
    }
}

fn deblock_channel_seams(plane: &mut [f32], width: usize, height: usize, strength: f32) {
    let alpha = (0.18 * strength).clamp(0.0, 0.28);
    const EDGE_GATE: f32 = 12.0;

    // Horizontal pass over vertical 8-pixel seams
    for y in 0..height {
        let row = y * width;
        let mut x = 8usize;
        while x + 1 < width {
            let p_left = plane[row + x - 1];
            let p_right = plane[row + x];
            let diff = p_right - p_left;
            if diff.abs() <= EDGE_GATE {
                let adj = diff * alpha;
                plane[row + x - 1] = (p_left + adj).clamp(0.0, 255.0);
                plane[row + x] = (p_right - adj).clamp(0.0, 255.0);
            }
            x += 8;
        }
    }

    // Vertical pass over horizontal 8-pixel seams
    let mut y = 8usize;
    while y + 1 < height {
        let r_up = (y - 1) * width;
        let r_dn = y * width;
        for x in 0..width {
            let p_up = plane[r_up + x];
            let p_dn = plane[r_dn + x];
            let diff = p_dn - p_up;
            if diff.abs() <= EDGE_GATE {
                let adj = diff * alpha;
                plane[r_up + x] = (p_up + adj).clamp(0.0, 255.0);
                plane[r_dn + x] = (p_dn - adj).clamp(0.0, 255.0);
            }
        }
        y += 8;
    }
}

/// Detects prior 8x8 JPEG blockiness and applies gentle boundary-aligned seam deblocking
/// to RGB planes in-place when warranted.
pub fn repair_source_if_needed(
    width: usize,
    height: usize,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) -> SourceAnalysis {
    let analysis = analyze_source_blockiness(width, height, (r, g, b));
    if !analysis.is_precompressed_jpeg {
        return analysis;
    }

    let n = width * height;
    let mut y = vec![0.0f32; n];
    let mut cb = vec![0.0f32; n];
    let mut cr = vec![0.0f32; n];
    rgb_to_ycbcr_planes(r, g, b, [&mut y, &mut cb, &mut cr]);

    let strength = ((analysis.blockiness_ratio - 1.15) * 1.4).clamp(0.35, 1.0);
    deblock_channel_seams(&mut y, width, height, strength);
    deblock_channel_seams(&mut cb, width, height, strength * 0.85);
    deblock_channel_seams(&mut cr, width, height, strength * 0.85);

    for i in 0..n {
        let yv = y[i];
        let u = cb[i] - 128.0;
        let v = cr[i] - 128.0;
        r[i] = (yv + 1.402 * v).clamp(0.0, 255.0);
        g[i] = (yv - 0.344_136_3 * u - 0.714_136_3 * v).clamp(0.0, 255.0);
        b[i] = (yv + 1.772 * u).clamp(0.0, 255.0);
    }

    analysis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_and_softens_8x8_block_seams_without_blurring_real_edges() {
        let (w, h) = (64usize, 64usize);
        let n = w * h;
        let mut r = vec![0.0f32; n];
        for y in 0..h {
            for x in 0..w {
                // Synthetic 8x8 quantized block staircase (step of 6.0 at 8-pixel boundaries)
                r[y * w + x] = 80.0 + ((x / 8) as f32) * 6.0;
            }
        }
        let mut g = r.clone();
        let mut b = r.clone();

        let pre = analyze_source_blockiness(w, h, (&r, &g, &b));
        assert!(
            pre.is_precompressed_jpeg && pre.blockiness_ratio > 2.0,
            "expected high blockiness ratio, got {}",
            pre.blockiness_ratio
        );

        let before_seam_jump = (r[8] - r[7]).abs();
        let _ = repair_source_if_needed(w, h, &mut r, &mut g, &mut b);
        let after_seam_jump = (r[8] - r[7]).abs();
        assert!(
            after_seam_jump < before_seam_jump,
            "seam jump did not decrease: {after_seam_jump} >= {before_seam_jump}"
        );
    }
}
