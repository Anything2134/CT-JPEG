//! Automatic chroma subsampling policy (`--subsampling auto`, Section 4.1.3).
//!
//! Evaluates saturated chromatic gradient density relative to luma edges to promote
//! crisp UI typography, syntax-highlighted text, and sharp saturated graphics to `4:4:4`,
//! while keeping natural photography on `4:2:0` Sharp YUV.

use crate::color::ResolvedSubsampling;
use crate::{SubsamplingMode, TuneProfile};

/// Resolves effective subsampling from user mode, tuning profile, and planar RGB `[0..255]`.
#[must_use]
pub fn detect_auto_subsampling(
    mode: SubsamplingMode,
    tune: TuneProfile,
    width: usize,
    height: usize,
    rgb: (&[f32], &[f32], &[f32]),
) -> ResolvedSubsampling {
    match mode {
        SubsamplingMode::Yuv444 => return ResolvedSubsampling::Yuv444,
        SubsamplingMode::Yuv422 => return ResolvedSubsampling::Yuv422,
        SubsamplingMode::Yuv420 => return ResolvedSubsampling::Yuv420,
        SubsamplingMode::Auto => {}
    }

    if width < 4 || height < 4 {
        return ResolvedSubsampling::Yuv444;
    }

    let (r, g, b) = rgb;
    let mut chroma_edge_sites = 0usize;
    let mut sampled_sites = 0usize;

    // Sample interior 2-pixel grid sites to detect crisp high-saturation color transitions
    for y in (1..(height - 1)).step_by(2) {
        let row = y * width;
        for x in (1..(width - 1)).step_by(2) {
            let idx = row + x;
            let right = idx + 1;
            let down = idx + width;

            let rg0 = r[idx] - g[idx];
            let by0 = b[idx] - 0.5 * (r[idx] + g[idx]);

            let d_rg = (rg0 - (r[right] - g[right]))
                .abs()
                .max((rg0 - (r[down] - g[down])).abs());
            let d_by = (by0 - (b[right] - 0.5 * (r[right] + g[right])))
                .abs()
                .max((by0 - (b[down] - 0.5 * (r[down] + g[down]))).abs());

            let sat = r[idx].max(g[idx]).max(b[idx]) - r[idx].min(g[idx]).min(b[idx]);

            if d_rg.max(d_by) > 34.0 && sat > 45.0 {
                chroma_edge_sites += 1;
            }
            sampled_sites += 1;
        }
    }

    if sampled_sites == 0 {
        return ResolvedSubsampling::Yuv420;
    }

    let density = (chroma_edge_sites as f32) / (sampled_sites as f32);
    let threshold = match tune {
        TuneProfile::Text => 0.0035,
        TuneProfile::Art => 0.010,
        TuneProfile::Photo | TuneProfile::Clean => 0.028,
        TuneProfile::Auto => 0.018,
    };

    if density >= threshold {
        ResolvedSubsampling::Yuv444
    } else {
        ResolvedSubsampling::Yuv420
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotes_saturated_ui_text_to_444_and_keeps_smooth_photo_at_420() {
        let (w, h) = (64usize, 64usize);
        let n = w * h;
        let mut r_ui = vec![15.0f32; n];
        let mut g_ui = vec![20.0f32; n];
        let mut b_ui = vec![190.0f32; n];
        for y in 8..56 {
            for x in 8..56 {
                if (x + y) % 4 < 2 {
                    r_ui[y * w + x] = 240.0;
                    g_ui[y * w + x] = 20.0;
                    b_ui[y * w + x] = 25.0;
                }
            }
        }
        let ui_sub = detect_auto_subsampling(
            SubsamplingMode::Auto,
            TuneProfile::Auto,
            w,
            h,
            (&r_ui, &g_ui, &b_ui),
        );
        assert_eq!(ui_sub, ResolvedSubsampling::Yuv444);

        // Smooth natural sunset gradient
        let mut r_nat = vec![0.0f32; n];
        let mut g_nat = vec![0.0f32; n];
        let mut b_nat = vec![0.0f32; n];
        for y in 0..h {
            for x in 0..w {
                r_nat[y * w + x] = 80.0 + (x as f32) * 1.2;
                g_nat[y * w + x] = 70.0 + (y as f32) * 1.1;
                b_nat[y * w + x] = 95.0 + ((x + y) as f32) * 0.5;
            }
        }
        let nat_sub = detect_auto_subsampling(
            SubsamplingMode::Auto,
            TuneProfile::Auto,
            w,
            h,
            (&r_nat, &g_nat, &b_nat),
        );
        assert_eq!(nat_sub, ResolvedSubsampling::Yuv420);
    }
}
