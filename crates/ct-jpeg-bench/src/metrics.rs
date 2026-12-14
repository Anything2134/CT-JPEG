//! Authorized CT-JPEG psychovisual metric stack (Section 6.1):
//! - Butteraugli (3-norm)
//! - SSIMULACRA2 (via SIMD-accelerated fast-ssim2)
//! - CIEDE2000 (Sharma, Wu & Dalal 2005 clean-room reference)
//! - CAMBI proxy (Phase 0 gradient-contour banding indicator)
//! - PCHIP cubic BD-rate integrator

use butteraugli::{ButteraugliParams, butteraugli};
use fast_ssim2::{PixelDescriptor, PixelSlice, compute_ssimulacra2};
use imgref::Img;
use rgb::RGB8;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MetricError {
    #[error("image dimensions mismatch or invalid ({width}x{height})")]
    InvalidImage { width: u32, height: u32 },
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    BufferMismatch { expected: usize, actual: usize },
    #[error("butteraugli failed: {0}")]
    Butteraugli(String),
    #[error("ssimulacra2 failed: {0}")]
    Ssimulacra2(String),
    #[error("insufficient overlapping curve points for BD-rate calculation")]
    InsufficientOverlap,
}

/// Combined perceptual metric report for a single distorted image against its source.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct PerceptualScores {
    pub butteraugli: f64,
    pub ssimulacra2: f64,
    pub mean_ciede2000: f64,
    pub p95_ciede2000: f64,
    pub cambi_proxy_ref: f64,
    pub cambi_proxy_dist: f64,
}

fn rgb8_slice_to_vec(bytes: &[u8]) -> Vec<RGB8> {
    let (pixels, _) = bytes.as_chunks::<3>();
    pixels.iter().map(|c| RGB8::new(c[0], c[1], c[2])).collect()
}

/// Evaluates all Phase 0 perceptual metrics for tightly packed RGB8 sRGB images.
pub fn evaluate_rgb8(
    reference_rgb: &[u8],
    distorted_rgb: &[u8],
    width: u32,
    height: u32,
) -> Result<PerceptualScores, MetricError> {
    if width < 8 || height < 8 {
        return Err(MetricError::InvalidImage { width, height });
    }
    let expected = (width as usize) * (height as usize) * 3;
    if reference_rgb.len() != expected {
        return Err(MetricError::BufferMismatch {
            expected,
            actual: reference_rgb.len(),
        });
    }
    if distorted_rgb.len() != expected {
        return Err(MetricError::BufferMismatch {
            expected,
            actual: distorted_rgb.len(),
        });
    }

    let r_img = Img::new(
        rgb8_slice_to_vec(reference_rgb),
        width as usize,
        height as usize,
    );
    let d_img = Img::new(
        rgb8_slice_to_vec(distorted_rgb),
        width as usize,
        height as usize,
    );
    let b_res = butteraugli(
        r_img.as_ref(),
        d_img.as_ref(),
        &ButteraugliParams::default(),
    )
    .map_err(|e| MetricError::Butteraugli(format!("{e:?}")))?;

    let stride = (width as usize) * 3;
    let src_slice = PixelSlice::new(
        reference_rgb,
        width,
        height,
        stride,
        PixelDescriptor::RGB8_SRGB,
    )
    .map_err(|e| MetricError::Ssimulacra2(format!("{e:?}")))?;
    let dst_slice = PixelSlice::new(
        distorted_rgb,
        width,
        height,
        stride,
        PixelDescriptor::RGB8_SRGB,
    )
    .map_err(|e| MetricError::Ssimulacra2(format!("{e:?}")))?;
    let ssimu2 = compute_ssimulacra2(&src_slice, &dst_slice)
        .map_err(|e| MetricError::Ssimulacra2(format!("{e:?}")))?;

    let (mean_ciede2000, p95_ciede2000) = compute_ciede2000_stats(reference_rgb, distorted_rgb);
    let cambi_proxy_ref = estimate_cambi_proxy_rgb8(reference_rgb, width as usize, height as usize);
    let cambi_proxy_dist =
        estimate_cambi_proxy_rgb8(distorted_rgb, width as usize, height as usize);

    Ok(PerceptualScores {
        butteraugli: b_res.score,
        ssimulacra2: ssimu2,
        mean_ciede2000,
        p95_ciede2000,
        cambi_proxy_ref,
        cambi_proxy_dist,
    })
}

/// Converts sRGB `u8` to CIELAB (D65) and returns `(mean, 95th percentile)` CIEDE2000.
#[must_use]
pub fn compute_ciede2000_stats(ref_rgb: &[u8], dist_rgb: &[u8]) -> (f64, f64) {
    let n = ref_rgb.len() / 3;
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut vals = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    let (ref_px, _) = ref_rgb.as_chunks::<3>();
    let (dist_px, _) = dist_rgb.as_chunks::<3>();
    for (a, b) in ref_px.iter().zip(dist_px.iter()) {
        let lab1 = srgb_u8_to_lab_d65(a[0], a[1], a[2]);
        let lab2 = srgb_u8_to_lab_d65(b[0], b[1], b[2]);
        let de = ciede2000_lab(lab1, lab2);
        sum += de;
        vals.push(de);
    }
    vals.sort_by(f64::total_cmp);
    let idx95 = ((n - 1) * 95) / 100;
    (sum / n as f64, vals[idx95])
}

#[inline]
fn srgb_to_linear(c: u8) -> f64 {
    let x = f64::from(c) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_u8_to_lab_d65(r: u8, g: u8, b: u8) -> (f64, f64, f64) {
    let rl = srgb_to_linear(r);
    let gl = srgb_to_linear(g);
    let bl = srgb_to_linear(b);

    // IEC 61966-2-1 sRGB to CIE XYZ (D65 reference white: Xn=0.95047, Yn=1.0, Zn=1.08883)
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;

    #[inline]
    fn f_lab(t: f64) -> f64 {
        const EPS: f64 = 216.0 / 24389.0;
        const KAPPA: f64 = 24389.0 / 27.0;
        if t > EPS {
            t.cbrt()
        } else {
            (KAPPA * t + 16.0) / 116.0
        }
    }

    let fx = f_lab(x);
    let fy = f_lab(y);
    let fz = f_lab(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// Exact Sharma, Wu & Dalal (2005) CIEDE2000 implementation (`kL = kC = kH = 1.0`).
#[must_use]
pub fn ciede2000_lab(lab1: (f64, f64, f64), lab2: (f64, f64, f64)) -> f64 {
    let (l1, a1, b1) = lab1;
    let (l2, a2, b2) = lab2;

    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let pow25_7 = 25.0f64.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + pow25_7)).sqrt());

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = a1p.hypot(b1);
    let c2p = a2p.hypot(b2);

    let hp = |ap: f64, b: f64| -> f64 {
        if ap == 0.0 && b == 0.0 {
            0.0
        } else {
            let deg = b.atan2(ap).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }
    };
    let h1p = hp(a1p, b1);
    let h2p = hp(a2p, b2);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;

    let (dhp, h_barp) = if c1p * c2p == 0.0 {
        (0.0, h1p + h2p)
    } else {
        let diff = h2p - h1p;
        let dhp = if diff.abs() <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        };
        let h_barp = if (h1p - h2p).abs() <= 180.0 {
            0.5 * (h1p + h2p)
        } else if (h1p + h2p) < 360.0 {
            0.5 * (h1p + h2p + 360.0)
        } else {
            0.5 * (h1p + h2p - 360.0)
        };
        (dhp, h_barp)
    };

    let d_big_hp = 2.0 * (c1p * c2p).sqrt() * (0.5 * dhp).to_radians().sin();
    let l_barp = 0.5 * (l1 + l2);
    let c_barp = 0.5 * (c1p + c2p);

    let t = 1.0 - 0.17 * (h_barp - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_barp).to_radians().cos()
        + 0.32 * (3.0 * h_barp + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_barp - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-((h_barp - 275.0) / 25.0).powi(2)).exp();
    let c_barp7 = c_barp.powi(7);
    let r_c = 2.0 * (c_barp7 / (c_barp7 + pow25_7)).sqrt();
    let l_term = (l_barp - 50.0).powi(2);
    let s_l = 1.0 + (0.015 * l_term) / (20.0 + l_term).sqrt();
    let s_c = 1.0 + 0.045 * c_barp;
    let s_h = 1.0 + 0.015 * c_barp * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let tl = dlp / s_l;
    let tc = dcp / s_c;
    let th = d_big_hp / s_h;
    (tl * tl + tc * tc + th * th + r_t * tc * th).sqrt()
}

/// Phase 0 clean-room gradient-contour banding proxy on 8-bit luma.
///
/// Measures the prevalence of isolated 1-to-3 LSB discrete stair-steps surrounded by
/// flat luma plateaus (higher values indicate stronger contour banding).
#[must_use]
pub fn estimate_cambi_proxy_rgb8(rgb: &[u8], width: usize, height: usize) -> f64 {
    if width < 4 || height < 4 {
        return 0.0;
    }
    let (luma_px, _) = rgb.as_chunks::<3>();
    let luma: Vec<u8> = luma_px
        .iter()
        .map(|p| {
            let y = 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
            y.round().clamp(0.0, 255.0) as u8
        })
        .collect();

    let mut step_energy = 0.0f64;
    let mut smooth_pixels = 0usize;

    for y in 1..(height - 1) {
        let row = y * width;
        for x in 1..(width - 1) {
            let idx = row + x;
            let c = i16::from(luma[idx]);
            let left = i16::from(luma[idx - 1]);
            let right = i16::from(luma[idx + 1]);
            let up = i16::from(luma[idx - width]);
            let down = i16::from(luma[idx + width]);

            let max_local = (c - left)
                .abs()
                .max((c - right).abs())
                .max((c - up).abs())
                .max((c - down).abs());

            if max_local <= 3 {
                smooth_pixels += 1;
                if max_local >= 1 && ((left == c && right != c) || (up == c && down != c)) {
                    // Contour transition weighted higher in dark shadow bands
                    let dark_weight = 1.0 + (255.0 - f64::from(c)) / 255.0;
                    step_energy += dark_weight * f64::from(max_local);
                }
            }
        }
    }

    if smooth_pixels == 0 {
        0.0
    } else {
        (step_energy / smooth_pixels as f64) * 100.0
    }
}

/// Computes Bjontegaard-Delta Rate (%) using Fritsch-Carlson monotonic cubic Hermite
/// interpolation (PCHIP) over the overlapping metric range.
///
/// Input curves are `(bpp, metric)`. Negative output indicates bitrate savings by `test`
/// relative to `anchor` at matched perceptual quality.
pub fn bd_rate(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> Result<f64, MetricError> {
    let prep = |pts: &[(f64, f64)]| -> Result<Vec<(f64, f64)>, MetricError> {
        let mut clean: Vec<(f64, f64)> = pts
            .iter()
            .filter(|&&(bpp, m)| bpp > 0.0 && bpp.is_finite() && m.is_finite())
            .map(|&(bpp, m)| (m, bpp.log10()))
            .collect();
        clean.sort_by(|a, b| a.0.total_cmp(&b.0));
        clean.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-12);
        if clean.len() < 2 {
            return Err(MetricError::InsufficientOverlap);
        }
        Ok(clean)
    };

    let a = prep(anchor)?;
    let b = prep(test)?;
    let low = a[0].0.max(b[0].0);
    let high = a[a.len() - 1].0.min(b[b.len() - 1].0);
    if high <= low {
        return Err(MetricError::InsufficientOverlap);
    }

    let int_a = integrate_pchip(&a, low, high);
    let int_b = integrate_pchip(&b, low, high);
    let avg_diff = (int_b - int_a) / (high - low);
    Ok((10.0f64.powf(avg_diff) - 1.0) * 100.0)
}

fn pchip_slopes(pts: &[(f64, f64)]) -> Vec<f64> {
    let n = pts.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let dx = pts[i + 1].0 - pts[i].0;
        let dy = pts[i + 1].1 - pts[i].1;
        h.push(dx);
        delta.push(dy / dx);
    }

    let mut d = vec![0.0; n];
    for i in 1..(n - 1) {
        if delta[i - 1] * delta[i] > 0.0 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
    }

    if n == 2 {
        d[0] = delta[0];
        d[1] = delta[0];
        return d;
    }

    let endpoint = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
        let val = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if val * d0 <= 0.0 {
            0.0
        } else if d0 * d1 <= 0.0 && val.abs() > 3.0 * d0.abs() {
            3.0 * d0
        } else {
            val
        }
    };
    d[0] = endpoint(h[0], h[1], delta[0], delta[1]);
    d[n - 1] = endpoint(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
    d
}

fn integrate_pchip(pts: &[(f64, f64)], low: f64, high: f64) -> f64 {
    // 4-point Gauss-Legendre nodes/weights on [-1, 1] (exact up to degree 7, exact for cubics)
    const GL_NODES: [f64; 4] = [
        -0.8611363115940526,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ];
    const GL_WEIGHTS: [f64; 4] = [
        0.3478548451374538,
        0.6521451548625461,
        0.6521451548625461,
        0.3478548451374538,
    ];

    let slopes = pchip_slopes(pts);
    let mut sum = 0.0;
    for i in 0..(pts.len() - 1) {
        let x0 = pts[i].0;
        let x1 = pts[i + 1].0;
        let seg_low = low.max(x0);
        let seg_high = high.min(x1);
        if seg_high <= seg_low {
            continue;
        }
        let h = x1 - x0;
        let y0 = pts[i].1;
        let y1 = pts[i + 1].1;
        let d0 = slopes[i];
        let d1 = slopes[i + 1];

        let half = 0.5 * (seg_high - seg_low);
        let mid = 0.5 * (seg_high + seg_low);
        for (&node, &weight) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
            let x = mid + half * node;
            let t = (x - x0) / h;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            let y = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1;
            sum += half * weight * y;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ciede2000_matches_sharma_wu_dalal_2005_vectors() {
        let cases = [
            ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
            ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
            ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
            ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
            ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
        ];
        for (a, b, expected) in cases {
            let got = ciede2000_lab(a, b);
            assert!(
                (got - expected).abs() < 1e-4,
                "ciede2000 mismatch: got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn bd_rate_measures_exact_rate_reduction() {
        let anchor = [(0.5, 50.0), (1.0, 68.0), (1.5, 78.0), (2.0, 84.0)];
        let test_minus_20pct: Vec<(f64, f64)> =
            anchor.iter().map(|&(bpp, m)| (bpp * 0.80, m)).collect();
        let delta = bd_rate(&anchor, &test_minus_20pct).expect("bd_rate");
        assert!((delta - (-20.0)).abs() < 1e-6, "got {delta}");
    }
}
