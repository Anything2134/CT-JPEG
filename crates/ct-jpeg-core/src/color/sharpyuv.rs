//! Linear-light Sharp YUV downsampling (4:2:0 and 4:2:2) and SIMD color kernels.
//!
//! Uses L1-resident 1025-entry piecewise-linear sRGB/Linear LUTs and rayon parallel
//! pixel chunks for high throughput while maintaining strict bit-exact determinism.

use std::sync::LazyLock;

use archmage::prelude::*;
use rayon::prelude::*;

const LUT_N: usize = 1024;

static SRGB_TO_LIN_LUT: LazyLock<[f32; LUT_N + 1]> = LazyLock::new(|| {
    let mut lut = [0.0f32; LUT_N + 1];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = (i as f32) / (LUT_N as f32);
        *slot = if x <= 0.040_45 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
});

static LIN_TO_SRGB_LUT: LazyLock<[f32; LUT_N + 1]> = LazyLock::new(|| {
    let mut lut = [0.0f32; LUT_N + 1];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = (i as f32) / (LUT_N as f32);
        *slot = if x <= 0.003_130_8 {
            x * 12.92
        } else {
            1.055 * x.powf(0.416_666_7) - 0.055
        };
    }
    lut
});

#[inline]
pub fn srgb_to_linear_01(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.040_45 {
        return x * (1.0 / 12.92);
    }
    let scaled = x * (LUT_N as f32);
    let idx = (scaled as usize).min(LUT_N - 1);
    let frac = scaled - (idx as f32);
    let a = SRGB_TO_LIN_LUT[idx];
    a + (SRGB_TO_LIN_LUT[idx + 1] - a) * frac
}

#[inline]
pub fn linear_to_srgb_01(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        return x * 12.92;
    }
    let scaled = x * (LUT_N as f32);
    let idx = (scaled as usize).min(LUT_N - 1);
    let frac = scaled - (idx as f32);
    let a = LIN_TO_SRGB_LUT[idx];
    a + (LIN_TO_SRGB_LUT[idx + 1] - a) * frac
}

/// Scalar oracle for full-range BT.601 RGB `[0..255]` -> YCbCr `[0..255]`.
pub fn rgb_to_ycbcr_scalar(r: &[f32], g: &[f32], b: &[f32], out: [&mut [f32]; 3]) {
    let [y_out, cb_out, cr_out] = out;
    for i in 0..r.len() {
        let rv = r[i];
        let gv = g[i];
        let bv = b[i];
        y_out[i] = 0.299 * rv + 0.587 * gv + 0.114 * bv;
        cb_out[i] = 128.0 - 0.168_735_9 * rv - 0.331_264_1 * gv + 0.5 * bv;
        cr_out[i] = 128.0 + 0.5 * rv - 0.418_687_6 * gv - 0.081_312_4 * bv;
    }
}

#[attune(_*_t, define(f32x8))]
fn rgb_to_ycbcr_simd_impl(token: Token, r: &[f32], g: &[f32], b: &[f32], out: [&mut [f32]; 3]) {
    let [y_out, cb_out, cr_out] = out;
    let (rc, rt) = r.as_chunks::<8>();
    let (gc, gt) = g.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    let (yc, yt) = y_out.as_chunks_mut::<8>();
    let (cbc, cbt) = cb_out.as_chunks_mut::<8>();
    let (crc, crt) = cr_out.as_chunks_mut::<8>();

    let c_yr = f32x8::splat_t(token, 0.299);
    let c_yg = f32x8::splat_t(token, 0.587);
    let c_yb = f32x8::splat_t(token, 0.114);
    let c_cbr = f32x8::splat_t(token, -0.168_735_9);
    let c_cbg = f32x8::splat_t(token, -0.331_264_1);
    let c_half = f32x8::splat_t(token, 0.5);
    let c_crg = f32x8::splat_t(token, -0.418_687_6);
    let c_crb = f32x8::splat_t(token, -0.081_312_4);
    let c_128 = f32x8::splat_t(token, 128.0);

    for i in 0..rc.len() {
        let rv = f32x8::load_t(token, &rc[i]);
        let gv = f32x8::load_t(token, &gc[i]);
        let bv = f32x8::load_t(token, &bc[i]);

        (c_yr * rv + c_yg * gv + c_yb * bv).store(&mut yc[i]);
        (c_128 + c_cbr * rv + c_cbg * gv + c_half * bv).store(&mut cbc[i]);
        (c_128 + c_half * rv + c_crg * gv + c_crb * bv).store(&mut crc[i]);
    }
    rgb_to_ycbcr_scalar(rt, gt, bt, [yt, cbt, crt]);
}

/// Converts planar RGB `[0..255]` into YCbCr `[0..255]` using AVX2/NEON SIMD.
pub fn rgb_to_ycbcr_planes(r: &[f32], g: &[f32], b: &[f32], out: [&mut [f32]; 3]) {
    attuned!(rgb_to_ycbcr_simd_impl(r, g, b, out));
}

#[attune(_*_t, define(f32x8))]
fn ycbcr_to_rgb_simd_impl(token: Token, y: &[f32], cb: &[f32], cr: &[f32], out: [&mut [f32]; 3]) {
    let [r_out, g_out, b_out] = out;
    let (yc, yt) = y.as_chunks::<8>();
    let (cbc, cbt) = cb.as_chunks::<8>();
    let (crc, crt) = cr.as_chunks::<8>();
    let (rc, rt) = r_out.as_chunks_mut::<8>();
    let (gc, gt) = g_out.as_chunks_mut::<8>();
    let (bc, bt) = b_out.as_chunks_mut::<8>();

    let c_128 = f32x8::splat_t(token, 128.0);
    let c_rv = f32x8::splat_t(token, 1.402);
    let c_gu = f32x8::splat_t(token, -0.344_136_3);
    let c_gv = f32x8::splat_t(token, -0.714_136_3);
    let c_bu = f32x8::splat_t(token, 1.772);

    for i in 0..yc.len() {
        let yv = f32x8::load_t(token, &yc[i]);
        let u = f32x8::load_t(token, &cbc[i]) - c_128;
        let v = f32x8::load_t(token, &crc[i]) - c_128;

        (yv + c_rv * v).store(&mut rc[i]);
        (yv + c_gu * u + c_gv * v).store(&mut gc[i]);
        (yv + c_bu * u).store(&mut bc[i]);
    }
    for i in 0..yt.len() {
        let yv = yt[i];
        let u = cbt[i] - 128.0;
        let v = crt[i] - 128.0;
        rt[i] = yv + 1.402 * v;
        gt[i] = yv - 0.344_136_3 * u - 0.714_136_3 * v;
        bt[i] = yv + 1.772 * u;
    }
}

fn upsample_h2(src: &[f32], cw: usize, w: usize, _h: usize, dst: &mut [f32]) {
    dst.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
        let srow = &src[y * cw..(y + 1) * cw];
        for (x, slot) in drow.iter_mut().enumerate() {
            let cx = x / 2;
            if (x & 1) == 0 {
                let left = cx.saturating_sub(1);
                *slot = 0.75 * srow[cx] + 0.25 * srow[left];
            } else {
                let right = (cx + 1).min(cw - 1);
                *slot = 0.75 * srow[cx] + 0.25 * srow[right];
            }
        }
    });
}

fn upsample_h2v2(src: &[f32], cw: usize, ch: usize, w: usize, h: usize, dst: &mut [f32]) {
    let _ = h;
    dst.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
        let cy = y / 2;
        let cy_nb = if (y & 1) == 0 {
            cy.saturating_sub(1)
        } else {
            (cy + 1).min(ch - 1)
        };
        let s0 = &src[cy * cw..(cy + 1) * cw];
        let s1 = &src[cy_nb * cw..(cy_nb + 1) * cw];
        for (x, slot) in drow.iter_mut().enumerate() {
            let cx = x / 2;
            let cx_nb = if (x & 1) == 0 {
                cx.saturating_sub(1)
            } else {
                (cx + 1).min(cw - 1)
            };
            let h0 = 0.75 * s0[cx] + 0.25 * s0[cx_nb];
            let h1 = 0.75 * s1[cx] + 0.25 * s1[cx_nb];
            *slot = 0.75 * h0 + 0.25 * h1;
        }
    });
}

pub fn downsample_box_h2(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let cw = w.div_ceil(2);
    let mut out = vec![0.0f32; cw * h];
    out.par_chunks_mut(cw).enumerate().for_each(|(y, out_row)| {
        let row = &src[y * w..(y + 1) * w];
        for (cx, slot) in out_row.iter_mut().enumerate() {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(w - 1);
            *slot = 0.5 * (row[x0] + row[x1]);
        }
    });
    out
}

pub fn downsample_box_h2v2(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut out = vec![0.0f32; cw * ch];
    out.par_chunks_mut(cw)
        .enumerate()
        .for_each(|(cy, out_row)| {
            let y0 = cy * 2;
            let y1 = (y0 + 1).min(h - 1);
            let r0 = &src[y0 * w..(y0 + 1) * w];
            let r1 = &src[y1 * w..(y1 + 1) * w];
            for (cx, slot) in out_row.iter_mut().enumerate() {
                let x0 = cx * 2;
                let x1 = (x0 + 1).min(w - 1);
                *slot = 0.25 * (r0[x0] + r0[x1] + r1[x0] + r1[x1]);
            }
        });
    out
}

/// Runs 4 iterations of linear-light Sharp YUV optimization for 4:2:0 or 4:2:2.
///
/// Updates `y_plane` in-place and returns optimized `(cb_sub, cr_sub)`.
pub fn sharp_yuv_subsampled(
    rgb: (&[f32], &[f32], &[f32]),
    y_plane: &mut [f32],
    chroma_full: (&[f32], &[f32]),
    w: usize,
    h: usize,
    vertical_sub: bool,
) -> (Vec<f32>, Vec<f32>) {
    let (r_src, g_src, b_src) = rgb;
    let (cb_orig, cr_orig) = chroma_full;
    let cw = w.div_ceil(2);
    let ch = if vertical_sub { h.div_ceil(2) } else { h };
    let n = w * h;

    // Warm LazyLock tables once before parallel dispatch
    let _ = LazyLock::force(&SRGB_TO_LIN_LUT);
    let _ = LazyLock::force(&LIN_TO_SRGB_LUT);

    let inv_255 = 1.0 / 255.0;
    let mut target_lin_y = vec![0.0f32; n];
    const CHUNK: usize = 8192;
    target_lin_y
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(cidx, dst)| {
            let base = cidx * CHUNK;
            for (k, slot) in dst.iter_mut().enumerate() {
                let i = base + k;
                let rl = srgb_to_linear_01(r_src[i] * inv_255);
                let gl = srgb_to_linear_01(g_src[i] * inv_255);
                let bl = srgb_to_linear_01(b_src[i] * inv_255);
                *slot = (0.2126 * rl + 0.7152 * gl + 0.0722 * bl).clamp(0.0, 1.0);
            }
        });

    let mut cb_sub = if vertical_sub {
        downsample_box_h2v2(cb_orig, w, h)
    } else {
        downsample_box_h2(cb_orig, w, h)
    };
    let mut cr_sub = if vertical_sub {
        downsample_box_h2v2(cr_orig, w, h)
    } else {
        downsample_box_h2(cr_orig, w, h)
    };

    let mut cb_up = vec![0.0f32; n];
    let mut cr_up = vec![0.0f32; n];
    let mut r_rec = vec![0.0f32; n];
    let mut g_rec = vec![0.0f32; n];
    let mut b_rec = vec![0.0f32; n];
    let mut d_cb_full = vec![0.0f32; n];
    let mut d_cr_full = vec![0.0f32; n];

    const ITERS: usize = 4;
    for iter in 0..ITERS {
        if vertical_sub {
            upsample_h2v2(&cb_sub, cw, ch, w, h, &mut cb_up);
            upsample_h2v2(&cr_sub, cw, ch, w, h, &mut cr_up);
        } else {
            upsample_h2(&cb_sub, cw, w, h, &mut cb_up);
            upsample_h2(&cr_sub, cw, w, h, &mut cr_up);
        }

        attuned!(ycbcr_to_rgb_simd_impl(
            y_plane,
            &cb_up,
            &cr_up,
            [&mut r_rec, &mut g_rec, &mut b_rec]
        ));

        y_plane
            .par_chunks_mut(CHUNK)
            .zip(d_cb_full.par_chunks_mut(CHUNK))
            .zip(d_cr_full.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(cidx, ((yc, dcbc), dcrc))| {
                let base = cidx * CHUNK;
                for k in 0..yc.len() {
                    let i = base + k;
                    let rr = r_rec[i].clamp(0.0, 255.0);
                    let gr = g_rec[i].clamp(0.0, 255.0);
                    let br = b_rec[i].clamp(0.0, 255.0);

                    let rec_lin_y = 0.2126 * srgb_to_linear_01(rr * inv_255)
                        + 0.7152 * srgb_to_linear_01(gr * inv_255)
                        + 0.0722 * srgb_to_linear_01(br * inv_255);
                    let err_lin = target_lin_y[i] - rec_lin_y;
                    let cur_y_lin = srgb_to_linear_01(yc[k] * inv_255);
                    let next_y_lin = (cur_y_lin + 0.80 * err_lin).clamp(0.0, 1.0);
                    yc[k] = (linear_to_srgb_01(next_y_lin) * 255.0).clamp(0.0, 255.0);

                    let dr = r_src[i] - rr;
                    let dg = g_src[i] - gr;
                    let db = b_src[i] - br;
                    dcbc[k] = -0.168_735_9 * dr - 0.331_264_1 * dg + 0.5 * db;
                    dcrc[k] = 0.5 * dr - 0.418_687_6 * dg - 0.081_312_4 * db;
                }
            });

        if iter + 1 < ITERS {
            let (dcb_sub, dcr_sub) = if vertical_sub {
                (
                    downsample_box_h2v2(&d_cb_full, w, h),
                    downsample_box_h2v2(&d_cr_full, w, h),
                )
            } else {
                (
                    downsample_box_h2(&d_cb_full, w, h),
                    downsample_box_h2(&d_cr_full, w, h),
                )
            };
            for idx in 0..cb_sub.len() {
                cb_sub[idx] = (cb_sub[idx] + 0.65 * dcb_sub[idx]).clamp(0.0, 255.0);
                cr_sub[idx] = (cr_sub[idx] + 0.65 * dcr_sub[idx]).clamp(0.0, 255.0);
            }
        }
    }

    (cb_sub, cr_sub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

    #[test]
    fn check_simd_rgb_to_ycbcr_matches_scalar_oracle() {
        let len = 37usize;
        let r: Vec<f32> = (0..len).map(|i| ((i * 17) % 256) as f32).collect();
        let g: Vec<f32> = (0..len).map(|i| ((i * 31 + 9) % 256) as f32).collect();
        let b: Vec<f32> = (0..len).map(|i| ((i * 53 + 21) % 256) as f32).collect();

        let (mut y_ref, mut cb_ref, mut cr_ref) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
        rgb_to_ycbcr_scalar(&r, &g, &b, [&mut y_ref, &mut cb_ref, &mut cr_ref]);

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let (mut y_s, mut cb_s, mut cr_s) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
            rgb_to_ycbcr_planes(&r, &g, &b, [&mut y_s, &mut cb_s, &mut cr_s]);
            for i in 0..len {
                assert!(
                    (y_ref[i] - y_s[i]).abs() < 1e-3,
                    "Y mismatch at {i} ({perm})"
                );
                assert!(
                    (cb_ref[i] - cb_s[i]).abs() < 1e-3,
                    "Cb mismatch at {i} ({perm})"
                );
                assert!(
                    (cr_ref[i] - cr_s[i]).abs() < 1e-3,
                    "Cr mismatch at {i} ({perm})"
                );
            }
        });
        eprintln!("YCbCr SIMD permutation report: {report}");
    }
}
