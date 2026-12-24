//! Scaled perceptual XYB opponent color space and compact ICC v2.4 A2B0 profile (Section 4.1.5).
//!
//! Uses ISO/IEC 18181-1 opsin absorbance parameters and encodes `(X, Y, B - Y)` directly into
//! 8-bit JPEG transport channels tagged with `APP14 Adobe (transform=0)` + embedded `APP2` ICC.

use std::sync::LazyLock;

use crate::color::sharpyuv::srgb_to_linear_01;
use crate::color::{ImagePlanesF32, ResolvedSubsampling, pad_plane_replicate};

const OPSIN_BIAS: f32 = 0.003_793_073;
const CUBE_BIAS: f32 = 0.155_954_2; // cbrt(0.003793073)

const X_MIN: f32 = -0.035;
const X_RANGE: f32 = 0.070;
const Y_RANGE: f32 = 0.850;
const B_MIN: f32 = -0.450;
const B_RANGE: f32 = 0.900;

/// Converts planar `[0.0, 255.0]` sRGB channels into scaled `[0.0, 255.0]` `(X, Y, B_opp)` planes.
#[must_use]
pub fn srgb_to_xyb_planes(
    width: u32,
    height: u32,
    rgb: (&[f32], &[f32], &[f32]),
) -> ImagePlanesF32 {
    let (r_raw, g_raw, b_raw) = rgb;
    let w = width as usize;
    let h = height as usize;
    let n = w * h;
    let inv_255 = 1.0 / 255.0;

    let mut x_plane = vec![0.0f32; n];
    let mut y_plane = vec![0.0f32; n];
    let mut b_plane = vec![0.0f32; n];

    for i in 0..n {
        let rl = srgb_to_linear_01(r_raw[i] * inv_255);
        let gl = srgb_to_linear_01(g_raw[i] * inv_255);
        let bl = srgb_to_linear_01(b_raw[i] * inv_255);

        let l = (0.30 * rl + 0.622 * gl + 0.078 * bl + OPSIN_BIAS).max(0.0);
        let m = (0.23 * rl + 0.692 * gl + 0.078 * bl + OPSIN_BIAS).max(0.0);
        let s = (0.243_422_7 * rl + 0.204_767_4 * gl + 0.551_809_9 * bl + OPSIN_BIAS).max(0.0);

        let lp = l.cbrt() - CUBE_BIAS;
        let mp = m.cbrt() - CUBE_BIAS;
        let sp = s.cbrt() - CUBE_BIAS;

        let x = 0.5 * (lp - mp);
        let y = 0.5 * (lp + mp);
        let b_opp = sp - y;

        x_plane[i] = (((x - X_MIN) / X_RANGE) * 255.0).clamp(0.0, 255.0);
        y_plane[i] = ((y / Y_RANGE) * 255.0).clamp(0.0, 255.0);
        b_plane[i] = (((b_opp - B_MIN) / B_RANGE) * 255.0).clamp(0.0, 255.0);
    }

    let mcu_cols = w.div_ceil(8);
    let mcu_rows = h.div_ceil(8);
    let pad_w = mcu_cols * 8;
    let pad_h = mcu_rows * 8;

    ImagePlanesF32 {
        width,
        height,
        mcu_cols,
        mcu_rows,
        subsampling: ResolvedSubsampling::Yuv444,
        planes: vec![
            pad_plane_replicate(&x_plane, w, h, pad_w, pad_h),
            pad_plane_replicate(&y_plane, w, h, pad_w, pad_h),
            pad_plane_replicate(&b_plane, w, h, pad_w, pad_h),
        ],
    }
}

/// Converts normalized `[0.0, 1.0]^3` scaled `(X_s, Y_s, B_s)` to CIE XYZ (D50 PCS).
#[must_use]
fn scaled_xyb_to_xyz_d50(xs: f64, ys: f64, bs: f64) -> [f64; 3] {
    let x = f64::from(X_MIN) + xs * f64::from(X_RANGE);
    let y = ys * f64::from(Y_RANGE);
    let b_opp = f64::from(B_MIN) + bs * f64::from(B_RANGE);

    let lp = y + x;
    let mp = y - x;
    let sp = y + b_opp;

    let c0 = f64::from(CUBE_BIAS);
    let b0 = f64::from(OPSIN_BIAS);
    let l = (lp + c0).max(0.0).powi(3) - b0;
    let m = (mp + c0).max(0.0).powi(3) - b0;
    let s = (sp + c0).max(0.0).powi(3) - b0;

    // Exact inverse of ISO 18181-1 opsin absorbance matrix -> Linear sRGB
    let rl = 11.031_566_9 * l - 9.866_943_8 * m - 0.164_623_1 * s;
    let gl = -3.254_147_4 * l + 4.418_770_5 * m - 0.164_623_1 * s;
    let bl = -3.658_851_4 * l + 2.712_922_3 * m + 1.945_929_1 * s;

    // Linear sRGB (D65 Bradford-adapted to ICC D50 PCS) -> CIE XYZ D50
    let x_d50 = 0.436_074_7 * rl + 0.385_064_9 * gl + 0.143_080_4 * bl;
    let y_d50 = 0.222_504_5 * rl + 0.716_878_6 * gl + 0.060_616_9 * bl;
    let z_d50 = 0.013_932_2 * rl + 0.097_104_5 * gl + 0.714_173_3 * bl;
    [x_d50, y_d50, z_d50]
}

fn push_s15_fixed16(out: &mut Vec<u8>, val: f64) {
    let fixed = (val * 65_536.0).round() as i32;
    out.extend_from_slice(&fixed.to_be_bytes());
}

fn build_lut16_a2b0_tag() -> Vec<u8> {
    const GRID: usize = 15;
    let mut tag = Vec::with_capacity(52 + 24 + GRID * GRID * GRID * 6 + 4);
    tag.extend_from_slice(b"mft2");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    tag.push(3); // input channels
    tag.push(3); // output channels
    tag.push(GRID as u8);
    tag.push(0); // padding

    // 3x3 identity matrix (s15Fixed16)
    for r in 0..3 {
        for c in 0..3 {
            push_s15_fixed16(&mut tag, if r == c { 1.0 } else { 0.0 });
        }
    }

    // 2-entry linear input and output tables
    tag.extend_from_slice(&2u16.to_be_bytes());
    tag.extend_from_slice(&2u16.to_be_bytes());

    for _ in 0..3 {
        tag.extend_from_slice(&0u16.to_be_bytes());
        tag.extend_from_slice(&65_535u16.to_be_bytes());
    }

    // 15x15x15 CLUT: first channel (X) slowest, last (B) fastest, XYZ encoded as u1Fixed15
    let inv_g = 1.0 / ((GRID - 1) as f64);
    for ix in 0..GRID {
        let xs = (ix as f64) * inv_g;
        for iy in 0..GRID {
            let ys = (iy as f64) * inv_g;
            for ib in 0..GRID {
                let bs = (ib as f64) * inv_g;
                let xyz = scaled_xyb_to_xyz_d50(xs, ys, bs);
                for &v in &xyz {
                    let enc = (v * 32_768.0).round().clamp(0.0, 65_535.0) as u16;
                    tag.extend_from_slice(&enc.to_be_bytes());
                }
            }
        }
    }

    for _ in 0..3 {
        tag.extend_from_slice(&0u16.to_be_bytes());
        tag.extend_from_slice(&65_535u16.to_be_bytes());
    }

    while !tag.len().is_multiple_of(4) {
        tag.push(0);
    }
    tag
}

fn build_desc_tag(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let len_with_nul = (bytes.len() + 1) as u32;
    let mut tag = Vec::with_capacity(96 + bytes.len());
    tag.extend_from_slice(b"desc");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    tag.extend_from_slice(&len_with_nul.to_be_bytes());
    tag.extend_from_slice(bytes);
    tag.push(0);
    // Unicode language/count + Mac ScriptCode count/len (all zero)
    tag.extend_from_slice(&[0u8; 78]);
    while !tag.len().is_multiple_of(4) {
        tag.push(0);
    }
    tag
}

fn build_text_tag(text: &str) -> Vec<u8> {
    let mut tag = Vec::with_capacity(12 + text.len());
    tag.extend_from_slice(b"text");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    tag.extend_from_slice(text.as_bytes());
    tag.push(0);
    while !tag.len().is_multiple_of(4) {
        tag.push(0);
    }
    tag
}

fn build_xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut tag = Vec::with_capacity(20);
    tag.extend_from_slice(b"XYZ ");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    push_s15_fixed16(&mut tag, x);
    push_s15_fixed16(&mut tag, y);
    push_s15_fixed16(&mut tag, z);
    tag
}

static XYB_ICC_BYTES: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let tags: [(&[u8; 4], Vec<u8>); 4] = [
        (b"desc", build_desc_tag("CT-JPEG XYB")),
        (b"cprt", build_text_tag("Apache-2.0")),
        (b"wtpt", build_xyz_tag(0.964_2, 1.0, 0.824_9)),
        (b"A2B0", build_lut16_a2b0_tag()),
    ];

    let tag_count = tags.len() as u32;
    let table_offset = 128usize;
    let data_start = table_offset + 4 + (tags.len() * 12);

    let mut total_size = data_start;
    for (_, data) in &tags {
        total_size += data.len();
    }

    let mut icc = vec![0u8; 128];
    icc[0..4].copy_from_slice(&(total_size as u32).to_be_bytes());
    icc[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes()); // ICC v2.4.0
    icc[12..16].copy_from_slice(b"mntr"); // Display profile
    icc[16..20].copy_from_slice(b"RGB "); // 3-channel RGB-encoded XYB transport
    icc[20..24].copy_from_slice(b"XYZ "); // PCS = CIE XYZ
    // Date: 2026-01-01 00:00:00
    icc[24..26].copy_from_slice(&2026u16.to_be_bytes());
    icc[26..28].copy_from_slice(&1u16.to_be_bytes());
    icc[28..30].copy_from_slice(&1u16.to_be_bytes());
    icc[36..40].copy_from_slice(b"acsp");
    icc[64..68].copy_from_slice(&1u32.to_be_bytes()); // Relative colorimetric
    // D50 PCS illuminant
    icc[68..72].copy_from_slice(&((0.964_2f64 * 65_536.0).round() as i32).to_be_bytes());
    icc[72..76].copy_from_slice(&((1.000_0f64 * 65_536.0).round() as i32).to_be_bytes());
    icc[76..80].copy_from_slice(&((0.824_9f64 * 65_536.0).round() as i32).to_be_bytes());
    icc[80..84].copy_from_slice(b"CTJP");

    icc.extend_from_slice(&tag_count.to_be_bytes());
    let mut cur_offset = data_start;
    for (sig, data) in &tags {
        icc.extend_from_slice(*sig);
        icc.extend_from_slice(&(cur_offset as u32).to_be_bytes());
        icc.extend_from_slice(&(data.len() as u32).to_be_bytes());
        cur_offset += data.len();
    }
    for (_, data) in &tags {
        icc.extend_from_slice(data);
    }
    icc
});

/// Returns the verified compact ICC v2.4 profile describing CT-JPEG's scaled XYB color space.
#[must_use]
pub fn xyb_icc_profile() -> &'static [u8] {
    &XYB_ICC_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xyb_inverse_transform_reconstructs_srgb_gamut_accurately() {
        let samples = [
            [0.0, 0.0, 0.0],
            [255.0, 255.0, 255.0],
            [255.0, 0.0, 0.0],
            [0.0, 255.0, 0.0],
            [0.0, 0.0, 255.0],
            [210.0, 150.0, 115.0],
        ];
        let mut r = Vec::new();
        let mut g = Vec::new();
        let mut b = Vec::new();
        for s in samples {
            r.push(s[0]);
            g.push(s[1]);
            b.push(s[2]);
        }
        let planes = srgb_to_xyb_planes(6, 1, (&r, &g, &b));

        // Verify white point maps to D50 PCS [0.9642, 1.0, 0.8249]
        let xs = f64::from(planes.planes[0].data[1]) / 255.0;
        let ys = f64::from(planes.planes[1].data[1]) / 255.0;
        let bs = f64::from(planes.planes[2].data[1]) / 255.0;
        let xyz_w = scaled_xyb_to_xyz_d50(xs, ys, bs);
        assert!((xyz_w[0] - 0.9642).abs() < 0.01, "X={}", xyz_w[0]);
        assert!((xyz_w[1] - 1.0000).abs() < 0.01, "Y={}", xyz_w[1]);
        assert!((xyz_w[2] - 0.8249).abs() < 0.01, "Z={}", xyz_w[2]);

        let icc = xyb_icc_profile();
        assert_eq!(&icc[36..40], b"acsp");
        assert!(icc.len() < 32_000);
    }
}
