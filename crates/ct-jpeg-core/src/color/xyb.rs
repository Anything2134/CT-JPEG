//! Scaled perceptual XYB opponent color space and compact ICC v4.3 `mAB ` profile (Section 4.1.5).
//!
//! Replaces the coarse 20.5 KB `mft2` 15x15x15 3D CLUT with an exact ~2.1 KB ICC v4.3 `lutAToBType`
//! (`2x2x2` affine CLUT + `256`-entry 1D cube `M_curves` + `3x3` D50 matrix with offset), cutting
//! ICC overhead by ~10x while eliminating cubic 3D interpolation error.

use std::sync::LazyLock;

use crate::color::sharpyuv::srgb_to_linear_01;
use crate::color::{ImagePlanesF32, ResolvedSubsampling, pad_plane_replicate};

const OPSIN_BIAS: f32 = 0.003_793_073;
const CUBE_BIAS: f32 = 0.155_954_2; // cbrt(0.003793073)

const X_MIN: f32 = -0.032;
const X_RANGE: f32 = 0.064;
const Y_RANGE: f32 = 0.860;
const B_MIN: f32 = -0.250;
const B_RANGE: f32 = 0.680;

// Covers all 8 corners of scaled XYB cube strictly inside (0, 1) without clamping
const S_MIN: f64 = -0.10;
const S_SPAN: f64 = 1.60;
const L_MAX: f64 = 3.40;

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

fn push_s15_fixed16(out: &mut Vec<u8>, val: f64) {
    let fixed = (val * 65_536.0).round() as i32;
    out.extend_from_slice(&fixed.to_be_bytes());
}

fn push_identity_curv(out: &mut Vec<u8>) {
    out.extend_from_slice(b"curv");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&0u32.to_be_bytes());
}

fn push_cube_m_curv(out: &mut Vec<u8>) {
    const N: usize = 256;
    out.extend_from_slice(b"curv");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(N as u32).to_be_bytes());
    let inv = 1.0 / ((N - 1) as f64);
    for i in 0..N {
        let u = (i as f64) * inv;
        let p = u * S_SPAN + S_MIN;
        let v = (p.max(0.0).powi(3) / L_MAX).clamp(0.0, 1.0);
        let q = (v * 65_535.0).round() as u16;
        out.extend_from_slice(&q.to_be_bytes());
    }
}

fn build_lut_a_to_b_tag() -> Vec<u8> {
    // Combined matrix: LMS -> Linear sRGB -> Bradford-adapted CIE XYZ D50
    const M_INV: [[f64; 3]; 3] = [
        [11.031_566_9, -9.866_943_8, -0.164_623_1],
        [-3.254_147_4, 4.418_770_5, -0.164_623_1],
        [-3.658_851_4, 2.712_922_3, 1.945_929_1],
    ];
    const M_SRGB_D50: [[f64; 3]; 3] = [
        [0.436_074_7, 0.385_064_9, 0.143_080_4],
        [0.222_504_5, 0.716_878_6, 0.060_616_9],
        [0.013_932_2, 0.097_104_5, 0.714_173_3],
    ];
    const PCS_SCALE: f64 = 65_535.0 / 32_768.0;

    let mut m_comb = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m_comb[r][c] = M_SRGB_D50[r][0] * M_INV[0][c]
                + M_SRGB_D50[r][1] * M_INV[1][c]
                + M_SRGB_D50[r][2] * M_INV[2][c];
        }
    }

    // Offsets inside the mAB header (4-byte aligned):
    // B_curves (36B) @ 32, Matrix (48B) @ 68, M_curves (3*524=1572B) @ 116,
    // CLUT 2x2x2 (68B) @ 1688, A_curves (36B) @ 1756 -> total 1792B
    const B_OFF: u32 = 32;
    const MAT_OFF: u32 = 68;
    const M_OFF: u32 = 116;
    const CLUT_OFF: u32 = 1688;
    const A_OFF: u32 = 1756;

    let mut tag = Vec::with_capacity(1792);
    tag.extend_from_slice(b"mAB ");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    tag.push(3); // input channels
    tag.push(3); // output channels
    tag.extend_from_slice(&[0, 0]); // padding
    tag.extend_from_slice(&B_OFF.to_be_bytes());
    tag.extend_from_slice(&MAT_OFF.to_be_bytes());
    tag.extend_from_slice(&M_OFF.to_be_bytes());
    tag.extend_from_slice(&CLUT_OFF.to_be_bytes());
    tag.extend_from_slice(&A_OFF.to_be_bytes());

    // B_curves: 3 identity curves (3 * 12 = 36 bytes)
    debug_assert_eq!(tag.len() as u32, B_OFF);
    for _ in 0..3 {
        push_identity_curv(&mut tag);
    }

    // Matrix 3x3 + 3 additive offsets (12 * 4 = 48 bytes)
    debug_assert_eq!(tag.len() as u32, MAT_OFF);
    for row in &m_comb {
        for &val in row {
            push_s15_fixed16(&mut tag, val * L_MAX / PCS_SCALE);
        }
    }
    let b0 = f64::from(OPSIN_BIAS);
    for row in &m_comb {
        let row_sum = row[0] + row[1] + row[2];
        push_s15_fixed16(&mut tag, -b0 * row_sum / PCS_SCALE);
    }

    // M_curves: 3 exact 256-entry 1D cube curves (3 * 524 = 1572 bytes)
    debug_assert_eq!(tag.len() as u32, M_OFF);
    for _ in 0..3 {
        push_cube_m_curv(&mut tag);
    }

    // CLUT: 2x2x2 exact affine transform from scaled XYB to normalized (lp+c0, mp+c0, sp+c0)
    debug_assert_eq!(tag.len() as u32, CLUT_OFF);
    let mut dims = [0u8; 16];
    dims[0] = 2;
    dims[1] = 2;
    dims[2] = 2;
    tag.extend_from_slice(&dims);
    tag.push(2); // 16-bit integer CLUT precision
    tag.extend_from_slice(&[0, 0, 0]);

    let c0 = f64::from(CUBE_BIAS);
    for ix in 0..2 {
        let x = f64::from(X_MIN) + (ix as f64) * f64::from(X_RANGE);
        for iy in 0..2 {
            let y = (iy as f64) * f64::from(Y_RANGE);
            for ib in 0..2 {
                let b_opp = f64::from(B_MIN) + (ib as f64) * f64::from(B_RANGE);
                let lms_p = [y + x + c0, y - x + c0, y + b_opp + c0];
                for &val in &lms_p {
                    let u = ((val - S_MIN) / S_SPAN).clamp(0.0, 1.0);
                    let q = (u * 65_535.0).round() as u16;
                    tag.extend_from_slice(&q.to_be_bytes());
                }
            }
        }
    }

    // A_curves: 3 identity curves (3 * 12 = 36 bytes)
    debug_assert_eq!(tag.len() as u32, A_OFF);
    for _ in 0..3 {
        push_identity_curv(&mut tag);
    }

    debug_assert_eq!(tag.len(), 1792);
    tag
}

fn build_mluc_tag(text: &str) -> Vec<u8> {
    let utf16_len = (text.len() * 2) as u32;
    let mut tag = Vec::with_capacity(32 + text.len() * 2);
    tag.extend_from_slice(b"mluc");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    tag.extend_from_slice(&1u32.to_be_bytes()); // record count
    tag.extend_from_slice(&12u32.to_be_bytes()); // record size
    tag.extend_from_slice(b"enUS");
    tag.extend_from_slice(&utf16_len.to_be_bytes());
    tag.extend_from_slice(&28u32.to_be_bytes());
    for byte in text.bytes() {
        tag.push(0);
        tag.push(byte);
    }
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
        (b"desc", build_mluc_tag("CT-JPEG XYB")),
        (b"cprt", build_mluc_tag("Apache-2.0")),
        (b"wtpt", build_xyz_tag(0.964_2, 1.0, 0.824_9)),
        (b"A2B0", build_lut_a_to_b_tag()),
    ];

    let tag_count = tags.len() as u32;
    let data_start = 128usize + 4 + (tags.len() * 12);
    let total_size: usize = data_start + tags.iter().map(|(_, d)| d.len()).sum::<usize>();

    let mut icc = vec![0u8; 128];
    icc[0..4].copy_from_slice(&(total_size as u32).to_be_bytes());
    icc[8..12].copy_from_slice(&0x0430_0000u32.to_be_bytes()); // ICC v4.3.0
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[24..26].copy_from_slice(&2026u16.to_be_bytes());
    icc[26..28].copy_from_slice(&1u16.to_be_bytes());
    icc[28..30].copy_from_slice(&1u16.to_be_bytes());
    icc[36..40].copy_from_slice(b"acsp");
    icc[64..68].copy_from_slice(&1u32.to_be_bytes()); // Relative colorimetric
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

/// Returns the compact ~2.1 KB ICC v4.3 `mAB ` profile describing CT-JPEG's scaled XYB space.
#[must_use]
pub fn xyb_icc_profile() -> &'static [u8] {
    &XYB_ICC_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xyb_icc_v4_mab_profile_is_compact_and_well_formed() {
        let icc = xyb_icc_profile();
        assert_eq!(&icc[36..40], b"acsp");
        assert!(
            icc.len() < 3_000,
            "expected compact <3KB ICC, got {}",
            icc.len()
        );

        let r = [0.0f32, 255.0, 255.0, 0.0, 0.0];
        let g = [0.0f32, 255.0, 0.0, 255.0, 0.0];
        let b = [0.0f32, 255.0, 0.0, 0.0, 255.0];
        let planes = srgb_to_xyb_planes(5, 1, (&r, &g, &b));
        assert_eq!(planes.planes.len(), 3);
        assert!(
            planes.planes[0].data[..5]
                .iter()
                .all(|&v| (0.0..=255.0).contains(&v))
        );

        // Verify all 8 corners of scaled XYB cube sit strictly inside (S_MIN, S_MIN + S_SPAN)
        let c0 = f64::from(CUBE_BIAS);
        for ix in 0..2 {
            let x = f64::from(X_MIN) + (ix as f64) * f64::from(X_RANGE);
            for iy in 0..2 {
                let y = (iy as f64) * f64::from(Y_RANGE);
                for ib in 0..2 {
                    let b_opp = f64::from(B_MIN) + (ib as f64) * f64::from(B_RANGE);
                    for val in [y + x + c0, y - x + c0, y + b_opp + c0] {
                        let u = (val - S_MIN) / S_SPAN;
                        assert!(
                            u > 0.0 && u < 1.0,
                            "CLUT corner clipped: val={val}, u={u}"
                        );
                    }
                }
            }
        }
        assert!(
            (S_MIN + S_SPAN).powi(3) <= L_MAX,
            "M_curve upper bound exceeds L_MAX"
        );
    }
}
