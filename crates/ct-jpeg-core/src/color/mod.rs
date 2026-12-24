//! Native f32 color ingestion (8/16/f32/Gray), YCbCr transform, and Sharp YUV (Invariant I & VI).

pub mod auto_subsampling;
pub mod sharpyuv;
pub mod xyb;

use crate::SubsamplingMode;
use crate::prof::{Profiler, Stage};
use sharpyuv::{downsample_box_h2, downsample_box_h2v2, rgb_to_ycbcr_planes, sharp_yuv_subsampled};

/// Effective subsampling geometry after resolving `SubsamplingMode::Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedSubsampling {
    Gray,
    Yuv444,
    Yuv422,
    Yuv420,
}

impl ResolvedSubsampling {
    #[must_use]
    pub const fn luma_factors(self) -> (u8, u8) {
        match self {
            Self::Gray | Self::Yuv444 => (1, 1),
            Self::Yuv422 => (2, 1),
            Self::Yuv420 => (2, 2),
        }
    }
}

/// Padded f32 planar representation ready for 8x8 block extraction.
#[derive(Debug, Clone)]
pub struct PlaneF32 {
    pub data: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub padded_width: usize,
    pub padded_height: usize,
}

impl PlaneF32 {
    #[must_use]
    pub fn extract_block_shifted(&self, bx: usize, by: usize) -> [f32; 64] {
        let mut block = [0.0f32; 64];
        let x0 = bx * 8;
        let y0 = by * 8;
        for row in 0..8 {
            let src_start = (y0 + row) * self.padded_width + x0;
            let dst_start = row * 8;
            for col in 0..8 {
                block[dst_start + col] = self.data[src_start + col] - 128.0;
            }
        }
        block
    }

    #[must_use]
    pub const fn blocks_w(&self) -> usize {
        self.width.div_ceil(8)
    }

    #[must_use]
    pub const fn blocks_h(&self) -> usize {
        self.height.div_ceil(8)
    }
}

/// Full set of planar f32 components for encoding.
#[derive(Debug, Clone)]
pub struct ImagePlanesF32 {
    pub width: u32,
    pub height: u32,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    pub subsampling: ResolvedSubsampling,
    pub planes: Vec<PlaneF32>,
}

/// Resolves `SubsamplingMode::Auto` in Phase 1 (`Yuv420` default; Phase 4 adds edge-density 444).
#[must_use]
pub const fn resolve_subsampling(mode: SubsamplingMode) -> ResolvedSubsampling {
    match mode {
        SubsamplingMode::Auto | SubsamplingMode::Yuv420 => ResolvedSubsampling::Yuv420,
        SubsamplingMode::Yuv422 => ResolvedSubsampling::Yuv422,
        SubsamplingMode::Yuv444 => ResolvedSubsampling::Yuv444,
    }
}

pub(crate) fn pad_plane_replicate(
    src: &[f32],
    w: usize,
    h: usize,
    padded_w: usize,
    padded_h: usize,
) -> PlaneF32 {
    let mut data = vec![0.0f32; padded_w * padded_h];
    for y in 0..padded_h {
        let sy = y.min(h - 1);
        let dst_row = y * padded_w;
        let src_row = sy * w;
        data[dst_row..dst_row + w].copy_from_slice(&src[src_row..src_row + w]);
        if padded_w > w {
            let edge = src[src_row + w - 1];
            data[dst_row + w..dst_row + padded_w].fill(edge);
        }
    }
    PlaneF32 {
        data,
        width: w,
        height: h,
        padded_width: padded_w,
        padded_height: padded_h,
    }
}

/// Converts planar `[0.0, 255.0]` sRGB `f32` channels into YCbCr planes with optional Sharp YUV.
pub fn planar_srgb_to_ycbcr_planes(
    width: u32,
    height: u32,
    rgb: (&[f32], &[f32], &[f32]),
    subsampling: ResolvedSubsampling,
    use_sharp_yuv: bool,
    profiler: &mut Profiler,
) -> ImagePlanesF32 {
    let (r_raw, g_raw, b_raw) = rgb;
    let w = width as usize;
    let h = height as usize;
    let (h_samp, v_samp) = subsampling.luma_factors();
    let mcu_w = usize::from(h_samp) * 8;
    let mcu_h = usize::from(v_samp) * 8;
    let mcu_cols = w.div_ceil(mcu_w);
    let mcu_rows = h.div_ceil(mcu_h);
    let y_pad_w = mcu_cols * mcu_w;
    let y_pad_h = mcu_rows * mcu_h;

    let mut y_raw = vec![0.0f32; w * h];
    let mut cb_raw = vec![0.0f32; w * h];
    let mut cr_raw = vec![0.0f32; w * h];

    profiler.measure(Stage::Color, || {
        rgb_to_ycbcr_planes(r_raw, g_raw, b_raw, [&mut y_raw, &mut cb_raw, &mut cr_raw]);
    });

    let planes = match subsampling {
        ResolvedSubsampling::Gray => vec![pad_plane_replicate(&y_raw, w, h, y_pad_w, y_pad_h)],
        ResolvedSubsampling::Yuv444 => vec![
            pad_plane_replicate(&y_raw, w, h, y_pad_w, y_pad_h),
            pad_plane_replicate(&cb_raw, w, h, y_pad_w, y_pad_h),
            pad_plane_replicate(&cr_raw, w, h, y_pad_w, y_pad_h),
        ],
        ResolvedSubsampling::Yuv422 => {
            let cw = w.div_ceil(2);
            let c_pad_w = mcu_cols * 8;
            let (cb_sub, cr_sub) = if use_sharp_yuv {
                profiler.measure(Stage::SharpYuv, || {
                    sharp_yuv_subsampled(
                        (r_raw, g_raw, b_raw),
                        &mut y_raw,
                        (&cb_raw, &cr_raw),
                        w,
                        h,
                        false,
                    )
                })
            } else {
                (
                    downsample_box_h2(&cb_raw, w, h),
                    downsample_box_h2(&cr_raw, w, h),
                )
            };
            vec![
                pad_plane_replicate(&y_raw, w, h, y_pad_w, y_pad_h),
                pad_plane_replicate(&cb_sub, cw, h, c_pad_w, y_pad_h),
                pad_plane_replicate(&cr_sub, cw, h, c_pad_w, y_pad_h),
            ]
        }
        ResolvedSubsampling::Yuv420 => {
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            let c_pad_w = mcu_cols * 8;
            let c_pad_h = mcu_rows * 8;
            let (cb_sub, cr_sub) = if use_sharp_yuv {
                profiler.measure(Stage::SharpYuv, || {
                    sharp_yuv_subsampled(
                        (r_raw, g_raw, b_raw),
                        &mut y_raw,
                        (&cb_raw, &cr_raw),
                        w,
                        h,
                        true,
                    )
                })
            } else {
                (
                    downsample_box_h2v2(&cb_raw, w, h),
                    downsample_box_h2v2(&cr_raw, w, h),
                )
            };
            vec![
                pad_plane_replicate(&y_raw, w, h, y_pad_w, y_pad_h),
                pad_plane_replicate(&cb_sub, cw, ch, c_pad_w, c_pad_h),
                pad_plane_replicate(&cr_sub, cw, ch, c_pad_w, c_pad_h),
            ]
        }
    };

    ImagePlanesF32 {
        width,
        height,
        mcu_cols,
        mcu_rows,
        subsampling,
        planes,
    }
}

/// Converts packed 8-bit sRGB pixels into nominal `[0.0, 255.0]` planar f32 channels.
#[must_use]
pub fn unpack_rgb8_to_planar(rgb8: &[u8]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (px, _) = rgb8.as_chunks::<3>();
    let mut r = Vec::with_capacity(px.len());
    let mut g = Vec::with_capacity(px.len());
    let mut b = Vec::with_capacity(px.len());
    for &[r8, g8, b8] in px {
        r.push(f32::from(r8));
        g.push(f32::from(g8));
        b.push(f32::from(b8));
    }
    (r, g, b)
}

/// Converts packed 16-bit sRGB pixels directly into sub-LSB f32 `[0.0, 255.0]` without u8 truncation.
#[must_use]
pub fn unpack_rgb16_to_planar(rgb16: &[u16]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (px, _) = rgb16.as_chunks::<3>();
    let scale = 255.0 / 65535.0;
    let mut r = Vec::with_capacity(px.len());
    let mut g = Vec::with_capacity(px.len());
    let mut b = Vec::with_capacity(px.len());
    for &[r16, g16, b16] in px {
        r.push(f32::from(r16) * scale);
        g.push(f32::from(g16) * scale);
        b.push(f32::from(b16) * scale);
    }
    (r, g, b)
}

/// Converts packed linear/sRGB `f32` (`[0.0, 1.0]`) directly into `[0.0, 255.0]` planar channels.
#[must_use]
pub fn unpack_rgb_f32_to_planar(rgb_f32: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (px, _) = rgb_f32.as_chunks::<3>();
    let mut r = Vec::with_capacity(px.len());
    let mut g = Vec::with_capacity(px.len());
    let mut b = Vec::with_capacity(px.len());
    for &[rf, gf, bf] in px {
        r.push((rf * 255.0).clamp(0.0, 255.0));
        g.push((gf * 255.0).clamp(0.0, 255.0));
        b.push((bf * 255.0).clamp(0.0, 255.0));
    }
    (r, g, b)
}

/// Wraps a single luma plane (8-bit or sub-LSB f32) into a 1-component `ImagePlanesF32`.
#[must_use]
pub fn gray_f32_to_planes(width: u32, height: u32, gray: &[f32]) -> ImagePlanesF32 {
    let w = width as usize;
    let h = height as usize;
    let mcu_cols = w.div_ceil(8);
    let mcu_rows = h.div_ceil(8);
    let y_plane = pad_plane_replicate(gray, w, h, mcu_cols * 8, mcu_rows * 8);
    ImagePlanesF32 {
        width,
        height,
        mcu_cols,
        mcu_rows,
        subsampling: ResolvedSubsampling::Gray,
        planes: vec![y_plane],
    }
}
