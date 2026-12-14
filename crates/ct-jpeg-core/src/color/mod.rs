//! Native f32 color conversion and edge-padded MCU plane preparation (Invariant I).
//!
//! Phase 1A establishes full-range BT.601 f32 YCbCr conversion with edge replication
//! and 4:4:4 / 4:2:2 / 4:2:0 / 1-component Grayscale layout. Phase 1B upgrades chroma
//! subsampling to linear-light Gauss-Newton Sharp YUV.

use crate::SubsamplingMode;

/// Effective subsampling geometry after resolving `SubsamplingMode::Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedSubsampling {
    Gray,
    Yuv444,
    Yuv422,
    Yuv420,
}

impl ResolvedSubsampling {
    /// Horizontal and vertical luma sampling factors `(h_samp, v_samp)`.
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
    /// Actual unpadded component width in pixels.
    pub width: usize,
    /// Actual unpadded component height in pixels.
    pub height: usize,
    /// Width padded up to MCU multiple (`h_factor * 8` for Y, `8` for chroma).
    pub padded_width: usize,
    /// Height padded up to MCU multiple (`v_factor * 8` for Y, `8` for chroma).
    pub padded_height: usize,
}

impl PlaneF32 {
    /// Extracts a level-shifted (`-128.0`) 8x8 block at block coordinates `(bx, by)`.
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

    /// Number of 8x8 blocks horizontally for non-interleaved scans (`ceil(width / 8)`).
    #[must_use]
    pub const fn blocks_w(&self) -> usize {
        self.width.div_ceil(8)
    }

    /// Number of 8x8 blocks vertically for non-interleaved scans (`ceil(height / 8)`).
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

/// Resolves `SubsamplingMode::Auto` in Phase 1A (`Yuv420` default; Phase 4 adds edge-density 444).
#[must_use]
pub const fn resolve_subsampling(mode: SubsamplingMode) -> ResolvedSubsampling {
    match mode {
        SubsamplingMode::Auto | SubsamplingMode::Yuv420 => ResolvedSubsampling::Yuv420,
        SubsamplingMode::Yuv422 => ResolvedSubsampling::Yuv422,
        SubsamplingMode::Yuv444 => ResolvedSubsampling::Yuv444,
    }
}

fn pad_plane_replicate(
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

/// Converts packed sRGB `u8` pixels directly into nominal `[0.0, 255.0]` f32 YCbCr planes.
#[must_use]
pub fn rgb8_to_ycbcr_planes(
    width: u32,
    height: u32,
    rgb8: &[u8],
    subsampling: ResolvedSubsampling,
) -> ImagePlanesF32 {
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

    let (pixels, _) = rgb8.as_chunks::<3>();
    for (idx, &[r8, g8, b8]) in pixels.iter().enumerate() {
        let r = f32::from(r8);
        let g = f32::from(g8);
        let b = f32::from(b8);
        // Full-range ITU-R BT.601
        y_raw[idx] = 0.299 * r + 0.587 * g + 0.114 * b;
        cb_raw[idx] = 128.0 - 0.168_735_89 * r - 0.331_264_11 * g + 0.5 * b;
        cr_raw[idx] = 128.0 + 0.5 * r - 0.418_687_59 * g - 0.081_312_41 * b;
    }

    let y_plane = pad_plane_replicate(&y_raw, w, h, y_pad_w, y_pad_h);

    let planes = match subsampling {
        ResolvedSubsampling::Gray => vec![y_plane],
        ResolvedSubsampling::Yuv444 => {
            let cb_plane = pad_plane_replicate(&cb_raw, w, h, y_pad_w, y_pad_h);
            let cr_plane = pad_plane_replicate(&cr_raw, w, h, y_pad_w, y_pad_h);
            vec![y_plane, cb_plane, cr_plane]
        }
        ResolvedSubsampling::Yuv422 => {
            let cw = w.div_ceil(2);
            let c_pad_w = mcu_cols * 8;
            let cb_sub = downsample_h2(&cb_raw, w, h);
            let cr_sub = downsample_h2(&cr_raw, w, h);
            vec![
                y_plane,
                pad_plane_replicate(&cb_sub, cw, h, c_pad_w, y_pad_h),
                pad_plane_replicate(&cr_sub, cw, h, c_pad_w, y_pad_h),
            ]
        }
        ResolvedSubsampling::Yuv420 => {
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            let c_pad_w = mcu_cols * 8;
            let c_pad_h = mcu_rows * 8;
            let cb_sub = downsample_h2v2(&cb_raw, w, h);
            let cr_sub = downsample_h2v2(&cr_raw, w, h);
            vec![
                y_plane,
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

fn downsample_h2(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let cw = w.div_ceil(2);
    let mut out = vec![0.0f32; cw * h];
    for y in 0..h {
        let row = y * w;
        let out_row = y * cw;
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(w - 1);
            out[out_row + cx] = 0.5 * (src[row + x0] + src[row + x1]);
        }
    }
    out
}

fn downsample_h2v2(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut out = vec![0.0f32; cw * ch];
    for cy in 0..ch {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = y0 * w;
        let r1 = y1 * w;
        let out_row = cy * cw;
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(w - 1);
            out[out_row + cx] = 0.25 * (src[r0 + x0] + src[r0 + x1] + src[r1 + x0] + src[r1 + x1]);
        }
    }
    out
}
