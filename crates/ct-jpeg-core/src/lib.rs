#![cfg_attr(not(feature = "hw-cycles"), forbid(unsafe_code))]

//! CT-JPEG Core Encoder Library.
//!
//! Phase 1 delivers end-to-end native f32 precision ingestion (8/16/f32/Gray),
//! linear-light Sharp YUV downsampling, archmage-accelerated AVX2/NEON FDCT & color
//! kernels, independent Y/Cb/Cr DQTs, Package-Merge <=16b Huffman coding, metadata
//! passthrough (EXIF/XMP/ICC), and strictly compliant Baseline SOF0 / Progressive SOF2 output.

pub mod analyze;
pub mod color;
pub mod container;
pub mod entropy;
pub mod prof;
pub mod psycho;
pub mod quantize;
pub mod transform;

use analyze::{BlockAnalysis, analyze_plane_blocks, chroma_block_analysis};
use color::{
    ImagePlanesF32, PlaneF32, ResolvedSubsampling, gray_f32_to_planes, planar_srgb_to_ycbcr_planes,
    resolve_subsampling, unpack_rgb_f32_to_planar, unpack_rgb8_to_planar, unpack_rgb16_to_planar,
};
pub use container::MetadataPayload;
use container::{write_dqt, write_eoi, write_metadata, write_sof, write_soi_and_jfif};
use entropy::{encode_baseline_sof0, encode_progressive_sof2};
use prof::{Profiler, Stage, StageReport};
use psycho::{apply_sub_lsb_gradient_dither, gradient_dither_amplitude};
use quantize::build_quant_tables;
use quantize::deadzone::{compute_deadzone_bias, quantize_block_deadzone};
use quantize::deringing::apply_overshoot_deringing;
use rayon::prelude::*;
use thiserror::Error;
use transform::fdct_8x8;

/// Continuous quality specification anchored to perceptual Butteraugli distance or 0..100 quality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QualitySpec {
    Distance(f32),
    Quality(f32),
}

impl Default for QualitySpec {
    fn default() -> Self {
        Self::Quality(85.0)
    }
}

/// Content-tuning preset controlling psychovisual bias and edge protection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TuneProfile {
    #[default]
    Auto,
    Photo,
    Art,
    Text,
    Clean,
}

/// Chroma subsampling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubsamplingMode {
    #[default]
    Auto,
    Yuv444,
    Yuv422,
    Yuv420,
}

/// Internal opponent/luma-chroma color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpaceMode {
    #[default]
    YCbCr,
    Xyb,
}

/// Metadata retention policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetadataMode {
    #[default]
    Minimal,
    Icc,
    All,
    Strip,
}

/// Target perceptual metric mode for in-memory bisection solver (Phase 5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TargetMetric {
    Ssimu2(f32),
    Butteraugli(f32),
}

/// Input pixel sample precision (Invariant I: ingested directly into f32 without u8 truncation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8,
    Rgba8,
    Gray8,
    Rgb16,
    RgbF32,
}

impl PixelFormat {
    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb8 | Self::Rgb16 | Self::RgbF32 => 3,
            Self::Rgba8 => 4,
        }
    }
}

/// Top-level encoder configuration matching Section 5.3 two-layer controls.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub quality: QualitySpec,
    /// Monotonic speed preset in `[0, 10]` (default: `4`).
    pub speed: u8,
    pub tune: TuneProfile,
    pub subsampling: SubsamplingMode,
    pub colorspace: ColorSpaceMode,
    pub metadata: MetadataMode,
    pub progressive: bool,
    pub sharp_yuv: bool,
    pub source_repair_auto: bool,
    pub hdr_gainmap: bool,
    pub arithmetic: bool,
    pub aq_strength: f32,
    pub ac_bias: f32,
    pub deringing_strength: f32,
    pub target_metric: Option<TargetMetric>,
    /// Number of worker threads (`0` = automatic deterministic hardware pool).
    pub threads: usize,
    pub profile: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            quality: QualitySpec::default(),
            speed: 4,
            tune: TuneProfile::Auto,
            subsampling: SubsamplingMode::Auto,
            colorspace: ColorSpaceMode::YCbCr,
            metadata: MetadataMode::Minimal,
            progressive: true,
            sharp_yuv: true,
            source_repair_auto: true,
            hdr_gainmap: false,
            arithmetic: false,
            aq_strength: 1.0,
            ac_bias: 1.0,
            deringing_strength: 1.0,
            target_metric: None,
            threads: 0,
            profile: false,
        }
    }
}

impl EncoderConfig {
    /// Validates configuration invariants and returns the effective Butteraugli distance.
    pub fn validate(&self) -> Result<f32, EncodeError> {
        if self.speed > 10 {
            return Err(EncodeError::InvalidConfig(format!(
                "speed preset must be in 0..=10, got {}",
                self.speed
            )));
        }
        if !(0.0..=3.0).contains(&self.deringing_strength) || !self.deringing_strength.is_finite() {
            return Err(EncodeError::InvalidConfig(format!(
                "deringing strength must be finite in 0.0..=3.0, got {}",
                self.deringing_strength
            )));
        }
        if !self.aq_strength.is_finite() || self.aq_strength < 0.0 {
            return Err(EncodeError::InvalidConfig(
                "aq_strength must be finite and non-negative".to_owned(),
            ));
        }
        if !self.ac_bias.is_finite() || self.ac_bias < 0.0 {
            return Err(EncodeError::InvalidConfig(
                "ac_bias must be finite and non-negative".to_owned(),
            ));
        }

        let distance = match self.quality {
            QualitySpec::Distance(d) => {
                if !d.is_finite() || d <= 0.0 || d > 25.0 {
                    return Err(EncodeError::InvalidConfig(format!(
                        "distance must be finite in (0.0, 25.0], got {d}"
                    )));
                }
                d
            }
            QualitySpec::Quality(q) => {
                if !q.is_finite() || !(0.0..=100.0).contains(&q) {
                    return Err(EncodeError::InvalidConfig(format!(
                        "quality must be finite in 0.0..=100.0, got {q}"
                    )));
                }
                quality_to_distance(q)
            }
        };

        if let Some(target) = self.target_metric {
            match target {
                TargetMetric::Ssimu2(v) if !v.is_finite() || v > 100.0 => {
                    return Err(EncodeError::InvalidConfig(format!(
                        "target ssimu2 must be <= 100.0, got {v}"
                    )));
                }
                TargetMetric::Butteraugli(v) if !v.is_finite() || v <= 0.0 => {
                    return Err(EncodeError::InvalidConfig(format!(
                        "target butteraugli must be > 0.0, got {v}"
                    )));
                }
                _ => {}
            }
        }

        Ok(distance)
    }

    /// Returns whether XYB ICC metadata would be dangerously stripped (Invariant VI).
    #[must_use]
    pub const fn warns_xyb_metadata_strip(&self) -> bool {
        matches!(self.colorspace, ColorSpaceMode::Xyb)
            && matches!(self.metadata, MetadataMode::Strip)
    }
}

/// Smooth monotonic mapping from `-q` (0..100) to perceptual `--distance`.
#[must_use]
pub fn quality_to_distance(quality: f32) -> f32 {
    let q = quality.clamp(0.0, 100.0);
    if q >= 90.0 {
        0.10 + (100.0 - q) * 0.09
    } else if q >= 50.0 {
        1.0 + ((90.0 - q) / 40.0).powf(1.25) * 3.2
    } else {
        4.2 + ((50.0 - q) / 50.0).powf(1.4) * 8.0
    }
}

/// Execution plan produced during dry-run / pipeline setup.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelinePlan {
    pub width: u32,
    pub height: u32,
    pub mcu_cols: u32,
    pub mcu_rows: u32,
    pub effective_distance: f32,
    pub effective_threads: usize,
    pub uses_trellis: bool,
    pub uses_dqt_opt: bool,
    pub profile_report: StageReport,
}

/// Output bytes plus optional stage profiling breakdown.
#[derive(Debug, Clone)]
pub struct EncodeOutput {
    pub jpeg: Vec<u8>,
    pub profile_report: StageReport,
}

/// Formal error taxonomy for CT-JPEG core operations.
#[derive(Debug, Error)]
pub enum EncodeError {
    #[error("invalid image dimensions {width}x{height} (must be 1..=65535)")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("input buffer length {actual} does not match expected {expected}")]
    BufferSizeMismatch { expected: usize, actual: usize },
    #[error("invalid encoder configuration: {0}")]
    InvalidConfig(String),
    #[error("failed to configure thread pool: {0}")]
    ThreadPool(String),
    #[error("CT-JPEG Phase {phase} subsystem not yet implemented: {subsystem}")]
    NotImplementedPhase { phase: u8, subsystem: &'static str },
}

/// Validates input geometry and constructs a deterministic pipeline execution plan.
pub fn plan_pipeline(
    width: u32,
    height: u32,
    format: PixelFormat,
    byte_len: usize,
    config: &EncoderConfig,
) -> Result<PipelinePlan, EncodeError> {
    if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
        return Err(EncodeError::InvalidDimensions { width, height });
    }
    let expected = match format {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Gray8 => {
            (width as usize) * (height as usize) * format.channels()
        }
        PixelFormat::Rgb16 => (width as usize) * (height as usize) * 3 * size_of::<u16>(),
        PixelFormat::RgbF32 => (width as usize) * (height as usize) * 3 * size_of::<f32>(),
    };
    if byte_len != expected {
        return Err(EncodeError::BufferSizeMismatch {
            expected,
            actual: byte_len,
        });
    }

    let effective_distance = config.validate()?;
    let effective_threads = if config.threads == 0 {
        rayon::current_num_threads().max(1)
    } else {
        config.threads
    };

    let mut profiler = Profiler::new(config.profile);
    let (mcu_cols, mcu_rows) =
        profiler.measure(Stage::Analyze, || (width.div_ceil(8), height.div_ceil(8)));

    Ok(PipelinePlan {
        width,
        height,
        mcu_cols,
        mcu_rows,
        effective_distance,
        effective_threads,
        uses_trellis: config.speed <= 6,
        uses_dqt_opt: config.speed <= 2,
        profile_report: profiler.report(),
    })
}

struct PlaneEncodeParams<'a> {
    comp_id: u8,
    is_chroma: bool,
    qtable: &'a [u16; 64],
    y_analysis: &'a [BlockAnalysis],
    y_stride_blocks: usize,
    subsampling: ResolvedSubsampling,
    dither_amp: f32,
    deringing_strength: f32,
    tune: TuneProfile,
}

fn process_plane_blocks(plane: &PlaneF32, params: &PlaneEncodeParams<'_>) -> Vec<[i16; 64]> {
    let bx_count = plane.padded_width / 8;
    let by_count = plane.padded_height / 8;
    let total_blocks = bx_count * by_count;
    let mut blocks = vec![[0i16; 64]; total_blocks];

    blocks
        .par_chunks_mut(bx_count)
        .enumerate()
        .for_each(|(by, row_blocks)| {
            for (bx, dst) in row_blocks.iter_mut().enumerate() {
                let analysis = if params.is_chroma {
                    chroma_block_analysis(
                        params.y_analysis,
                        params.y_stride_blocks,
                        bx,
                        by,
                        params.subsampling,
                    )
                } else {
                    params.y_analysis[by * bx_count + bx]
                };

                let mut spatial = plane.extract_block_shifted(bx, by);
                if analysis.is_gradient && params.dither_amp > 0.0 {
                    apply_sub_lsb_gradient_dither(
                        &mut spatial,
                        params.comp_id,
                        bx,
                        by,
                        params.dither_amp,
                    );
                }
                if !params.is_chroma && analysis.is_overshoot_candidate {
                    apply_overshoot_deringing(
                        &mut spatial,
                        params.qtable,
                        params.deringing_strength,
                    );
                }

                let dct = fdct_8x8(&spatial);
                let dz = compute_deadzone_bias(&analysis, params.is_chroma, params.tune);
                *dst = quantize_block_deadzone(&dct, params.qtable, &dz);
            }
        });
    blocks
}

fn run_in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> Result<R, EncodeError> {
    if threads == 0 {
        return Ok(f());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| EncodeError::ThreadPool(e.to_string()))?;
    Ok(pool.install(f))
}

fn encode_planes_internal(
    planes: ImagePlanesF32,
    effective_distance: f32,
    config: &EncoderConfig,
    meta: &MetadataPayload,
    mut profiler: Profiler,
) -> Result<EncodeOutput, EncodeError> {
    let y_stride_blocks = planes.planes[0].padded_width / 8;
    let y_analysis = profiler.measure(Stage::Analyze, || {
        run_in_pool(config.threads, || {
            analyze_plane_blocks(&planes.planes[0], config)
        })
    })?;

    let qtables = build_quant_tables(effective_distance);
    let dither_amp = gradient_dither_amplitude(effective_distance, config.tune);
    let comp_blocks = profiler.measure(Stage::Fdct, || {
        run_in_pool(config.threads, || {
            let y_params = PlaneEncodeParams {
                comp_id: 0,
                is_chroma: false,
                qtable: &qtables.y,
                y_analysis: &y_analysis,
                y_stride_blocks,
                subsampling: planes.subsampling,
                dither_amp,
                deringing_strength: config.deringing_strength,
                tune: config.tune,
            };
            let y_blocks = process_plane_blocks(&planes.planes[0], &y_params);
            if matches!(planes.subsampling, ResolvedSubsampling::Gray) {
                vec![y_blocks]
            } else {
                let cb_params = PlaneEncodeParams {
                    comp_id: 1,
                    is_chroma: true,
                    qtable: &qtables.cb,
                    deringing_strength: 0.0,
                    ..y_params
                };
                let cr_params = PlaneEncodeParams {
                    comp_id: 2,
                    qtable: &qtables.cr,
                    ..cb_params
                };
                let cb_blocks = process_plane_blocks(&planes.planes[1], &cb_params);
                let cr_blocks = process_plane_blocks(&planes.planes[2], &cr_params);
                vec![y_blocks, cb_blocks, cr_blocks]
            }
        })
    })?;

    let mut jpeg = Vec::with_capacity((planes.width as usize * planes.height as usize) / 4 + 1024);
    profiler.measure(Stage::Bitpack, || {
        write_soi_and_jfif(&mut jpeg);
        write_metadata(&mut jpeg, config.metadata, meta);
        write_dqt(&mut jpeg, 0, &qtables.y);
        if !matches!(planes.subsampling, ResolvedSubsampling::Gray) {
            write_dqt(&mut jpeg, 1, &qtables.cb);
            write_dqt(&mut jpeg, 2, &qtables.cr);
        }
        write_sof(
            &mut jpeg,
            config.progressive,
            planes.width as u16,
            planes.height as u16,
            planes.subsampling,
        );
        if config.progressive {
            encode_progressive_sof2(&mut jpeg, &planes, &comp_blocks);
        } else {
            encode_baseline_sof0(&mut jpeg, &planes, &comp_blocks);
        }
        write_eoi(&mut jpeg);
    });

    Ok(EncodeOutput {
        jpeg,
        profile_report: profiler.report(),
    })
}

/// Encodes packed 8-bit sRGB pixels with metadata passthrough and stage profile.
pub fn encode_rgb8_with_options(
    width: u32,
    height: u32,
    rgb8: &[u8],
    config: &EncoderConfig,
    meta: &MetadataPayload,
) -> Result<EncodeOutput, EncodeError> {
    let plan = plan_pipeline(width, height, PixelFormat::Rgb8, rgb8.len(), config)?;
    let mut profiler = Profiler::new(config.profile);
    let (r, g, b) = profiler.measure(Stage::Color, || unpack_rgb8_to_planar(rgb8));
    let sub = resolve_subsampling(config.subsampling);
    let planes = planar_srgb_to_ycbcr_planes(
        width,
        height,
        (&r, &g, &b),
        sub,
        config.sharp_yuv,
        &mut profiler,
    );
    encode_planes_internal(planes, plan.effective_distance, config, meta, profiler)
}

/// Encodes packed 16-bit sRGB pixels natively in f32 without u8 truncation (Invariant I).
pub fn encode_rgb16_with_options(
    width: u32,
    height: u32,
    rgb16: &[u16],
    config: &EncoderConfig,
    meta: &MetadataPayload,
) -> Result<EncodeOutput, EncodeError> {
    let plan = plan_pipeline(
        width,
        height,
        PixelFormat::Rgb16,
        std::mem::size_of_val(rgb16),
        config,
    )?;
    let mut profiler = Profiler::new(config.profile);
    let (r, g, b) = profiler.measure(Stage::Color, || unpack_rgb16_to_planar(rgb16));
    let sub = resolve_subsampling(config.subsampling);
    let planes = planar_srgb_to_ycbcr_planes(
        width,
        height,
        (&r, &g, &b),
        sub,
        config.sharp_yuv,
        &mut profiler,
    );
    encode_planes_internal(planes, plan.effective_distance, config, meta, profiler)
}

/// Encodes packed `[0.0, 1.0]` f32 RGB pixels natively in f32 without u8 truncation (Invariant I).
pub fn encode_rgb_f32_with_options(
    width: u32,
    height: u32,
    rgb_f32: &[f32],
    config: &EncoderConfig,
    meta: &MetadataPayload,
) -> Result<EncodeOutput, EncodeError> {
    let plan = plan_pipeline(
        width,
        height,
        PixelFormat::RgbF32,
        std::mem::size_of_val(rgb_f32),
        config,
    )?;
    let mut profiler = Profiler::new(config.profile);
    let (r, g, b) = profiler.measure(Stage::Color, || unpack_rgb_f32_to_planar(rgb_f32));
    let sub = resolve_subsampling(config.subsampling);
    let planes = planar_srgb_to_ycbcr_planes(
        width,
        height,
        (&r, &g, &b),
        sub,
        config.sharp_yuv,
        &mut profiler,
    );
    encode_planes_internal(planes, plan.effective_distance, config, meta, profiler)
}

/// Encodes 8-bit grayscale pixels as a 1-component JPEG (`SOF0` / `SOF2`).
pub fn encode_gray8_with_options(
    width: u32,
    height: u32,
    gray8: &[u8],
    config: &EncoderConfig,
    meta: &MetadataPayload,
) -> Result<EncodeOutput, EncodeError> {
    let plan = plan_pipeline(width, height, PixelFormat::Gray8, gray8.len(), config)?;
    let mut profiler = Profiler::new(config.profile);
    let gray_f32: Vec<f32> = profiler.measure(Stage::Color, || {
        gray8.iter().map(|&v| f32::from(v)).collect()
    });
    let planes = gray_f32_to_planes(width, height, &gray_f32);
    encode_planes_internal(planes, plan.effective_distance, config, meta, profiler)
}

/// Encodes packed 8-bit sRGB pixels and returns bitstream + stage profile.
pub fn encode_rgb8_with_report(
    width: u32,
    height: u32,
    rgb8: &[u8],
    config: &EncoderConfig,
) -> Result<EncodeOutput, EncodeError> {
    encode_rgb8_with_options(width, height, rgb8, config, &MetadataPayload::default())
}

/// Primary 8-bit RGB encoding entry point returning the JPEG bitstream.
pub fn encode_rgb8(
    width: u32,
    height: u32,
    rgb8: &[u8],
    config: &EncoderConfig,
) -> Result<Vec<u8>, EncodeError> {
    Ok(encode_rgb8_with_report(width, height, rgb8, config)?.jpeg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_distance_mapping_is_monotonic() {
        let mut prev = quality_to_distance(100.0);
        for q in (0..100).rev() {
            let d = quality_to_distance(q as f32);
            assert!(d > prev, "distance failed monotonicity at q={q}");
            prev = d;
        }
    }

    #[test]
    fn rejects_zero_and_oversized_dimensions() {
        let cfg = EncoderConfig::default();
        assert!(matches!(
            plan_pipeline(0, 16, PixelFormat::Rgb8, 0, &cfg),
            Err(EncodeError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            plan_pipeline(70_000, 16, PixelFormat::Rgb8, 0, &cfg),
            Err(EncodeError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn flags_xyb_strip_invariant_vi_hazard() {
        let cfg = EncoderConfig {
            colorspace: ColorSpaceMode::Xyb,
            metadata: MetadataMode::Strip,
            ..Default::default()
        };
        assert!(cfg.warns_xyb_metadata_strip());
    }

    #[test]
    fn encodes_deterministic_baseline_and_progressive_across_threads() {
        let (w, h) = (53u32, 37u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 7 + y * 3) % 256) as u8);
                rgb.push(((x * 5 + y * 11) % 256) as u8);
                rgb.push(((x * 13 + y * 2) % 256) as u8);
            }
        }
        for progressive in [false, true] {
            let c1 = EncoderConfig {
                progressive,
                threads: 1,
                profile: true,
                ..Default::default()
            };
            let c4 = EncoderConfig {
                progressive,
                threads: 4,
                profile: true,
                ..Default::default()
            };
            let o1 = encode_rgb8_with_report(w, h, &rgb, &c1).expect("1-thread encode");
            let o4 = encode_rgb8_with_report(w, h, &rgb, &c4).expect("4-thread encode");
            assert_eq!(o1.jpeg, o4.jpeg, "thread non-determinism detected");
            assert_eq!(&o1.jpeg[..2], &[0xFF, 0xD8]);
            assert_eq!(&o1.jpeg[o1.jpeg.len() - 2..], &[0xFF, 0xD9]);
        }
    }
}
