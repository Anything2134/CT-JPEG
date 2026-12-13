#![cfg_attr(not(feature = "hw-cycles"), forbid(unsafe_code))]

//! CT-JPEG Core Encoder Library.
//!
//! Phase 0 establishes immutable architectural contracts, configuration invariants,
//! multi-core determinism policy, and stage-level profiling prior to Phase 1
//! transform and bitstream implementation.

pub mod analyze;
pub mod color;
pub mod container;
pub mod entropy;
pub mod prof;
pub mod psycho;
pub mod quantize;
pub mod transform;

use prof::{Profiler, Stage, StageReport};
use thiserror::Error;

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
        // High-quality ramp: q=90 -> 1.0, q=100 -> 0.10
        0.10 + (100.0 - q) * 0.09
    } else if q >= 50.0 {
        // Core photographic range: q=85 -> ~1.35, q=50 -> ~4.2
        1.0 + ((90.0 - q) / 40.0).powf(1.25) * 3.2
    } else {
        // Low bitrate tail
        4.2 + ((50.0 - q) / 50.0).powf(1.4) * 8.0
    }
}

/// Execution plan produced during Phase 0 dry-run / pipeline setup.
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

/// Formal error taxonomy for CT-JPEG core operations.
#[derive(Debug, Error)]
pub enum EncodeError {
    #[error("invalid image dimensions {width}x{height} (must be 1..=65535)")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("input buffer length {actual} does not match expected {expected}")]
    BufferSizeMismatch { expected: usize, actual: usize },
    #[error("invalid encoder configuration: {0}")]
    InvalidConfig(String),
    #[error("CT-JPEG Phase {phase} subsystem not yet implemented: {subsystem}")]
    NotImplementedPhase { phase: u8, subsystem: &'static str },
}

/// Validates input geometry and constructs a deterministic Phase 0 pipeline execution plan.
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
    let (mcu_cols, mcu_rows) = profiler.measure(Stage::Analyze, || {
        (width.div_ceil(8), height.div_ceil(8))
    });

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

/// Primary encoding entry point (activated in Phase 1).
pub fn encode_rgb8(
    width: u32,
    height: u32,
    rgb8: &[u8],
    config: &EncoderConfig,
) -> Result<Vec<u8>, EncodeError> {
    let _plan = plan_pipeline(width, height, PixelFormat::Rgb8, rgb8.len(), config)?;
    Err(EncodeError::NotImplementedPhase {
        phase: 1,
        subsystem: "f32 FDCT, Sharp YUV, DQT, and T.81 bitstream writer",
    })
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
}
