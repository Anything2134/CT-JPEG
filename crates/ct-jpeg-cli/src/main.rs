use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgAction, Parser, ValueEnum};
use ct_jpeg_core::{
    ColorSpaceMode, EncoderConfig, MetadataMode, PixelFormat, QualitySpec, SubsamplingMode,
    TargetMetric, TuneProfile, plan_pipeline,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTune {
    Auto,
    Photo,
    Art,
    Text,
    Clean,
}

impl From<CliTune> for TuneProfile {
    fn from(v: CliTune) -> Self {
        match v {
            CliTune::Auto => Self::Auto,
            CliTune::Photo => Self::Photo,
            CliTune::Art => Self::Art,
            CliTune::Text => Self::Text,
            CliTune::Clean => Self::Clean,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSubsampling {
    Auto,
    #[value(name = "444")]
    S444,
    #[value(name = "422")]
    S422,
    #[value(name = "420")]
    S420,
}

impl From<CliSubsampling> for SubsamplingMode {
    fn from(v: CliSubsampling) -> Self {
        match v {
            CliSubsampling::Auto => Self::Auto,
            CliSubsampling::S444 => Self::Yuv444,
            CliSubsampling::S422 => Self::Yuv422,
            CliSubsampling::S420 => Self::Yuv420,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliColorspace {
    Ycbcr,
    Xyb,
}

impl From<CliColorspace> for ColorSpaceMode {
    fn from(v: CliColorspace) -> Self {
        match v {
            CliColorspace::Ycbcr => Self::YCbCr,
            CliColorspace::Xyb => Self::Xyb,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMetadata {
    Minimal,
    Icc,
    All,
    Strip,
}

impl From<CliMetadata> for MetadataMode {
    fn from(v: CliMetadata) -> Self {
        match v {
            CliMetadata::Minimal => Self::Minimal,
            CliMetadata::Icc => Self::Icc,
            CliMetadata::All => Self::All,
            CliMetadata::Strip => Self::Strip,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOnOff {
    On,
    Off,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSourceRepair {
    Auto,
    Off,
}

#[derive(Debug, Parser)]
#[command(
    name = "ct-jpeg",
    version,
    about = "CT-JPEG: Native f32 Daala-Trellis Psychovisual JPEG Encoder"
)]
struct Cli {
    /// Input image path (PNG/JPEG in Phase 0; extended formats in Phase 1+).
    input: PathBuf,

    /// Output JPEG path.
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,

    /// Perceptual Butteraugli distance target (e.g. 1.0 = visual transparency).
    #[arg(short = 'd', long = "distance", conflicts_with = "quality")]
    distance: Option<f32>,

    /// Continuous quality scale in 0.0..=100.0 (default: 85.0).
    #[arg(short = 'q', long = "quality")]
    quality: Option<f32>,

    /// Speed/efficiency preset in 0..=10 (0 = slowest/highest density, 10 = fastest).
    #[arg(long = "speed", default_value_t = 4, value_parser = clap::value_parser!(u8).range(0..=10))]
    speed: u8,

    /// Content-aware psychovisual tuning preset.
    #[arg(long = "tune", value_enum, default_value_t = CliTune::Auto)]
    tune: CliTune,

    /// Chroma subsampling mode.
    #[arg(long = "subsampling", value_enum, default_value_t = CliSubsampling::Auto)]
    subsampling: CliSubsampling,

    /// Direct perceptual metric target: `ssimu2:<X>` or `butteraugli:<Y>`.
    #[arg(long = "target-metric", value_parser = parse_target_metric)]
    target_metric: Option<TargetMetric>,

    /// Emit universal Baseline SOF0 JPEG instead of Progressive SOF2.
    #[arg(long = "baseline", action = ArgAction::SetTrue, conflicts_with = "progressive")]
    baseline: bool,

    /// Emit Progressive SOF2 JPEG with scan optimization (default).
    #[arg(long = "progressive", action = ArgAction::SetTrue)]
    progressive: bool,

    /// Metadata retention mode.
    #[arg(long = "metadata", value_enum, default_value_t = CliMetadata::Minimal)]
    metadata: CliMetadata,

    /// Emit ISO 21496-1 SDR + Gain Map MPF container (Phase 4).
    #[arg(long = "hdr-gainmap", action = ArgAction::SetTrue)]
    hdr_gainmap: bool,

    /// Expert: Internal color space (`ycbcr` default for universal viewer compatibility).
    #[arg(long = "colorspace", value_enum, default_value_t = CliColorspace::Ycbcr)]
    colorspace: CliColorspace,

    /// Expert: Daala activity masking strength multiplier.
    #[arg(long = "aq-strength", default_value_t = 1.0)]
    aq_strength: f32,

    /// Expert: Daala PVQ AC band energy conservation weight.
    #[arg(long = "ac-bias", default_value_t = 1.0)]
    ac_bias: f32,

    /// Expert: DCT overshoot deringing strength (0.0..=2.0).
    #[arg(long = "deringing", default_value_t = 1.0)]
    deringing: f32,

    /// Expert: Linear-light Sharp YUV downsampling toggle.
    #[arg(long = "sharp-yuv", value_enum, default_value_t = CliOnOff::On)]
    sharp_yuv: CliOnOff,

    /// Expert: Pre-compressed JPEG source repair guard.
    #[arg(long = "source-repair", value_enum, default_value_t = CliSourceRepair::Auto)]
    source_repair: CliSourceRepair,

    /// Expert: Arithmetic entropy coding (SOF9/SOF10).
    #[arg(long = "arithmetic", action = ArgAction::SetTrue)]
    arithmetic: bool,

    /// Worker thread count (`0` = automatic).
    #[arg(long = "threads", default_value_t = 0)]
    threads: usize,

    /// Print stage-median profiler breakdown to stderr.
    #[arg(long = "profile", action = ArgAction::SetTrue)]
    profile: bool,

    /// Validate input + configuration and display the execution plan without encoding.
    #[arg(long = "plan", action = ArgAction::SetTrue)]
    plan: bool,
}

fn parse_target_metric(raw: &str) -> Result<TargetMetric, String> {
    let (kind, val_str) = raw
        .split_once(':')
        .ok_or_else(|| "expected format `ssimu2:<X>` or `butteraugli:<Y>`".to_owned())?;
    let val: f32 = val_str
        .parse()
        .map_err(|_| format!("invalid numeric value `{val_str}` in --target-metric"))?;
    match kind.to_ascii_lowercase().as_str() {
        "ssimu2" => Ok(TargetMetric::Ssimu2(val)),
        "butteraugli" => Ok(TargetMetric::Butteraugli(val)),
        _ => Err(format!(
            "unsupported metric `{kind}`; expected `ssimu2` or `butteraugli`"
        )),
    }
}

fn build_config(cli: &Cli) -> EncoderConfig {
    let quality = if let Some(d) = cli.distance {
        QualitySpec::Distance(d)
    } else {
        QualitySpec::Quality(cli.quality.unwrap_or(85.0))
    };

    EncoderConfig {
        quality,
        speed: cli.speed,
        tune: cli.tune.into(),
        subsampling: cli.subsampling.into(),
        colorspace: cli.colorspace.into(),
        metadata: cli.metadata.into(),
        progressive: cli.progressive || !cli.baseline,
        sharp_yuv: matches!(cli.sharp_yuv, CliOnOff::On),
        source_repair_auto: matches!(cli.source_repair, CliSourceRepair::Auto),
        hdr_gainmap: cli.hdr_gainmap,
        arithmetic: cli.arithmetic,
        aq_strength: cli.aq_strength,
        ac_bias: cli.ac_bias,
        deringing_strength: cli.deringing,
        target_metric: cli.target_metric,
        threads: cli.threads,
        profile: cli.profile || cli.plan,
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cfg = build_config(&cli);

    if cfg.warns_xyb_metadata_strip() {
        eprintln!(
            "warning: --colorspace xyb with --metadata strip discards the APP2 XYB ICC profile; \
             viewers will render shifted colors"
        );
    }

    let mut decoder = match image::ImageReader::open(&cli.input)
        .map_err(image::ImageError::IoError)
        .and_then(|r| r.with_guessed_format().map_err(image::ImageError::IoError))
        .and_then(|r| r.into_decoder())
    {
        Ok(dec) => dec,
        Err(err) => {
            eprintln!(
                "error: failed to open input `{}`: {err}",
                cli.input.display()
            );
            return ExitCode::FAILURE;
        }
    };

    use image::ImageDecoder as _;
    let meta = ct_jpeg_core::MetadataPayload {
        icc_profile: decoder.icc_profile().ok().flatten(),
        exif: decoder.exif_metadata().ok().flatten(),
        xmp: None,
    };

    let dyn_img = match image::DynamicImage::from_decoder(decoder) {
        Ok(i) => i,
        Err(err) => {
            eprintln!("error: failed to decode `{}`: {err}", cli.input.display());
            return ExitCode::FAILURE;
        }
    };
    let w = dyn_img.width();
    let h = dyn_img.height();

    if cli.plan {
        let fmt = match &dyn_img {
            image::DynamicImage::ImageLuma8(_) => PixelFormat::Gray8,
            image::DynamicImage::ImageRgb16(_)
            | image::DynamicImage::ImageRgba16(_)
            | image::DynamicImage::ImageLuma16(_) => PixelFormat::Rgb16,
            image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_) => {
                PixelFormat::RgbF32
            }
            _ => PixelFormat::Rgb8,
        };
        let byte_len = (w as usize)
            * (h as usize)
            * match fmt {
                PixelFormat::Gray8 => 1,
                PixelFormat::Rgb16 => 6,
                PixelFormat::RgbF32 => 12,
                _ => 3,
            };
        match plan_pipeline(w, h, fmt, byte_len, &cfg) {
            Ok(plan) => {
                println!(
                    "CT-JPEG Plan: {}x{} ({}x{} MCUs), distance={:.3}, threads={}, trellis={}, dqt_opt={}",
                    plan.width,
                    plan.height,
                    plan.mcu_cols,
                    plan.mcu_rows,
                    plan.effective_distance,
                    plan.effective_threads,
                    plan.uses_trellis,
                    plan.uses_dqt_opt
                );
                if cli.profile {
                    eprint!("{}", plan.profile_report.format_table());
                }
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let encode_res = match dyn_img {
        image::DynamicImage::ImageLuma8(gray) => {
            ct_jpeg_core::encode_gray8_with_options(w, h, &gray.into_raw(), &cfg, &meta)
        }
        image::DynamicImage::ImageRgb16(rgb16) => {
            ct_jpeg_core::encode_rgb16_with_options(w, h, &rgb16.into_raw(), &cfg, &meta)
        }
        image::DynamicImage::ImageRgba16(rgba16) => {
            let raw = rgba16.into_raw();
            let (px, _) = raw.as_chunks::<4>();
            let mut rgb16 = Vec::with_capacity(px.len() * 3);
            for &[r, g, b, _] in px {
                rgb16.extend_from_slice(&[r, g, b]);
            }
            ct_jpeg_core::encode_rgb16_with_options(w, h, &rgb16, &cfg, &meta)
        }
        image::DynamicImage::ImageLuma16(luma16) => {
            let raw = luma16.into_raw();
            let mut rgb16 = Vec::with_capacity(raw.len() * 3);
            for &y in &raw {
                rgb16.extend_from_slice(&[y, y, y]);
            }
            ct_jpeg_core::encode_rgb16_with_options(w, h, &rgb16, &cfg, &meta)
        }
        image::DynamicImage::ImageRgb32F(rgbf) => {
            ct_jpeg_core::encode_rgb_f32_with_options(w, h, &rgbf.into_raw(), &cfg, &meta)
        }
        other => {
            let rgb8 = other.to_rgb8().into_raw();
            if cfg.hdr_gainmap {
                let lin = ct_jpeg_core::container::gainmap::srgb8_to_linear_rgb(&rgb8);
                ct_jpeg_core::encode_rgb_f32_with_options(w, h, &lin, &cfg, &meta)
            } else {
                ct_jpeg_core::encode_rgb8_with_options(w, h, &rgb8, &cfg, &meta)
            }
        }
    };

    match (encode_res, &cli.output) {
        (Ok(out), Some(out_path)) => {
            if let Err(err) = std::fs::write(out_path, &out.jpeg) {
                eprintln!("error: failed to write `{}`: {err}", out_path.display());
                return ExitCode::FAILURE;
            }
            if cli.profile {
                eprint!("{}", out.profile_report.format_table());
            }
            ExitCode::SUCCESS
        }
        (Ok(out), None) => {
            if cli.profile {
                eprint!("{}", out.profile_report.format_table());
            }
            ExitCode::SUCCESS
        }
        (Err(err), _) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_target_metric_variants() {
        assert_eq!(
            parse_target_metric("ssimu2:82.5"),
            Ok(TargetMetric::Ssimu2(82.5))
        );
        assert_eq!(
            parse_target_metric("butteraugli:1.25"),
            Ok(TargetMetric::Butteraugli(1.25))
        );
        assert!(parse_target_metric("psnr:40").is_err());
    }
}
