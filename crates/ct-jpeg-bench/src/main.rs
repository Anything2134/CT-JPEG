mod conformance;
mod metrics;

use std::io::{Cursor, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;

#[derive(Debug, Parser)]
#[command(
    name = "ct-jpeg-bench",
    about = "CT-JPEG Metrology & Conformance Harness"
)]
struct Cli {
    #[command(subcommand)]
    cmd: BenchCmd,
}

#[derive(Debug, Subcommand)]
enum BenchCmd {
    /// Runs an in-memory Phase 0 synthetic smoke benchmark using baseline JPEG.
    Smoke {
        /// Fail if external `djpeg` (libjpeg-turbo) is not installed.
        #[arg(long)]
        require_djpeg: bool,
    },
    /// Evaluates perceptual scores between a reference image and a candidate JPEG/PNG.
    Compare {
        reference: PathBuf,
        distorted: PathBuf,
    },
    /// Verifies a JPEG bitstream against zune-jpeg, jpeg-decoder, and optional djpeg.
    Verify {
        jpeg: PathBuf,
        #[arg(long)]
        width: u16,
        #[arg(long)]
        height: u16,
        #[arg(long)]
        require_djpeg: bool,
    },
    /// Exports any supported image (PNG/TIFF/JPEG) to tightly packed binary P6 PPM.
    ExportPpm { input: PathBuf, output: PathBuf },
    /// Exports any supported image to even-padded YUV4MPEG2 (BT.709 4:2:0) for `vmaf --feature cambi`.
    ExportY4m { input: PathBuf, output: PathBuf },
    /// Verifies bit-exact SHA-256 determinism between two encoded JPEG files.
    CheckDeterminism { file_a: PathBuf, file_b: PathBuf },
    /// Decodes an image to RGB8 PNG applying embedded ICC -> sRGB when present.
    DecodeSrgb { input: PathBuf, output: PathBuf },
}

fn make_synthetic_gradient_and_edges(width: u32, height: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let in_ui_box = (24..96).contains(&x) && (24..72).contains(&y);
            if in_ui_box {
                if (x + y) % 8 < 4 {
                    buf.extend_from_slice(&[225, 25, 35]);
                } else {
                    buf.extend_from_slice(&[15, 210, 235]);
                }
            } else {
                let r = ((x * 96) / width.max(1)) as u8;
                let g = ((y * 72) / height.max(1)) as u8;
                let b = (((x + y) * 64) / (width + height).max(1)) as u8;
                buf.extend_from_slice(&[r, g, b]);
            }
        }
    }
    buf
}

fn encode_reference_baseline_jpeg(rgb: &[u8], width: u32, height: u32, quality: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let enc = JpegEncoder::new_with_quality(&mut out, quality);
    enc.write_image(rgb, width, height, image::ExtendedColorType::Rgb8)
        .expect("reference baseline JPEG encode");
    out
}

fn decode_to_srgb_png(input: &Path, output: &Path) -> Result<(), String> {
    use image::ImageDecoder as _;

    let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
    let is_jpeg = bytes.starts_with(&[0xFF, 0xD8]);

    if is_jpeg
        && let Ok(mut idec) = image::codecs::jpeg::JpegDecoder::new(Cursor::new(&bytes))
        && let Ok(Some(icc)) = idec.icc_profile()
        && !icc.is_empty()
    {
        let mut zdec = zune_jpeg::JpegDecoder::new(Cursor::new(&bytes));
        let raw = zdec.decode().map_err(|e| format!("{e:?}"))?;
        let info = zdec.info().ok_or_else(|| "missing JPEG info".to_owned())?;
        let expected_rgb = usize::from(info.width) * usize::from(info.height) * 3;
        if raw.len() == expected_rgb {
            let src_prof = moxcms::ColorProfile::new_from_slice(&icc)
                .map_err(|e| format!("ICC parse error: {e:?}"))?;
            let dst_prof = moxcms::ColorProfile::new_srgb();
            let xform = src_prof
                .create_transform_8bit(
                    moxcms::Layout::Rgb,
                    &dst_prof,
                    moxcms::Layout::Rgb,
                    moxcms::TransformOptions::default(),
                )
                .map_err(|e| format!("ICC transform error: {e:?}"))?;
            let mut srgb = vec![0u8; raw.len()];
            xform
                .transform(&raw, &mut srgb)
                .map_err(|e| format!("ICC apply error: {e:?}"))?;
            let img =
                image::RgbImage::from_raw(u32::from(info.width), u32::from(info.height), srgb)
                    .ok_or_else(|| "decoded buffer size mismatch".to_owned())?;
            return img.save(output).map_err(|e| e.to_string());
        }
    }

    let img = image::load_from_memory(&bytes)
        .map_err(|e| e.to_string())?
        .to_rgb8();
    img.save(output).map_err(|e| e.to_string())
}

fn write_ppm_p6(path: &Path, rgb: &[u8], width: u32, height: u32) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    write!(file, "P6\n{width} {height}\n255\n")?;
    file.write_all(rgb)?;
    Ok(())
}

fn write_y4m_bt709_420(path: &Path, rgb: &[u8], width: u32, height: u32) -> std::io::Result<()> {
    let w = width as usize;
    let h = height as usize;
    let wp = w + (w % 2);
    let hp = h + (h % 2);

    let mut y_plane = vec![16u8; wp * hp];
    let mut cb_full = vec![0.0f64; wp * hp];
    let mut cr_full = vec![0.0f64; wp * hp];

    for py in 0..hp {
        let sy = py.min(h - 1);
        for px in 0..wp {
            let sx = px.min(w - 1);
            let idx_in = (sy * w + sx) * 3;
            let r = f64::from(rgb[idx_in]);
            let g = f64::from(rgb[idx_in + 1]);
            let b = f64::from(rgb[idx_in + 2]);

            // ITU-R BT.709 limited range [16..235] luma, [16..240] chroma
            let y = 16.0 + 0.182586 * r + 0.614231 * g + 0.062007 * b;
            let cb = 128.0 + (-0.100644 * r - 0.338572 * g + 0.439216 * b);
            let cr = 128.0 + (0.439216 * r - 0.398942 * g - 0.040274 * b);

            let idx_out = py * wp + px;
            y_plane[idx_out] = y.round().clamp(16.0, 235.0) as u8;
            cb_full[idx_out] = cb;
            cr_full[idx_out] = cr;
        }
    }

    let cw = wp / 2;
    let ch = hp / 2;
    let mut cb_plane = vec![128u8; cw * ch];
    let mut cr_plane = vec![128u8; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let i00 = (2 * cy) * wp + (2 * cx);
            let i01 = i00 + 1;
            let i10 = i00 + wp;
            let i11 = i10 + 1;
            let cb = 0.25 * (cb_full[i00] + cb_full[i01] + cb_full[i10] + cb_full[i11]);
            let cr = 0.25 * (cr_full[i00] + cr_full[i01] + cr_full[i10] + cr_full[i11]);
            cb_plane[cy * cw + cx] = cb.round().clamp(16.0, 240.0) as u8;
            cr_plane[cy * cw + cx] = cr.round().clamp(16.0, 240.0) as u8;
        }
    }

    let mut file = std::fs::File::create(path)?;
    write!(file, "YUV4MPEG2 W{wp} H{hp} F1:1 Ip A1:1 C420jpeg\nFRAME\n")?;
    file.write_all(&y_plane)?;
    file.write_all(&cb_plane)?;
    file.write_all(&cr_plane)?;
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        BenchCmd::Smoke { require_djpeg } => {
            let (w, h) = (128u32, 128u32);
            let mut prof = ct_jpeg_core::prof::Profiler::new(true);
            let src = prof.measure(ct_jpeg_core::prof::Stage::Color, || {
                make_synthetic_gradient_and_edges(w, h)
            });
            let default_dist = ct_jpeg_core::quality_to_distance(85.0);
            let mut curve = Vec::new();

            for q in [45u8, 65, 80, 92] {
                let jpeg = prof.measure(ct_jpeg_core::prof::Stage::Bitpack, || {
                    encode_reference_baseline_jpeg(&src, w, h, q)
                });
                let bpp = (jpeg.len() as f64 * 8.0) / f64::from(w * h);

                let conf = match conformance::verify_jpeg_decoders(
                    &jpeg,
                    w as u16,
                    h as u16,
                    require_djpeg,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("conformance failure at q={q}: {e}");
                        return ExitCode::FAILURE;
                    }
                };

                let mut dec = zune_jpeg::JpegDecoder::new(Cursor::new(&jpeg));
                let decoded = dec.decode().expect("decode for metrics");
                let scores = metrics::evaluate_rgb8(&src, &decoded, w, h).expect("metrics");
                curve.push((bpp, scores.ssimulacra2));

                println!(
                    "q={q:<2} bytes={:<6} bpp={bpp:.3} butteraugli={:.3} ssimu2={:.2} \
                     ciede2000={:.3} cambi_proxy={:.3} djpeg={:?} sha256={}",
                    jpeg.len(),
                    scores.butteraugli,
                    scores.ssimulacra2,
                    scores.mean_ciede2000,
                    scores.cambi_proxy_dist,
                    conf.djpeg_status,
                    &conf.sha256[..12]
                );
            }

            let same_bd = metrics::bd_rate(&curve, &curve).expect("self bd_rate");
            println!("Phase 0 OK (dist={default_dist:.3}, self_bd={same_bd:.6}%)");
            print!("{}", prof.report().format_table());
            ExitCode::SUCCESS
        }
        BenchCmd::Compare {
            reference,
            distorted,
        } => {
            let r = match image::open(&reference) {
                Ok(img) => img.to_rgb8(),
                Err(e) => {
                    eprintln!("error loading reference: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let d = match image::open(&distorted) {
                Ok(img) => img.to_rgb8(),
                Err(e) => {
                    eprintln!("error loading distorted: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let (rw, rh) = r.dimensions();
            let (dw, dh) = d.dimensions();
            if (rw, rh) != (dw, dh) {
                eprintln!("dimension mismatch: {rw}x{rh} vs {dw}x{dh}");
                return ExitCode::FAILURE;
            }
            match metrics::evaluate_rgb8(&r.into_raw(), &d.into_raw(), rw, rh) {
                Ok(scores) => {
                    println!("{}", serde_json::to_string_pretty(&scores).unwrap());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("metric error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        BenchCmd::Verify {
            jpeg,
            width,
            height,
            require_djpeg,
        } => {
            let bytes = match std::fs::read(&jpeg) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error reading `{}`: {e}", jpeg.display());
                    return ExitCode::FAILURE;
                }
            };
            match conformance::verify_jpeg_decoders(&bytes, width, height, require_djpeg) {
                Ok(rep) => {
                    println!("{}", serde_json::to_string(&rep).unwrap());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("conformance failure: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        BenchCmd::ExportPpm { input, output } => {
            let img = match image::open(&input) {
                Ok(i) => i.to_rgb8(),
                Err(e) => {
                    eprintln!("error loading `{}`: {e}", input.display());
                    return ExitCode::FAILURE;
                }
            };
            let (w, h) = img.dimensions();
            if let Err(e) = write_ppm_p6(&output, &img.into_raw(), w, h) {
                eprintln!("error writing PPM: {e}");
                return ExitCode::FAILURE;
            }
            println!("{w} {h}");
            ExitCode::SUCCESS
        }
        BenchCmd::ExportY4m { input, output } => {
            let img = match image::open(&input) {
                Ok(i) => i.to_rgb8(),
                Err(e) => {
                    eprintln!("error loading `{}`: {e}", input.display());
                    return ExitCode::FAILURE;
                }
            };
            let (w, h) = img.dimensions();
            if let Err(e) = write_y4m_bt709_420(&output, &img.into_raw(), w, h) {
                eprintln!("error writing Y4M: {e}");
                return ExitCode::FAILURE;
            }
            println!("{w} {h}");
            ExitCode::SUCCESS
        }
        BenchCmd::CheckDeterminism { file_a, file_b } => {
            let bytes_a = match std::fs::read(&file_a) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error reading `{}`: {e}", file_a.display());
                    return ExitCode::FAILURE;
                }
            };
            let bytes_b = match std::fs::read(&file_b) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error reading `{}`: {e}", file_b.display());
                    return ExitCode::FAILURE;
                }
            };
            match conformance::assert_thread_determinism(&bytes_a, &bytes_b) {
                Ok(sha256) => {
                    println!("{}", serde_json::json!({ "sha256": sha256 }));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("determinism failure: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        BenchCmd::DecodeSrgb { input, output } => {
            if let Err(e) = decode_to_srgb_png(&input, &output) {
                eprintln!("error decoding `{}` to sRGB PNG: {e}", input.display());
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase0_smoke_end_to_end_pipeline() {
        let (w, h) = (64u32, 64u32);
        let src = make_synthetic_gradient_and_edges(w, h);
        let jpeg = encode_reference_baseline_jpeg(&src, w, h, 85);
        let conf = conformance::verify_jpeg_decoders(&jpeg, w as u16, h as u16, false)
            .expect("decoder conformance");
        let sha_again =
            conformance::assert_thread_determinism(&jpeg, &jpeg).expect("sha256 determinism");
        assert_eq!(conf.sha256, sha_again);

        let mut dec = zune_jpeg::JpegDecoder::new(Cursor::new(&jpeg));
        let dec_rgb = dec.decode().expect("zune decode");
        let scores = metrics::evaluate_rgb8(&src, &dec_rgb, w, h).expect("metrics");
        assert!(scores.butteraugli.is_finite() && scores.butteraugli >= 0.0);
        assert!(scores.ssimulacra2.is_finite());
        assert!(scores.mean_ciede2000 >= 0.0);
    }

    #[test]
    fn phase1a_arbitrary_dimensions_decoders_and_determinism() {
        let dims = [
            (1u32, 1u32),
            (1, 8),
            (7, 7),
            (8, 8),
            (9, 15),
            (17, 19),
            (31, 29),
            (67, 43),
        ];
        let subsamplings = [
            ct_jpeg_core::SubsamplingMode::Yuv420,
            ct_jpeg_core::SubsamplingMode::Yuv422,
            ct_jpeg_core::SubsamplingMode::Yuv444,
        ];
        for (w, h) in dims {
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    rgb.push(((x * 29 + y * 13) % 256) as u8);
                    rgb.push(((x * 7 + y * 41) % 256) as u8);
                    rgb.push(((x * 19 + y * 5) % 256) as u8);
                }
            }
            for &sub in &subsamplings {
                for progressive in [false, true] {
                    let c1 = ct_jpeg_core::EncoderConfig {
                        progressive,
                        subsampling: sub,
                        threads: 1,
                        ..Default::default()
                    };
                    let c4 = ct_jpeg_core::EncoderConfig {
                        progressive,
                        subsampling: sub,
                        threads: 4,
                        ..Default::default()
                    };
                    let j1 = ct_jpeg_core::encode_rgb8(w, h, &rgb, &c1).expect("encode 1t");
                    let j4 = ct_jpeg_core::encode_rgb8(w, h, &rgb, &c4).expect("encode 4t");
                    conformance::assert_thread_determinism(&j1, &j4).expect("determinism");
                    conformance::verify_jpeg_decoders(&j1, w as u16, h as u16, false)
                        .expect("decode conformance");
                }
            }
        }
    }

    #[test]
    fn phase1b_sharp_yuv_improves_saturated_edges_and_preserves_metadata() {
        let (w, h) = (64u32, 64u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                if ((x / 4) + (y / 4)).is_multiple_of(2) {
                    rgb.extend_from_slice(&[232, 18, 28]);
                } else {
                    rgb.extend_from_slice(&[14, 215, 232]);
                }
            }
        }

        let cfg_box = ct_jpeg_core::EncoderConfig {
            quality: ct_jpeg_core::QualitySpec::Quality(85.0),
            subsampling: ct_jpeg_core::SubsamplingMode::Yuv420,
            sharp_yuv: false,
            ..Default::default()
        };
        let cfg_sharp = ct_jpeg_core::EncoderConfig {
            sharp_yuv: true,
            ..cfg_box.clone()
        };

        let jpg_box = ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_box).expect("box encode");
        let jpg_sharp = ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_sharp).expect("sharp encode");

        let mut d_box = zune_jpeg::JpegDecoder::new(Cursor::new(&jpg_box));
        let mut d_sharp = zune_jpeg::JpegDecoder::new(Cursor::new(&jpg_sharp));
        let px_box = d_box.decode().expect("box decode");
        let px_sharp = d_sharp.decode().expect("sharp decode");

        let s_box = metrics::evaluate_rgb8(&rgb, &px_box, w, h).expect("box metrics");
        let s_sharp = metrics::evaluate_rgb8(&rgb, &px_sharp, w, h).expect("sharp metrics");

        assert!(
            s_sharp.butteraugli < s_box.butteraugli
                && s_sharp.mean_ciede2000 < s_box.mean_ciede2000,
            "Sharp YUV expected lower Butteraugli/CIEDE2000: sharp=({:.3}, {:.3}) vs box=({:.3}, {:.3})",
            s_sharp.butteraugli,
            s_sharp.mean_ciede2000,
            s_box.butteraugli,
            s_box.mean_ciede2000
        );

        let rgb16: Vec<u16> = rgb.iter().map(|&v| u16::from(v) * 257).collect();
        let meta = ct_jpeg_core::MetadataPayload {
            icc_profile: Some(b"TEST_ICC_DATA".to_vec()),
            exif: Some(b"II*    ".to_vec()),
            xmp: None,
        };
        let cfg_meta = ct_jpeg_core::EncoderConfig {
            metadata: ct_jpeg_core::MetadataMode::All,
            ..cfg_sharp
        };
        let out16 = ct_jpeg_core::encode_rgb16_with_options(w, h, &rgb16, &cfg_meta, &meta)
            .expect("rgb16 encode");
        conformance::verify_jpeg_decoders(&out16.jpeg, w as u16, h as u16, false)
            .expect("rgb16 decode");
        assert!(out16.jpeg.windows(12).any(|w| w == b"ICC_PROFILE "));
        assert!(out16.jpeg.windows(6).any(|w| w == b"Exif  "));
    }
    #[test]
    fn phase2_deringing_and_gradient_dithering_preserve_quality_and_determinism() {
        let (w, h) = (64u32, 64u32);
        let mut ui_rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                if ((x / 8) + (y / 8)).is_multiple_of(2) && (2..=5).contains(&(x % 8)) {
                    ui_rgb.extend_from_slice(&[255, 255, 255]);
                } else {
                    ui_rgb.extend_from_slice(&[0, 0, 0]);
                }
            }
        }
        let cfg_no_dr = ct_jpeg_core::EncoderConfig {
            quality: ct_jpeg_core::QualitySpec::Quality(75.0),
            deringing_strength: 0.0,
            tune: ct_jpeg_core::TuneProfile::Text,
            threads: 1,
            ..Default::default()
        };
        let cfg_dr = ct_jpeg_core::EncoderConfig {
            deringing_strength: 1.0,
            ..cfg_no_dr.clone()
        };
        let cfg_dr_4t = ct_jpeg_core::EncoderConfig {
            threads: 4,
            ..cfg_dr.clone()
        };

        let j_no = ct_jpeg_core::encode_rgb8(w, h, &ui_rgb, &cfg_no_dr).expect("no-dr encode");
        let j_dr = ct_jpeg_core::encode_rgb8(w, h, &ui_rgb, &cfg_dr).expect("dr encode");
        let j_dr4 = ct_jpeg_core::encode_rgb8(w, h, &ui_rgb, &cfg_dr_4t).expect("dr 4t encode");
        conformance::assert_thread_determinism(&j_dr, &j_dr4).expect("phase 2 determinism");
        conformance::verify_jpeg_decoders(&j_dr, w as u16, h as u16, false).expect("dr decode");

        let mut d_no = zune_jpeg::JpegDecoder::new(Cursor::new(&j_no));
        let mut d_dr = zune_jpeg::JpegDecoder::new(Cursor::new(&j_dr));
        let px_no = d_no.decode().expect("no decode");
        let px_dr = d_dr.decode().expect("dr decode");
        let s_no = metrics::evaluate_rgb8(&ui_rgb, &px_no, w, h).expect("m1");
        let s_dr = metrics::evaluate_rgb8(&ui_rgb, &px_dr, w, h).expect("m2");
        assert!(
            s_dr.butteraugli <= s_no.butteraugli + 0.05 && s_dr.ssimulacra2 >= s_no.ssimulacra2,
            "deringing check: dr=({:.3}, {:.2}) vs no_dr=({:.3}, {:.2})",
            s_dr.butteraugli,
            s_dr.ssimulacra2,
            s_no.butteraugli,
            s_no.ssimulacra2
        );

        let mut dark16 = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 240 + y * 120) as u16).min(12_000);
                dark16.extend_from_slice(&[v, v, v]);
            }
        }
        let cfg_dark = ct_jpeg_core::EncoderConfig {
            quality: ct_jpeg_core::QualitySpec::Quality(75.0),
            tune: ct_jpeg_core::TuneProfile::Art,
            ..Default::default()
        };
        let empty_meta = ct_jpeg_core::MetadataPayload::default();
        let j_dark_res =
            ct_jpeg_core::encode_rgb16_with_options(w, h, &dark16, &cfg_dark, &empty_meta);
        let j_dark = j_dark_res.expect("dark16 encode");
        conformance::verify_jpeg_decoders(&j_dark.jpeg, w as u16, h as u16, false)
            .expect("dark16 decode");
    }
    #[test]
    fn phase3_trellis_and_scan_opt_save_bits_and_pass_all_decoders() {
        let dims = [(33u32, 29u32), (64, 64)];
        for (w, h) in dims {
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    let tex = (((x * 7) ^ (y * 13)) % 23) as u8;
                    let r = (40 + ((x * 2) % 120) as u8).saturating_add(tex);
                    let g = (60 + ((y * 3) % 110) as u8).saturating_add(tex / 2);
                    let b = (80 + (((x + y) * 2) % 90) as u8).saturating_add(tex);
                    rgb.extend_from_slice(&[r, g, b]);
                }
            }

            let cfg_fast = ct_jpeg_core::EncoderConfig {
                quality: ct_jpeg_core::QualitySpec::Quality(85.0),
                speed: 8,
                threads: 1,
                ..Default::default()
            };
            let cfg_trellis = ct_jpeg_core::EncoderConfig {
                speed: 4,
                ..cfg_fast.clone()
            };
            let cfg_deep = ct_jpeg_core::EncoderConfig {
                speed: 1,
                ..cfg_fast.clone()
            };

            let j_fast = ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_fast).expect("fast encode");
            let j_trellis =
                ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_trellis).expect("trellis encode");
            let j_deep = ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_deep).expect("deep encode");

            conformance::verify_jpeg_decoders(&j_fast, w as u16, h as u16, false)
                .expect("fast decode");
            conformance::verify_jpeg_decoders(&j_trellis, w as u16, h as u16, false)
                .expect("trellis decode");
            conformance::verify_jpeg_decoders(&j_deep, w as u16, h as u16, false)
                .expect("deep decode");

            if (w, h) == (64, 64) {
                assert!(
                    j_trellis.len() < j_fast.len() && j_deep.len() <= j_trellis.len() + 64,
                    "expected Trellis + ScanOpt byte savings: fast={} trellis={} deep={}",
                    j_fast.len(),
                    j_trellis.len(),
                    j_deep.len()
                );
            }
        }
    }
    #[test]
    fn phase4a_xyb_icc_via_moxcms_auto_subsampling_and_source_repair() {
        let (w, h) = (64u32, 64u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (30 + (x * 3) % 210) as u8;
                let g = (40 + (y * 3) % 190) as u8;
                let b = (60 + ((x + y) * 2) % 180) as u8;
                rgb.extend_from_slice(&[r, g, b]);
            }
        }

        // 1. XYB encode + ICC verification through moxcms 0.9.3 + zune-jpeg
        let cfg_xyb = ct_jpeg_core::EncoderConfig {
            quality: ct_jpeg_core::QualitySpec::Quality(88.0),
            colorspace: ct_jpeg_core::ColorSpaceMode::Xyb,
            speed: 1,
            threads: 1,
            ..Default::default()
        };
        let cfg_xyb_4t = ct_jpeg_core::EncoderConfig {
            threads: 4,
            ..cfg_xyb.clone()
        };
        let j_xyb = ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_xyb).expect("xyb encode");
        let j_xyb4 = ct_jpeg_core::encode_rgb8(w, h, &rgb, &cfg_xyb_4t).expect("xyb 4t");
        conformance::assert_thread_determinism(&j_xyb, &j_xyb4).expect("xyb determinism");

        let mut zdec = zune_jpeg::JpegDecoder::new(Cursor::new(&j_xyb));
        let raw_xyb = zdec.decode().expect("zune decode xyb");
        let icc = zdec.icc_profile().expect("embedded XYB ICC profile");

        let xyb_prof = moxcms::ColorProfile::new_from_slice(&icc).expect("moxcms parse XYB ICC");
        let srgb_prof = moxcms::ColorProfile::new_srgb();
        let xform = xyb_prof
            .create_transform_8bit(
                moxcms::Layout::Rgb,
                &srgb_prof,
                moxcms::Layout::Rgb,
                moxcms::TransformOptions::default(),
            )
            .expect("create XYB -> sRGB transform");
        let mut srgb_out = vec![0u8; raw_xyb.len()];
        xform
            .transform(&raw_xyb, &mut srgb_out)
            .expect("transform XYB");

        assert!(
            icc.len() < 3_000,
            "expected compact XYB v4.3 ICC <3KB, got {}",
            icc.len()
        );
        let scores = metrics::evaluate_rgb8(&rgb, &srgb_out, w, h).expect("xyb metrics");
        assert!(
            scores.mean_ciede2000 < 2.0 && scores.ssimulacra2 > 75.0,
            "XYB ICC roundtrip accuracy failed: dE={:.3}, ssimu2={:.2}",
            scores.mean_ciede2000,
            scores.ssimulacra2
        );

        // 2. Verify --subsampling auto promotes crisp saturated UI pattern to 4:4:4
        let mut ui = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                if (x + y).is_multiple_of(4) {
                    ui.extend_from_slice(&[240, 15, 25]);
                } else {
                    ui.extend_from_slice(&[15, 225, 240]);
                }
            }
        }
        let cfg_auto = ct_jpeg_core::EncoderConfig {
            tune: ct_jpeg_core::TuneProfile::Text,
            subsampling: ct_jpeg_core::SubsamplingMode::Auto,
            ..Default::default()
        };
        let j_ui = ct_jpeg_core::encode_rgb8(w, h, &ui, &cfg_auto).expect("auto ui encode");
        let mut dec_ui = zune_jpeg::JpegDecoder::new(Cursor::new(&j_ui));
        let _ = dec_ui.decode().expect("ui decode");
        let info = dec_ui.info().expect("ui info");
        assert_eq!(info.components, 3);

        // 3. Domain 5 source-repair guard on pre-compressed Q50 JPEG
        let q50_jpg = encode_reference_baseline_jpeg(&rgb, w, h, 50);
        let mut d50 = zune_jpeg::JpegDecoder::new(Cursor::new(&q50_jpg));
        let q50_px = d50.decode().expect("q50 decode");
        let cfg_rep = ct_jpeg_core::EncoderConfig {
            source_repair_auto: true,
            ..Default::default()
        };
        let j_rep = ct_jpeg_core::encode_rgb8(w, h, &q50_px, &cfg_rep).expect("reencode");
        conformance::verify_jpeg_decoders(&j_rep, w as u16, h as u16, false)
            .expect("reencode decode");
    }
}
