mod conformance;
mod metrics;

use std::io::Cursor;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use image::ImageEncoder;
use image::codecs::jpeg::JpegEncoder;

#[derive(Debug, Parser)]
#[command(name = "ct-jpeg-bench", about = "CT-JPEG Metrology & Conformance Harness")]
struct Cli {
    #[command(subcommand)]
    cmd: BenchCmd,
}

#[derive(Debug, Subcommand)]
enum BenchCmd {
    /// Runs an in-memory Phase 0 synthetic 5-domain smoke benchmark using baseline JPEG.
    Smoke {
        /// Fail if external `djpeg` (libjpeg-turbo) is not installed.
        #[arg(long)]
        require_djpeg: bool,
    },
    /// Evaluates perceptual scores between a reference PNG and a candidate JPEG/PNG.
    Compare {
        reference: PathBuf,
        distorted: PathBuf,
    },
}

fn make_synthetic_gradient_and_edges(width: u32, height: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            // Smooth dark gradient background (Domain 2) + crisp saturated UI rect (Domain 4)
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        BenchCmd::Smoke { require_djpeg } => {
            let (w, h) = (128u32, 128u32);
            let src = make_synthetic_gradient_and_edges(w, h);
            let mut curve = Vec::new();

            for q in [45u8, 65, 80, 92] {
                let jpeg = encode_reference_baseline_jpeg(&src, w, h, q);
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
            println!("Phase 0 Metrology Smoke OK (self BD-rate={same_bd:.6}%)");
            ExitCode::SUCCESS
        }
        BenchCmd::Compare { reference, distorted } => {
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
}
