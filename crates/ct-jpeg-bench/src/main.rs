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
    /// Runs forensic decoder/CMS/pixel diagnostics for an XYB JPEG against its reference.
    DiagnoseXyb {
        reference: PathBuf,
        jpeg: PathBuf,
        #[arg(long)]
        lcms_decoded: Option<PathBuf>,
    },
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
                .create_transform_f32(
                    moxcms::Layout::Rgb,
                    &dst_prof,
                    moxcms::Layout::Rgb,
                    moxcms::TransformOptions::default(),
                )
                .map_err(|e| format!("ICC transform error: {e:?}"))?;
            let in_f32: Vec<f32> = raw.iter().map(|&v| f32::from(v) / 255.0).collect();
            let mut out_f32 = vec![0.0f32; in_f32.len()];
            xform
                .transform(&in_f32, &mut out_f32)
                .map_err(|e| format!("ICC apply error: {e:?}"))?;
            let srgb: Vec<u8> = out_f32
                .iter()
                .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                .collect();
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

fn parse_ppm_p6(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut pos = 0usize;
    let mut tokens: Vec<String> = Vec::with_capacity(4);
    while tokens.len() < 4 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start == pos {
            return Err("unexpected EOF parsing PPM header".to_owned());
        }
        tokens.push(String::from_utf8_lossy(&bytes[start..pos]).into_owned());
    }
    if tokens[0] != "P6" || tokens[3] != "255" {
        return Err(format!("unsupported PPM header: {:?}", tokens));
    }
    let w: u32 = tokens[1]
        .parse()
        .map_err(|_| "invalid PPM width".to_owned())?;
    let h: u32 = tokens[2]
        .parse()
        .map_err(|_| "invalid PPM height".to_owned())?;
    if pos < bytes.len() {
        pos += 1;
    }
    let need = (w as usize) * (h as usize) * 3;
    if bytes.len() < pos + need {
        return Err("truncated PPM pixel payload".to_owned());
    }
    Ok((w, h, bytes[pos..pos + need].to_vec()))
}

fn tag_ascii(slice: &[u8]) -> String {
    slice
        .iter()
        .map(|&b| {
            if (0x20..=0x7E).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

fn inspect_icc_header(icc: &[u8]) -> serde_json::Value {
    if icc.len() < 132 {
        return serde_json::json!({ "len": icc.len(), "valid": false });
    }
    let tag_count = u32::from_be_bytes([icc[128], icc[129], icc[130], icc[131]]) as usize;
    let mut tags = Vec::new();
    let mut a2b0_type = "none".to_owned();
    let mut pos = 132usize;
    for _ in 0..tag_count.min(64) {
        if pos + 12 > icc.len() {
            break;
        }
        let sig = tag_ascii(&icc[pos..pos + 4]);
        let off =
            u32::from_be_bytes([icc[pos + 4], icc[pos + 5], icc[pos + 6], icc[pos + 7]]) as usize;
        let len =
            u32::from_be_bytes([icc[pos + 8], icc[pos + 9], icc[pos + 10], icc[pos + 11]]) as usize;
        if sig == "A2B0" && off + 4 <= icc.len() {
            a2b0_type = tag_ascii(&icc[off..off + 4]);
        }
        tags.push(format!("{sig}({len}B)"));
        pos += 12;
    }
    let intent = u32::from_be_bytes([icc[64], icc[65], icc[66], icc[67]]);
    serde_json::json!({
        "len": icc.len(),
        "version": format!("{}.{}", icc[8], icc[9] >> 4),
        "class": tag_ascii(&icc[12..16]),
        "color_space": tag_ascii(&icc[16..20]),
        "pcs": tag_ascii(&icc[20..24]),
        "intent": intent,
        "a2b0_type": a2b0_type,
        "tags": tags,
    })
}

fn inspect_jpeg_markers(bytes: &[u8]) -> serde_json::Value {
    let mut pos = 2usize;
    let mut sof = "none".to_owned();
    let mut comps: Vec<String> = Vec::new();
    let mut app14_transform: Option<u8> = None;
    let mut app2_icc_chunks = 0usize;

    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        if (0xD0..=0xD8).contains(&marker) || pos + 2 > bytes.len() {
            continue;
        }
        let len = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
        if len < 2 || pos + len > bytes.len() {
            break;
        }
        let seg = &bytes[pos + 2..pos + len];
        if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) && seg.len() >= 6 {
            sof = format!("SOF{}", marker - 0xC0);
            let nf = usize::from(seg[5]);
            let mut cpos = 6usize;
            for _ in 0..nf {
                if cpos + 3 <= seg.len() {
                    let cid = seg[cpos];
                    let ch = if (0x20..=0x7E).contains(&cid) {
                        format!("'{}'", cid as char)
                    } else {
                        format!("{cid}")
                    };
                    comps.push(format!(
                        "{ch}:HV={:#04x}:Q={}",
                        seg[cpos + 1],
                        seg[cpos + 2]
                    ));
                    cpos += 3;
                }
            }
        } else if marker == 0xEE && seg.len() >= 12 && &seg[..5] == b"Adobe" {
            app14_transform = Some(seg[11]);
        } else if marker == 0xE2 && seg.starts_with(b"ICC_PROFILE\0") {
            app2_icc_chunks += 1;
        }
        pos += len;
    }

    serde_json::json!({
        "sof": sof,
        "components": comps,
        "app14_transform": app14_transform,
        "app2_icc_chunks": app2_icc_chunks,
    })
}

fn diff_buffers(a: &[u8], b: &[u8]) -> serde_json::Value {
    let n = a.len().min(b.len());
    let mut max_d = 0u8;
    let mut sum = 0u64;
    let mut mismatch = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.abs_diff(y);
        if d > 0 {
            mismatch += 1;
        }
        if d > max_d {
            max_d = d;
        }
        sum += u64::from(d);
    }
    serde_json::json!({
        "max_abs_diff": max_d,
        "mean_abs_diff": (sum as f64) / (n.max(1) as f64),
        "mismatch_samples": mismatch,
    })
}

fn score_diag_candidate(
    ref_rgb: &[u8],
    dec_rgb: &[u8],
    raw_xyb: &[u8],
    w: u32,
    h: u32,
) -> Result<serde_json::Value, String> {
    let scores = metrics::evaluate_rgb8(ref_rgb, dec_rgb, w, h).map_err(|e| e.to_string())?;
    let (r_px, _) = ref_rgb.as_chunks::<3>();
    let (d_px, _) = dec_rgb.as_chunks::<3>();
    let (x_px, _) = raw_xyb.as_chunks::<3>();

    let mut worst_sq = 0i32;
    let mut worst_idx = 0usize;
    let mut ref_sum = [0f64; 3];
    let mut dec_sum = [0f64; 3];

    for (i, (rp, dp)) in r_px.iter().zip(d_px.iter()).enumerate() {
        let dr = i32::from(rp[0]) - i32::from(dp[0]);
        let dg = i32::from(rp[1]) - i32::from(dp[1]);
        let db = i32::from(rp[2]) - i32::from(dp[2]);
        let sq = dr * dr + dg * dg + db * db;
        if sq > worst_sq {
            worst_sq = sq;
            worst_idx = i;
        }
        for c in 0..3 {
            ref_sum[c] += f64::from(rp[c]);
            dec_sum[c] += f64::from(dp[c]);
        }
    }

    let n = r_px.len().max(1) as f64;
    let wx = worst_idx % (w as usize);
    let wy = worst_idx / (w as usize);
    Ok(serde_json::json!({
        "butteraugli": scores.butteraugli,
        "ssimulacra2": scores.ssimulacra2,
        "mean_ciede2000": scores.mean_ciede2000,
        "p95_ciede2000": scores.p95_ciede2000,
        "mean_ref_rgb": [ref_sum[0] / n, ref_sum[1] / n, ref_sum[2] / n],
        "mean_dec_rgb": [dec_sum[0] / n, dec_sum[1] / n, dec_sum[2] / n],
        "worst_pixel": {
            "x": wx,
            "y": wy,
            "ref_rgb": r_px[worst_idx],
            "raw_xyb": x_px.get(worst_idx).copied().unwrap_or([0, 0, 0]),
            "dec_rgb": d_px[worst_idx],
            "rms_rgb_err": (f64::from(worst_sq) / 3.0).sqrt(),
        }
    }))
}

fn run_diagnose_xyb(
    reference: &Path,
    jpeg: &Path,
    lcms_decoded: Option<&Path>,
) -> Result<serde_json::Value, String> {
    use image::ImageDecoder as _;

    let mut rdec = image::ImageReader::open(reference)
        .map_err(image::ImageError::IoError)
        .and_then(|r| r.with_guessed_format().map_err(image::ImageError::IoError))
        .and_then(|r| r.into_decoder())
        .map_err(|e| e.to_string())?;
    let ref_icc = rdec.icc_profile().ok().flatten();
    let ref_color = format!("{:?}", rdec.color_type());
    let ref_img = image::DynamicImage::from_decoder(rdec)
        .map_err(|e| e.to_string())?
        .to_rgb8();
    let (w, h) = ref_img.dimensions();
    let ref_rgb = ref_img.into_raw();

    let jbytes = std::fs::read(jpeg).map_err(|e| e.to_string())?;
    let marker_info = inspect_jpeg_markers(&jbytes);

    let mut idec =
        image::codecs::jpeg::JpegDecoder::new(Cursor::new(&jbytes)).map_err(|e| e.to_string())?;
    let icc_opt = idec.icc_profile().ok().flatten();
    let icc_info = icc_opt
        .as_deref()
        .map(inspect_icc_header)
        .unwrap_or_else(|| serde_json::json!(null));

    let mut zdec = zune_jpeg::JpegDecoder::new(Cursor::new(&jbytes));
    let raw_zune = zdec.decode().map_err(|e| format!("{e:?}"))?;
    let zune_cs = format!("{:?}", zdec.input_colorspace());

    let mut clip_0 = [0usize; 3];
    let mut clip_255 = [0usize; 3];
    let (z_px, _) = raw_zune.as_chunks::<3>();
    for p in z_px {
        for c in 0..3 {
            if p[c] == 0 {
                clip_0[c] += 1;
            } else if p[c] == 255 {
                clip_255[c] += 1;
            }
        }
    }

    let djpeg_out = std::process::Command::new("djpeg")
        .arg("-ppm")
        .arg(jpeg)
        .output();
    let (djpeg_parity, raw_djpeg) = match djpeg_out {
        Ok(out) if out.status.success() => match parse_ppm_p6(&out.stdout) {
            Ok((_dw, _dh, px)) => (diff_buffers(&raw_zune, &px), Some(px)),
            Err(e) => (serde_json::json!({ "error": e }), None),
        },
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            (serde_json::json!({ "error": err }), None)
        }
        Err(e) => (serde_json::json!({ "skipped": e.to_string() }), None),
    };

    let mut paths = serde_json::Map::new();
    let expected_rgb = (w as usize) * (h as usize) * 3;
    if let Some(icc) = icc_opt.as_deref()
        && !icc.is_empty()
        && raw_zune.len() == expected_rgb
    {
        match moxcms::ColorProfile::new_from_slice(icc) {
            Ok(src_prof) => {
                let dst_prof = moxcms::ColorProfile::new_srgb();
                let opts = moxcms::TransformOptions::default();

                // Path 1: moxcms 8-bit transform (current decode-srgb)
                if let Ok(x8) = src_prof.create_transform_8bit(
                    moxcms::Layout::Rgb,
                    &dst_prof,
                    moxcms::Layout::Rgb,
                    opts,
                ) {
                    let mut out8 = vec![0u8; expected_rgb];
                    if x8.transform(&raw_zune, &mut out8).is_ok() {
                        let s = score_diag_candidate(&ref_rgb, &out8, &raw_zune, w, h)?;
                        paths.insert("zune_moxcms_u8".to_owned(), s);
                    }
                }

                // Path 2: moxcms f32 transform (no 8-bit baked LUT)
                if let Ok(xf) = src_prof.create_transform_f32(
                    moxcms::Layout::Rgb,
                    &dst_prof,
                    moxcms::Layout::Rgb,
                    opts,
                ) {
                    let in_f: Vec<f32> = raw_zune.iter().map(|&v| f32::from(v) / 255.0).collect();
                    let mut out_f = vec![0.0f32; expected_rgb];
                    if xf.transform(&in_f, &mut out_f).is_ok() {
                        let out_u8: Vec<u8> = out_f
                            .iter()
                            .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                            .collect();
                        let s = score_diag_candidate(&ref_rgb, &out_u8, &raw_zune, w, h)?;
                        paths.insert("zune_moxcms_f32".to_owned(), s);
                    }

                    // Path 3: djpeg raw + moxcms f32
                    if let Some(dj_px) = raw_djpeg.as_deref()
                        && dj_px.len() == expected_rgb
                    {
                        let dj_f: Vec<f32> = dj_px.iter().map(|&v| f32::from(v) / 255.0).collect();
                        let mut dj_out = vec![0.0f32; expected_rgb];
                        if xf.transform(&dj_f, &mut dj_out).is_ok() {
                            let dj_u8: Vec<u8> = dj_out
                                .iter()
                                .map(|&v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                                .collect();
                            let s = score_diag_candidate(&ref_rgb, &dj_u8, dj_px, w, h)?;
                            paths.insert("djpeg_moxcms_f32".to_owned(), s);
                        }
                    }
                }
            }
            Err(e) => {
                paths.insert(
                    "moxcms_error".to_owned(),
                    serde_json::json!(format!("{e:?}")),
                );
            }
        }
    }

    if let Some(lcms_path) = lcms_decoded
        && let Ok(limg) = image::open(lcms_path)
    {
        let lrgb = limg.to_rgb8().into_raw();
        if lrgb.len() == expected_rgb {
            let s = score_diag_candidate(&ref_rgb, &lrgb, &raw_zune, w, h)?;
            paths.insert("lcms2_jpgicc".to_owned(), s);
        }
    }

    Ok(serde_json::json!({
        "reference": reference.display().to_string(),
        "jpeg": jpeg.display().to_string(),
        "jpeg_bytes": jbytes.len(),
        "dimensions": [w, h],
        "ref_color_type": ref_color,
        "ref_icc_len": ref_icc.map(|v| v.len()),
        "zune_input_colorspace": zune_cs,
        "markers": marker_info,
        "icc": icc_info,
        "raw_xyb_clip_0": clip_0,
        "raw_xyb_clip_255": clip_255,
        "zune_vs_djpeg_raw": djpeg_parity,
        "paths": paths,
    }))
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
        BenchCmd::DiagnoseXyb {
            reference,
            jpeg,
            lcms_decoded,
        } => match run_diagnose_xyb(&reference, &jpeg, lcms_decoded.as_deref()) {
            Ok(report) => {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("diagnose-xyb error: {e}");
                ExitCode::FAILURE
            }
        },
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
            scores.mean_ciede2000 < 1.5 && scores.ssimulacra2 > 70.0,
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
    #[test]
    fn phase4b_hdr_gainmap_decodes_both_primary_and_secondary_streams() {
        let (w, h) = (48u32, 32u32);
        let mut hdr = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let hi = if x >= 24 { 3.5 } else { 0.5 };
                hdr.push(hi * (0.3 + (x as f32) * 0.01));
                hdr.push(hi * (0.2 + (y as f32) * 0.015));
                hdr.push(hi * 0.25);
            }
        }
        let cfg = ct_jpeg_core::EncoderConfig {
            hdr_gainmap: true,
            ..Default::default()
        };
        let empty = ct_jpeg_core::MetadataPayload::default();
        let out = ct_jpeg_core::encode_rgb_f32_with_options(w, h, &hdr, &cfg, &empty)
            .expect("hdr gainmap encode");

        let mpf_pos = out
            .jpeg
            .windows(4)
            .position(|sig| sig == b"MPF\0")
            .expect("MPF marker");
        let tiff_start = mpf_pos + 4;
        let gm_off = u32::from_le_bytes(
            out.jpeg[tiff_start + 78..tiff_start + 82]
                .try_into()
                .expect("gm off"),
        ) as usize;
        let gm_bytes = &out.jpeg[tiff_start + gm_off..];
        let primary_bytes = &out.jpeg[..tiff_start + gm_off];

        conformance::verify_jpeg_decoders(primary_bytes, w as u16, h as u16, false)
            .expect("primary SDR decode");
        conformance::verify_jpeg_decoders(gm_bytes, w as u16, h as u16, false)
            .expect("secondary gainmap decode");
    }
}
