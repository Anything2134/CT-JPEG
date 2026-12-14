//! Decoder conformance (`zune-jpeg`, `jpeg-decoder`, optional `djpeg`) and
//! SHA-256 thread-determinism verification (Section 6.2 & Invariants IV/V).

use std::fmt::Write as _;
use std::io::{Cursor, Write as _};
use std::process::{Command, Stdio};

use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConformanceError {
    #[error("zune-jpeg decode failed: {0}")]
    ZuneJpeg(String),
    #[error("jpeg-decoder decode failed: {0}")]
    JpegDecoder(String),
    #[error("libjpeg-turbo djpeg failed: {0}")]
    LibjpegTurbo(String),
    #[error(
        "decoded dimension mismatch in {decoder}: expected {exp_w}x{exp_h}, got {got_w}x{got_h}"
    )]
    DimensionMismatch {
        decoder: &'static str,
        exp_w: u16,
        exp_h: u16,
        got_w: u16,
        got_h: u16,
    },
    #[error("non-deterministic SHA-256 across thread counts: 1-thread={t1} vs N-thread={tn}")]
    NonDeterministic { t1: String, tn: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum DjpegStatus {
    Passed,
    SkippedNotInstalled,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ConformanceReport {
    pub sha256: String,
    pub zune_pixels_len: usize,
    pub jpeg_decoder_pixels_len: usize,
    pub djpeg_status: DjpegStatus,
}

/// Computes lowercase SHA-256 hexadecimal digest (compatible with `sha2` 0.11).
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest.iter() {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Verifies a JPEG bitstream across `zune-jpeg`, `jpeg-decoder`, and `djpeg` (if installed).
pub fn verify_jpeg_decoders(
    jpeg_bytes: &[u8],
    expected_width: u16,
    expected_height: u16,
    require_djpeg: bool,
) -> Result<ConformanceReport, ConformanceError> {
    // 1. zune-jpeg (uses std::io::Read + Seek via Cursor in v0.5+)
    let mut zune = zune_jpeg::JpegDecoder::new(Cursor::new(jpeg_bytes));
    let zune_pixels = zune
        .decode()
        .map_err(|e| ConformanceError::ZuneJpeg(format!("{e:?}")))?;
    let z_info = zune
        .info()
        .ok_or_else(|| ConformanceError::ZuneJpeg("missing image info after decode".to_owned()))?;
    if z_info.width != expected_width || z_info.height != expected_height {
        return Err(ConformanceError::DimensionMismatch {
            decoder: "zune-jpeg",
            exp_w: expected_width,
            exp_h: expected_height,
            got_w: z_info.width,
            got_h: z_info.height,
        });
    }

    // 2. image-rs/jpeg-decoder
    let mut jdec = jpeg_decoder::Decoder::new(Cursor::new(jpeg_bytes));
    let jdec_pixels = jdec
        .decode()
        .map_err(|e| ConformanceError::JpegDecoder(format!("{e:?}")))?;
    let j_info = jdec
        .info()
        .ok_or_else(|| ConformanceError::JpegDecoder("missing image info".to_owned()))?;
    if j_info.width != expected_width || j_info.height != expected_height {
        return Err(ConformanceError::DimensionMismatch {
            decoder: "jpeg-decoder",
            exp_w: expected_width,
            exp_h: expected_height,
            got_w: j_info.width,
            got_h: j_info.height,
        });
    }

    // 3. libjpeg-turbo djpeg subprocess probe
    let djpeg_status = match Command::new("djpeg")
        .args(["-ppm", "-outfile", "/dev/null"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(mut child) => {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(jpeg_bytes);
            }
            let out = child
                .wait_with_output()
                .map_err(|e| ConformanceError::LibjpegTurbo(e.to_string()))?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(ConformanceError::LibjpegTurbo(format!(
                    "exit {:?}: {}",
                    out.status.code(),
                    stderr.trim()
                )));
            }
            DjpegStatus::Passed
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && !require_djpeg => {
            DjpegStatus::SkippedNotInstalled
        }
        Err(err) => {
            return Err(ConformanceError::LibjpegTurbo(format!(
                "failed to invoke djpeg: {err}"
            )));
        }
    };

    Ok(ConformanceReport {
        sha256: sha256_hex(jpeg_bytes),
        zune_pixels_len: zune_pixels.len(),
        jpeg_decoder_pixels_len: jdec_pixels.len(),
        djpeg_status,
    })
}

/// Enforces bit-exact SHA-256 equivalence between single-thread and multi-thread outputs.
pub fn assert_thread_determinism(
    single_thread: &[u8],
    multi_thread: &[u8],
) -> Result<String, ConformanceError> {
    let h1 = sha256_hex(single_thread);
    let hn = sha256_hex(multi_thread);
    if h1 != hn {
        return Err(ConformanceError::NonDeterministic { t1: h1, tn: hn });
    }
    Ok(h1)
}
