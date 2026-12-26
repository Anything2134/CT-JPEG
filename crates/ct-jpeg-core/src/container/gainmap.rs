//! Standards-compliant ISO 21496-1 (APP2) + CIPA DC-007 MPF HDR Gain Map writer.
//!
//! Produces a backward-compatible SDR base JPEG containing an `APP2` ISO 21496-1
//! version marker and an `APP2 MPF` directory pointing (relative to the MPF TIFF
//! header `II*\0`) to the appended logarithmic grayscale Gain Map JPEG.

use crate::color::sharpyuv::{linear_to_srgb_01, srgb_to_linear_01};
use crate::{
    ColorSpaceMode, EncodeError, EncoderConfig, MetadataMode, MetadataPayload, QualitySpec,
    SubsamplingMode, encode_gray8_with_options, encode_rgb8_with_options,
};

const ISO_GAINMAP_URN: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const MPF_SIGNATURE: &[u8] = b"MPF\0";
// Byte layout of fixed MPF payload after `APP2` marker(2)+len(2)+`MPF\0`(4):
// II*\0(4) + ifd_off(4) + count(2) + 3*entry(36) + next_ifd(4) + ver(4) + 2*mp_entry(32) = 86B
const MPF_TIFF_LEN: usize = 86;
// Offset of Entry 1 (gain map) `size` and `data_offset` relative to start of `II*\0`
const MPF_ENTRY0_SIZE_REL: usize = 58;
const MPF_ENTRY1_SIZE_REL: usize = 74;
const MPF_ENTRY1_OFF_REL: usize = 78;

/// Tone-maps linear HDR RGB `[0.0, +inf)` to sRGB `u8` SDR + logarithmic Gain Map plane.
#[must_use]
pub fn tone_map_and_extract_gainmap(hdr_linear_rgb: &[f32]) -> (Vec<u8>, Vec<u8>, f32, f32) {
    let (px, _) = hdr_linear_rgb.as_chunks::<3>();
    let mut max_log2 = 0.0f32;
    let mut min_log2 = 0.0f32;
    let mut log_gains = Vec::with_capacity(px.len());
    let mut sdr_rgb8 = Vec::with_capacity(px.len() * 3);

    for &[r_in, g_in, b_in] in px {
        let rl = r_in.max(0.0);
        let gl = g_in.max(0.0);
        let bl = b_in.max(0.0);
        let peak = rl.max(gl).max(bl);

        // Reinhard shoulder preserves SDR highlight continuity while reserving HDR headroom
        let tm_scale = if peak > 1e-6 {
            (1.0 / (1.0 + peak * 0.25)).min(1.0 / peak.max(1.0))
        } else {
            1.0
        };
        let rs = (rl * tm_scale).clamp(0.0, 1.0);
        let gs = (gl * tm_scale).clamp(0.0, 1.0);
        let bs = (bl * tm_scale).clamp(0.0, 1.0);

        sdr_rgb8.push((linear_to_srgb_01(rs) * 255.0).round().clamp(0.0, 255.0) as u8);
        sdr_rgb8.push((linear_to_srgb_01(gs) * 255.0).round().clamp(0.0, 255.0) as u8);
        sdr_rgb8.push((linear_to_srgb_01(bs) * 255.0).round().clamp(0.0, 255.0) as u8);

        let sdr_y = (0.2126 * rs + 0.7152 * gs + 0.0722 * bs).max(1.0 / 64.0);
        let hdr_y = (0.2126 * rl + 0.7152 * gl + 0.0722 * bl).max(1.0 / 64.0);
        let gain = ((hdr_y + 1.0 / 64.0) / (sdr_y + 1.0 / 64.0)).log2();
        min_log2 = min_log2.min(gain);
        max_log2 = max_log2.max(gain);
        log_gains.push(gain);
    }

    let min_cap = min_log2.min(0.0);
    let max_cap = max_log2.max(min_cap + 1.0);
    let span = max_cap - min_cap;
    let gainmap_gray8: Vec<u8> = log_gains
        .into_iter()
        .map(|g| (((g - min_cap) / span) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();

    (sdr_rgb8, gainmap_gray8, min_cap, max_cap)
}

fn build_iso_primary_app2() -> Vec<u8> {
    let payload_len = ISO_GAINMAP_URN.len() + 4;
    let marker_len = (2 + payload_len) as u16;
    let mut seg = Vec::with_capacity(4 + payload_len);
    seg.extend_from_slice(&[0xFF, 0xE2]);
    seg.extend_from_slice(&marker_len.to_be_bytes());
    seg.extend_from_slice(ISO_GAINMAP_URN);
    seg.extend_from_slice(&0u16.to_be_bytes()); // min_version
    seg.extend_from_slice(&0u16.to_be_bytes()); // writer_version
    seg
}

fn build_iso_gainmap_app2(min_log2: f32, max_log2: f32) -> Vec<u8> {
    const DEN: u32 = 1000;
    let min_n = (min_log2 * DEN as f32).round() as i32;
    let max_n = (max_log2 * DEN as f32).round() as i32;
    let hdr_headroom_n = (max_log2.max(0.0) * DEN as f32).round() as u32;

    // 2(min_v) + 2(writer_v) + 1(flags) + 8(base_hr) + 8(alt_hr) + 40(single channel) = 61 bytes
    let payload_len = ISO_GAINMAP_URN.len() + 61;
    let marker_len = (2 + payload_len) as u16;
    let mut seg = Vec::with_capacity(4 + payload_len);
    seg.extend_from_slice(&[0xFF, 0xE2]);
    seg.extend_from_slice(&marker_len.to_be_bytes());
    seg.extend_from_slice(ISO_GAINMAP_URN);
    seg.extend_from_slice(&0u16.to_be_bytes()); // min_version
    seg.extend_from_slice(&0u16.to_be_bytes()); // writer_version
    seg.push(0x00); // flags: single channel, SDR base rendition
    seg.extend_from_slice(&0u32.to_be_bytes()); // base_hdr_headroom numerator
    seg.extend_from_slice(&1u32.to_be_bytes()); // base_hdr_headroom denominator
    seg.extend_from_slice(&hdr_headroom_n.to_be_bytes());
    seg.extend_from_slice(&DEN.to_be_bytes());
    seg.extend_from_slice(&min_n.to_be_bytes());
    seg.extend_from_slice(&DEN.to_be_bytes());
    seg.extend_from_slice(&max_n.to_be_bytes());
    seg.extend_from_slice(&DEN.to_be_bytes());
    seg.extend_from_slice(&DEN.to_be_bytes()); // gamma numerator (1.0)
    seg.extend_from_slice(&DEN.to_be_bytes()); // gamma denominator
    seg.extend_from_slice(&1i32.to_be_bytes()); // base_offset (1/64)
    seg.extend_from_slice(&64u32.to_be_bytes());
    seg.extend_from_slice(&1i32.to_be_bytes()); // alternate_offset (1/64)
    seg.extend_from_slice(&64u32.to_be_bytes());
    seg
}

fn build_mpf_placeholder_app2() -> Vec<u8> {
    let marker_len = (2 + MPF_SIGNATURE.len() + MPF_TIFF_LEN) as u16;
    let mut seg = Vec::with_capacity(4 + MPF_SIGNATURE.len() + MPF_TIFF_LEN);
    seg.extend_from_slice(&[0xFF, 0xE2]);
    seg.extend_from_slice(&marker_len.to_be_bytes());
    seg.extend_from_slice(MPF_SIGNATURE);

    // TIFF Little-Endian header ("II", 42, IFD offset = 8)
    seg.extend_from_slice(b"II");
    seg.extend_from_slice(&42u16.to_le_bytes());
    seg.extend_from_slice(&8u32.to_le_bytes());

    // MP Index IFD: 3 entries
    seg.extend_from_slice(&3u16.to_le_bytes());
    // Tag 0xB000: MPFVersion (UNDEFINED, count 4, inline "0100")
    seg.extend_from_slice(&0xB000u16.to_le_bytes());
    seg.extend_from_slice(&7u16.to_le_bytes());
    seg.extend_from_slice(&4u32.to_le_bytes());
    seg.extend_from_slice(b"0100");
    // Tag 0xB001: NumberOfImages (LONG, count 1, inline 2)
    seg.extend_from_slice(&0xB001u16.to_le_bytes());
    seg.extend_from_slice(&4u16.to_le_bytes());
    seg.extend_from_slice(&1u32.to_le_bytes());
    seg.extend_from_slice(&2u32.to_le_bytes());
    // Tag 0xB002: MPEntry (UNDEFINED, count 32, offset = 54 from `II*\0`)
    seg.extend_from_slice(&0xB002u16.to_le_bytes());
    seg.extend_from_slice(&7u16.to_le_bytes());
    seg.extend_from_slice(&32u32.to_le_bytes());
    seg.extend_from_slice(&54u32.to_le_bytes());
    // Next IFD offset = 0
    seg.extend_from_slice(&0u32.to_le_bytes());
    // Wait: align offset 50..54 with MPF version marker? Actually offset 54 starts right after!
    // Check byte count: 8(hdr)+2(cnt)+36(tags)+4(next)=50 -> add 4-byte padding so MPEntry is at 54
    seg.extend_from_slice(&[0u8; 4]);

    // Entry 0 (Primary SDR image): attr=0x00030000, size=placeholder, offset=0, dep=0,0
    seg.extend_from_slice(&0x0003_0000u32.to_le_bytes());
    seg.extend_from_slice(&0u32.to_le_bytes()); // patched @ rel 58
    seg.extend_from_slice(&0u32.to_le_bytes());
    seg.extend_from_slice(&0u32.to_le_bytes());

    // Entry 1 (Gain Map image): attr=0x00000000, size=placeholder, offset=placeholder, dep=0,0
    seg.extend_from_slice(&0x0000_0000u32.to_le_bytes());
    seg.extend_from_slice(&0u32.to_le_bytes()); // patched @ rel 74
    seg.extend_from_slice(&0u32.to_le_bytes()); // patched @ rel 78
    seg.extend_from_slice(&0u32.to_le_bytes());

    debug_assert_eq!(seg.len(), 4 + MPF_SIGNATURE.len() + MPF_TIFF_LEN);
    seg
}

/// Inserts `extra_segments` immediately after `SOI` + optional `APP0` header.
fn insert_after_soi_app0(jpeg: &[u8], extra_segments: &[u8]) -> (Vec<u8>, usize) {
    let insert_pos = if jpeg.len() >= 20 && jpeg[2] == 0xFF && jpeg[3] == 0xE0 {
        let app0_len = usize::from(u16::from_be_bytes([jpeg[4], jpeg[5]]));
        4 + app0_len
    } else {
        2
    };
    let mut out = Vec::with_capacity(jpeg.len() + extra_segments.len());
    out.extend_from_slice(&jpeg[..insert_pos]);
    out.extend_from_slice(extra_segments);
    out.extend_from_slice(&jpeg[insert_pos..]);
    (out, insert_pos)
}

/// Encodes an HDR linear RGB (`[0.0, +inf)`) buffer into an ISO 21496-1 + MPF dual-JPEG container.
pub fn encode_hdr_gainmap_f32(
    width: u32,
    height: u32,
    hdr_linear_rgb: &[f32],
    config: &EncoderConfig,
    meta: &MetadataPayload,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
        return Err(EncodeError::InvalidDimensions { width, height });
    }
    let expected = (width as usize) * (height as usize) * 3;
    if hdr_linear_rgb.len() != expected {
        return Err(EncodeError::BufferSizeMismatch {
            expected,
            actual: hdr_linear_rgb.len(),
        });
    }

    let (sdr_rgb8, gainmap_gray8, min_log2, max_log2) =
        tone_map_and_extract_gainmap(hdr_linear_rgb);

    // 1. Encode SDR base image (safe YCbCr default)
    let mut sdr_cfg = config.clone();
    sdr_cfg.hdr_gainmap = false;
    sdr_cfg.colorspace = ColorSpaceMode::YCbCr;
    let base_raw = encode_rgb8_with_options(width, height, &sdr_rgb8, &sdr_cfg, meta)?.jpeg;

    // 2. Encode single-channel logarithmic Gain Map
    let gm_cfg = EncoderConfig {
        quality: QualitySpec::Quality(80.0),
        speed: config.speed.max(4),
        subsampling: SubsamplingMode::Yuv444,
        colorspace: ColorSpaceMode::YCbCr,
        metadata: MetadataMode::Strip,
        progressive: false,
        sharp_yuv: false,
        source_repair_auto: false,
        hdr_gainmap: false,
        threads: config.threads,
        profile: false,
        ..Default::default()
    };
    let gm_raw = encode_gray8_with_options(
        width,
        height,
        &gainmap_gray8,
        &gm_cfg,
        &MetadataPayload::default(),
    )?
    .jpeg;
    let gm_iso_app2 = build_iso_gainmap_app2(min_log2, max_log2);
    let (gm_jpeg, _) = insert_after_soi_app0(&gm_raw, &gm_iso_app2);

    // 3. Inject ISO 21496-1 version marker + MPF placeholder into primary SDR JPEG
    let iso_primary = build_iso_primary_app2();
    let mpf_seg = build_mpf_placeholder_app2();
    let mut extra = Vec::with_capacity(iso_primary.len() + mpf_seg.len());
    extra.extend_from_slice(&iso_primary);
    let mpf_tiff_rel_in_extra = extra.len() + 4 + MPF_SIGNATURE.len();
    extra.extend_from_slice(&mpf_seg);

    let (mut primary, insert_pos) = insert_after_soi_app0(&base_raw, &extra);
    let mpf_tiff_start = insert_pos + mpf_tiff_rel_in_extra;
    let primary_len = primary.len();
    let gm_len = gm_jpeg.len();
    let gm_offset_from_tiff = primary_len - mpf_tiff_start;

    // Patch exact MPF sizes and relative offset
    primary[mpf_tiff_start + MPF_ENTRY0_SIZE_REL..mpf_tiff_start + MPF_ENTRY0_SIZE_REL + 4]
        .copy_from_slice(&(primary_len as u32).to_le_bytes());
    primary[mpf_tiff_start + MPF_ENTRY1_SIZE_REL..mpf_tiff_start + MPF_ENTRY1_SIZE_REL + 4]
        .copy_from_slice(&(gm_len as u32).to_le_bytes());
    primary[mpf_tiff_start + MPF_ENTRY1_OFF_REL..mpf_tiff_start + MPF_ENTRY1_OFF_REL + 4]
        .copy_from_slice(&(gm_offset_from_tiff as u32).to_le_bytes());

    primary.extend_from_slice(&gm_jpeg);
    Ok(primary)
}

/// Convenience helper converting sRGB `u8` pixels into linear `[0.0, 1.0]` HDR for Gain Map export.
#[must_use]
pub fn srgb8_to_linear_rgb(rgb8: &[u8]) -> Vec<f32> {
    rgb8.iter()
        .map(|&v| srgb_to_linear_01(f32::from(v) / 255.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_gainmap_mpf_offsets_point_directly_to_secondary_soi() {
        let (w, h) = (32u32, 24u32);
        let mut hdr = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let boost = if x >= 16 { 4.0 } else { 0.4 };
                hdr.push(boost * (0.2 + (x as f32) * 0.02));
                hdr.push(boost * (0.2 + (y as f32) * 0.02));
                hdr.push(boost * 0.3);
            }
        }
        let cfg = EncoderConfig {
            hdr_gainmap: true,
            ..Default::default()
        };
        let container =
            encode_hdr_gainmap_f32(w, h, &hdr, &cfg, &MetadataPayload::default()).expect("gainmap");

        let mpf_pos = container
            .windows(4)
            .position(|w| w == b"MPF\0")
            .expect("MPF signature");
        let tiff_start = mpf_pos + 4;
        assert_eq!(&container[tiff_start..tiff_start + 2], b"II");

        let gm_size = u32::from_le_bytes(
            container[tiff_start + MPF_ENTRY1_SIZE_REL..tiff_start + MPF_ENTRY1_SIZE_REL + 4]
                .try_into()
                .expect("gm size bytes"),
        ) as usize;
        let gm_off = u32::from_le_bytes(
            container[tiff_start + MPF_ENTRY1_OFF_REL..tiff_start + MPF_ENTRY1_OFF_REL + 4]
                .try_into()
                .expect("gm off bytes"),
        ) as usize;
        let gm_start = tiff_start + gm_off;
        assert_eq!(&container[gm_start..gm_start + 2], &[0xFF, 0xD8]);
        assert_eq!(gm_start + gm_size, container.len());
        assert_eq!(&container[container.len() - 2..], &[0xFF, 0xD9]);
        assert!(
            container
                .windows(ISO_GAINMAP_URN.len())
                .any(|w| w == ISO_GAINMAP_URN)
        );
    }
}
