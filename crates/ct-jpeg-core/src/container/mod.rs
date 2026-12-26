//! ITU-T T.81 JPEG marker formatting and EXIF/XMP/ICC metadata segment writers.

pub mod gainmap;

use crate::MetadataMode;
use crate::color::ResolvedSubsampling;
use crate::entropy::HuffmanTable;
use crate::quantize::ZIGZAG_TO_NATURAL;

/// Optional metadata segments forwarded from source images.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetadataPayload {
    pub icc_profile: Option<Vec<u8>>,
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
}

/// Writes SOI (`0xFF 0xD8`) + standard JFIF 1.01 APP0 segment.
pub fn write_soi_and_jfif(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0xFF, 0xD8]);
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
}

/// Writes APP1 EXIF segment (`Exif\0\0` + TIFF header) if within 16-bit marker length limits.
pub fn write_app1_exif(out: &mut Vec<u8>, raw_exif: &[u8]) {
    if raw_exif.is_empty() {
        return;
    }
    let has_prefix = raw_exif.starts_with(b"Exif\0\0");
    let payload_len = raw_exif.len() + if has_prefix { 0 } else { 6 };
    if payload_len + 2 > usize::from(u16::MAX) {
        return;
    }
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((payload_len + 2) as u16).to_be_bytes());
    if !has_prefix {
        out.extend_from_slice(b"Exif\0\0");
    }
    out.extend_from_slice(raw_exif);
}

/// Writes APP1 XMP segment (`http://ns.adobe.com/xap/1.0/\0` + UTF-8 packet).
pub fn write_app1_xmp(out: &mut Vec<u8>, raw_xmp: &[u8]) {
    const XMP_NS: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
    if raw_xmp.is_empty() {
        return;
    }
    let has_ns = raw_xmp.starts_with(XMP_NS);
    let payload_len = raw_xmp.len() + if has_ns { 0 } else { XMP_NS.len() };
    if payload_len + 2 > usize::from(u16::MAX) {
        return;
    }
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((payload_len + 2) as u16).to_be_bytes());
    if !has_ns {
        out.extend_from_slice(XMP_NS);
    }
    out.extend_from_slice(raw_xmp);
}

/// Writes ICC profile across one or more `APP2` chunks per ICC.1 (`ICC_PROFILE\0` + seq/total).
pub fn write_app2_icc(out: &mut Vec<u8>, icc: &[u8]) {
    const ICC_TAG: &[u8] = b"ICC_PROFILE\0";
    const MAX_CHUNK: usize = 65_519; // 65535 - 2 (len) - 12 (tag) - 2 (seq/total)
    if icc.is_empty() {
        return;
    }
    let total = icc.len().div_ceil(MAX_CHUNK);
    if total > 255 {
        return;
    }
    for (idx, chunk) in icc.chunks(MAX_CHUNK).enumerate() {
        let marker_len = (2 + ICC_TAG.len() + 2 + chunk.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xE2]);
        out.extend_from_slice(&marker_len.to_be_bytes());
        out.extend_from_slice(ICC_TAG);
        out.push((idx + 1) as u8);
        out.push(total as u8);
        out.extend_from_slice(chunk);
    }
}

/// Emits metadata markers according to the configured retention policy.
pub fn write_metadata(out: &mut Vec<u8>, mode: MetadataMode, meta: &MetadataPayload) {
    match mode {
        MetadataMode::Strip => {}
        MetadataMode::Minimal | MetadataMode::Icc => {
            if let Some(icc) = &meta.icc_profile {
                write_app2_icc(out, icc);
            }
        }
        MetadataMode::All => {
            if let Some(exif) = &meta.exif {
                write_app1_exif(out, exif);
            }
            if let Some(xmp) = &meta.xmp {
                write_app1_xmp(out, xmp);
            }
            if let Some(icc) = &meta.icc_profile {
                write_app2_icc(out, icc);
            }
        }
    }
}

/// Writes an 8-bit precision (`Pq = 0`) DQT segment in standard zigzag order.
pub fn write_dqt(out: &mut Vec<u8>, table_id: u8, table_natural: &[u16; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, table_id & 0x03]);
    for &nat_idx in &ZIGZAG_TO_NATURAL {
        out.push(table_natural[nat_idx].clamp(1, 255) as u8);
    }
}

/// Writes SOI (`0xFF 0xD8`) + APP14 Adobe transform=0 marker (signals RGB/XYB without YCbCr).
pub fn write_soi_and_adobe_rgb(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0xFF, 0xD8]);
    out.extend_from_slice(&[
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ]);
}

/// Writes SOF0 (`0xC0`, Baseline) or SOF2 (`0xC2`, Progressive) frame header.
pub fn write_sof_with_ids(
    out: &mut Vec<u8>,
    progressive: bool,
    width: u16,
    height: u16,
    subsampling: ResolvedSubsampling,
    comp_ids: [u8; 3],
) {
    let marker = if progressive { 0xC2 } else { 0xC0 };
    let num_comp: u8 = if matches!(subsampling, ResolvedSubsampling::Gray) {
        1
    } else {
        3
    };
    let len = 8u16 + 3 * u16::from(num_comp);
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(num_comp);

    let (yh, yv) = subsampling.luma_factors();
    out.extend_from_slice(&[comp_ids[0], (yh << 4) | yv, 0]);
    if num_comp == 3 {
        out.extend_from_slice(&[comp_ids[1], 0x11, 1]);
        out.extend_from_slice(&[comp_ids[2], 0x11, 2]);
    }
}

/// Writes SOF0 (`0xC0`, Baseline) or SOF2 (`0xC2`, Progressive) frame header with standard `[1, 2, 3]` IDs.
pub fn write_sof(
    out: &mut Vec<u8>,
    progressive: bool,
    width: u16,
    height: u16,
    subsampling: ResolvedSubsampling,
) {
    write_sof_with_ids(out, progressive, width, height, subsampling, [1, 2, 3]);
}

/// Writes a DHT marker (`table_class`: `0` = DC, `1` = AC; `table_id`: `0..=3`).
pub fn write_dht(out: &mut Vec<u8>, table_class: u8, table_id: u8, table: &HuffmanTable) {
    let len = 2u16 + 1 + 16 + (table.vals.len() as u16);
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&len.to_be_bytes());
    out.push(((table_class & 0x01) << 4) | (table_id & 0x03));
    out.extend_from_slice(&table.bits[1..=16]);
    out.extend_from_slice(&table.vals);
}

/// Writes a Scan Header (SOS `0xFF 0xDA`).
pub fn write_sos(out: &mut Vec<u8>, components: &[(u8, u8, u8)], ss: u8, se: u8, ah: u8, al: u8) {
    let len = 6u16 + 2 * (components.len() as u16);
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&len.to_be_bytes());
    out.push(components.len() as u8);
    for &(comp_id, td, ta) in components {
        out.push(comp_id);
        out.push(((td & 0x0F) << 4) | (ta & 0x0F));
    }
    out.push(ss);
    out.push(se);
    out.push(((ah & 0x0F) << 4) | (al & 0x0F));
}

/// Writes EOI (`0xFF 0xD9`).
pub fn write_eoi(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0xFF, 0xD9]);
}
