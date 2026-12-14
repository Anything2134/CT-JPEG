//! ITU-T T.81 JPEG marker formatting (SOI, APP0/JFIF, DQT, SOF0/SOF2, DHT, SOS, EOI).

use crate::color::ResolvedSubsampling;
use crate::entropy::HuffmanTable;
use crate::quantize::ZIGZAG_TO_NATURAL;

/// Writes SOI (`0xFF 0xD8`) + standard JFIF 1.01 APP0 segment.
pub fn write_soi_and_jfif(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF 1.01 (length 16)
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
}

/// Writes an 8-bit precision (`Pq = 0`) DQT segment in standard zigzag order.
pub fn write_dqt(out: &mut Vec<u8>, table_id: u8, table_natural: &[u16; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, table_id & 0x03]);
    for &nat_idx in &ZIGZAG_TO_NATURAL {
        out.push(table_natural[nat_idx].clamp(1, 255) as u8);
    }
}

/// Writes SOF0 (`0xC0`, Baseline) or SOF2 (`0xC2`, Progressive) frame header.
pub fn write_sof(
    out: &mut Vec<u8>,
    progressive: bool,
    width: u16,
    height: u16,
    subsampling: ResolvedSubsampling,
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
    out.push(8); // 8-bit sample precision
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(num_comp);

    let (yh, yv) = subsampling.luma_factors();
    // Component 1: Y -> DQT slot 0
    out.extend_from_slice(&[1, (yh << 4) | yv, 0]);
    if num_comp == 3 {
        // Component 2: Cb -> DQT slot 1, Component 3: Cr -> DQT slot 2
        out.extend_from_slice(&[2, 0x11, 1]);
        out.extend_from_slice(&[3, 0x11, 2]);
    }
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
///
/// `components` holds `(component_id, dc_table_id, ac_table_id)`.
pub fn write_sos(
    out: &mut Vec<u8>,
    components: &[(u8, u8, u8)],
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
) {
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
