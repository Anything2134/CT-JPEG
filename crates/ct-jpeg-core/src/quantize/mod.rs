//! Calibrated independent Y, Cb, Cr quantization tables and T.81 bounds enforcement.

/// Standard ITU-T T.81 Table A.1 natural-order index (`row * 8 + col`) for zigzag position `k`.
pub const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Psychovisually calibrated base luma (`Y`) quantization matrix (natural 8x8 order).
#[rustfmt::skip]
const BASE_DQT_Y: [f32; 64] = [
    10.0,  8.0,  8.5, 12.0, 17.0, 26.0, 36.0, 44.0,
     8.5,  8.5, 10.0, 14.0, 19.0, 32.0, 42.0, 46.0,
    10.0, 10.0, 13.0, 18.0, 26.0, 38.0, 48.0, 50.0,
    12.0, 14.0, 18.0, 23.0, 34.0, 48.0, 56.0, 52.0,
    15.0, 18.0, 26.0, 36.0, 46.0, 60.0, 64.0, 58.0,
    20.0, 26.0, 36.0, 44.0, 54.0, 66.0, 72.0, 64.0,
    34.0, 42.0, 50.0, 58.0, 66.0, 76.0, 78.0, 70.0,
    46.0, 54.0, 60.0, 66.0, 74.0, 76.0, 76.0, 74.0,
];

/// Calibrated blue-yellow (`Cb`) base matrix (lower CSF sensitivity than Y and Cr).
#[rustfmt::skip]
const BASE_DQT_CB: [f32; 64] = [
    12.0, 15.0, 20.0, 32.0, 52.0, 68.0, 78.0, 86.0,
    15.0, 18.0, 24.0, 40.0, 60.0, 76.0, 86.0, 92.0,
    20.0, 24.0, 36.0, 54.0, 72.0, 86.0, 94.0, 98.0,
    32.0, 40.0, 54.0, 72.0, 86.0, 96.0, 102.0, 104.0,
    52.0, 60.0, 72.0, 86.0, 98.0, 106.0, 110.0, 112.0,
    68.0, 76.0, 86.0, 96.0, 106.0, 114.0, 118.0, 120.0,
    78.0, 86.0, 94.0, 102.0, 110.0, 118.0, 122.0, 124.0,
    86.0, 92.0, 98.0, 104.0, 112.0, 120.0, 124.0, 126.0,
];

/// Calibrated red-green (`Cr`) base matrix (preserved sharper than `Cb` per human CSF).
#[rustfmt::skip]
const BASE_DQT_CR: [f32; 64] = [
    11.0, 13.0, 17.0, 26.0, 42.0, 58.0, 68.0, 76.0,
    13.0, 15.0, 20.0, 32.0, 48.0, 64.0, 74.0, 82.0,
    17.0, 20.0, 30.0, 44.0, 60.0, 74.0, 84.0, 88.0,
    26.0, 32.0, 44.0, 60.0, 74.0, 86.0, 92.0, 96.0,
    42.0, 48.0, 60.0, 74.0, 86.0, 96.0, 102.0, 104.0,
    58.0, 64.0, 74.0, 86.0, 96.0, 104.0, 110.0, 112.0,
    68.0, 74.0, 84.0, 92.0, 102.0, 110.0, 114.0, 116.0,
    76.0, 82.0, 88.0, 96.0, 104.0, 112.0, 116.0, 118.0,
];

/// Quantization tables for Y, Cb, and Cr (8-bit DQT `1..=255` in natural 8x8 order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantTables {
    pub y: [u16; 64],
    pub cb: [u16; 64],
    pub cr: [u16; 64],
}

fn scale_matrix(base: &[f32; 64], distance: f32) -> [u16; 64] {
    let d = distance.clamp(0.05, 25.0);
    // Anchor d = 1.0 (~q=90) near scale 0.90; gentle DC scaling vs steeper HF scaling
    let scale = if d <= 1.0 {
        0.10 + 0.80 * d.powf(1.15)
    } else {
        0.90 * d.powf(1.08)
    };
    let mut out = [1u16; 64];
    for (idx, (&b, slot)) in base.iter().zip(out.iter_mut()).enumerate() {
        let freq_boost = if idx == 0 {
            1.0
        } else if d > 1.0 {
            1.0 + 0.08 * (d - 1.0).min(4.0)
        } else {
            1.0
        };
        let q = (b * scale * freq_boost).round().clamp(1.0, 255.0) as u16;
        *slot = q.max(1);
    }
    out
}

/// Builds independent `Y`, `Cb`, `Cr` quantization matrices for the effective Butteraugli distance.
#[must_use]
pub fn build_quant_tables(distance: f32) -> QuantTables {
    QuantTables {
        y: scale_matrix(&BASE_DQT_Y, distance),
        cb: scale_matrix(&BASE_DQT_CB, distance),
        cr: scale_matrix(&BASE_DQT_CR, distance),
    }
}

/// Quantizes an 8x8 f32 DCT block into zigzag-ordered `i16` coefficients
/// strictly clamped to ITU-T T.81 bounds (`DC in [-1024, 1023]`, `AC in [-1023, 1023]`).
#[must_use]
pub fn quantize_block_zigzag(dct: &[f32; 64], qtable_natural: &[u16; 64]) -> [i16; 64] {
    let mut zz = [0i16; 64];
    for (k, (&nat_idx, out)) in ZIGZAG_TO_NATURAL.iter().zip(zz.iter_mut()).enumerate() {
        let q = f32::from(qtable_natural[nat_idx].max(1));
        let val = (dct[nat_idx] / q).round();
        let clamped = if k == 0 {
            val.clamp(-1024.0, 1023.0) as i16
        } else {
            val.clamp(-1023.0, 1023.0) as i16
        };
        *out = clamped;
    }
    zz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_tables_stay_within_8bit_dqt_bounds() {
        for d in [0.1, 0.5, 1.0, 2.0, 5.0, 12.0] {
            let qt = build_quant_tables(d);
            for table in [&qt.y, &qt.cb, &qt.cr] {
                for &q in table {
                    assert!((1..=255).contains(&q));
                }
            }
        }
    }

    #[test]
    fn quantized_coefficients_obey_invariant_iv_bounds() {
        let mut extreme = [50_000.0f32; 64];
        extreme[1] = -50_000.0;
        let qt = [1u16; 64];
        let zz = quantize_block_zigzag(&extreme, &qt);
        assert_eq!(zz[0], 1023);
        assert_eq!(zz[1], -1023);
        assert!(zz[2..].iter().all(|&c| (-1023..=1023).contains(&c)));
    }
}
