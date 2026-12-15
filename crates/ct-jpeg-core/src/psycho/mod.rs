//! Psychovisual perceptual helpers: deterministic SplitMix64 sub-LSB gradient dithering
//! for CAMBI contour banding suppression (Invariants III & V).

pub mod psnr_hvs_m;

use crate::TuneProfile;

const SPLITMIX_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_unit_f32(state: &mut u64) -> f32 {
    // Top 24 bits mapped cleanly to [0.0, 1.0)
    let bits = (splitmix64(state) >> 40) as u32;
    (bits as f32) * (1.0 / 16_777_216.0)
}

/// Computes sub-LSB gradient dithering amplitude in LSB units, tapering smoothly to `0.0`
/// below `--distance 0.35` so near-transparent pixel metrics remain unaffected.
#[must_use]
pub fn gradient_dither_amplitude(distance: f32, tune: TuneProfile) -> f32 {
    if distance <= 0.35 {
        return 0.0;
    }
    let ramp = ((distance - 0.35) / 0.85).clamp(0.0, 1.0);
    let max_amp = match tune {
        TuneProfile::Art => 0.42,
        TuneProfile::Clean => 0.24,
        TuneProfile::Text => 0.20,
        TuneProfile::Auto | TuneProfile::Photo => 0.36,
    };
    max_amp * ramp
}

/// Applies deterministic zero-mean, zero-DC-sum triangular (TPDF) sub-LSB dithering
/// to a level-shifted 8x8 gradient block (Invariant V).
pub fn apply_sub_lsb_gradient_dither(
    spatial_shifted: &mut [f32; 64],
    comp_id: u8,
    bx: usize,
    by: usize,
    amplitude: f32,
) {
    if amplitude <= 0.0 {
        return;
    }

    let mut state = SPLITMIX_SEED
        ^ (u64::from(comp_id) << 48)
        ^ ((by as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        ^ ((bx as u64).wrapping_mul(0xA5A3_564E_27F8_862D));

    let mut noise = [0.0f32; 64];
    let mut sum = 0.0f32;
    for slot in &mut noise {
        let u1 = next_unit_f32(&mut state);
        let u2 = next_unit_f32(&mut state);
        let tpdf = (u1 + u2 - 1.0) * amplitude;
        *slot = tpdf;
        sum += tpdf;
    }

    // Subtract block mean so DC coefficient stays strictly unperturbed
    let mean = sum * (1.0 / 64.0);
    for (px, n) in spatial_shifted.iter_mut().zip(noise.iter()) {
        *px += *n - mean;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_dither_is_zero_mean_and_positional_deterministic() {
        let mut a = [10.0f32; 64];
        let mut b = [10.0f32; 64];
        let mut c = [10.0f32; 64];

        apply_sub_lsb_gradient_dither(&mut a, 0, 11, 7, 0.36);
        apply_sub_lsb_gradient_dither(&mut b, 0, 11, 7, 0.36);
        apply_sub_lsb_gradient_dither(&mut c, 0, 12, 7, 0.36);

        assert_eq!(a, b);
        assert_ne!(a, c);
        let sum: f32 = a.iter().map(|v| v - 10.0).sum();
        assert!(sum.abs() < 1e-4, "DC perturbation detected: {sum}");
        assert!(gradient_dither_amplitude(0.30, TuneProfile::Photo).abs() < 1e-6);
    }
}
