//! Bounded DCT-domain Overshoot Deringing via alternating spatial/DCT projections.
//!
//! Exploits standard `[0, 255]` decoder IDCT output clamping by pushing saturated pixels
//! (`<= 0.5` or `>= 254.5`) within bounded excursion limits `[-32.0, 287.0]` so Gibbs
//! oscillations flatten cleanly inside the visible `[0, 255]` range (Invariant IV).

use crate::transform::{fdct_8x8, idct_8x8};

#[inline]
fn clamped_visible_sse(
    orig_shifted: &[f32; 64],
    candidate_shifted: &[f32; 64],
    qt: &[u16; 64],
) -> Option<f32> {
    let dct = fdct_8x8(candidate_shifted);
    let mut deq = [0.0f32; 64];
    for (idx, (&c, &q_u16)) in dct.iter().zip(qt.iter()).enumerate() {
        let q = f32::from(q_u16.max(1));
        let level = (c / q).round();
        // Hard Invariant IV overflow guard
        if (idx == 0 && !(-1024.0..=1023.0).contains(&level))
            || (idx > 0 && !(-1023.0..=1023.0).contains(&level))
        {
            return None;
        }
        deq[idx] = level * q;
    }
    let rec = idct_8x8(&deq);
    let mut sse = 0.0f32;
    for (&o, &r) in orig_shifted.iter().zip(rec.iter()) {
        let o_vis = (o + 128.0).clamp(0.0, 255.0);
        let r_vis = (r + 128.0).clamp(0.0, 255.0);
        let diff = o_vis - r_vis;
        sse += diff * diff;
    }
    Some(sse)
}

/// Applies bounded Overshoot Deringing in-place on a level-shifted `[-128, 127]` luma block.
///
/// Guaranteed never to overflow T.81 coefficient bounds or worsen `[0, 255]` clamped SSE.
pub fn apply_overshoot_deringing(
    spatial_shifted: &mut [f32; 64],
    qtable_natural: &[u16; 64],
    strength: f32,
) {
    if strength <= 0.0 {
        return;
    }
    let orig = *spatial_shifted;
    let Some(base_sse) = clamped_visible_sse(&orig, &orig, qtable_natural) else {
        return;
    };
    if base_sse < 1.0 {
        return;
    }

    let max_excursion = (24.0 * strength).clamp(0.0, 32.0);
    let low_floor = -128.0 - max_excursion;
    let high_ceil = 127.0 + max_excursion;
    let mut work = orig;

    for _ in 0..3 {
        let dct = fdct_8x8(&work);
        let mut deq = [0.0f32; 64];
        for ((&c, &q_u16), slot) in dct.iter().zip(qtable_natural.iter()).zip(deq.iter_mut()) {
            let q = f32::from(q_u16.max(1));
            let level = (c / q).round().clamp(-1023.0, 1023.0);
            *slot = level * q;
        }
        let rec = idct_8x8(&deq);

        for i in 0..64 {
            let o = orig[i];
            if o <= -127.5 {
                // Dark saturated pixels can safely undershoot below 0 (clamped to 0 on decode)
                work[i] = rec[i].clamp(low_floor, -128.0);
            } else if o >= 126.5 {
                // Bright saturated pixels can safely overshoot above 255 (clamped to 255 on decode)
                work[i] = rec[i].clamp(127.0, high_ceil);
            } else {
                // Interior pixels target exact original luminance
                work[i] = o;
            }
        }
    }

    if let Some(new_sse) = clamped_visible_sse(&orig, &work, qtable_natural)
        && new_sse < base_sse
    {
        *spatial_shifted = work;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::build_quant_tables;

    #[test]
    fn overshoot_deringing_reduces_or_preserves_visible_edge_sse() {
        let mut block = [-128.0f32; 64];
        for y in 0..8 {
            for x in 4..8 {
                block[y * 8 + x] = 127.0;
            }
        }
        block[2 * 8 + 3] = 0.0; // anti-aliased edge transition pixel
        let qt = build_quant_tables(2.2).y;
        let orig = block;
        let before = clamped_visible_sse(&orig, &orig, &qt).expect("before sse");

        apply_overshoot_deringing(&mut block, &qt, 1.0);
        let after = clamped_visible_sse(&orig, &block, &qt).expect("after sse");
        assert!(
            after <= before,
            "deringing worsened sse: {after} > {before}"
        );
    }
}
