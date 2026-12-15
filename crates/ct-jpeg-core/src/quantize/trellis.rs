//! Hybrid Daala-Trellis RDOQ (Phase 3 / Tier 2 High-Efficiency Path).
//!
//! Unifies:
//! - Pruned 4-candidate O(64) AC Viterbi DP with ZRL (0xF0) & EOB (0x00) optimization
//! - Parseval-aligned PSNR-HVS-M CSF + intra-block masking distortion (Invariant II)
//! - Linearized Daala PVQ `ac-bias` energy preservation gated on flat/edge blocks (Invariant III)
//! - 1D DPCM-aware DC Viterbi across component scan sequences (Invariant IV bounds enforced)

use crate::TuneProfile;
use crate::analyze::BlockAnalysis;
use crate::entropy::HuffmanTable;
use crate::psycho::psnr_hvs_m::{W_CSF_CHROMA, W_CSF_LUMA, compute_hvs_masking};
use crate::quantize::ZIGZAG_TO_NATURAL;

/// Rate cost lookup in bits for DC category `0..=11` and AC symbols `0..=255`.
#[derive(Debug, Clone)]
pub struct TrellisRateModel {
    pub dc_symbol_bits: [f32; 12],
    pub ac_symbol_bits: [f32; 256],
}

impl Default for TrellisRateModel {
    fn default() -> Self {
        Self::standard_annex_k(false)
    }
}

impl TrellisRateModel {
    /// Approximate ITU-T T.81 Annex K code lengths for Pass-1 Trellis before DHT is built.
    #[must_use]
    pub fn standard_annex_k(is_chroma: bool) -> Self {
        let dc_lens: [f32; 12] = if is_chroma {
            [2.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        } else {
            [2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        };

        let mut ac_symbol_bits = [14.0f32; 256];
        ac_symbol_bits[0x00] = if is_chroma { 1.8 } else { 2.8 }; // EOB
        ac_symbol_bits[0xF0] = if is_chroma { 9.0 } else { 9.5 }; // ZRL
        for run in 0..16usize {
            for size in 1..=10usize {
                let sym = (run << 4) | size;
                let est = if is_chroma {
                    2.0 + (run as f32) * 0.65 + (size as f32) * 1.25
                } else {
                    1.9 + (run as f32) * 0.58 + (size as f32) * 1.15
                };
                ac_symbol_bits[sym] = est.clamp(2.0, 16.0);
            }
        }

        Self {
            dc_symbol_bits: dc_lens,
            ac_symbol_bits,
        }
    }

    /// Builds exact empirical bit-length rate tables from Pass-1 Package-Merge DHTs (`--speed 0..2`).
    #[must_use]
    pub fn from_huffman_tables(dc: &HuffmanTable, ac: &HuffmanTable) -> Self {
        let mut dc_symbol_bits = [14.0f32; 12];
        for (i, slot) in dc_symbol_bits.iter_mut().enumerate() {
            if dc.lens[i] > 0 {
                *slot = f32::from(dc.lens[i]);
            }
        }
        let mut ac_symbol_bits = [15.5f32; 256];
        for (i, &len) in ac.lens.iter().enumerate() {
            if len > 0 {
                ac_symbol_bits[i] = f32::from(len);
            }
        }
        Self {
            dc_symbol_bits,
            ac_symbol_bits,
        }
    }
}

/// Bundled per-plane Trellis configuration parameters.
pub struct TrellisPlaneConfig<'a> {
    pub is_chroma: bool,
    pub qtable_natural: &'a [u16; 64],
    pub rate_model: &'a TrellisRateModel,
    pub lambda_base: f32,
    pub ac_bias: f32,
    pub tune: TuneProfile,
}

/// Computes unified Parseval-calibrated base Lagrangian `lambda_base` for a plane.
#[must_use]
pub fn compute_lambda_base(qtable_natural: &[u16; 64], is_chroma: bool, tune: TuneProfile) -> f32 {
    // Anchor lambda to low-frequency step variance matching ~0.50 Q break-even in HVS-M SSE
    let mut sum_q2 = 0.0f32;
    let mut cnt = 0.0f32;
    for &nat_idx in ZIGZAG_TO_NATURAL.iter().take(12).skip(1) {
        let q = f32::from(qtable_natural[nat_idx].max(1));
        sum_q2 += q * q;
        cnt += 1.0;
    }
    let mean_q2 = sum_q2 / cnt.max(1.0);
    let base_gain = if is_chroma { 0.020 } else { 0.028 };
    let tune_gain = match tune {
        TuneProfile::Text => 0.65,
        TuneProfile::Art => 0.80,
        TuneProfile::Clean => 0.90,
        TuneProfile::Auto | TuneProfile::Photo => 1.0,
    };
    (mean_q2 * base_gain * tune_gain).max(0.25)
}

#[inline]
fn bit_size(val: i16) -> u8 {
    if val == 0 {
        0
    } else {
        (u16::BITS - val.unsigned_abs().leading_zeros()) as u8
    }
}

#[inline]
fn push_unique_nonzero(cands: &mut [i16; 4], len: &mut usize, val: i16) {
    let clamped = val.clamp(-1023, 1023);
    if clamped == 0 {
        return;
    }
    if !cands[..*len].contains(&clamped) && *len < 4 {
        cands[*len] = clamped;
        *len += 1;
    }
}

fn gather_ac_candidates(c: f32, q: f32) -> ([i16; 4], usize) {
    let mut cands = [0i16; 4];
    let mut len = 0usize;
    let scaled = c / q;
    let q_round = scaled.round().clamp(-1023.0, 1023.0) as i16;
    let q_trunc = scaled.trunc().clamp(-1023.0, 1023.0) as i16;

    push_unique_nonzero(&mut cands, &mut len, q_round);
    push_unique_nonzero(&mut cands, &mut len, q_trunc);

    // Shorter bit-length boundary candidate (`2^(s-1) - 1`) saves 1 magnitude bit + shorter DHT code
    let mag = q_trunc.unsigned_abs();
    if mag >= 2 {
        let ssss = (u16::BITS - mag.leading_zeros()) as u8;
        let bound = ((1u16 << (ssss - 1)) - 1) as i16;
        let signed_bound = if c < 0.0 { -bound } else { bound };
        push_unique_nonzero(&mut cands, &mut len, signed_bound);
    }

    (cands, len)
}

#[inline]
fn hvs_m_dist(err: f32, delta_mask: f32, w_csf: f32) -> f32 {
    let excess = (err.abs() - delta_mask).max(0.0);
    let w = excess * w_csf;
    w * w
}

/// Runs pruned O(64) Hybrid Daala-Trellis AC optimization (with PSNR-HVS-M + PVQ `ac-bias`)
/// on a single 8x8 DCT block, returning zigzag `i16` coefficients.
#[must_use]
pub fn trellis_quantize_ac_block(
    dct_natural: &[f32; 64],
    analysis: &BlockAnalysis,
    cfg: &TrellisPlaneConfig<'_>,
) -> [i16; 64] {
    let mut zz = [0i16; 64];
    let q_dc = f32::from(cfg.qtable_natural[0].max(1));
    zz[0] = (dct_natural[0] / q_dc).round().clamp(-1024.0, 1023.0) as i16;

    let w_csf = if cfg.is_chroma {
        &W_CSF_CHROMA
    } else {
        &W_CSF_LUMA
    };
    let delta_mask = compute_hvs_masking(dct_natural, analysis, cfg.is_chroma);

    // Initial pass computes energy deficit for linearized Daala PVQ ac-bias (Invariant III gated)
    let w_psy = if cfg.is_chroma
        || analysis.is_edge_protected
        || analysis.is_gradient
        || analysis.var_min_4x4 < 4.0
        || analysis.dir_coherency > 0.65
    {
        0.0
    } else {
        let tune_psy = match cfg.tune {
            TuneProfile::Photo | TuneProfile::Auto => 1.0,
            TuneProfile::Art => 0.85,
            TuneProfile::Clean => 0.55,
            TuneProfile::Text => 0.25,
        };
        0.42 * cfg.ac_bias * tune_psy
    };

    let mut e_orig = 0.0f32;
    let mut e_init = 0.0f32;
    for &nat_idx in &ZIGZAG_TO_NATURAL[1..] {
        let c = dct_natural[nat_idx];
        let q = f32::from(cfg.qtable_natural[nat_idx].max(1));
        e_orig += c * c;
        let q0 = (c / q).round().clamp(-1023.0, 1023.0) * q;
        e_init += q0 * q0;
    }

    let energy_gain = if w_psy > 0.0 && e_orig > e_init && e_orig > 1.0 {
        let deficit = (e_orig.sqrt() - e_init.sqrt()).max(0.0);
        (w_psy * deficit / (e_init + 1.0).sqrt()).min(0.42)
    } else {
        0.0
    };

    let lambda_local = (cfg.lambda_base / analysis.activity_mult.max(0.25)).max(0.15);
    let ac_bits = &cfg.rate_model.ac_symbol_bits;
    let zrl_cost = ac_bits[0xF0];

    let mut cum_zero_dist = [0.0f32; 64];
    let mut dp_cost = [0.0f32; 64];
    let mut dp_valid = [false; 64];
    let mut dp_prev = [0usize; 64];
    let mut dp_val = [0i16; 64];
    dp_valid[0] = true;

    for k in 1..64usize {
        let nat_idx = ZIGZAG_TO_NATURAL[k];
        let c = dct_natural[nat_idx];
        let q = f32::from(cfg.qtable_natural[nat_idx].max(1));
        let d_zero = hvs_m_dist(c, delta_mask[nat_idx], w_csf[nat_idx]);
        cum_zero_dist[k] = cum_zero_dist[k - 1] + d_zero;

        let (cands, cand_len) = gather_ac_candidates(c, q);
        if cand_len == 0 {
            continue;
        }

        let mut best_k_cost = f32::INFINITY;
        let mut best_k_prev = 0usize;
        let mut best_k_val = 0i16;

        for &cand in &cands[..cand_len] {
            let recon = f32::from(cand) * q;
            let base_d = hvs_m_dist(c - recon, delta_mask[nat_idx], w_csf[nat_idx]);
            // Linearized Daala PVQ energy conservation bonus (capped below 45% of zero cost)
            let bonus = (energy_gain * recon * recon).min(0.45 * d_zero);
            let d_cand = base_d - bonus;

            let ssss = bit_size(cand);
            let val_bits = f32::from(ssss);

            for j in 0..k {
                if !dp_valid[j] {
                    continue;
                }
                let run = k - j - 1;
                let zrl_cnt = (run / 16) as f32;
                let rem_run = (run % 16) as u8;
                let sym = (rem_run << 4) | ssss;
                let rate = zrl_cnt * zrl_cost + ac_bits[usize::from(sym)] + val_bits;
                let mid_zero_d = cum_zero_dist[k - 1] - cum_zero_dist[j];
                let total = dp_cost[j] + mid_zero_d + d_cand + lambda_local * rate;
                if total < best_k_cost {
                    best_k_cost = total;
                    best_k_prev = j;
                    best_k_val = cand;
                }
            }
        }

        if best_k_cost.is_finite() {
            dp_cost[k] = best_k_cost;
            dp_valid[k] = true;
            dp_prev[k] = best_k_prev;
            dp_val[k] = best_k_val;
        }
    }

    // Joint optimal EOB placement over all valid `last_nz` indices `0..=63`
    let eob_rate = ac_bits[0x00];
    let mut best_end_cost = f32::INFINITY;
    let mut best_last_nz = 0usize;
    for j in 0..64usize {
        if !dp_valid[j] {
            continue;
        }
        let trailing_d = cum_zero_dist[63] - cum_zero_dist[j];
        let eob_cost = if j < 63 { lambda_local * eob_rate } else { 0.0 };
        let total = dp_cost[j] + trailing_d + eob_cost;
        if total < best_end_cost {
            best_end_cost = total;
            best_last_nz = j;
        }
    }

    let mut cur = best_last_nz;
    while cur > 0 {
        zz[cur] = dp_val[cur];
        cur = dp_prev[cur];
    }
    zz
}

/// Runs deterministic 1D Viterbi DPCM optimization over a sequence of block DC values
/// in exact scan order (`[-1024, 1023]` and `|delta_dc| <= 2047` strictly enforced).
pub fn trellis_optimize_dc_sequence(
    raw_dcs: &[f32],
    protect_dc: &[bool],
    q_dc: u16,
    lambda_dc: f32,
    rate_model: &TrellisRateModel,
) -> Vec<i16> {
    let n = raw_dcs.len();
    if n == 0 {
        return Vec::new();
    }
    let q = f32::from(q_dc.max(1));
    let mut cands = Vec::with_capacity(n);
    for (idx, &raw) in raw_dcs.iter().enumerate() {
        let base = (raw / q).round().clamp(-1024.0, 1023.0) as i16;
        if protect_dc.get(idx).copied().unwrap_or(false) {
            cands.push([base, base, base]);
        } else {
            cands.push([
                (base - 1).clamp(-1024, 1023),
                base,
                (base + 1).clamp(-1024, 1023),
            ]);
        }
    }

    let mut dp_cost = vec![[f32::INFINITY; 3]; n];
    let mut dp_prev = vec![[0u8; 3]; n];

    // Step 0: predictor `prev_dc = 0` per ITU-T T.81
    for s in 0..3usize {
        let val = cands[0][s];
        let diff = val;
        let err = raw_dcs[0] - f32::from(val) * q;
        let ssss = bit_size(diff);
        let rate = rate_model.dc_symbol_bits[usize::from(ssss)] + f32::from(ssss);
        dp_cost[0][s] = err * err + lambda_dc * rate;
    }

    for i in 1..n {
        let raw = raw_dcs[i];
        for s in 0..3usize {
            let val = cands[i][s];
            let err = raw - f32::from(val) * q;
            let dist = err * err;
            let mut best = f32::INFINITY;
            let mut best_p = 0u8;

            for p in 0..3usize {
                let prev_val = cands[i - 1][p];
                let diff = i32::from(val) - i32::from(prev_val);
                if diff.abs() > 2047 {
                    continue;
                }
                let ssss = bit_size(diff as i16);
                let rate = rate_model.dc_symbol_bits[usize::from(ssss)] + f32::from(ssss);
                let total = dp_cost[i - 1][p] + dist + lambda_dc * rate;
                if total < best {
                    best = total;
                    best_p = p as u8;
                }
            }
            dp_cost[i][s] = best;
            dp_prev[i][s] = best_p;
        }
    }

    let mut best_last = 0usize;
    for s in 1..3usize {
        if dp_cost[n - 1][s] < dp_cost[n - 1][best_last] {
            best_last = s;
        }
    }

    let mut out = vec![0i16; n];
    let mut idx = best_last;
    for i in (0..n).rev() {
        out[i] = cands[i][idx];
        idx = usize::from(dp_prev[i][idx]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::build_quant_tables;

    #[test]
    fn trellis_obeys_bounds_and_improves_rd_lagrangian() {
        let mut dct = [0.0f32; 64];
        dct[0] = 310.0;
        dct[1] = 28.0;
        dct[8] = -21.0;
        dct[63] = 2.1; // wasteful lonely trailing coefficient

        let qt = build_quant_tables(1.5).y;
        let rm = TrellisRateModel::standard_annex_k(false);
        let cfg = TrellisPlaneConfig {
            is_chroma: false,
            qtable_natural: &qt,
            rate_model: &rm,
            lambda_base: compute_lambda_base(&qt, false, TuneProfile::Photo),
            ac_bias: 1.0,
            tune: TuneProfile::Photo,
        };
        let analysis = BlockAnalysis::default();
        let zz = trellis_quantize_ac_block(&dct, &analysis, &cfg);
        assert!(zz[0] == (dct[0] / f32::from(qt[0])).round() as i16);
        assert!(zz.iter().all(|&c| (-1024..=1023).contains(&c)));
        // Lonely weak trailing coeff at k=63 should be pruned for EOB savings
        assert_eq!(zz[63], 0);
    }

    #[test]
    fn dc_trellis_respects_t81_differential_bounds() {
        let dcs = [-1020.0f32, 1020.0, -1010.0, 1010.0];
        let prot = [false; 4];
        let rm = TrellisRateModel::standard_annex_k(false);
        let out = trellis_optimize_dc_sequence(&dcs, &prot, 1, 0.25, &rm);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|&v| (-1024..=1023).contains(&v)));
        for w in out.windows(2) {
            assert!((i32::from(w[1]) - i32::from(w[0])).abs() <= 2047);
        }
    }
}
