# CT-JPEG Phase 5 & Long-Term SIMD/ASM Optimization Masterplan

This document defines the multi-sprint execution blueprint for an autonomous coding agent
starting from post-Phase-4B.2 `main` (`SOF9` arithmetic coding integrated).

## 0. Non-Negotiable Safety & Metrology Gates
1. **License:** Strictly `Apache-2.0`. Zero GPL/LGPL/AGPL dependencies in Rust crates.
2. **Oracle Equivalence:** Every `unsafe` SIMD intrinsic or hand-written `asm!` kernel MUST
   match its safe scalar reference oracle within strict error bounds (`< 1e-3` for `f32`
   FDCT/IDCT/color, bit-exact for integer entropy/quantization) across widths `1..=64`,
   odd block tails (`53x37`), and runtime CPU feature permutations (`AVX2`, `FMA`, `NEON`).
3. **Bit-Exact Determinism (Invariant V):** Output `SHA-256` must remain identical between
   `--threads 1` and `--threads N` for every speed preset and colorspace.
4. **No Blind Assembly:** Hand-written `core::arch::asm!` is permitted ONLY after Level 1
   (algorithmic/cache) and Level 2 (`std::arch` intrinsics) are complete, `prof.rs` proves
   the target stage consumes `>= 15%` of total runtime, and `cargo asm` / disassembly shows
   measurable LLVM register spills or suboptimal instruction scheduling.

---

## 1. Milestone 5.0 — CVVDP Fullscreen-PPD Fix & Corpus Hygiene
- **Problem:** `ci/cvvdp/display_models_ct.json` sets `resolution: [1920, 1080]` and fixed
  `pixels_per_degree: 12.0`. `pycvvdp.predict()` does NOT auto-scale large numpy images and
  instead expands the assumed virtual screen to e.g. `500 deg` FOV on 6-24 MP photos.
- **Fix (`scripts/bench_rigorous.py`, `scripts/bench_xyb.py`):**
  1. Load `display_photometry = vvdp_display_photometry.load(...)` and reference geometry
     `(ref_w, ref_h, base_ppd)` once.
  2. Add `--cvvdp-scale-mode {fullscreen_ppd,native,center_crop}` (default: `fullscreen_ppd`).
  3. Under `fullscreen_ppd`, compute per-image geometry without lossy pixel downsampling:
     `scale = max(1.0, w / ref_w, h / ref_h)` and `eff_ppd = min(base_ppd * scale, 120.0)`,
     creating `vvdp_display_geometry([w, h], ppd=eff_ppd)` cached by `(w, h, eff_ppd)`.
  4. Review `base_ppd` in `ci/cvvdp/display_models_ct.json` (evaluate `24.0` or `30.0` PPD
     realistic strict close-viewing vs `12.0` macro zoom) and add `--cvvdp-max-megapixels`
     center-crop guard only if CPU PyTorch OOMs on 24+ MP inputs.
- **Corpus Hygiene:**
  - Add pure `4:4:4` RGB UI screenshots to Domain 4 (`ci/corpus/UI-images-rgb444-png/`).
  - Resolve or document the 5 unreadable legacy `.tif` files in `standard_test_images`.

---

## 2. Milestone 5.1 — Zero-`unsafe` Algorithmic & Cache Wins (Mandatory Prerequisite)
Target 2.5x-4x speedup in pure safe Rust before introducing `unsafe`:
1. **Single ThreadPool (`lib.rs`):** Build `rayon::ThreadPool` ONCE at entry when `threads > 0`,
   instead of rebuilding pools across `Analyze`, `Fdct`, and `Trellis` stages.
2. **Eliminate Pass-2 Cloning (`lib.rs`):** Avoid `pass_results.iter().map(|r| r.blocks.clone())`
   by reading block slices directly when building empirical Huffman tables.
3. **Instrument `Stage::Deringing` (`lib.rs`):** Record overshoot deringing separately in `Profiler`.
4. **Fix `ImageRgba32F` Precision (`ct-jpeg-cli/src/main.rs`):** Strip alpha directly into `f32`
   RGB and call `encode_rgb_f32_with_options` (eliminate premature `.to_rgb8()` truncation).
5. **Stack Tile Cache in `analyze_plane_blocks` (`analyze/mod.rs`):** Load a padded `10x10`
   stack tile once per `8x8` block, removing ~512 clamped `sample_clamped()` calls per block.
6. **Parallel XYB Conversion (`color/xyb.rs`):** Parallelize `srgb_to_xyb_planes` with `rayon`.
7. **Trellis Loop Factoring (`quantize/trellis.rs`):** Precompute `dp_cost[j] - cum_zero_dist[j]`
   and hoist `zrl` lookup tables so the inner `0..k` Viterbi loop eliminates integer div/mod.

---

## 3. Milestone 5.2 — Feature-Gated `unsafe` SIMD Intrinsics (`feature = "unsafe-simd"`)
Update `crates/ct-jpeg-core/src/lib.rs` crate root attribute to:
`#![cfg_attr(not(any(feature = "hw-cycles", feature = "unsafe-simd", feature = "asm-kernels")), forbid(unsafe_code))]`
and isolate all `unsafe` intrinsics inside `crates/ct-jpeg-core/src/simd_kernels/`.

### Target Intrinsic Kernels (Priority Order by `prof.rs`)
1. **`idct_8x8` AVX2+FMA / NEON (`transform/`):**
   - Replace the scalar `8x8` triple-nested matrix IDCT used by `Overshoot Deringing` and the
     upcoming `--target-metric` fast probe with an in-register butterfly IDCT.
2. **In-Register `8x8` Transpose for `fdct_8x8` & `idct_8x8` (`x86_64` & `aarch64`):**
   - Replace scalar `transpose_8x8_inplace` memory swaps with `_mm256_unpacklo/hi_ps` +
     `_mm256_permute2f128_ps` (AVX2) and `vtrn1q/vtrn2q_f32` + `vuzp/vzip` (NEON).
3. **Fused Row-Strip Sharp YUV (`color/sharpyuv.rs`):**
   - Replace scalar 1025-entry LUT gathers (which block vectorization) with minimax polynomial
     SIMD approximations of `srgb_to_linear_01` and `linear_to_srgb_01` (`max error < 1e-5`),
     and fuse Gauss-Newton updates in L1/L2 strips instead of 7 full-plane `Vec<f32>` buffers.
4. **Vectorized 3x3 Scharr + 2x2 Structure Tensor (`analyze/mod.rs`):**
   - Process 8 pixels/row simultaneously in `f32x8` / NEON over the `10x10` padded tile.
5. **SIMD Trellis AC Inner Reduction (`quantize/trellis.rs`):**
   - Vectorize `min_{j < k}` scan over `dp_adj[j] + rate_cost[k - j - 1]` using `f32x8`
     vertical comparisons while preserving deterministic tie-breaking (`<=` vs `<`).
6. **SIMD Polynomial/Halley `cbrt` for `srgb_to_xyb_planes` (`color/xyb.rs`).**

---

## 4. Milestone 5.3 — Hand-Written `core::arch::asm!` Kernels (`feature = "asm-kernels"`)
Enable only if `prof.rs` after Milestone 5.2 still shows `>= 15%` time in transform/trellis/sharpyuv
AND disassembly (`cargo rustc -- --emit=asm` / `objdump`) proves LLVM register spills:
1. **Dual-Block In-Register `8x8` FDCT+Quantize / IDCT (`x86_64` AVX2+FMA & `aarch64` NEON):**
   - Pin all 16 `YMM` (`x86_64`) or 32 `V` (`aarch64`) registers to eliminate stack spills.
   - Respect System V AMD64 / AAPCS64 callee-saved registers (`clobber_abi("C")` or explicit
     preserved registers) and `options(nostack)` where applicable.
2. **Sharp YUV / Trellis Inner Critical Loop:**
   - Only if LLVM fails to unroll/schedule FMA chains cleanly without pipeline stalls.

---

## 5. Milestone 5.4 — `--target-metric` Solver & Psychovisual Calibration
1. **Instant `--target-metric <ssimu2:X | butteraugli:Y>`:**
   - Define a lean `pub trait MetricProbe` / callback inside `ct-jpeg-core` (zero heavy metric
     crate dependencies inside `core`) injected by `ct-jpeg-cli` / `ct-jpeg-bench`.
   - Reuse cached `f32` DCT blocks + Daala maps over a deterministic `15%` stratified subset;
     run 3-4 secant/bisection probes (`quantize + SIMD IDCT + metric`) within `+-0.5 SSIMULACRA2`
     or `+-0.05 Butteraugli` before executing entropy coding once.
2. **Psychovisual Fixes:**
   - **Fix `CAMBI` rise under Trellis (`--speed 4`):** Tighten `lambda_local` and low-frequency
     preservation on `is_gradient` blocks in `trellis.rs`.
   - **Fix `--speed 1` vs `4` monotonicity:** Re-calibrate `dqt_opt.rs` shrinkage threshold
     (`0.58 Q`) + Pass-2 `lambda` interaction so `--speed 0..10` is strictly monotonic.
   - **Calibrate `--tune` & taper dither/deringing to `0.0` below `--distance 0.4`.**

---

## 6. Milestone 5.5 — `v1.0.0-release` Audit
- Align `CT-JPEG_SUPER_DOC-V1.1.md` license references to `Apache-2.0`.
- Test extreme dimensions (`1x1` up to `16384x16384`) under `zune-jpeg`, `jpeg-decoder`, `djpeg`.
- Run `profile.release-pgo` + final full-corpus `rigorous-bench.yml` and `xyb-bench.yml`.
