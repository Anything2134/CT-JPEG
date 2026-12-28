---
trigger: glob
globs: "crates/ct-jpeg-core/src/quantize/**, crates/ct-jpeg-core/src/psycho/**, crates/ct-jpeg-core/src/analyze/**, crates/ct-jpeg-core/src/lib.rs"
description: "Parseval calibration, CAMBI gradient protection, --speed monotonicity, and --target-metric constraints."
---
# Psychovisual & Pipeline Rules (Phase 5)
- Preserve exact Parseval orthonormal DCT scaling across CSF, `contrast_var_dist_8x8`, and Trellis `lambda`.
- Keep `is_gradient` and `is_edge_protected` guards intact (`ac-bias` and Ponomarenko masking zeroed on flat/edge/gradient blocks) so CAMBI never regresses under Trellis.
- Do not add heavy metric crates (`fast-ssim2`, `butteraugli`) to `ct-jpeg-core`; define a trait or callback in `core` for `--target-metric` and inject evaluators from `ct-jpeg-cli` / `ct-jpeg-bench`.
- Build at most ONE `rayon::ThreadPool` per `encode_*` call and avoid cloning block vectors across Trellis passes.
