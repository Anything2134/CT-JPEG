---
name: simd-bench
description: >-
  Verifies both safe-Rust and unsafe-SIMD/ASM feature builds, runs scalar-equivalence tests,
  and captures prof.rs stage-median speedups on CT-JPEG. Use when optimizing hot kernels in
  transform, sharpyuv, analyze, or trellis. Don't use for pure docs or GitHub Actions YAML edits.
---
# SIMD & ASM Verification Workflow

1. Test pure-safe baseline build first (`forbid(unsafe_code)` enforced):
   ```bash
   cargo test -p ct-jpeg-core --no-default-features
   ```
2. Test unsafe SIMD / ASM feature paths against scalar oracles:
   ```bash
   cargo test -p ct-jpeg-core --all-features
   ```
3. Verify workspace formatting, clippy (strict `-D warnings`), and determinism:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets --all-features -- -D warnings
   cargo test --workspace --all-features
   ```
4. Measure stage-level median improvement using the built-in `--profile` flag on a synthetic
   or test PNG before and after the change (record `prof.rs` stage shares in your summary).
