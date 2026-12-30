---
trigger: glob
globs: "crates/ct-jpeg-core/src/simd_kernels/**, crates/ct-jpeg-core/src/transform/**, crates/ct-jpeg-core/src/color/sharpyuv.rs, crates/ct-jpeg-core/src/quantize/trellis.rs, crates/ct-jpeg-core/src/quantize/deadzone.rs, crates/ct-jpeg-core/src/analyze/mod.rs"
description: "Strict safety, feature-gating, and scalar-oracle invariants for unsafe SIMD and hand-written ASM."
---
# Unsafe SIMD & Hand-Written ASM Rules

1. **Feature Gate Required:** Never remove `forbid(unsafe_code)` unconditionally. Gate all
   `unsafe` intrinsics under `#[cfg(feature = "unsafe-simd")]` and all `core::arch::asm!`
   under `#[cfg(feature = "asm-kernels")]`, keeping default safe Rust 100% `forbid(unsafe_code)`.
2. **Isolation:** Keep `unsafe` strictly inside leaf kernel modules (`simd_kernels/`). Public
   functions and pipeline orchestration must remain safe Rust.
3. **Mandatory Safety Comments:** Every `unsafe` block and `asm!` block must carry a precise
   `// SAFETY:` comment proving pointer alignment/bounds, CPUID target-feature gating
   (`is_x86_feature_detected!`), register clobbers, and absence of aliasing UB.
4. **Mandatory Scalar Oracle & Tail Fuzzing:** Every SIMD/ASM kernel must have unit tests
   verifying equivalence against the safe scalar oracle across odd dimensions, unaligned slice
   offsets, edge tails (`1..=64`), and `--threads 1` vs `--threads N` SHA-256 parity.
5. **FMA & Rounding Parity:** Check whether `fmadd` alters deadzone/Trellis boundary decisions;
   never allow SIMD/ASM to degrade `BD-rate`, `CAMBI`, or multi-thread determinism.
6. **ASM Justification Gate:** Do not write `core::arch::asm!` until `prof.rs` benchmark data
   confirms the target stage exceeds 15% total runtime after safe optimizations and intrinsics.
