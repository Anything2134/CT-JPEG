---
description: "CT-JPEG engineering invariants, Git safety, and low-quota cloud execution rules."
---
# CT-JPEG Agent Contract

## Non-Negotiable Technical Invariants
1. **License:** Strictly `Apache-2.0` (never add GPL/LGPL/AGPL or non-permissive crates).
2. **Safety:** Keep `#![cfg_attr(not(feature = "hw-cycles"), forbid(unsafe_code))]` in `ct-jpeg-core`. Use `archmage` + `magetypes` only for SIMD.
3. **IP Hygiene:** Zero C/FFI bindings (`ffmpeg` never linked) and zero CDEF-style directional loop filters.
4. **Precision & Determinism:** End-to-end `f32` before final quantization; bit-exact `SHA-256` across `--threads 1` and `--threads N`.
5. **Metrology:** Optimize strictly for Butteraugli, SSIMULACRA2, CIEDE2000, CAMBI, and CVVDP. Never tune for PSNR/plain SSIM, and never relax failing test assertions to pass CI.
6. **Language:** All code, identifiers, comments, commits, and repo docs must be in English.

## Cloud Quota & Token Discipline (Free Tier)
- NEVER read, list, or glob `ci/corpus/`, `target/`, `bench_out/`, or `CT-JPEG_SUPER_DOC-V1.1.md`.
- NEVER run `scripts/bench_*.py`, `prepare_corpus.sh`, or `--release` full-corpus sweeps inside Remote Agents; heavy metrology runs on GitHub Actions.
- Run targeted tests first (`cargo test -p <crate> <filter>`), then run full checks once before committing:
  `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`

## Git Safety
- NEVER push directly to `main`/`master`, NEVER use `git push --force`, and NEVER edit `.git/`.
- Work exclusively on dedicated feature branches (e.g., `feat/phase4b2-arithmetic`) and open/update a Pull Request.
