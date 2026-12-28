---
name: rust-verify
description: >-
  Runs low-token targeted Rust tests followed by formatting, clippy, and smoke conformance
  checks for CT-JPEG. Use after editing Rust source files. Don't use for corpus BD-rate
  benchmarks or Python metrology scripts (use GitHub Actions instead).
---
# Fast CT-JPEG Verification Loop

1. Run targeted unit tests for the modified module first (minimal output):
   `cargo test -p <crate> <module_or_test_filter>`
2. Once targeted tests pass, run the exact CI parity gate:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
3. Run decoder smoke check (enforce `djpeg` if installed):
   ```bash
   if command -v djpeg >/dev/null 2>&1; then
     cargo run -p ct-jpeg-bench -- smoke --require-djpeg
   else
     cargo run -p ct-jpeg-bench -- smoke
   fi
   ```
4. Never weaken existing test tolerances or add `#[allow(...)]` to bypass `-D warnings` without explicit rationale.
