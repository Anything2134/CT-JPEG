---
trigger: glob
globs: "crates/ct-jpeg-core/src/entropy/**, crates/ct-jpeg-core/src/container/**"
description: "ITU-T T.81 bitstream compliance, Huffman Package-Merge, and QM-coder rules."
---
# Entropy & Container Rules (ITU-T T.81)
- Enforce strict bounds: `DC in [-1024, 1023]`, `AC in [-1023, 1023]`, `|delta_dc| <= 2047`.
- Every `0xFF` byte inside entropy-coded data must be byte-stuffed with `0x00`.
- Huffman tables: length <= 16 bits, Kraft-bounded, phantom symbol reserving all-1s codeword.
- Arithmetic coding (`SOF9` `0xC9` + `DAC` `0xCC`): implement clean-room ITU-T T.81 Annex D QM-coder with full 114-entry Table D.2 state machine, DC/AC statistical contexts, and an independent `#[cfg(test)]` QM decoder verifying lossless round-trip of quantized coefficient grids.
