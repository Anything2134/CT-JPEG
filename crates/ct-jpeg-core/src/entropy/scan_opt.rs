//! Zero-loss Progressive Scan Script Optimizer (Section 4.5.3).
//!
//! Tests candidate scan decompositions (DC joint vs split, spectral bands Ss..Se,
//! and successive approximation Ah/Al refinement) directly over already-quantized
//! `[i16; 64]` blocks, selecting the exact byte-minimal progressive stream.

use crate::color::{ImagePlanesF32, ResolvedSubsampling};
use crate::entropy::{ProgressiveScanSpec, encode_progressive_script};

fn build_candidate_scripts(is_gray: bool, speed: u8) -> Vec<Vec<ProgressiveScanSpec>> {
    if is_gray {
        let mut scripts = vec![
            vec![
                ProgressiveScanSpec::dc(vec![1], 0, 0),
                ProgressiveScanSpec::ac(1, 1, 5, 0, 0),
                ProgressiveScanSpec::ac(1, 6, 63, 0, 0),
            ],
            vec![
                ProgressiveScanSpec::dc(vec![1], 0, 0),
                ProgressiveScanSpec::ac(1, 1, 8, 0, 0),
                ProgressiveScanSpec::ac(1, 9, 63, 0, 0),
            ],
            vec![
                ProgressiveScanSpec::dc(vec![1], 0, 0),
                ProgressiveScanSpec::ac(1, 1, 63, 0, 0),
            ],
        ];
        if speed <= 5 {
            scripts.push(vec![
                ProgressiveScanSpec::dc(vec![1], 0, 1),
                ProgressiveScanSpec::ac(1, 1, 9, 0, 1),
                ProgressiveScanSpec::ac(1, 10, 63, 0, 1),
                ProgressiveScanSpec::dc(vec![1], 1, 0),
                ProgressiveScanSpec::ac(1, 1, 63, 1, 0),
            ]);
        }
        return scripts;
    }

    let mut scripts = vec![
        // Script A: joint DC, Y low/high split, unified chroma AC
        vec![
            ProgressiveScanSpec::dc(vec![1, 2, 3], 0, 0),
            ProgressiveScanSpec::ac(1, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(3, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(1, 6, 63, 0, 0),
        ],
        // Script B: joint DC, 3-band Y split + chroma low/high split
        vec![
            ProgressiveScanSpec::dc(vec![1, 2, 3], 0, 0),
            ProgressiveScanSpec::ac(1, 1, 2, 0, 0),
            ProgressiveScanSpec::ac(1, 3, 9, 0, 0),
            ProgressiveScanSpec::ac(2, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(3, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(2, 6, 63, 0, 0),
            ProgressiveScanSpec::ac(3, 6, 63, 0, 0),
            ProgressiveScanSpec::ac(1, 10, 63, 0, 0),
        ],
        // Script C: split per-component DC (avoids padding overhead on odd MCU borders)
        vec![
            ProgressiveScanSpec::dc(vec![1], 0, 0),
            ProgressiveScanSpec::dc(vec![2], 0, 0),
            ProgressiveScanSpec::dc(vec![3], 0, 0),
            ProgressiveScanSpec::ac(1, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(3, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(1, 6, 63, 0, 0),
        ],
        // Script D: compact 4-scan script (effective at high distance / small icons)
        vec![
            ProgressiveScanSpec::dc(vec![1, 2, 3], 0, 0),
            ProgressiveScanSpec::ac(1, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(3, 1, 63, 0, 0),
        ],
    ];

    if speed <= 6 {
        // Script E: Y 4-band spectral progression
        scripts.push(vec![
            ProgressiveScanSpec::dc(vec![1, 2, 3], 0, 0),
            ProgressiveScanSpec::ac(1, 1, 2, 0, 0),
            ProgressiveScanSpec::ac(1, 3, 6, 0, 0),
            ProgressiveScanSpec::ac(1, 7, 17, 0, 0),
            ProgressiveScanSpec::ac(2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(3, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(1, 18, 63, 0, 0),
        ]);
        // Script F: MozJPEG-style successive approximation (Al=1 -> Al=0)
        scripts.push(vec![
            ProgressiveScanSpec::dc(vec![1, 2, 3], 0, 1),
            ProgressiveScanSpec::ac(1, 1, 5, 0, 1),
            ProgressiveScanSpec::ac(1, 6, 63, 0, 1),
            ProgressiveScanSpec::ac(2, 1, 63, 0, 1),
            ProgressiveScanSpec::ac(3, 1, 63, 0, 1),
            ProgressiveScanSpec::dc(vec![1, 2, 3], 1, 0),
            ProgressiveScanSpec::ac(1, 1, 5, 1, 0),
            ProgressiveScanSpec::ac(1, 6, 63, 1, 0),
            ProgressiveScanSpec::ac(2, 1, 63, 1, 0),
            ProgressiveScanSpec::ac(3, 1, 63, 1, 0),
        ]);
    }

    if speed <= 2 {
        // Script G: deep successive approximation (Al=2 -> Al=1 -> Al=0 on Y)
        scripts.push(vec![
            ProgressiveScanSpec::dc(vec![1, 2, 3], 0, 1),
            ProgressiveScanSpec::ac(1, 1, 8, 0, 2),
            ProgressiveScanSpec::ac(1, 9, 63, 0, 2),
            ProgressiveScanSpec::ac(2, 1, 63, 0, 1),
            ProgressiveScanSpec::ac(3, 1, 63, 0, 1),
            ProgressiveScanSpec::dc(vec![1, 2, 3], 1, 0),
            ProgressiveScanSpec::ac(1, 1, 8, 2, 1),
            ProgressiveScanSpec::ac(1, 9, 63, 2, 1),
            ProgressiveScanSpec::ac(1, 1, 63, 1, 0),
            ProgressiveScanSpec::ac(2, 1, 63, 1, 0),
            ProgressiveScanSpec::ac(3, 1, 63, 1, 0),
        ]);
    }

    scripts
}

/// Evaluates candidate progressive scan scripts and appends the smallest byte-exact stream.
pub fn encode_optimal_progressive_sof2(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    speed: u8,
) {
    let is_gray = matches!(planes.subsampling, ResolvedSubsampling::Gray);
    let candidates = build_candidate_scripts(is_gray, speed);

    // Fast path (--speed 7..10): encode first canonical script directly without search
    if speed >= 7 {
        encode_progressive_script(out, planes, comp_blocks, &candidates[0]);
        return;
    }

    let mut best_buf = Vec::new();
    let mut trial_buf = Vec::with_capacity((planes.width as usize * planes.height as usize) / 4);

    for script in &candidates {
        trial_buf.clear();
        encode_progressive_script(&mut trial_buf, planes, comp_blocks, script);
        if best_buf.is_empty() || trial_buf.len() < best_buf.len() {
            std::mem::swap(&mut best_buf, &mut trial_buf);
        }
    }
    out.extend_from_slice(&best_buf);
}
