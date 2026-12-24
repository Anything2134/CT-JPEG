//! Zero-loss Progressive Scan Script Optimizer (Section 4.5.3).
//!
//! Tests candidate scan decompositions (DC joint vs split, spectral bands Ss..Se,
//! and successive approximation Ah/Al refinement) directly over already-quantized
//! `[i16; 64]` blocks, selecting the exact byte-minimal progressive stream.

use crate::color::{ImagePlanesF32, ResolvedSubsampling};
use crate::entropy::{ProgressiveScanSpec, encode_progressive_script_with_ids};

fn build_candidate_scripts(
    is_gray: bool,
    speed: u8,
    comp_ids: [u8; 3],
) -> Vec<Vec<ProgressiveScanSpec>> {
    let [c1, c2, c3] = comp_ids;
    if is_gray {
        let mut scripts = vec![
            vec![
                ProgressiveScanSpec::dc(vec![c1], 0, 0),
                ProgressiveScanSpec::ac(c1, 1, 5, 0, 0),
                ProgressiveScanSpec::ac(c1, 6, 63, 0, 0),
            ],
            vec![
                ProgressiveScanSpec::dc(vec![c1], 0, 0),
                ProgressiveScanSpec::ac(c1, 1, 8, 0, 0),
                ProgressiveScanSpec::ac(c1, 9, 63, 0, 0),
            ],
            vec![
                ProgressiveScanSpec::dc(vec![c1], 0, 0),
                ProgressiveScanSpec::ac(c1, 1, 63, 0, 0),
            ],
        ];
        if speed <= 5 {
            scripts.push(vec![
                ProgressiveScanSpec::dc(vec![c1], 0, 1),
                ProgressiveScanSpec::ac(c1, 1, 9, 0, 1),
                ProgressiveScanSpec::ac(c1, 10, 63, 0, 1),
                ProgressiveScanSpec::dc(vec![c1], 1, 0),
                ProgressiveScanSpec::ac(c1, 1, 63, 1, 0),
            ]);
        }
        return scripts;
    }

    let mut scripts = vec![
        vec![
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 0, 0),
            ProgressiveScanSpec::ac(c1, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(c2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c3, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c1, 6, 63, 0, 0),
        ],
        vec![
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 0, 0),
            ProgressiveScanSpec::ac(c1, 1, 2, 0, 0),
            ProgressiveScanSpec::ac(c1, 3, 9, 0, 0),
            ProgressiveScanSpec::ac(c2, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(c3, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(c2, 6, 63, 0, 0),
            ProgressiveScanSpec::ac(c3, 6, 63, 0, 0),
            ProgressiveScanSpec::ac(c1, 10, 63, 0, 0),
        ],
        vec![
            ProgressiveScanSpec::dc(vec![c1], 0, 0),
            ProgressiveScanSpec::dc(vec![c2], 0, 0),
            ProgressiveScanSpec::dc(vec![c3], 0, 0),
            ProgressiveScanSpec::ac(c1, 1, 5, 0, 0),
            ProgressiveScanSpec::ac(c2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c3, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c1, 6, 63, 0, 0),
        ],
        vec![
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 0, 0),
            ProgressiveScanSpec::ac(c1, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c3, 1, 63, 0, 0),
        ],
    ];

    if speed <= 6 {
        scripts.push(vec![
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 0, 0),
            ProgressiveScanSpec::ac(c1, 1, 2, 0, 0),
            ProgressiveScanSpec::ac(c1, 3, 6, 0, 0),
            ProgressiveScanSpec::ac(c1, 7, 17, 0, 0),
            ProgressiveScanSpec::ac(c2, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c3, 1, 63, 0, 0),
            ProgressiveScanSpec::ac(c1, 18, 63, 0, 0),
        ]);
        scripts.push(vec![
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 0, 1),
            ProgressiveScanSpec::ac(c1, 1, 5, 0, 1),
            ProgressiveScanSpec::ac(c1, 6, 63, 0, 1),
            ProgressiveScanSpec::ac(c2, 1, 63, 0, 1),
            ProgressiveScanSpec::ac(c3, 1, 63, 0, 1),
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 1, 0),
            ProgressiveScanSpec::ac(c1, 1, 5, 1, 0),
            ProgressiveScanSpec::ac(c1, 6, 63, 1, 0),
            ProgressiveScanSpec::ac(c2, 1, 63, 1, 0),
            ProgressiveScanSpec::ac(c3, 1, 63, 1, 0),
        ]);
    }

    if speed <= 2 {
        scripts.push(vec![
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 0, 1),
            ProgressiveScanSpec::ac(c1, 1, 8, 0, 2),
            ProgressiveScanSpec::ac(c1, 9, 63, 0, 2),
            ProgressiveScanSpec::ac(c2, 1, 63, 0, 1),
            ProgressiveScanSpec::ac(c3, 1, 63, 0, 1),
            ProgressiveScanSpec::dc(vec![c1, c2, c3], 1, 0),
            ProgressiveScanSpec::ac(c1, 1, 8, 2, 1),
            ProgressiveScanSpec::ac(c1, 9, 63, 2, 1),
            ProgressiveScanSpec::ac(c1, 1, 63, 1, 0),
            ProgressiveScanSpec::ac(c2, 1, 63, 1, 0),
            ProgressiveScanSpec::ac(c3, 1, 63, 1, 0),
        ]);
    }

    scripts
}

/// Evaluates candidate progressive scan scripts with explicit component IDs.
pub fn encode_optimal_progressive_sof2_with_ids(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    speed: u8,
    comp_ids: [u8; 3],
) {
    let is_gray = matches!(planes.subsampling, ResolvedSubsampling::Gray);
    let candidates = build_candidate_scripts(is_gray, speed, comp_ids);

    if speed >= 7 {
        encode_progressive_script_with_ids(out, planes, comp_blocks, &candidates[0], comp_ids);
        return;
    }

    let mut best_buf = Vec::new();
    let mut trial_buf = Vec::with_capacity((planes.width as usize * planes.height as usize) / 4);

    for script in &candidates {
        trial_buf.clear();
        encode_progressive_script_with_ids(&mut trial_buf, planes, comp_blocks, script, comp_ids);
        if best_buf.is_empty() || trial_buf.len() < best_buf.len() {
            std::mem::swap(&mut best_buf, &mut trial_buf);
        }
    }
    out.extend_from_slice(&best_buf);
}

/// Evaluates candidate progressive scan scripts using standard `[1, 2, 3]` component IDs.
pub fn encode_optimal_progressive_sof2(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    speed: u8,
) {
    encode_optimal_progressive_sof2_with_ids(out, planes, comp_blocks, speed, [1, 2, 3]);
}
