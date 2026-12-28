//! Length-limited Package-Merge Huffman builder (<=16 bits, phantom all-1s guard),
//! T.81 BitWriter with 0xFF 0x00 stuffing, Baseline SOF0, and Progressive SOF2 (with Ah/Al).

pub mod arithmetic;
pub mod scan_opt;

use crate::color::{ImagePlanesF32, ResolvedSubsampling};
use crate::container::{write_dht, write_sos};

const PHANTOM_SYM: u16 = 256;

/// Canonical JPEG Huffman table and fast encoding lookup.
#[derive(Debug, Clone)]
pub struct HuffmanTable {
    /// Number of symbols for bit length `1..=16` (`bits[0]` unused).
    pub bits: [u8; 17],
    /// Symbols sorted by canonical code length.
    pub vals: Vec<u8>,
    /// Codeword per 8-bit symbol (`0` when length is `0`).
    pub codes: [u16; 256],
    /// Bit length per 8-bit symbol (`0` if unused).
    pub lens: [u8; 256],
}

#[derive(Debug, Clone, Copy)]
enum PmNode {
    Leaf(u16),
    Pair(usize, usize),
}

impl HuffmanTable {
    /// Builds a length-limited canonical JPEG Huffman table (`1 <= len <= 16`)
    /// guaranteeing no transmitted active symbol receives an all-1s codeword (Invariant IV).
    #[must_use]
    pub fn from_frequencies(freqs: &[u64; 256]) -> Self {
        let mut active: Vec<(u128, u16)> = freqs
            .iter()
            .enumerate()
            .filter_map(|(sym, &f)| {
                if f > 0 {
                    Some((u128::from(f) * 2, sym as u16))
                } else {
                    None
                }
            })
            .collect();

        if active.is_empty() {
            let mut bits = [0u8; 17];
            bits[1] = 1;
            let mut codes = [0u16; 256];
            let mut lens = [0u8; 256];
            codes[0] = 0;
            lens[0] = 1;
            return Self {
                bits,
                vals: vec![0],
                codes,
                lens,
            };
        }

        active.push((1, PHANTOM_SYM));
        active.sort_unstable();
        let m = active.len();

        let mut arena = Vec::with_capacity(m * 32);
        let mut leaves = Vec::with_capacity(m);
        for &(w, sym) in &active {
            let id = arena.len();
            arena.push(PmNode::Leaf(sym));
            leaves.push((w, id));
        }

        let mut current = leaves.clone();
        for _ in 1..16 {
            let mut packages = Vec::with_capacity(current.len() / 2);
            let (pairs, _) = current.as_chunks::<2>();
            for &[(w0, n0), (w1, n1)] in pairs {
                let id = arena.len();
                arena.push(PmNode::Pair(n0, n1));
                packages.push((w0 + w1, id));
            }
            let mut merged = Vec::with_capacity(leaves.len() + packages.len());
            let mut i = 0;
            let mut j = 0;
            while i < leaves.len() && j < packages.len() {
                if leaves[i].0 <= packages[j].0 {
                    merged.push(leaves[i]);
                    i += 1;
                } else {
                    merged.push(packages[j]);
                    j += 1;
                }
            }
            merged.extend_from_slice(&leaves[i..]);
            merged.extend_from_slice(&packages[j..]);
            current = merged;
        }

        let mut raw_lens = [0u8; 257];
        let mut stack = Vec::with_capacity(64);
        for &(_, root_id) in &current[..(2 * m - 2)] {
            stack.push(root_id);
            while let Some(nid) = stack.pop() {
                match arena[nid] {
                    PmNode::Leaf(sym) => raw_lens[usize::from(sym)] += 1,
                    PmNode::Pair(a, b) => {
                        stack.push(a);
                        stack.push(b);
                    }
                }
            }
        }

        let mut active_lens: Vec<(u8, u8)> = raw_lens[..256]
            .iter()
            .enumerate()
            .filter_map(|(sym, &len)| {
                if len > 0 {
                    Some((len, sym as u8))
                } else {
                    None
                }
            })
            .collect();
        active_lens.sort_unstable();

        let mut bits = [0u8; 17];
        let mut vals = Vec::with_capacity(active_lens.len());
        for &(len, sym) in &active_lens {
            bits[usize::from(len)] += 1;
            vals.push(sym);
        }

        let mut codes = [0u16; 256];
        let mut lens = [0u8; 256];
        let mut code: u32 = 0;
        let mut val_idx = 0usize;
        for (bit_len, &count_u8) in bits.iter().enumerate().skip(1) {
            let count = usize::from(count_u8);
            for _ in 0..count {
                let sym = usize::from(vals[val_idx]);
                codes[sym] = code as u16;
                lens[sym] = bit_len as u8;
                code += 1;
                val_idx += 1;
            }
            code <<= 1;
        }

        Self {
            bits,
            vals,
            codes,
            lens,
        }
    }
}

/// MSB-first JPEG bitstream writer with automatic `0xFF -> 0xFF 0x00` byte stuffing.
pub struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitWriter<'a> {
    #[must_use]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    pub fn put_bits(&mut self, bits: u16, nbits: u8) {
        if nbits == 0 {
            return;
        }
        let n = u32::from(nbits);
        let masked = u64::from(bits) & ((1u64 << n) - 1);
        self.bit_buf = (self.bit_buf << n) | masked;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.bit_cnt -= 8;
            let byte = ((self.bit_buf >> self.bit_cnt) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    #[inline]
    pub fn put_huff(&mut self, table: &HuffmanTable, symbol: u8) {
        let idx = usize::from(symbol);
        self.put_bits(table.codes[idx], table.lens[idx]);
    }

    /// Pads remaining partial byte with `1` bits per ITU-T T.81 Section F.1.2.3.
    pub fn flush(mut self) {
        if self.bit_cnt > 0 {
            let pad = 8 - self.bit_cnt;
            let ones = (1u16 << pad) - 1;
            self.put_bits(ones, pad as u8);
        }
    }
}

#[inline]
fn comp_index(comp_id: u8, comp_ids: [u8; 3]) -> usize {
    if comp_id == comp_ids[0] {
        0
    } else if comp_id == comp_ids[1] {
        1
    } else {
        2
    }
}

#[inline]
fn encode_ssss_and_bits(val: i16) -> (u8, u16) {
    if val == 0 {
        return (0, 0);
    }
    let abs_val = val.unsigned_abs();
    let ssss = (u16::BITS - abs_val.leading_zeros()) as u8;
    let bits = if val > 0 {
        abs_val
    } else {
        let mask = (1u16 << ssss) - 1;
        (!abs_val) & mask
    };
    (ssss, bits)
}

#[inline]
fn emit_dc(
    bw: &mut Option<BitWriter<'_>>,
    freqs: &mut [u64; 256],
    table: Option<&HuffmanTable>,
    diff: i16,
) {
    let (ssss, bits) = encode_ssss_and_bits(diff);
    if let (Some(w), Some(t)) = (bw.as_mut(), table) {
        w.put_huff(t, ssss);
        w.put_bits(bits, ssss);
    } else {
        freqs[usize::from(ssss)] += 1;
    }
}

fn process_baseline_block(
    block: &[i16; 64],
    prev_dc: &mut i16,
    dc_freqs: &mut [u64; 256],
    ac_freqs: &mut [u64; 256],
    dc_table: Option<&HuffmanTable>,
    ac_table: Option<&HuffmanTable>,
    bw: &mut Option<BitWriter<'_>>,
) {
    let dc = block[0];
    let diff = dc - *prev_dc;
    *prev_dc = dc;
    emit_dc(bw, dc_freqs, dc_table, diff);

    let last_nz = block[1..64]
        .iter()
        .rposition(|&c| c != 0)
        .map(|i| i + 1)
        .unwrap_or(0);

    let mut zero_run = 0u8;
    for &coeff in &block[1..=last_nz] {
        if coeff == 0 {
            zero_run += 1;
            continue;
        }
        while zero_run >= 16 {
            if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
                w.put_huff(t, 0xF0);
            } else {
                ac_freqs[0xF0] += 1;
            }
            zero_run -= 16;
        }
        let (ssss, bits) = encode_ssss_and_bits(coeff);
        let sym = (zero_run << 4) | ssss;
        if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
            w.put_huff(t, sym);
            w.put_bits(bits, ssss);
        } else {
            ac_freqs[usize::from(sym)] += 1;
        }
        zero_run = 0;
    }

    if last_nz < 63 {
        if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
            w.put_huff(t, 0x00);
        } else {
            ac_freqs[0x00] += 1;
        }
    }
}

fn run_baseline_pass(
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    dc_tables: Option<&[HuffmanTable; 2]>,
    ac_tables: Option<&[HuffmanTable; 2]>,
    out: Option<&mut Vec<u8>>,
) -> ([[u64; 256]; 2], [[u64; 256]; 2]) {
    let mut dc_freqs = [[0u64; 256]; 2];
    let mut ac_freqs = [[0u64; 256]; 2];
    let mut bw = out.map(BitWriter::new);
    let mut prev_dc = [0i16; 3];

    let (yh, yv) = planes.subsampling.luma_factors();
    let y_stride = planes.mcu_cols * usize::from(yh);
    let is_gray = matches!(planes.subsampling, ResolvedSubsampling::Gray);

    for mcu_y in 0..planes.mcu_rows {
        for mcu_x in 0..planes.mcu_cols {
            for dy in 0..usize::from(yv) {
                for dx in 0..usize::from(yh) {
                    let by = mcu_y * usize::from(yv) + dy;
                    let bx = mcu_x * usize::from(yh) + dx;
                    let block = &comp_blocks[0][by * y_stride + bx];
                    process_baseline_block(
                        block,
                        &mut prev_dc[0],
                        &mut dc_freqs[0],
                        &mut ac_freqs[0],
                        dc_tables.map(|t| &t[0]),
                        ac_tables.map(|t| &t[0]),
                        &mut bw,
                    );
                }
            }
            if !is_gray {
                let c_idx = mcu_y * planes.mcu_cols + mcu_x;
                for comp in 1..=2 {
                    let block = &comp_blocks[comp][c_idx];
                    process_baseline_block(
                        block,
                        &mut prev_dc[comp],
                        &mut dc_freqs[1],
                        &mut ac_freqs[1],
                        dc_tables.map(|t| &t[1]),
                        ac_tables.map(|t| &t[1]),
                        &mut bw,
                    );
                }
            }
        }
    }

    if let Some(w) = bw {
        w.flush();
    }
    (dc_freqs, ac_freqs)
}

/// Builds empirical `(dc_tables, ac_tables)` for Pass-2 Trellis Huffman feedback.
#[must_use]
pub fn build_empirical_tables(
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
) -> ([HuffmanTable; 2], [HuffmanTable; 2]) {
    let (dc_freqs, ac_freqs) = run_baseline_pass(planes, comp_blocks, None, None, None);
    let dc_tables = [
        HuffmanTable::from_frequencies(&dc_freqs[0]),
        HuffmanTable::from_frequencies(&dc_freqs[1]),
    ];
    let ac_tables = [
        HuffmanTable::from_frequencies(&ac_freqs[0]),
        HuffmanTable::from_frequencies(&ac_freqs[1]),
    ];
    (dc_tables, ac_tables)
}

/// Encodes optimal 2-pass Baseline JPEG (SOF0) into `out` with explicit component IDs.
pub fn encode_baseline_sof0_with_ids(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    comp_ids: [u8; 3],
) {
    let (dc_tables, ac_tables) = build_empirical_tables(planes, comp_blocks);

    let is_gray = matches!(planes.subsampling, ResolvedSubsampling::Gray);
    write_dht(out, 0, 0, &dc_tables[0]);
    write_dht(out, 1, 0, &ac_tables[0]);
    if !is_gray {
        write_dht(out, 0, 1, &dc_tables[1]);
        write_dht(out, 1, 1, &ac_tables[1]);
    }

    let sos_comps: Vec<(u8, u8, u8)> = if is_gray {
        vec![(comp_ids[0], 0, 0)]
    } else {
        vec![
            (comp_ids[0], 0, 0),
            (comp_ids[1], 1, 1),
            (comp_ids[2], 1, 1),
        ]
    };
    write_sos(out, &sos_comps, 0, 63, 0, 0);
    run_baseline_pass(
        planes,
        comp_blocks,
        Some(&dc_tables),
        Some(&ac_tables),
        Some(out),
    );
}

/// Encodes optimal 2-pass Baseline JPEG (SOF0) into `out` with standard component IDs `[1, 2, 3]`.
pub fn encode_baseline_sof0(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
) {
    encode_baseline_sof0_with_ids(out, planes, comp_blocks, [1, 2, 3]);
}

/// Descriptor for a single progressive SOF2 scan.
#[derive(Debug, Clone)]
pub struct ProgressiveScanSpec {
    pub comps: Vec<u8>,
    pub ss: u8,
    pub se: u8,
    pub ah: u8,
    pub al: u8,
}

impl ProgressiveScanSpec {
    #[must_use]
    pub fn dc(comps: Vec<u8>, ah: u8, al: u8) -> Self {
        Self {
            comps,
            ss: 0,
            se: 0,
            ah,
            al,
        }
    }

    #[must_use]
    pub fn ac(comp_id: u8, ss: u8, se: u8, ah: u8, al: u8) -> Self {
        Self {
            comps: vec![comp_id],
            ss,
            se,
            ah,
            al,
        }
    }
}

fn emit_eob_run(
    eob_run: u16,
    freqs: &mut [u64; 256],
    table: Option<&HuffmanTable>,
    bw: &mut Option<BitWriter<'_>>,
) {
    if eob_run == 0 {
        return;
    }
    let rrrr = (u16::BITS - 1 - eob_run.leading_zeros()) as u8;
    let sym = rrrr << 4;
    if let (Some(w), Some(t)) = (bw.as_mut(), table) {
        w.put_huff(t, sym);
        if rrrr > 0 {
            let extra = eob_run - (1u16 << rrrr);
            w.put_bits(extra, rrrr);
        }
    } else {
        freqs[usize::from(sym)] += 1;
    }
}

fn emit_eob_refine(
    eob_run: u16,
    ref_bits: &mut Vec<u16>,
    freqs: &mut [u64; 256],
    table: Option<&HuffmanTable>,
    bw: &mut Option<BitWriter<'_>>,
) {
    emit_eob_run(eob_run, freqs, table, bw);
    if let Some(w) = bw.as_mut() {
        for &b in ref_bits.iter() {
            w.put_bits(b, 1);
        }
    }
    ref_bits.clear();
}

fn run_progressive_dc_first_pass(
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    comp_ids: [u8; 3],
    comps: &[u8],
    al: u8,
    dc_tables: Option<&[HuffmanTable; 2]>,
    out: Option<&mut Vec<u8>>,
) -> [[u64; 256]; 2] {
    let mut dc_freqs = [[0u64; 256]; 2];
    let mut bw = out.map(BitWriter::new);
    let mut prev_dc = [0i16; 3];

    if comps.len() == 1 {
        let cid = comp_index(comps[0], comp_ids);
        let plane = &planes.planes[cid];
        let stride = plane.padded_width / 8;
        let tbl_idx = if cid == 0 { 0 } else { 1 };
        for by in 0..plane.blocks_h() {
            for bx in 0..plane.blocks_w() {
                let dc = comp_blocks[cid][by * stride + bx][0] >> al;
                let diff = dc - prev_dc[cid];
                prev_dc[cid] = dc;
                emit_dc(
                    &mut bw,
                    &mut dc_freqs[tbl_idx],
                    dc_tables.map(|t| &t[tbl_idx]),
                    diff,
                );
            }
        }
    } else {
        let (yh, yv) = planes.subsampling.luma_factors();
        let y_stride = planes.mcu_cols * usize::from(yh);
        for mcu_y in 0..planes.mcu_rows {
            for mcu_x in 0..planes.mcu_cols {
                for &comp_id in comps {
                    let cid = comp_index(comp_id, comp_ids);
                    if cid == 0 {
                        for dy in 0..usize::from(yv) {
                            for dx in 0..usize::from(yh) {
                                let by = mcu_y * usize::from(yv) + dy;
                                let bx = mcu_x * usize::from(yh) + dx;
                                let dc = comp_blocks[0][by * y_stride + bx][0] >> al;
                                let diff = dc - prev_dc[0];
                                prev_dc[0] = dc;
                                emit_dc(&mut bw, &mut dc_freqs[0], dc_tables.map(|t| &t[0]), diff);
                            }
                        }
                    } else {
                        let c_idx = mcu_y * planes.mcu_cols + mcu_x;
                        let dc = comp_blocks[cid][c_idx][0] >> al;
                        let diff = dc - prev_dc[cid];
                        prev_dc[cid] = dc;
                        emit_dc(&mut bw, &mut dc_freqs[1], dc_tables.map(|t| &t[1]), diff);
                    }
                }
            }
        }
    }

    if let Some(w) = bw {
        w.flush();
    }
    dc_freqs
}

fn emit_progressive_dc_refine(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    comp_ids: [u8; 3],
    comps: &[u8],
    ah: u8,
    al: u8,
) {
    let sos_comps: Vec<(u8, u8, u8)> = comps.iter().map(|&c| (c, 0, 0)).collect();
    write_sos(out, &sos_comps, 0, 0, ah, al);
    let mut bw = BitWriter::new(out);

    if comps.len() == 1 {
        let cid = comp_index(comps[0], comp_ids);
        let plane = &planes.planes[cid];
        let stride = plane.padded_width / 8;
        for by in 0..plane.blocks_h() {
            for bx in 0..plane.blocks_w() {
                let bit = ((comp_blocks[cid][by * stride + bx][0] >> al) & 1) as u16;
                bw.put_bits(bit, 1);
            }
        }
    } else {
        let (yh, yv) = planes.subsampling.luma_factors();
        let y_stride = planes.mcu_cols * usize::from(yh);
        for mcu_y in 0..planes.mcu_rows {
            for mcu_x in 0..planes.mcu_cols {
                for &comp_id in comps {
                    let cid = comp_index(comp_id, comp_ids);
                    if cid == 0 {
                        for dy in 0..usize::from(yv) {
                            for dx in 0..usize::from(yh) {
                                let by = mcu_y * usize::from(yv) + dy;
                                let bx = mcu_x * usize::from(yh) + dx;
                                let bit =
                                    ((comp_blocks[0][by * y_stride + bx][0] >> al) & 1) as u16;
                                bw.put_bits(bit, 1);
                            }
                        }
                    } else {
                        let c_idx = mcu_y * planes.mcu_cols + mcu_x;
                        let bit = ((comp_blocks[cid][c_idx][0] >> al) & 1) as u16;
                        bw.put_bits(bit, 1);
                    }
                }
            }
        }
    }
    bw.flush();
}

#[derive(Clone, Copy)]
struct AcScanView<'a> {
    comp_id: u8,
    blocks: &'a [[i16; 64]],
    stride_blocks: usize,
    active_cols: usize,
    active_rows: usize,
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
}

fn run_progressive_ac_first_pass(
    scan: &AcScanView<'_>,
    ac_table: Option<&HuffmanTable>,
    out: Option<&mut Vec<u8>>,
) -> [u64; 256] {
    let mut freqs = [0u64; 256];
    let mut bw = out.map(BitWriter::new);
    let mut eob_run: u16 = 0;
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;

    #[inline]
    fn scaled_al(c: i16, al: u8) -> i16 {
        if c >= 0 {
            c >> al
        } else {
            -(((-i32::from(c)) >> al) as i16)
        }
    }

    for by in 0..scan.active_rows {
        for bx in 0..scan.active_cols {
            let block = &scan.blocks[by * scan.stride_blocks + bx];
            let last_rel = block[ss..=se].iter().rposition(|&c| scaled_al(c, al) != 0);
            let Some(rel_idx) = last_rel else {
                eob_run += 1;
                if eob_run == 32_767 {
                    emit_eob_run(eob_run, &mut freqs, ac_table, &mut bw);
                    eob_run = 0;
                }
                continue;
            };

            if eob_run > 0 {
                emit_eob_run(eob_run, &mut freqs, ac_table, &mut bw);
                eob_run = 0;
            }

            let last_nz = ss + rel_idx;
            let mut zero_run = 0u8;
            for &raw_coeff in &block[ss..=last_nz] {
                let coeff = scaled_al(raw_coeff, al);
                if coeff == 0 {
                    zero_run += 1;
                    continue;
                }
                while zero_run >= 16 {
                    if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
                        w.put_huff(t, 0xF0);
                    } else {
                        freqs[0xF0] += 1;
                    }
                    zero_run -= 16;
                }
                let (ssss, bits) = encode_ssss_and_bits(coeff);
                let sym = (zero_run << 4) | ssss;
                if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
                    w.put_huff(t, sym);
                    w.put_bits(bits, ssss);
                } else {
                    freqs[usize::from(sym)] += 1;
                }
                zero_run = 0;
            }

            if last_nz < se {
                eob_run += 1;
                if eob_run == 32_767 {
                    emit_eob_run(eob_run, &mut freqs, ac_table, &mut bw);
                    eob_run = 0;
                }
            }
        }
    }

    if eob_run > 0 {
        emit_eob_run(eob_run, &mut freqs, ac_table, &mut bw);
    }
    if let Some(w) = bw {
        w.flush();
    }
    freqs
}

fn run_progressive_ac_refine_pass(
    scan: &AcScanView<'_>,
    ac_table: Option<&HuffmanTable>,
    out: Option<&mut Vec<u8>>,
) -> [u64; 256] {
    let mut freqs = [0u64; 256];
    let mut bw = out.map(BitWriter::new);
    let mut eob_run: u16 = 0;
    let mut eob_ref_bits: Vec<u16> = Vec::with_capacity(256);
    let mut blk_ref_bits: Vec<u16> = Vec::with_capacity(64);
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let ah = scan.ah;
    let al = scan.al;

    #[inline]
    fn was_nz(c: i16, ah: u8) -> bool {
        (c.unsigned_abs() >> ah) != 0
    }
    #[inline]
    fn newly_nz(c: i16, ah: u8, al: u8) -> bool {
        let mag = c.unsigned_abs();
        (mag >> ah) == 0 && (mag >> al) != 0
    }
    #[inline]
    fn ref_bit(c: i16, al: u8) -> u16 {
        (c.unsigned_abs() >> al) & 1
    }

    for by in 0..scan.active_rows {
        for bx in 0..scan.active_cols {
            let block = &scan.blocks[by * scan.stride_blocks + bx];
            let last_rel = block[ss..=se].iter().rposition(|&c| newly_nz(c, ah, al));

            let Some(rel_idx) = last_rel else {
                eob_run += 1;
                for &c in &block[ss..=se] {
                    if was_nz(c, ah) {
                        eob_ref_bits.push(ref_bit(c, al));
                    }
                }
                if eob_run == 32_767 {
                    emit_eob_refine(eob_run, &mut eob_ref_bits, &mut freqs, ac_table, &mut bw);
                    eob_run = 0;
                }
                continue;
            };

            if eob_run > 0 {
                emit_eob_refine(eob_run, &mut eob_ref_bits, &mut freqs, ac_table, &mut bw);
                eob_run = 0;
            }

            let last_nz = ss + rel_idx;
            let mut zero_run = 0u8;
            blk_ref_bits.clear();

            for &c in &block[ss..=last_nz] {
                if was_nz(c, ah) {
                    blk_ref_bits.push(ref_bit(c, al));
                } else if newly_nz(c, ah, al) {
                    let sym = (zero_run << 4) | 1;
                    let sign = if c > 0 { 1u16 } else { 0u16 };
                    if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
                        w.put_huff(t, sym);
                        w.put_bits(sign, 1);
                        for &b in &blk_ref_bits {
                            w.put_bits(b, 1);
                        }
                    } else {
                        freqs[usize::from(sym)] += 1;
                    }
                    blk_ref_bits.clear();
                    zero_run = 0;
                } else {
                    zero_run += 1;
                    if zero_run == 16 {
                        if let (Some(w), Some(t)) = (bw.as_mut(), ac_table) {
                            w.put_huff(t, 0xF0);
                            for &b in &blk_ref_bits {
                                w.put_bits(b, 1);
                            }
                        } else {
                            freqs[0xF0] += 1;
                        }
                        blk_ref_bits.clear();
                        zero_run = 0;
                    }
                }
            }

            if last_nz < se {
                eob_run += 1;
                for &c in &block[(last_nz + 1)..=se] {
                    if was_nz(c, ah) {
                        eob_ref_bits.push(ref_bit(c, al));
                    }
                }
                if eob_run == 32_767 {
                    emit_eob_refine(eob_run, &mut eob_ref_bits, &mut freqs, ac_table, &mut bw);
                    eob_run = 0;
                }
            }
        }
    }

    if eob_run > 0 {
        emit_eob_refine(eob_run, &mut eob_ref_bits, &mut freqs, ac_table, &mut bw);
    }
    if let Some(w) = bw {
        w.flush();
    }
    freqs
}

fn emit_progressive_ac_scan(out: &mut Vec<u8>, scan: &AcScanView<'_>) {
    if scan.ah == 0 {
        let freqs = run_progressive_ac_first_pass(scan, None, None);
        let table = HuffmanTable::from_frequencies(&freqs);
        write_dht(out, 1, 0, &table);
        write_sos(
            out,
            &[(scan.comp_id, 0, 0)],
            scan.ss,
            scan.se,
            scan.ah,
            scan.al,
        );
        run_progressive_ac_first_pass(scan, Some(&table), Some(out));
    } else {
        let freqs = run_progressive_ac_refine_pass(scan, None, None);
        let table = HuffmanTable::from_frequencies(&freqs);
        write_dht(out, 1, 0, &table);
        write_sos(
            out,
            &[(scan.comp_id, 0, 0)],
            scan.ss,
            scan.se,
            scan.ah,
            scan.al,
        );
        run_progressive_ac_refine_pass(scan, Some(&table), Some(out));
    }
}

/// Encodes an arbitrary progressive SOF2 scan script into `out` with explicit component IDs.
pub fn encode_progressive_script_with_ids(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    script: &[ProgressiveScanSpec],
    comp_ids: [u8; 3],
) {
    for spec in script {
        if spec.ss == 0 && spec.se == 0 {
            if spec.ah == 0 {
                let freqs = run_progressive_dc_first_pass(
                    planes,
                    comp_blocks,
                    comp_ids,
                    &spec.comps,
                    spec.al,
                    None,
                    None,
                );
                let mut tables = [
                    HuffmanTable::from_frequencies(&freqs[0]),
                    HuffmanTable::from_frequencies(&freqs[1]),
                ];
                let mut sos_comps = Vec::with_capacity(spec.comps.len());
                let mut wrote_t0 = false;
                let mut wrote_t1 = false;
                for &comp_id in &spec.comps {
                    let tid = if comp_id == comp_ids[0] { 0 } else { 1 };
                    if tid == 0 && !wrote_t0 {
                        write_dht(out, 0, 0, &tables[0]);
                        wrote_t0 = true;
                    } else if tid == 1 && !wrote_t1 {
                        write_dht(out, 0, 1, &tables[1]);
                        wrote_t1 = true;
                    }
                    sos_comps.push((comp_id, tid, 0));
                }
                if !wrote_t0 && !wrote_t1 {
                    tables[0] = HuffmanTable::from_frequencies(&[0u64; 256]);
                    write_dht(out, 0, 0, &tables[0]);
                }
                write_sos(out, &sos_comps, 0, 0, spec.ah, spec.al);
                run_progressive_dc_first_pass(
                    planes,
                    comp_blocks,
                    comp_ids,
                    &spec.comps,
                    spec.al,
                    Some(&tables),
                    Some(out),
                );
            } else {
                emit_progressive_dc_refine(
                    out,
                    planes,
                    comp_blocks,
                    comp_ids,
                    &spec.comps,
                    spec.ah,
                    spec.al,
                );
            }
        } else {
            for &comp_id in &spec.comps {
                let cid = comp_index(comp_id, comp_ids);
                let plane = &planes.planes[cid];
                let view = AcScanView {
                    comp_id,
                    blocks: &comp_blocks[cid],
                    stride_blocks: plane.padded_width / 8,
                    active_cols: plane.blocks_w(),
                    active_rows: plane.blocks_h(),
                    ss: spec.ss,
                    se: spec.se,
                    ah: spec.ah,
                    al: spec.al,
                };
                emit_progressive_ac_scan(out, &view);
            }
        }
    }
}

/// Encodes an arbitrary progressive SOF2 scan script into `out` using `[1, 2, 3]` IDs.
pub fn encode_progressive_script(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    script: &[ProgressiveScanSpec],
) {
    encode_progressive_script_with_ids(out, planes, comp_blocks, script, [1, 2, 3]);
}

/// Encodes compliant Progressive JPEG (SOF2) using the default canonical scan script.
pub fn encode_progressive_sof2(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
) {
    scan_opt::encode_optimal_progressive_sof2(out, planes, comp_blocks, 7);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_merge_enforces_depth_16_kraft_and_no_all_ones() {
        let mut freqs = [0u64; 256];
        for (i, slot) in freqs.iter_mut().enumerate() {
            let shift = (i / 8).min(48);
            *slot = 1u64 << shift;
        }
        let tbl = HuffmanTable::from_frequencies(&freqs);
        assert_eq!(tbl.vals.len(), 256);

        let mut kraft_scaled: u32 = 0;
        for (sym, &len) in tbl.lens.iter().enumerate() {
            assert!(
                (1..=16).contains(&len),
                "invalid code length {len} for sym {sym}"
            );
            let code = tbl.codes[sym];
            let all_ones = ((1u32 << len) - 1) as u16;
            assert_ne!(code, all_ones, "all-1s codeword emitted for sym {sym}");
            kraft_scaled += 1u32 << (16 - u32::from(len));
        }
        assert!(
            kraft_scaled < (1u32 << 16),
            "Kraft sum >= 1.0 leaves no phantom slot"
        );
    }
}
