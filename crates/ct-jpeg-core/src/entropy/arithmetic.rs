//! ITU-T T.81 (ISO/IEC 10918-1) Annex D adaptive binary arithmetic coder (QM-coder).
//!
//! Provides:
//! - Full 114-entry probability estimation table (`Table D.3` / draft `Table D.2`,
//!   indices `0..=112` plus fixed probability-0.5 state `113` per T.851 Section 10.3).
//! - QM-coder encoder with carry propagation, `0xFF -> 0xFF 0x00` byte stuffing,
//!   and T.81 Figure D.14/D.15 termination.
//! - Sequential DC and AC conditioning and context modeling (Annex D.2.2 / D.2.3).
//! - `SOF9` (`0xFFC9`) + `DAC` (`0xFFCC`) sequential arithmetic scan helpers.
//! - Reference QM-coder decoder and round-trip conformance tests under `#[cfg(test)]`.

use crate::color::{ImagePlanesF32, ResolvedSubsampling};
use crate::container::write_sos;

/// Number of probability estimation states in [`PROB_STATES`].
///
/// Indices `0..=112` are the 113 adaptive QM-coder states from ITU-T T.81
/// Table D.3 (draft Table D.2). Index `113` is the non-adaptive fixed
/// `P = 0.5` state (`Qe = 0x5A1D`) used for bypass/sign bins.
pub const NUM_PROB_STATES: usize = 114;

/// Index of the non-adaptive fixed `P = 0.5` probability state in [`PROB_STATES`].
pub const FIXED_PROB_INDEX: u8 = 113;

/// Number of adaptive probability bins per DC conditioning table.
pub const DC_STAT_BINS: usize = 64;

/// Number of adaptive probability bins per AC conditioning table.
pub const AC_STAT_BINS: usize = 256;

/// Number of arithmetic table slots (`0..=3`) defined by ITU-T T.81.
pub const NUM_ARITH_TABLES: usize = 4;

/// Single entry of the ITU-T T.81 Annex D probability estimation state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbState {
    /// Quantized LPS probability estimate (`Qe`).
    pub qe: u16,
    /// Next state index after encoding/decoding an LPS.
    pub next_lps: u8,
    /// Next state index after encoding/decoding an MPS.
    pub next_mps: u8,
    /// If `true`, invert the current MPS sense after an LPS transition.
    pub switch_mps: bool,
}

/// Complete 114-entry probability estimation table (ITU-T T.81 Table D.3 / draft Table D.2
/// plus fixed `P = 0.5` entry at index `113`).
pub const PROB_STATES: [ProbState; NUM_PROB_STATES] = [
    // index, qe, next_lps, next_mps, switch_mps
    ProbState {
        qe: 0x5a1d,
        next_lps: 1,
        next_mps: 1,
        switch_mps: true,
    }, // 0
    ProbState {
        qe: 0x2586,
        next_lps: 14,
        next_mps: 2,
        switch_mps: false,
    }, // 1
    ProbState {
        qe: 0x1114,
        next_lps: 16,
        next_mps: 3,
        switch_mps: false,
    }, // 2
    ProbState {
        qe: 0x080b,
        next_lps: 18,
        next_mps: 4,
        switch_mps: false,
    }, // 3
    ProbState {
        qe: 0x03d8,
        next_lps: 20,
        next_mps: 5,
        switch_mps: false,
    }, // 4
    ProbState {
        qe: 0x01da,
        next_lps: 23,
        next_mps: 6,
        switch_mps: false,
    }, // 5
    ProbState {
        qe: 0x00e5,
        next_lps: 25,
        next_mps: 7,
        switch_mps: false,
    }, // 6
    ProbState {
        qe: 0x006f,
        next_lps: 28,
        next_mps: 8,
        switch_mps: false,
    }, // 7
    ProbState {
        qe: 0x0036,
        next_lps: 30,
        next_mps: 9,
        switch_mps: false,
    }, // 8
    ProbState {
        qe: 0x001a,
        next_lps: 33,
        next_mps: 10,
        switch_mps: false,
    }, // 9
    ProbState {
        qe: 0x000d,
        next_lps: 35,
        next_mps: 11,
        switch_mps: false,
    }, // 10
    ProbState {
        qe: 0x0006,
        next_lps: 9,
        next_mps: 12,
        switch_mps: false,
    }, // 11
    ProbState {
        qe: 0x0003,
        next_lps: 10,
        next_mps: 13,
        switch_mps: false,
    }, // 12
    ProbState {
        qe: 0x0001,
        next_lps: 12,
        next_mps: 13,
        switch_mps: false,
    }, // 13
    ProbState {
        qe: 0x5a7f,
        next_lps: 15,
        next_mps: 15,
        switch_mps: true,
    }, // 14
    ProbState {
        qe: 0x3f25,
        next_lps: 36,
        next_mps: 16,
        switch_mps: false,
    }, // 15
    ProbState {
        qe: 0x2cf2,
        next_lps: 38,
        next_mps: 17,
        switch_mps: false,
    }, // 16
    ProbState {
        qe: 0x207c,
        next_lps: 39,
        next_mps: 18,
        switch_mps: false,
    }, // 17
    ProbState {
        qe: 0x17b9,
        next_lps: 40,
        next_mps: 19,
        switch_mps: false,
    }, // 18
    ProbState {
        qe: 0x1182,
        next_lps: 42,
        next_mps: 20,
        switch_mps: false,
    }, // 19
    ProbState {
        qe: 0x0cef,
        next_lps: 43,
        next_mps: 21,
        switch_mps: false,
    }, // 20
    ProbState {
        qe: 0x09a1,
        next_lps: 45,
        next_mps: 22,
        switch_mps: false,
    }, // 21
    ProbState {
        qe: 0x072f,
        next_lps: 46,
        next_mps: 23,
        switch_mps: false,
    }, // 22
    ProbState {
        qe: 0x055c,
        next_lps: 48,
        next_mps: 24,
        switch_mps: false,
    }, // 23
    ProbState {
        qe: 0x0406,
        next_lps: 49,
        next_mps: 25,
        switch_mps: false,
    }, // 24
    ProbState {
        qe: 0x0303,
        next_lps: 51,
        next_mps: 26,
        switch_mps: false,
    }, // 25
    ProbState {
        qe: 0x0240,
        next_lps: 52,
        next_mps: 27,
        switch_mps: false,
    }, // 26
    ProbState {
        qe: 0x01b1,
        next_lps: 54,
        next_mps: 28,
        switch_mps: false,
    }, // 27
    ProbState {
        qe: 0x0144,
        next_lps: 56,
        next_mps: 29,
        switch_mps: false,
    }, // 28
    ProbState {
        qe: 0x00f5,
        next_lps: 57,
        next_mps: 30,
        switch_mps: false,
    }, // 29
    ProbState {
        qe: 0x00b7,
        next_lps: 59,
        next_mps: 31,
        switch_mps: false,
    }, // 30
    ProbState {
        qe: 0x008a,
        next_lps: 60,
        next_mps: 32,
        switch_mps: false,
    }, // 31
    ProbState {
        qe: 0x0068,
        next_lps: 62,
        next_mps: 33,
        switch_mps: false,
    }, // 32
    ProbState {
        qe: 0x004e,
        next_lps: 63,
        next_mps: 34,
        switch_mps: false,
    }, // 33
    ProbState {
        qe: 0x003b,
        next_lps: 32,
        next_mps: 35,
        switch_mps: false,
    }, // 34
    ProbState {
        qe: 0x002c,
        next_lps: 33,
        next_mps: 9,
        switch_mps: false,
    }, // 35
    ProbState {
        qe: 0x5ae1,
        next_lps: 37,
        next_mps: 37,
        switch_mps: true,
    }, // 36
    ProbState {
        qe: 0x484c,
        next_lps: 64,
        next_mps: 38,
        switch_mps: false,
    }, // 37
    ProbState {
        qe: 0x3a0d,
        next_lps: 65,
        next_mps: 39,
        switch_mps: false,
    }, // 38
    ProbState {
        qe: 0x2ef1,
        next_lps: 67,
        next_mps: 40,
        switch_mps: false,
    }, // 39
    ProbState {
        qe: 0x261f,
        next_lps: 68,
        next_mps: 41,
        switch_mps: false,
    }, // 40
    ProbState {
        qe: 0x1f33,
        next_lps: 69,
        next_mps: 42,
        switch_mps: false,
    }, // 41
    ProbState {
        qe: 0x19a8,
        next_lps: 70,
        next_mps: 43,
        switch_mps: false,
    }, // 42
    ProbState {
        qe: 0x1518,
        next_lps: 72,
        next_mps: 44,
        switch_mps: false,
    }, // 43
    ProbState {
        qe: 0x1177,
        next_lps: 73,
        next_mps: 45,
        switch_mps: false,
    }, // 44
    ProbState {
        qe: 0x0e74,
        next_lps: 74,
        next_mps: 46,
        switch_mps: false,
    }, // 45
    ProbState {
        qe: 0x0bfb,
        next_lps: 75,
        next_mps: 47,
        switch_mps: false,
    }, // 46
    ProbState {
        qe: 0x09f8,
        next_lps: 77,
        next_mps: 48,
        switch_mps: false,
    }, // 47
    ProbState {
        qe: 0x0861,
        next_lps: 78,
        next_mps: 49,
        switch_mps: false,
    }, // 48
    ProbState {
        qe: 0x0706,
        next_lps: 79,
        next_mps: 50,
        switch_mps: false,
    }, // 49
    ProbState {
        qe: 0x05cd,
        next_lps: 48,
        next_mps: 51,
        switch_mps: false,
    }, // 50
    ProbState {
        qe: 0x04de,
        next_lps: 50,
        next_mps: 52,
        switch_mps: false,
    }, // 51
    ProbState {
        qe: 0x040f,
        next_lps: 50,
        next_mps: 53,
        switch_mps: false,
    }, // 52
    ProbState {
        qe: 0x0363,
        next_lps: 51,
        next_mps: 54,
        switch_mps: false,
    }, // 53
    ProbState {
        qe: 0x02d4,
        next_lps: 52,
        next_mps: 55,
        switch_mps: false,
    }, // 54
    ProbState {
        qe: 0x025c,
        next_lps: 53,
        next_mps: 56,
        switch_mps: false,
    }, // 55
    ProbState {
        qe: 0x01f8,
        next_lps: 54,
        next_mps: 57,
        switch_mps: false,
    }, // 56
    ProbState {
        qe: 0x01a4,
        next_lps: 55,
        next_mps: 58,
        switch_mps: false,
    }, // 57
    ProbState {
        qe: 0x0160,
        next_lps: 56,
        next_mps: 59,
        switch_mps: false,
    }, // 58
    ProbState {
        qe: 0x0125,
        next_lps: 57,
        next_mps: 60,
        switch_mps: false,
    }, // 59
    ProbState {
        qe: 0x00f6,
        next_lps: 58,
        next_mps: 61,
        switch_mps: false,
    }, // 60
    ProbState {
        qe: 0x00cb,
        next_lps: 59,
        next_mps: 62,
        switch_mps: false,
    }, // 61
    ProbState {
        qe: 0x00ab,
        next_lps: 61,
        next_mps: 63,
        switch_mps: false,
    }, // 62
    ProbState {
        qe: 0x008f,
        next_lps: 61,
        next_mps: 32,
        switch_mps: false,
    }, // 63
    ProbState {
        qe: 0x5b12,
        next_lps: 65,
        next_mps: 65,
        switch_mps: true,
    }, // 64
    ProbState {
        qe: 0x4d04,
        next_lps: 80,
        next_mps: 66,
        switch_mps: false,
    }, // 65
    ProbState {
        qe: 0x412c,
        next_lps: 81,
        next_mps: 67,
        switch_mps: false,
    }, // 66
    ProbState {
        qe: 0x37d8,
        next_lps: 82,
        next_mps: 68,
        switch_mps: false,
    }, // 67
    ProbState {
        qe: 0x2fe8,
        next_lps: 83,
        next_mps: 69,
        switch_mps: false,
    }, // 68
    ProbState {
        qe: 0x293c,
        next_lps: 84,
        next_mps: 70,
        switch_mps: false,
    }, // 69
    ProbState {
        qe: 0x2379,
        next_lps: 86,
        next_mps: 71,
        switch_mps: false,
    }, // 70
    ProbState {
        qe: 0x1edf,
        next_lps: 87,
        next_mps: 72,
        switch_mps: false,
    }, // 71
    ProbState {
        qe: 0x1aa9,
        next_lps: 87,
        next_mps: 73,
        switch_mps: false,
    }, // 72
    ProbState {
        qe: 0x174e,
        next_lps: 72,
        next_mps: 74,
        switch_mps: false,
    }, // 73
    ProbState {
        qe: 0x1424,
        next_lps: 72,
        next_mps: 75,
        switch_mps: false,
    }, // 74
    ProbState {
        qe: 0x119c,
        next_lps: 74,
        next_mps: 76,
        switch_mps: false,
    }, // 75
    ProbState {
        qe: 0x0f6b,
        next_lps: 74,
        next_mps: 77,
        switch_mps: false,
    }, // 76
    ProbState {
        qe: 0x0d51,
        next_lps: 75,
        next_mps: 78,
        switch_mps: false,
    }, // 77
    ProbState {
        qe: 0x0bb6,
        next_lps: 77,
        next_mps: 79,
        switch_mps: false,
    }, // 78
    ProbState {
        qe: 0x0a40,
        next_lps: 77,
        next_mps: 48,
        switch_mps: false,
    }, // 79
    ProbState {
        qe: 0x5832,
        next_lps: 80,
        next_mps: 81,
        switch_mps: true,
    }, // 80
    ProbState {
        qe: 0x4d1c,
        next_lps: 88,
        next_mps: 82,
        switch_mps: false,
    }, // 81
    ProbState {
        qe: 0x438e,
        next_lps: 89,
        next_mps: 83,
        switch_mps: false,
    }, // 82
    ProbState {
        qe: 0x3bdd,
        next_lps: 90,
        next_mps: 84,
        switch_mps: false,
    }, // 83
    ProbState {
        qe: 0x34ee,
        next_lps: 91,
        next_mps: 85,
        switch_mps: false,
    }, // 84
    ProbState {
        qe: 0x2eae,
        next_lps: 92,
        next_mps: 86,
        switch_mps: false,
    }, // 85
    ProbState {
        qe: 0x299a,
        next_lps: 93,
        next_mps: 87,
        switch_mps: false,
    }, // 86
    ProbState {
        qe: 0x2516,
        next_lps: 86,
        next_mps: 71,
        switch_mps: false,
    }, // 87
    ProbState {
        qe: 0x5570,
        next_lps: 88,
        next_mps: 89,
        switch_mps: true,
    }, // 88
    ProbState {
        qe: 0x4ca9,
        next_lps: 95,
        next_mps: 90,
        switch_mps: false,
    }, // 89
    ProbState {
        qe: 0x44d9,
        next_lps: 96,
        next_mps: 91,
        switch_mps: false,
    }, // 90
    ProbState {
        qe: 0x3e22,
        next_lps: 97,
        next_mps: 92,
        switch_mps: false,
    }, // 91
    ProbState {
        qe: 0x3824,
        next_lps: 99,
        next_mps: 93,
        switch_mps: false,
    }, // 92
    ProbState {
        qe: 0x32b4,
        next_lps: 99,
        next_mps: 94,
        switch_mps: false,
    }, // 93
    ProbState {
        qe: 0x2e17,
        next_lps: 93,
        next_mps: 86,
        switch_mps: false,
    }, // 94
    ProbState {
        qe: 0x56a8,
        next_lps: 95,
        next_mps: 96,
        switch_mps: true,
    }, // 95
    ProbState {
        qe: 0x4f46,
        next_lps: 101,
        next_mps: 97,
        switch_mps: false,
    }, // 96
    ProbState {
        qe: 0x47e5,
        next_lps: 102,
        next_mps: 98,
        switch_mps: false,
    }, // 97
    ProbState {
        qe: 0x41cf,
        next_lps: 103,
        next_mps: 99,
        switch_mps: false,
    }, // 98
    ProbState {
        qe: 0x3c3d,
        next_lps: 104,
        next_mps: 100,
        switch_mps: false,
    }, // 99
    ProbState {
        qe: 0x375e,
        next_lps: 99,
        next_mps: 93,
        switch_mps: false,
    }, // 100
    ProbState {
        qe: 0x5231,
        next_lps: 105,
        next_mps: 102,
        switch_mps: false,
    }, // 101
    ProbState {
        qe: 0x4c0f,
        next_lps: 106,
        next_mps: 103,
        switch_mps: false,
    }, // 102
    ProbState {
        qe: 0x4639,
        next_lps: 107,
        next_mps: 104,
        switch_mps: false,
    }, // 103
    ProbState {
        qe: 0x415e,
        next_lps: 103,
        next_mps: 99,
        switch_mps: false,
    }, // 104
    ProbState {
        qe: 0x5627,
        next_lps: 105,
        next_mps: 106,
        switch_mps: true,
    }, // 105
    ProbState {
        qe: 0x50e7,
        next_lps: 108,
        next_mps: 107,
        switch_mps: false,
    }, // 106
    ProbState {
        qe: 0x4b85,
        next_lps: 109,
        next_mps: 103,
        switch_mps: false,
    }, // 107
    ProbState {
        qe: 0x5597,
        next_lps: 110,
        next_mps: 109,
        switch_mps: false,
    }, // 108
    ProbState {
        qe: 0x504f,
        next_lps: 111,
        next_mps: 107,
        switch_mps: false,
    }, // 109
    ProbState {
        qe: 0x5a10,
        next_lps: 110,
        next_mps: 111,
        switch_mps: true,
    }, // 110
    ProbState {
        qe: 0x5522,
        next_lps: 112,
        next_mps: 109,
        switch_mps: false,
    }, // 111
    ProbState {
        qe: 0x59eb,
        next_lps: 112,
        next_mps: 111,
        switch_mps: true,
    }, // 112
    // Fixed probability estimate of 0.5 (ITU-T T.851 Section 10.3 Table 5).
    ProbState {
        qe: 0x5a1d,
        next_lps: 113,
        next_mps: 113,
        switch_mps: false,
    }, // 113
];

/// Adaptive binary context state (state machine index + current MPS bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProbCtx {
    /// Index into [`PROB_STATES`] (`0..=113`).
    pub index: u8,
    /// Current Most Probable Symbol (`0` or `1`).
    pub mps: u8,
}

impl ProbCtx {
    /// Creates an initial adaptive context (`index = 0`, `mps = 0`).
    #[must_use]
    pub const fn new() -> Self {
        Self { index: 0, mps: 0 }
    }

    /// Creates a non-adaptive fixed `P = 0.5` context (`index = 113`, `mps = 0`).
    #[must_use]
    pub const fn fixed_half() -> Self {
        Self {
            index: FIXED_PROB_INDEX,
            mps: 0,
        }
    }
}

/// ITU-T T.81 Annex D.1 QM-coder encoder with carry propagation and `0xFF 0x00` stuffing.
pub struct QmEncoder<'a> {
    out: &'a mut Vec<u8>,
    /// Starting length of `out` (so trailing-zero discard never touches header bytes).
    start_len: usize,
    /// Interval width register (`0x8000..=0xFFFF`, initialized to `0x10000`).
    a: u32,
    /// Code register (low 16 bits fractional, bits 16..=18 spacer, bits 19..=26 byte, bit 27 carry).
    c: u32,
    /// Shift counter until next `byte_out` (`11` initially, `8` thereafter).
    ct: i32,
    /// Pending output byte (`-1` before the first non-stacked byte is buffered).
    buffer: i32,
    /// Count of stacked `0xFF` bytes awaiting carry resolution.
    sc: u32,
}

impl<'a> QmEncoder<'a> {
    /// Initializes a new QM-coder writing entropy-coded bytes into `out`.
    #[must_use]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        let start_len = out.len();
        Self {
            out,
            start_len,
            a: 0x1_0000,
            c: 0,
            ct: 11,
            buffer: -1,
            sc: 0,
        }
    }

    #[inline]
    fn emit_byte(&mut self, byte: u8) {
        self.out.push(byte);
        if byte == 0xFF {
            self.out.push(0x00);
        }
    }

    /// Emits buffered bytes resolving any carry bit at `c >> 19` (ITU-T T.81 Figure D.11).
    fn byte_out(&mut self) {
        let t = self.c >> 19;
        self.c &= 0x7_FFFF;

        if t > 0xFF {
            if self.buffer >= 0 {
                self.emit_byte((self.buffer + 1) as u8);
            }
            for _ in 0..self.sc {
                self.out.push(0x00);
            }
            self.sc = 0;
            self.buffer = (t & 0xFF) as i32;
        } else if t == 0xFF {
            self.sc += 1;
        } else {
            if self.buffer >= 0 {
                self.emit_byte(self.buffer as u8);
            }
            for _ in 0..self.sc {
                self.emit_byte(0xFF);
            }
            self.sc = 0;
            self.buffer = t as i32;
        }
    }

    #[inline]
    fn renorm_e(&mut self) {
        while self.a < 0x8000 {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byte_out();
                self.ct = 8;
            }
        }
    }

    /// Encodes a single binary decision (`0` or `1`) under adaptive context `ctx`.
    #[inline]
    pub fn encode_bin(&mut self, ctx: &mut ProbCtx, bit: u8) {
        debug_assert!(bit <= 1, "binary decision must be 0 or 1");
        let entry = PROB_STATES[usize::from(ctx.index)];
        let qe = u32::from(entry.qe);
        self.a -= qe;

        if bit == ctx.mps {
            if self.a < 0x8000 {
                if self.a < qe {
                    // Conditional exchange: assign the larger upper interval to MPS.
                    self.c += self.a;
                    self.a = qe;
                }
                ctx.index = entry.next_mps;
                self.renorm_e();
            }
        } else {
            if self.a >= qe {
                // Normal LPS path: assign the smaller upper interval to LPS.
                self.c += self.a;
                self.a = qe;
            }
            if entry.switch_mps {
                ctx.mps ^= 1;
            }
            ctx.index = entry.next_lps;
            self.renorm_e();
        }
    }

    /// Encodes an equiprobable (`P = 0.5`) non-adaptive binary decision (`0` or `1`).
    #[inline]
    pub fn encode_fixed(&mut self, bit: u8) {
        let mut fixed = ProbCtx::fixed_half();
        self.encode_bin(&mut fixed, bit);
    }

    /// Terminates the arithmetic stream per ITU-T T.81 Figures D.14 and D.15.
    ///
    /// Rounds `c` up to a multiple of `0x8000` inside `[c, c + a)`, flushes remaining
    /// buffered and stacked bytes with `0xFF 0x00` stuffing, and removes redundant
    /// trailing `0x00` bytes without stripping the stuffing byte of a trailing `0xFF 0x00`.
    pub fn flush(mut self) {
        let temp = (self.a - 1 + self.c) & 0xFFFF_0000;
        self.c = if temp < self.c { temp + 0x8000 } else { temp };

        self.c <<= self.ct;
        self.byte_out();
        self.c <<= 8;
        self.byte_out();

        if self.buffer >= 0 {
            self.emit_byte(self.buffer as u8);
        }
        for _ in 0..self.sc {
            self.emit_byte(0xFF);
        }

        // Discard trailing zero bytes, preserving any `0x00` stuffing byte after `0xFF`.
        while self.out.len() > self.start_len && self.out.last() == Some(&0x00) {
            let len = self.out.len();
            if len >= self.start_len + 2 && self.out[len - 2] == 0xFF {
                break;
            }
            self.out.pop();
        }
    }
}

/// Conditioning parameters for arithmetic DC and AC coding (ITU-T T.81 Table B.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArithConditioning {
    /// DC lower conditioning bound `L` (`0..=15`, default `0`).
    pub dc_l: u8,
    /// DC upper conditioning bound `U` (`L..=15`, default `1`).
    pub dc_u: u8,
    /// AC conditioning crossover zigzag index `Kx` (`1..=63`, default `5`).
    pub ac_kx: u8,
}

impl Default for ArithConditioning {
    fn default() -> Self {
        Self {
            dc_l: 0,
            dc_u: 1,
            ac_kx: 5,
        }
    }
}

/// Probability context bins and DC prediction state for a sequential arithmetic scan.
#[derive(Debug, Clone)]
pub struct ArithContextSet {
    pub dc_stats: [[ProbCtx; DC_STAT_BINS]; NUM_ARITH_TABLES],
    pub ac_stats: [[ProbCtx; AC_STAT_BINS]; NUM_ARITH_TABLES],
    pub prev_dc: [i16; 4],
    pub dc_context: [usize; 4],
}

impl Default for ArithContextSet {
    fn default() -> Self {
        Self::new()
    }
}

impl ArithContextSet {
    /// Initializes all DC and AC probability bins to `(index = 0, mps = 0)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dc_stats: [[ProbCtx::new(); DC_STAT_BINS]; NUM_ARITH_TABLES],
            ac_stats: [[ProbCtx::new(); AC_STAT_BINS]; NUM_ARITH_TABLES],
            prev_dc: [0; 4],
            dc_context: [0; 4],
        }
    }

    /// Resets all probability bins and DC predictors (e.g., at restart intervals).
    pub fn reset(&mut self) {
        self.dc_stats = [[ProbCtx::new(); DC_STAT_BINS]; NUM_ARITH_TABLES];
        self.ac_stats = [[ProbCtx::new(); AC_STAT_BINS]; NUM_ARITH_TABLES];
        self.prev_dc = [0; 4];
        self.dc_context = [0; 4];
    }
}

/// Computes the next DC context offset `{0, 4, 8, 12, 16}` per ITU-T T.81 Section D.2.2.
#[inline]
fn next_dc_context(diff: i16, dc_l: u8, dc_u: u8) -> usize {
    let abs_diff = u32::from(diff.unsigned_abs());
    let small_limit = if dc_l == 0 { 0u32 } else { 1u32 << (dc_l - 1) };
    let large_limit = 1u32 << dc_u;

    if abs_diff <= small_limit {
        0
    } else if abs_diff <= large_limit {
        if diff > 0 { 4 } else { 8 }
    } else if diff > 0 {
        12
    } else {
        16
    }
}

/// Encodes a DC differential coefficient per ITU-T T.81 Annex D.2.2 (`S0, SS, SP/SN, X, M`).
pub fn encode_dc_diff(
    enc: &mut QmEncoder<'_>,
    stats: &mut [ProbCtx; DC_STAT_BINS],
    dc_context: &mut usize,
    diff: i16,
    dc_l: u8,
    dc_u: u8,
) {
    let st = *dc_context;
    if diff == 0 {
        enc.encode_bin(&mut stats[st], 0);
        *dc_context = 0;
        return;
    }

    // Non-zero decision (S0 = 1).
    enc.encode_bin(&mut stats[st], 1);

    // Adaptive sign decision (SS: 0 = positive, 1 = negative).
    let (neg, mut v) = if diff > 0 {
        (0u8, u32::from(diff as u16) - 1)
    } else {
        (1u8, u32::from(diff.unsigned_abs()) - 1)
    };
    enc.encode_bin(&mut stats[st + 1], neg);

    // First magnitude decision (SP = st + 2 for positive, SN = st + 3 for negative).
    let mag_bin = st + 2 + usize::from(neg);
    if v == 0 {
        enc.encode_bin(&mut stats[mag_bin], 0);
    } else {
        enc.encode_bin(&mut stats[mag_bin], 1);

        // Exponential-Golomb-like magnitude category (X1..X15 at bins 20..35)
        // followed by refinement bits (M2..M15 at bins 35..50).
        let mut x_idx = 20usize;
        let mut m = 2u32;
        while m <= v {
            enc.encode_bin(&mut stats[x_idx], 1);
            m <<= 1;
            x_idx += 1;
        }
        enc.encode_bin(&mut stats[x_idx], 0);

        let m_idx = x_idx + 14;
        let mut mask = m >> 2;
        v -= m >> 1;
        while mask != 0 {
            enc.encode_bin(&mut stats[m_idx], u8::from((v & mask) != 0));
            mask >>= 1;
        }
    }

    *dc_context = next_dc_context(diff, dc_l, dc_u);
}

/// Encodes AC zigzag coefficients `block[1..=63]` per ITU-T T.81 Annex D.2.3.
pub fn encode_ac_coeffs(
    enc: &mut QmEncoder<'_>,
    stats: &mut [ProbCtx; AC_STAT_BINS],
    block: &[i16; 64],
    ac_kx: u8,
) {
    let last_nz = block[1..64]
        .iter()
        .rposition(|&c| c != 0)
        .map(|i| i + 1)
        .unwrap_or(0);
    let kx = usize::from(ac_kx.clamp(1, 63));

    let mut k = 1usize;
    while k <= last_nz {
        let mut st = 3 * (k - 1);
        // End-of-block decision (SE = 0: at least one nonzero coefficient remains in k..=63).
        // Per ITU-T T.81 Figure F.5, SE is only coded at k=1 or immediately after a nonzero AC.
        enc.encode_bin(&mut stats[st], 0);

        while block[k] == 0 {
            // Zero coefficient (S0 = 0). No SE decision follows because we already
            // committed to at least one nonzero coefficient ahead.
            enc.encode_bin(&mut stats[st + 1], 0);
            st += 3;
            k += 1;
        }
        // Non-zero coefficient (S0 = 1).
        enc.encode_bin(&mut stats[st + 1], 1);

        let coeff = block[k];
        // Sign bit uses fixed probability 0.5 (state 113).
        let neg = u8::from(coeff < 0);
        enc.encode_fixed(neg);

        let v = u32::from(coeff.unsigned_abs()) - 1;
        // First magnitude step (|coeff| == 1 vs >= 2) uses bin `st + 2`.
        if v == 0 {
            enc.encode_bin(&mut stats[st + 2], 0);
            k += 1;
            continue;
        }
        enc.encode_bin(&mut stats[st + 2], 1);

        // Second magnitude step (|coeff| == 2 vs >= 3) also uses bin `st + 2`.
        if v == 1 {
            enc.encode_bin(&mut stats[st + 2], 0);
            k += 1;
            continue;
        }
        enc.encode_bin(&mut stats[st + 2], 1);

        // Higher magnitude category and mantissa bins conditioned on `k <= Kx`.
        let mut x_idx = if k <= kx { 189usize } else { 217usize };
        let mut m = 4u32;
        while m <= v {
            enc.encode_bin(&mut stats[x_idx], 1);
            m <<= 1;
            x_idx += 1;
        }
        enc.encode_bin(&mut stats[x_idx], 0);

        let m_idx = x_idx + 14;
        let rem = v - (m >> 1);
        let mut mask = m >> 2;
        while mask != 0 {
            enc.encode_bin(&mut stats[m_idx], u8::from((rem & mask) != 0));
            mask >>= 1;
        }
        k += 1;
    }

    // Emit final EOB (SE = 1) only if coefficients remain after `last_nz`.
    if k <= 63 {
        enc.encode_bin(&mut stats[3 * (k - 1)], 1);
    }
}

/// Encodes one sequential 8x8 zigzag block (DC diff + AC coeffs) using table slot `tbl`.
pub fn encode_sequential_block(
    enc: &mut QmEncoder<'_>,
    ctxs: &mut ArithContextSet,
    comp: usize,
    tbl: usize,
    cond: ArithConditioning,
    block: &[i16; 64],
) {
    let diff = block[0] - ctxs.prev_dc[comp];
    ctxs.prev_dc[comp] = block[0];
    encode_dc_diff(
        enc,
        &mut ctxs.dc_stats[tbl],
        &mut ctxs.dc_context[comp],
        diff,
        cond.dc_l,
        cond.dc_u,
    );
    encode_ac_coeffs(enc, &mut ctxs.ac_stats[tbl], block, cond.ac_kx);
}

/// Writes a `DAC` (`0xFF 0xCC`) marker segment defining DC/AC conditioning parameters.
pub fn write_dac(out: &mut Vec<u8>, entries: &[(u8, u8, u8)]) {
    if entries.is_empty() {
        return;
    }
    let len = 2u16 + 2 * (entries.len() as u16);
    out.extend_from_slice(&[0xFF, 0xCC]);
    out.extend_from_slice(&len.to_be_bytes());
    for &(table_class, table_id, cs) in entries {
        out.push(((table_class & 0x01) << 4) | (table_id & 0x03));
        out.push(cs);
    }
}

/// Writes an `SOF9` (`0xFF 0xC9`, Extended Sequential DCT, Arithmetic Coding) frame header.
pub fn write_sof9_with_ids(
    out: &mut Vec<u8>,
    width: u16,
    height: u16,
    subsampling: ResolvedSubsampling,
    comp_ids: [u8; 3],
) {
    let num_comp: u8 = if matches!(subsampling, ResolvedSubsampling::Gray) {
        1
    } else {
        3
    };
    let len = 8u16 + 3 * u16::from(num_comp);
    out.extend_from_slice(&[0xFF, 0xC9]);
    out.extend_from_slice(&len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(num_comp);

    let (yh, yv) = subsampling.luma_factors();
    out.extend_from_slice(&[comp_ids[0], (yh << 4) | yv, 0]);
    if num_comp == 3 {
        out.extend_from_slice(&[comp_ids[1], 0x11, 1]);
        out.extend_from_slice(&[comp_ids[2], 0x11, 2]);
    }
}

/// Encodes a sequential arithmetic JPEG scan (`DAC` + `SOS` + entropy data) with explicit IDs.
pub fn encode_sequential_arith_sof9_with_ids(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
    comp_ids: [u8; 3],
    cond: ArithConditioning,
) {
    let is_gray = matches!(planes.subsampling, ResolvedSubsampling::Gray);
    let dc_cs = ((cond.dc_u & 0x0F) << 4) | (cond.dc_l & 0x0F);
    let ac_cs = cond.ac_kx.clamp(1, 63);

    if is_gray {
        write_dac(out, &[(0, 0, dc_cs), (1, 0, ac_cs)]);
        write_sos(out, &[(comp_ids[0], 0, 0)], 0, 63, 0, 0);
    } else {
        write_dac(
            out,
            &[(0, 0, dc_cs), (1, 0, ac_cs), (0, 1, dc_cs), (1, 1, ac_cs)],
        );
        write_sos(
            out,
            &[
                (comp_ids[0], 0, 0),
                (comp_ids[1], 1, 1),
                (comp_ids[2], 1, 1),
            ],
            0,
            63,
            0,
            0,
        );
    }

    let mut ctxs = ArithContextSet::new();
    let mut enc = QmEncoder::new(out);

    let (yh, yv) = planes.subsampling.luma_factors();
    let y_stride = planes.mcu_cols * usize::from(yh);

    for mcu_y in 0..planes.mcu_rows {
        for mcu_x in 0..planes.mcu_cols {
            for dy in 0..usize::from(yv) {
                for dx in 0..usize::from(yh) {
                    let by = mcu_y * usize::from(yv) + dy;
                    let bx = mcu_x * usize::from(yh) + dx;
                    let block = &comp_blocks[0][by * y_stride + bx];
                    encode_sequential_block(&mut enc, &mut ctxs, 0, 0, cond, block);
                }
            }
            if !is_gray {
                let c_idx = mcu_y * planes.mcu_cols + mcu_x;
                for (comp, blocks) in comp_blocks.iter().enumerate().skip(1).take(2) {
                    let block = &blocks[c_idx];
                    encode_sequential_block(&mut enc, &mut ctxs, comp, 1, cond, block);
                }
            }
        }
    }

    enc.flush();
}

/// Encodes a sequential arithmetic JPEG scan using standard component IDs `[1, 2, 3]`
/// and default ITU-T T.81 Table B.5 conditioning (`L=0, U=1, Kx=5`).
pub fn encode_sequential_arith_sof9(
    out: &mut Vec<u8>,
    planes: &ImagePlanesF32,
    comp_blocks: &[Vec<[i16; 64]>],
) {
    encode_sequential_arith_sof9_with_ids(
        out,
        planes,
        comp_blocks,
        [1, 2, 3],
        ArithConditioning::default(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::PlaneF32;
    use crate::container::{write_dqt, write_eoi, write_soi_and_jfif};

    /// Reference ITU-T T.81 Annex D.1 QM-coder decoder for round-trip verification.
    struct QmDecoder<'a> {
        data: &'a [u8],
        pos: usize,
        a: u32,
        c: u32,
        ct: i32,
        hit_marker: bool,
    }

    impl<'a> QmDecoder<'a> {
        fn new(data: &'a [u8]) -> Self {
            let mut dec = Self {
                data,
                pos: 0,
                a: 0x1_0000,
                c: 0,
                ct: 0,
                hit_marker: false,
            };
            dec.byte_in();
            dec.c <<= 8;
            dec.byte_in();
            dec.c <<= 8;
            dec.ct = 0;
            dec
        }

        /// Reads one unstuffed byte into bits `8..=15` of `c` (virtual `0x00` past end/marker).
        fn byte_in(&mut self) {
            if self.hit_marker || self.pos >= self.data.len() {
                self.ct = 8;
                return;
            }
            let b = self.data[self.pos];
            if b == 0xFF {
                if self.pos + 1 < self.data.len() && self.data[self.pos + 1] == 0x00 {
                    // Stuffed 0xFF byte.
                    self.pos += 2;
                    self.c |= 0xFF00;
                } else {
                    // Marker encountered (or trailing 0xFF): feed virtual 0x00 bytes.
                    self.hit_marker = true;
                }
            } else {
                self.pos += 1;
                self.c |= u32::from(b) << 8;
            }
            self.ct = 8;
        }

        #[inline]
        fn renorm_d(&mut self) {
            while self.a < 0x8000 {
                if self.ct == 0 {
                    self.byte_in();
                }
                self.a <<= 1;
                self.c <<= 1;
                self.ct -= 1;
            }
        }

        #[inline]
        fn decode_bin(&mut self, ctx: &mut ProbCtx) -> u8 {
            let entry = PROB_STATES[usize::from(ctx.index)];
            let qe = u32::from(entry.qe);
            self.a -= qe;

            if (self.c >> 16) < self.a {
                if self.a < 0x8000 {
                    let bit = if self.a < qe {
                        let d = ctx.mps ^ 1;
                        if entry.switch_mps {
                            ctx.mps ^= 1;
                        }
                        ctx.index = entry.next_lps;
                        d
                    } else {
                        let d = ctx.mps;
                        ctx.index = entry.next_mps;
                        d
                    };
                    self.renorm_d();
                    bit
                } else {
                    ctx.mps
                }
            } else {
                self.c -= self.a << 16;
                let bit = if self.a < qe {
                    let d = ctx.mps;
                    ctx.index = entry.next_mps;
                    d
                } else {
                    let d = ctx.mps ^ 1;
                    if entry.switch_mps {
                        ctx.mps ^= 1;
                    }
                    ctx.index = entry.next_lps;
                    d
                };
                self.a = qe;
                self.renorm_d();
                bit
            }
        }

        #[inline]
        fn decode_fixed(&mut self) -> u8 {
            let mut fixed = ProbCtx::fixed_half();
            self.decode_bin(&mut fixed)
        }
    }

    fn decode_dc_diff(
        dec: &mut QmDecoder<'_>,
        stats: &mut [ProbCtx; DC_STAT_BINS],
        dc_context: &mut usize,
        dc_l: u8,
        dc_u: u8,
    ) -> i16 {
        let st = *dc_context;
        if dec.decode_bin(&mut stats[st]) == 0 {
            *dc_context = 0;
            return 0;
        }

        let neg = dec.decode_bin(&mut stats[st + 1]);
        let mag_bin = st + 2 + usize::from(neg);
        let mag: i32 = if dec.decode_bin(&mut stats[mag_bin]) == 0 {
            1
        } else {
            let mut x_idx = 20usize;
            let mut m = 2u32;
            while dec.decode_bin(&mut stats[x_idx]) != 0 {
                m <<= 1;
                x_idx += 1;
            }
            let m_idx = x_idx + 14;
            let mut v = m >> 1;
            let mut mask = m >> 2;
            while mask != 0 {
                if dec.decode_bin(&mut stats[m_idx]) != 0 {
                    v |= mask;
                }
                mask >>= 1;
            }
            (v + 1) as i32
        };

        let diff = if neg != 0 { -mag } else { mag } as i16;
        *dc_context = next_dc_context(diff, dc_l, dc_u);
        diff
    }

    fn decode_ac_coeffs(
        dec: &mut QmDecoder<'_>,
        stats: &mut [ProbCtx; AC_STAT_BINS],
        ac_kx: u8,
    ) -> [i16; 64] {
        let mut block = [0i16; 64];
        let kx = usize::from(ac_kx.clamp(1, 63));

        let mut k = 1usize;
        while k <= 63 {
            let mut st = 3 * (k - 1);
            if dec.decode_bin(&mut stats[st]) != 0 {
                break;
            }
            while dec.decode_bin(&mut stats[st + 1]) == 0 {
                if k >= 63 {
                    return block;
                }
                st += 3;
                k += 1;
            }
            let neg = dec.decode_fixed();
            let v: i32 = if dec.decode_bin(&mut stats[st + 2]) == 0 {
                1
            } else if dec.decode_bin(&mut stats[st + 2]) == 0 {
                2
            } else {
                let mut x_idx = if k <= kx { 189usize } else { 217usize };
                let mut m = 4u32;
                while dec.decode_bin(&mut stats[x_idx]) != 0 {
                    m <<= 1;
                    x_idx += 1;
                }
                let m_idx = x_idx + 14;
                let mut val = m >> 1;
                let mut mask = m >> 2;
                while mask != 0 {
                    if dec.decode_bin(&mut stats[m_idx]) != 0 {
                        val |= mask;
                    }
                    mask >>= 1;
                }
                (val + 1) as i32
            };
            block[k] = if neg != 0 { -v } else { v } as i16;
            k += 1;
        }

        block
    }

    fn decode_sequential_block(
        dec: &mut QmDecoder<'_>,
        ctxs: &mut ArithContextSet,
        comp: usize,
        tbl: usize,
        cond: ArithConditioning,
    ) -> [i16; 64] {
        let diff = decode_dc_diff(
            dec,
            &mut ctxs.dc_stats[tbl],
            &mut ctxs.dc_context[comp],
            cond.dc_l,
            cond.dc_u,
        );
        let dc = ctxs.prev_dc[comp] + diff;
        ctxs.prev_dc[comp] = dc;
        let mut block = decode_ac_coeffs(dec, &mut ctxs.ac_stats[tbl], cond.ac_kx);
        block[0] = dc;
        block
    }

    fn assert_valid_byte_stuffing(entropy: &[u8]) {
        let mut i = 0;
        while i < entropy.len() {
            if entropy[i] == 0xFF {
                assert!(
                    i + 1 < entropy.len() && entropy[i + 1] == 0x00,
                    "un-stuffed 0xFF byte at offset {i} in entropy segment of len {}",
                    entropy.len()
                );
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    /// Deterministic xorshift64 PRNG for reproducible tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn table_d2_invariants_and_bounds() {
        assert_eq!(PROB_STATES.len(), 114);
        assert_eq!(PROB_STATES[0].qe, 0x5A1D);
        assert_eq!(PROB_STATES[13].qe, 0x0001);
        assert_eq!(PROB_STATES[112].qe, 0x59EB);
        assert_eq!(PROB_STATES[113].qe, 0x5A1D);
        assert_eq!(PROB_STATES[113].next_lps, 113);
        assert_eq!(PROB_STATES[113].next_mps, 113);
        assert!(!PROB_STATES[113].switch_mps);

        for (i, st) in PROB_STATES.iter().enumerate() {
            assert!(st.qe > 0 && st.qe <= 0x5B12, "invalid Qe at state {i}");
            assert!(
                usize::from(st.next_lps) < NUM_PROB_STATES,
                "next_lps OOB at state {i}"
            );
            assert!(
                usize::from(st.next_mps) < NUM_PROB_STATES,
                "next_mps OOB at state {i}"
            );
            if st.switch_mps {
                assert!(
                    st.qe >= 0x5500,
                    "unexpected switch_mps at state {i} (qe={:#x})",
                    st.qe
                );
            }
        }
    }

    #[test]
    fn qm_roundtrip_skewed_and_alternating() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
        let patterns: Vec<Vec<(usize, u8)>> = vec![
            // All zeros (extreme MPS skew)
            (0..500).map(|_| (0, 0)).collect(),
            // All ones (forces MPS switch from initial mps=0)
            (0..500).map(|_| (0, 1)).collect(),
            // Strict alternating (forces repeated conditional exchange checks)
            (0..600).map(|i| (i % 3, (i & 1) as u8)).collect(),
            // Multi-context mixed adaptive + fixed bypass bins
            (0..4000)
                .map(|_| {
                    let r = rng.next_u64();
                    let ctx = (r as usize) % 5;
                    let bias = match ctx {
                        0 => (r >> 8).is_multiple_of(16),
                        1 => !(r >> 8).is_multiple_of(8),
                        2 => (r >> 8).is_multiple_of(2),
                        3 => (r >> 8).is_multiple_of(32),
                        _ => (r >> 8) & 1 == 0,
                    };
                    (ctx, u8::from(bias))
                })
                .collect(),
        ];

        for (case_idx, seq) in patterns.iter().enumerate() {
            let mut buf = Vec::new();
            let mut enc_ctxs = [ProbCtx::new(); 4];
            {
                let mut enc = QmEncoder::new(&mut buf);
                for &(ctx_id, bit) in seq {
                    if ctx_id < 4 {
                        enc.encode_bin(&mut enc_ctxs[ctx_id], bit);
                    } else {
                        enc.encode_fixed(bit);
                    }
                }
                enc.flush();
            }
            assert_valid_byte_stuffing(&buf);

            let mut dec = QmDecoder::new(&buf);
            let mut dec_ctxs = [ProbCtx::new(); 4];
            for (pos, &(ctx_id, expected)) in seq.iter().enumerate() {
                let got = if ctx_id < 4 {
                    dec.decode_bin(&mut dec_ctxs[ctx_id])
                } else {
                    dec.decode_fixed()
                };
                assert_eq!(got, expected, "mismatch in case {case_idx} at symbol {pos}");
            }
        }
    }

    #[test]
    fn qm_roundtrip_heavy_ff_stuffing_and_carry() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut total_stuffed_ff = 0usize;

        for trial in 0..64u64 {
            let n = 2000;
            let mut bits = Vec::with_capacity(n);
            for i in 0..n {
                // Alternate high-probability 1s (pushes C toward 0xFF runs) with sporadic 0s
                // that trigger carry propagation over stacked 0xFF bytes.
                let b = if (i / 17 + trial as usize).is_multiple_of(5) {
                    u8::from(!rng.next_u64().is_multiple_of(10))
                } else {
                    u8::from(rng.next_u64() & 1 == 0)
                };
                bits.push(b);
            }

            let mut buf = Vec::new();
            let mut enc_ctx = ProbCtx::new();
            {
                let mut enc = QmEncoder::new(&mut buf);
                for &b in &bits {
                    enc.encode_bin(&mut enc_ctx, b);
                }
                enc.flush();
            }
            assert_valid_byte_stuffing(&buf);

            let ff_count = buf.windows(2).filter(|w| *w == [0xFF, 0x00]).count();
            total_stuffed_ff += ff_count;

            let mut dec = QmDecoder::new(&buf);
            let mut dec_ctx = ProbCtx::new();
            for (i, &expected) in bits.iter().enumerate() {
                assert_eq!(
                    dec.decode_bin(&mut dec_ctx),
                    expected,
                    "carry/stuffing mismatch trial={trial} bit={i} (ff_count={ff_count})"
                );
            }
        }

        assert!(
            total_stuffed_ff > 0,
            "test must exercise at least one stuffed 0xFF 0x00 sequence"
        );
    }

    #[test]
    fn dc_ac_context_block_roundtrip() {
        let mut blocks = Vec::new();
        // All-zero block
        blocks.push([0i16; 64]);

        // Extreme DC differentials spanning all 5 context groups and large magnitudes
        let dc_vals = [
            0i16, 1, 1, 2, 4, 1, 0, -1, -3, -2, 127, -128, 1024, -1023, 2000, -1999,
        ];
        for (i, &dc) in dc_vals.iter().enumerate() {
            let mut b = [0i16; 64];
            b[0] = dc;
            if i.is_multiple_of(2) {
                b[1] = (i as i16) - 5;
                b[2] = 1;
                b[3] = -2;
                b[4] = 3;
                b[5] = -4;
                b[6] = 15;
                b[7] = -31;
                b[62] = 1;
                b[63] = -129; // k == 63 non-zero (no trailing EOB)
            } else {
                b[10] = 255;
                b[30] = -256;
                b[63] = 1;
            }
            blocks.push(b);
        }

        // Dense random block across full range
        let mut rng = Rng(0xCAFE_F00D_0123_4567);
        for _ in 0..32 {
            let mut b = [0i16; 64];
            b[0] = ((rng.next_u64() % 2001) as i16) - 1000;
            for coeff in &mut b[1..64] {
                let r = rng.next_u64();
                if r.is_multiple_of(3) {
                    *coeff = ((r >> 16) % 601) as i16 - 300;
                }
            }
            blocks.push(b);
        }

        for cond in [
            ArithConditioning::default(),
            ArithConditioning {
                dc_l: 1,
                dc_u: 3,
                ac_kx: 10,
            },
            ArithConditioning {
                dc_l: 0,
                dc_u: 2,
                ac_kx: 1,
            },
        ] {
            let mut buf = Vec::new();
            let mut enc_ctxs = ArithContextSet::new();
            {
                let mut enc = QmEncoder::new(&mut buf);
                for b in &blocks {
                    encode_sequential_block(&mut enc, &mut enc_ctxs, 0, 0, cond, b);
                }
                enc.flush();
            }
            assert_valid_byte_stuffing(&buf);

            let mut dec = QmDecoder::new(&buf);
            let mut dec_ctxs = ArithContextSet::new();
            for (i, expected) in blocks.iter().enumerate() {
                let got = decode_sequential_block(&mut dec, &mut dec_ctxs, 0, 0, cond);
                assert_eq!(got, *expected, "block mismatch at {i} for cond={cond:?}");
            }
        }
    }

    fn make_dummy_plane(w: usize, h: usize, pw: usize, ph: usize) -> PlaneF32 {
        PlaneF32 {
            data: Vec::new(),
            width: w,
            height: h,
            padded_width: pw,
            padded_height: ph,
        }
    }

    fn make_dummy_planes(w: usize, h: usize, sub: ResolvedSubsampling) -> ImagePlanesF32 {
        let (yh, yv) = sub.luma_factors();
        let mcu_cols = w.div_ceil(8 * usize::from(yh));
        let mcu_rows = h.div_ceil(8 * usize::from(yv));
        let y_pw = mcu_cols * 8 * usize::from(yh);
        let y_ph = mcu_rows * 8 * usize::from(yv);
        let c_pw = mcu_cols * 8;
        let c_ph = mcu_rows * 8;
        let cw = w.div_ceil(usize::from(yh));
        let ch = h.div_ceil(usize::from(yv));
        ImagePlanesF32 {
            width: w as u32,
            height: h as u32,
            subsampling: sub,
            mcu_cols,
            mcu_rows,
            planes: vec![
                make_dummy_plane(w, h, y_pw, y_ph),
                make_dummy_plane(cw, ch, c_pw, c_ph),
                make_dummy_plane(cw, ch, c_pw, c_ph),
            ],
        }
    }

    fn random_blocks(count: usize, seed: u64) -> Vec<[i16; 64]> {
        let mut rng = Rng(seed);
        (0..count)
            .map(|i| {
                let mut b = [0i16; 64];
                b[0] = ((rng.next_u64() % 121) as i16) - 60;
                for (k, slot) in b[1..64].iter_mut().enumerate() {
                    let r = rng.next_u64();
                    if r.is_multiple_of(k as u64 / 6 + 2) {
                        let scale = if k < 8 { 40 } else { 8 };
                        *slot = ((r >> 12) % (2 * scale + 1)) as i16 - scale as i16;
                    }
                }
                if i.is_multiple_of(7) {
                    b = [0i16; 64];
                }
                b
            })
            .collect()
    }

    #[test]
    fn sequential_sof9_roundtrip_and_determinism() {
        for sub in [
            ResolvedSubsampling::Gray,
            ResolvedSubsampling::Yuv444,
            ResolvedSubsampling::Yuv420,
        ] {
            let planes = make_dummy_planes(32, 24, sub);
            let (yh, yv) = sub.luma_factors();
            let y_count = planes.mcu_cols * planes.mcu_rows * usize::from(yh) * usize::from(yv);
            let c_count = planes.mcu_cols * planes.mcu_rows;

            let comp_blocks = if matches!(sub, ResolvedSubsampling::Gray) {
                vec![random_blocks(y_count, 0xA11CE)]
            } else {
                vec![
                    random_blocks(y_count, 0xA11CE),
                    random_blocks(c_count, 0xB0B00),
                    random_blocks(c_count, 0xCA700),
                ]
            };

            let mut out1 = Vec::new();
            encode_sequential_arith_sof9(&mut out1, &planes, &comp_blocks);
            let mut out2 = Vec::new();
            encode_sequential_arith_sof9(&mut out2, &planes, &comp_blocks);
            assert_eq!(out1, out2, "arithmetic scan encoding must be deterministic");

            // Find end of SOS header to locate the entropy-coded segment.
            let sos_pos = out1.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
            let sos_len = u16::from_be_bytes([out1[sos_pos + 2], out1[sos_pos + 3]]) as usize;
            let entropy = &out1[sos_pos + 2 + sos_len..];
            assert_valid_byte_stuffing(entropy);

            // Decode all MCUs back and verify exact coefficient match.
            let mut dec = QmDecoder::new(entropy);
            let mut ctxs = ArithContextSet::new();
            let cond = ArithConditioning::default();
            let y_stride = planes.mcu_cols * usize::from(yh);
            let is_gray = matches!(sub, ResolvedSubsampling::Gray);

            for mcu_y in 0..planes.mcu_rows {
                for mcu_x in 0..planes.mcu_cols {
                    for dy in 0..usize::from(yv) {
                        for dx in 0..usize::from(yh) {
                            let by = mcu_y * usize::from(yv) + dy;
                            let bx = mcu_x * usize::from(yh) + dx;
                            let idx = by * y_stride + bx;
                            let got = decode_sequential_block(&mut dec, &mut ctxs, 0, 0, cond);
                            assert_eq!(
                                got, comp_blocks[0][idx],
                                "luma mismatch at {idx} ({sub:?})"
                            );
                        }
                    }
                    if !is_gray {
                        let c_idx = mcu_y * planes.mcu_cols + mcu_x;
                        for (comp, blocks) in comp_blocks.iter().enumerate().skip(1).take(2) {
                            let got = decode_sequential_block(&mut dec, &mut ctxs, comp, 1, cond);
                            assert_eq!(
                                got, blocks[c_idx],
                                "chroma comp={comp} mismatch at {c_idx} ({sub:?})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sof9_header_and_djpeg_interop() {
        let configs = [
            (ResolvedSubsampling::Gray, ArithConditioning::default()),
            (ResolvedSubsampling::Yuv444, ArithConditioning::default()),
            (ResolvedSubsampling::Yuv420, ArithConditioning::default()),
            (
                ResolvedSubsampling::Yuv420,
                ArithConditioning {
                    dc_l: 1,
                    dc_u: 3,
                    ac_kx: 12,
                },
            ),
        ];

        for (sub, cond) in configs {
            let planes = make_dummy_planes(32, 24, sub);
            let (yh, yv) = sub.luma_factors();
            let y_count = planes.mcu_cols * planes.mcu_rows * usize::from(yh) * usize::from(yv);
            let c_count = planes.mcu_cols * planes.mcu_rows;
            let comp_blocks = if matches!(sub, ResolvedSubsampling::Gray) {
                vec![random_blocks(y_count, 0x1111_2222)]
            } else {
                vec![
                    random_blocks(y_count, 0x1111_2222),
                    random_blocks(c_count, 0x3333_4444),
                    random_blocks(c_count, 0x5555_6666),
                ]
            };

            let mut jpeg = Vec::new();
            write_soi_and_jfif(&mut jpeg);
            let qtbl = [16u16; 64];
            write_dqt(&mut jpeg, 0, &qtbl);
            if !matches!(sub, ResolvedSubsampling::Gray) {
                write_dqt(&mut jpeg, 1, &qtbl);
                write_dqt(&mut jpeg, 2, &qtbl);
            }
            write_sof9_with_ids(
                &mut jpeg,
                planes.width as u16,
                planes.height as u16,
                planes.subsampling,
                [1, 2, 3],
            );
            encode_sequential_arith_sof9_with_ids(
                &mut jpeg,
                &planes,
                &comp_blocks,
                [1, 2, 3],
                cond,
            );
            write_eoi(&mut jpeg);

            assert!(jpeg.windows(2).any(|w| w == [0xFF, 0xC9]), "missing SOF9");
            assert!(jpeg.windows(2).any(|w| w == [0xFF, 0xCC]), "missing DAC");

            // Optional external conformance verification via libjpeg-turbo's `djpeg`.
            if let Ok(output) = std::process::Command::new("djpeg")
                .arg("-outfile")
                .arg("/dev/null")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .and_then(|mut child| {
                    use std::io::Write;
                    if let Some(mut stdin) = child.stdin.take() {
                        stdin.write_all(&jpeg)?;
                    }
                    child.wait_with_output()
                })
            {
                assert!(
                    output.status.success(),
                    "djpeg failed on SOF9 output ({sub:?}, {cond:?}): {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
    }
}
