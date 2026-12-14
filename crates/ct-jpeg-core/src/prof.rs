//! Cycle/nanosecond stage-median profiler for CT-JPEG pipeline stages.
//!
//! By default uses monotonic `std::time::Instant` (safe on all platforms including
//! Android/Termux vDSO without `unsafe`). Enabling the `hw-cycles` feature uses
//! `_rdtsc` on `x86_64` or `cntvct_el0` on `aarch64` where permitted by the kernel.

use std::time::Instant;

/// Canonical pipeline stages required by CT-JPEG Phase 0 metrology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Stage {
    Color = 0,
    SharpYuv = 1,
    Fdct = 2,
    Analyze = 3,
    Deringing = 4,
    Trellis = 5,
    ScanOpt = 6,
    Bitpack = 7,
}

impl Stage {
    /// Ordered list of all instrumented stages.
    pub const ALL: [Stage; 8] = [
        Stage::Color,
        Stage::SharpYuv,
        Stage::Fdct,
        Stage::Analyze,
        Stage::Deringing,
        Stage::Trellis,
        Stage::ScanOpt,
        Stage::Bitpack,
    ];

    /// Stable machine-readable stage identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Stage::Color => "color",
            Stage::SharpYuv => "sharpyuv",
            Stage::Fdct => "fdct",
            Stage::Analyze => "analyze",
            Stage::Deringing => "deringing",
            Stage::Trellis => "trellis",
            Stage::ScanOpt => "scan_opt",
            Stage::Bitpack => "bitpack",
        }
    }
}

/// Summary statistics for a single stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageSummary {
    pub stage: Stage,
    pub samples: usize,
    pub min_ticks: u64,
    pub median_ticks: u64,
    pub max_ticks: u64,
    pub total_ticks: u64,
    pub share_pct: f64,
}

/// Complete profiling report across all stages.
#[derive(Debug, Clone, PartialEq)]
pub struct StageReport {
    pub unit_label: &'static str,
    pub total_ticks: u64,
    pub stages: Vec<StageSummary>,
}

impl StageReport {
    /// Formats a compact human-readable table for CLI/benchmark diagnostics.
    #[must_use]
    pub fn format_table(&self) -> String {
        let mut out = format!(
            "CT-JPEG Stage Profile ({}, total={}):\n",
            self.unit_label, self.total_ticks
        );
        for s in &self.stages {
            if s.samples == 0 {
                continue;
            }
            out.push_str(&format!(
                "  {:<10} samples={:<4} min={:<10} median={:<10} max={:<10} share={:>5.1}%\n",
                s.stage.name(),
                s.samples,
                s.min_ticks,
                s.median_ticks,
                s.max_ticks,
                s.share_pct
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
enum ClockReading {
    Nanos(Instant),
    #[cfg(feature = "hw-cycles")]
    Cycles(u64),
}

impl ClockReading {
    #[inline]
    fn now() -> Self {
        #[cfg(all(feature = "hw-cycles", target_arch = "x86_64"))]
        {
            // SAFETY: `_rdtsc` reads the x86_64 timestamp counter without memory side effects.
            let val = unsafe { core::arch::x86_64::_rdtsc() };
            return Self::Cycles(val);
        }
        #[cfg(all(feature = "hw-cycles", target_arch = "aarch64"))]
        {
            let cnt: u64;
            // SAFETY: Reads virtual counter register when EL0 access is enabled by kernel.
            unsafe {
                core::arch::asm!(
                    "mrs {}, cntvct_el0",
                    out(reg) cnt,
                    options(nomem, nostack, preserves_flags)
                );
            }
            return Self::Cycles(cnt);
        }
        #[allow(unreachable_code)]
        Self::Nanos(Instant::now())
    }

    #[inline]
    fn unit_label() -> &'static str {
        #[cfg(all(
            feature = "hw-cycles",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            return "hw_ticks";
        }
        #[allow(unreachable_code)]
        "ns"
    }

    #[inline]
    fn elapsed_since(self, earlier: Self) -> u64 {
        match (self, earlier) {
            (Self::Nanos(end), Self::Nanos(start)) => {
                let nanos = end.saturating_duration_since(start).as_nanos();
                u64::try_from(nanos).unwrap_or(u64::MAX)
            }
            #[cfg(feature = "hw-cycles")]
            (Self::Cycles(end), Self::Cycles(start)) => end.saturating_sub(start),
            #[cfg(feature = "hw-cycles")]
            _ => 0,
        }
    }
}

/// Deterministic per-invocation stage profiler.
#[derive(Debug, Clone)]
pub struct Profiler {
    enabled: bool,
    samples: [Vec<u64>; 8],
}

impl Default for Profiler {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Profiler {
    /// Creates a new profiler instance. When disabled, timing calls are zero-cost no-ops.
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            samples: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Returns whether profiling is active.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Executes `f` while recording its duration under `stage`.
    #[inline]
    pub fn measure<R>(&mut self, stage: Stage, f: impl FnOnce() -> R) -> R {
        if !self.enabled {
            return f();
        }
        let start = ClockReading::now();
        let out = f();
        let end = ClockReading::now();
        self.record_ticks(stage, end.elapsed_since(start));
        out
    }

    /// Records a pre-measured sample (useful for deterministic aggregation of parallel worker batches).
    #[inline]
    pub fn record_ticks(&mut self, stage: Stage, ticks: u64) {
        if self.enabled {
            self.samples[stage as usize].push(ticks);
        }
    }

    /// Produces a stage-median summary report.
    #[must_use]
    pub fn report(&self) -> StageReport {
        let mut totals = [0u64; 8];
        let mut grand_total = 0u64;

        for stage in Stage::ALL {
            let sum = self.samples[stage as usize]
                .iter()
                .copied()
                .fold(0u64, u64::saturating_add);
            totals[stage as usize] = sum;
            grand_total = grand_total.saturating_add(sum);
        }

        let stages = Stage::ALL
            .into_iter()
            .map(|stage| {
                let raw = &self.samples[stage as usize];
                if raw.is_empty() {
                    return StageSummary {
                        stage,
                        samples: 0,
                        min_ticks: 0,
                        median_ticks: 0,
                        max_ticks: 0,
                        total_ticks: 0,
                        share_pct: 0.0,
                    };
                }
                let mut sorted = raw.clone();
                sorted.sort_unstable();
                let min_ticks = sorted[0];
                let max_ticks = sorted[sorted.len() - 1];
                let median_ticks = compute_median(&sorted);
                let total_ticks = totals[stage as usize];
                let share_pct = if grand_total == 0 {
                    0.0
                } else {
                    (total_ticks as f64 / grand_total as f64) * 100.0
                };
                StageSummary {
                    stage,
                    samples: sorted.len(),
                    min_ticks,
                    median_ticks,
                    max_ticks,
                    total_ticks,
                    share_pct,
                }
            })
            .collect();

        StageReport {
            unit_label: ClockReading::unit_label(),
            total_ticks: grand_total,
            stages,
        }
    }
}

#[inline]
fn compute_median(sorted: &[u64]) -> u64 {
    let n = sorted.len();
    if n == 0 {
        return 0;
    }
    if (n & 1) == 1 {
        sorted[n / 2]
    } else {
        let a = sorted[(n / 2) - 1];
        let b = sorted[n / 2];
        a / 2 + b / 2 + (((a & 1) + (b & 1)) / 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_calculation_handles_odd_and_even_counts() {
        let mut prof = Profiler::new(true);
        for v in [50, 10, 30, 90, 20] {
            prof.record_ticks(Stage::Fdct, v);
        }
        for v in [10, 20, 40, 100] {
            prof.record_ticks(Stage::Trellis, v);
        }

        let report = prof.report();
        let fdct = report
            .stages
            .iter()
            .find(|s| s.stage == Stage::Fdct)
            .expect("fdct stage present");
        let trellis = report
            .stages
            .iter()
            .find(|s| s.stage == Stage::Trellis)
            .expect("trellis stage present");

        assert_eq!(fdct.min_ticks, 10);
        assert_eq!(fdct.median_ticks, 30);
        assert_eq!(fdct.max_ticks, 90);
        assert_eq!(trellis.median_ticks, 30);
        assert_eq!(report.total_ticks, 200 + 170);
    }

    #[test]
    fn disabled_profiler_records_nothing() {
        let mut prof = Profiler::new(false);
        let out = prof.measure(Stage::Color, || 42);
        assert_eq!(out, 42);
        let report = prof.report();
        assert_eq!(report.total_ticks, 0);
        assert!(report.stages.iter().all(|s| s.samples == 0));
    }
}
