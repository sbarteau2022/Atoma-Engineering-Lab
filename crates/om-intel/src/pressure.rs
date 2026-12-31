//! Advisory decode routing. All thresholds are trial settings, never a
//! serving policy or a claim about device utilization.
//! Provenance: written here for HyperCore, 2026-12-31.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub width: u32,
    pub ns_per_token: u64,
    pub p99_gap_ns: u64,
}

/// Compare only recent, measured widths of this attachment and context
/// octave. A throughput win cannot buy an increase in tail latency.
pub fn alternative(current: Cost, others: impl Iterator<Item = Cost>) -> Option<u32> {
    others
        .filter(|other| {
            other.width != current.width
                && other.width != 0
                && other.ns_per_token > 0
                && other.p99_gap_ns > 0
                && other.p99_gap_ns <= current.p99_gap_ns
                && u128::from(other.ns_per_token) * 100 <= u128::from(current.ns_per_token) * 95
        })
        .min_by_key(|s| (s.ns_per_token, s.p99_gap_ns, s.width))
        .map(|s| s.width)
}

/// An increase of 25% over the preceding window in two successive,
/// disjoint blocks. Use medians so a single long pause cannot trip it.
/// Freeze the reference during a slowdown, release below 10% excess.
#[derive(Default)]
pub struct Slowdown {
    baseline: Option<u64>,
    confirmed: bool,
}
impl Slowdown {
    pub fn update(&mut self, baseline: u64, recent: u64) -> bool {
        let reference = self.baseline.unwrap_or(baseline);
        let threshold = if self.confirmed { 110 } else { 125 };
        if reference > 0 && u128::from(recent) * 100 >= u128::from(reference) * threshold {
            self.confirmed = self.baseline.is_some();
            self.baseline = Some(reference);
        } else {
            *self = Self::default();
        }
        self.confirmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn persistent_pressure_requires_two_blocks_and_recovers() {
        let mut state = Slowdown::default();
        assert!(!state.update(100, 130));
        assert!(!state.update(100, 100));
        assert!(!state.update(100, 125));
        assert!(state.update(150, 125));
        assert!(state.update(150, 110));
        assert!(!state.update(150, 109));
        assert!(!state.update(u64::MAX, u64::MAX));
    }
    #[test]
    fn tail_regression_vetoes_throughput_gain() {
        let now = Cost {
            width: 4,
            ns_per_token: 100,
            p99_gap_ns: 800,
        };
        let fast = Cost {
            width: 8,
            ns_per_token: 50,
            p99_gap_ns: 801,
        };
        let near = Cost {
            width: 3,
            ns_per_token: 96,
            ..now
        };
        assert_eq!(alternative(now, [fast, near].into_iter()), None);
        assert_eq!(
            alternative(
                now,
                [Cost {
                    ns_per_token: 95,
                    ..near
                }]
                .into_iter()
            ),
            Some(3)
        );
    }
}
