//! Seeded generator and the G-STAT statistic (bootstrap intervals in `f64`).
//!
//! Provenance: written in this repository; SplitMix64 as published.
//!
//! SplitMix64 (Steele, Lea, Flood 2014), written here as in om-bench's
//! PR-MEM-3 tool. The bootstrap resamples the paired values (per seed or per
//! session) with replacement, takes the median ([`boot_median`]) or the mean
//! ([`boot_mean`]) of each resample, and reports the 2.5 and 97.5 percentiles
//! of those. The caller gives the number of resamples and the seed.

pub struct Mix(pub u64);

impl Mix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` (n > 0), by rejection so no value is favoured.
    pub fn below(&mut self, n: u64) -> u64 {
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let v = self.next();
            if v < zone {
                return v % n;
            }
        }
    }
}

/// Median of a non-empty list (mean of the two middle values when even).
pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// `stat` of the values and its bootstrap 95% interval.
fn boot(v: &[f64], resamples: usize, seed: u64, stat: fn(&[f64]) -> f64) -> (f64, f64, f64) {
    let mut g = Mix(seed);
    let n = v.len();
    let mut of: Vec<f64> = (0..resamples)
        .map(|_| {
            let s: Vec<f64> = (0..n).map(|_| v[g.below(n as u64) as usize]).collect();
            stat(&s)
        })
        .collect();
    of.sort_by(f64::total_cmp);
    let lo = of[resamples * 25 / 1000];
    let hi = of[(resamples * 975 / 1000).min(resamples - 1)];
    (stat(v), lo, hi)
}

/// Median and bootstrap 95% interval of the median.
pub fn boot_median(v: &[f64], resamples: usize, seed: u64) -> (f64, f64, f64) {
    boot(v, resamples, seed, median)
}

/// Mean and bootstrap 95% interval of the mean (PR-MEM-2C: a median of
/// mostly tied sessions is 0 whatever the untied ones say).
pub fn boot_mean(v: &[f64], resamples: usize, seed: u64) -> (f64, f64, f64) {
    boot(v, resamples, seed, |s| {
        s.iter().sum::<f64>() / s.len() as f64
    })
}

/// G-STAT's reading of a bootstrap interval (PR-MEM-2 stage A and PR-MEM-2B,
/// frozen text): the claim needs the interval to lie *above* 0 (`lo > 0`);
/// the falsifier is an interval at or below 0 (`hi <= 0`); anything else
/// contains 0.
pub fn gap_verdict(lo: f64, hi: f64) -> &'static str {
    if lo > 0.0 {
        "ABOVE_0"
    } else if hi <= 0.0 {
        "AT_OR_BELOW_0"
    } else {
        "CONTAINS_0"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn median_and_interval() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        let (m, lo, hi) = boot_median(&[1.0, 1.0, 1.0, 1.0, 1.0], 1000, 7);
        assert_eq!((m, lo, hi), (1.0, 1.0, 1.0));
        let (_, lo, hi) = boot_median(&[0.9, 0.8, 0.85, 0.95, 0.7], 1000, 7);
        assert!(lo >= 0.7 && hi <= 0.95 && lo <= hi);
    }

    /// At and either side of both thresholds (night review 2026-12-21):
    /// an interval touching 0 from above is not above 0, and [0, 0] is the
    /// falsifier, as R-044 recorded.
    #[test]
    fn the_gap_verdict_is_read_at_each_threshold() {
        assert_eq!(gap_verdict(0.1, 5.0), "ABOVE_0");
        assert_eq!(gap_verdict(0.0, 5.0), "CONTAINS_0");
        assert_eq!(gap_verdict(-0.1, 5.0), "CONTAINS_0");
        assert_eq!(gap_verdict(0.0, 0.0), "AT_OR_BELOW_0");
        assert_eq!(gap_verdict(-5.0, 0.0), "AT_OR_BELOW_0");
        assert_eq!(gap_verdict(-5.0, 0.1), "CONTAINS_0");
    }

    #[test]
    fn the_mean_interval_brackets_the_mean_and_replays() {
        let v = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 800.0];
        let (m, lo, hi) = boot_mean(&v, 2_000, 7);
        assert_eq!(m, 150.0);
        assert!(lo <= m && m <= hi && lo >= 0.0 && hi <= 800.0);
        assert_eq!((m, lo, hi), boot_mean(&v, 2_000, 7));
        // A median of mostly tied gaps is 0; the mean is not.
        assert_eq!(boot_median(&v, 2_000, 7).0, 0.0);
        assert_eq!(boot_mean(&[5.0; 4], 100, 1), (5.0, 5.0, 5.0));
    }

    /// Ten values far apart, 1,000 resamples: the ends are the 26th and the
    /// 976th of the sorted means, computed apart from this code (the 25th,
    /// 27th, 975th and 977th are 21.0, 22.0, 215.4 and 218.4).
    #[test]
    fn the_interval_is_read_at_the_two_percentiles() {
        let v: Vec<f64> = (0..10).map(|i| f64::from(1 << i)).collect();
        assert_eq!(boot_mean(&v, 1_000, 7), (102.3, 21.3, 217.0));
    }
}
