//! The working memory a run has needed, beside the reserve it was planned
//! with (packet AIN-8, evidence/crate-audit/om-intel/PREREG-FIX.txt).
//!
//! Provenance: written in this repository (2026-12-25, packet AIN-8). No
//! source file is carried.
//!
//! The reserve is the operator's statement and nothing sizes it, so a run
//! measures what it takes: the most bytes the engine's arrays have used, and
//! the most it has kept for reuse, less every part the plan counts on its own
//! ([`PlannedMemory::need`]).
//!
//! What the figure is and is not:
//!
//! - MLX has one allocator a process, so the counters are the whole process's
//!   and not one engine's.
//! - The peak is MLX's own high mark, so no reading can miss it. What is kept
//!   for reuse is a figure of the moment: the most seen at the readings, one
//!   after each step, is taken. The two highs need not have met, so the
//!   need is never below what was held at a reading.
//! - The states the plan counts outside the pool are those of every sequence
//!   it admits. While fewer run, the need is smaller by the states not there,
//!   and is below zero where the plan's own parts were never filled.
//! - The process's other memory is not in it: MLX does not count it.

use om_engine_sys::engine::MemoryStats;
use om_ir::OmError;
use std::io::Write as _;
use std::sync::Mutex;

/// The parts of a memory plan, in bytes: what is held whatever runs, the
/// states counted outside the snapshot store, and the reserve for the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedMemory {
    pub weights_bytes: u64,
    pub page_pool_bytes: u64,
    pub snapshot_store_bytes: u64,
    /// Of every sequence the plan admits together.
    pub states_outside_pool_bytes: u64,
    pub working_reserve_bytes: u64,
}

impl PlannedMemory {
    /// The bytes needed beside the parts the plan counts: what the reserve
    /// has to hold. Exact for every input, since six 64-bit numbers cannot
    /// leave 128 bits; below zero when the parts were never filled.
    pub fn need(&self, peak_active_bytes: u64, kept_bytes: u64) -> i128 {
        let counted = [
            self.weights_bytes,
            self.page_pool_bytes,
            self.snapshot_store_bytes,
            self.states_outside_pool_bytes,
        ];
        i128::from(peak_active_bytes) + i128::from(kept_bytes)
            - counted.into_iter().map(i128::from).sum::<i128>()
    }

    /// Whether a need is more than the reserve. One equal to it is not.
    pub fn passes_reserve(&self, need: i128) -> bool {
        need > i128::from(self.working_reserve_bytes)
    }
}

/// The most the engine's counters have shown at the readings so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemorySeen {
    pub peak_active_bytes: u64,
    pub kept_bytes: u64,
}

/// A plan, and what its run has shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryReport {
    pub planned: PlannedMemory,
    /// The engine's own words where it could not be read, and then no figure.
    pub seen: Result<MemorySeen, String>,
}

#[derive(Debug)]
struct State {
    /// `None` before the first reading; the engine's words once it refused
    /// one, for good.
    seen: Option<Result<MemorySeen, String>>,
    /// That the need passed the reserve was said.
    said: bool,
}

/// Follows a run's memory. The driver thread reads the engine into it and any
/// thread takes the report.
#[derive(Debug)]
pub struct MemoryWatch {
    planned: PlannedMemory,
    state: Mutex<State>,
}

impl MemoryWatch {
    pub fn new(planned: PlannedMemory) -> Self {
        Self {
            planned,
            state: Mutex::new(State {
                seen: None,
                said: false,
            }),
        }
    }

    /// Takes one reading, and says on stderr what [`MemoryWatch::note`] gives
    /// to say. A stderr nobody reads stops no run: the report has it too.
    pub fn read(&self, reading: Result<MemoryStats, OmError>) {
        if let Some(line) = self.note(reading) {
            let _ = writeln!(std::io::stderr(), "{line}");
        }
    }

    /// Takes one reading. Returns the line to say when this is the first that
    /// puts the need above the reserve, or the first the engine refused.
    pub fn note(&self, reading: Result<MemoryStats, OmError>) -> Option<String> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let before = match &state.seen {
            Some(Err(_)) => return None,
            Some(Ok(seen)) => *seen,
            None => MemorySeen::default(),
        };
        let now = match reading {
            Ok(m) => m,
            Err(e) => {
                let why = format!("drive.memory: the engine does not say what it holds ({e})");
                state.seen = Some(Err(why.clone()));
                return Some(why);
            }
        };
        let seen = MemorySeen {
            peak_active_bytes: before.peak_active_bytes.max(now.peak_active_bytes),
            kept_bytes: before.kept_bytes.max(now.cache_bytes),
        };
        state.seen = Some(Ok(seen));
        let p = &self.planned;
        let need = p.need(seen.peak_active_bytes, seen.kept_bytes);
        if state.said || !p.passes_reserve(need) {
            return None;
        }
        state.said = true;
        Some(format!(
            "drive.memory: the working memory needed is above the reserve it was planned with; \
             state a larger reserve or run fewer sequences (needed_bytes={need}, \
             working_reserve_bytes={}, peak_active_bytes={}, kept_bytes={}, weights_bytes={}, \
             page_pool_bytes={}, snapshot_store_bytes={}, states_outside_pool_bytes={})",
            p.working_reserve_bytes,
            seen.peak_active_bytes,
            seen.kept_bytes,
            p.weights_bytes,
            p.page_pool_bytes,
            p.snapshot_store_bytes,
            p.states_outside_pool_bytes
        ))
    }

    pub fn report(&self) -> MemoryReport {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        MemoryReport {
            planned: self.planned,
            seen: state
                .seen
                .clone()
                .unwrap_or_else(|| Err("drive.memory: the engine was not read yet".to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 786_432;
    const STATE: u64 = 20_201_472;

    /// A load of evidence/crate-audit/om-intel/a1-a2-memory.txt.
    struct Load {
        streams: u64,
        pages: u64,
        opened_active: u64,
        peak: u64,
        kept: u64,
    }

    const LOADS: [Load; 2] = [
        Load {
            streams: 4,
            pages: 36,
            opened_active: 989_809_416,
            peak: 1_430_749_200,
            kept: 33_554_351,
        },
        Load {
            streams: 1,
            pages: 126,
            opened_active: 939_379_464,
            peak: 1_116_585_320,
            kept: 33_553_779,
        },
    ];

    impl Load {
        fn planned(&self) -> PlannedMemory {
            let (pages, store) = (self.pages * PAGE, 2 * self.streams * STATE);
            PlannedMemory {
                weights_bytes: self.opened_active - pages - store,
                page_pool_bytes: pages,
                snapshot_store_bytes: store,
                states_outside_pool_bytes: 3 * self.streams * STATE,
                working_reserve_bytes: 1 << 30,
            }
        }
    }

    fn stats(peak: u64, kept: u64) -> Result<MemoryStats, OmError> {
        Ok(MemoryStats {
            active_bytes: 0,
            cache_bytes: kept,
            peak_active_bytes: peak,
            cache_limit_bytes: None,
        })
    }

    #[test]
    fn the_recorded_loads_needed_221_and_143_mib() {
        let evidence = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../evidence/crate-audit/om-intel/a1-a2-memory.txt"
        );
        let evidence = std::fs::read_to_string(evidence).unwrap();
        let wants = [
            (474_494_135 - 12 * 20_201_472, 221),
            (210_759_635 - 3 * 20_201_472, 143),
        ];
        for (load, (bytes, mib)) in LOADS.iter().zip(wants) {
            for recorded in [
                format!(
                    "\"opened\": \"MemoryStats {{ active_bytes: {},",
                    load.opened_active
                ),
                format!(
                    "cache_bytes: {}, peak_active_bytes: {},",
                    load.kept, load.peak
                ),
            ] {
                assert!(evidence.contains(&recorded), "{recorded}");
            }
            let need = load.planned().need(load.peak, load.kept);
            assert_eq!(need, bytes);
            assert_eq!((need + (1 << 19)) >> 20, mib);
        }
    }

    #[test]
    fn a_need_one_byte_above_the_reserve_is_said_once_and_one_at_it_is_not() {
        let load = &LOADS[0];
        let need = u64::try_from(load.planned().need(load.peak, load.kept)).unwrap();
        let watch = MemoryWatch::new(PlannedMemory {
            working_reserve_bytes: need,
            ..load.planned()
        });
        assert_eq!(watch.note(stats(load.peak, load.kept)), None);
        let line = watch.note(stats(load.peak + 1, load.kept)).unwrap();
        for part in [
            "drive.memory: ",
            &format!("needed_bytes={}", need + 1),
            &format!("working_reserve_bytes={need}"),
        ] {
            assert!(line.contains(part), "{line}");
        }
        assert_eq!(watch.note(stats(load.peak + 2, load.kept)), None);
    }

    /// The kept figure is of the moment: a later, smaller one takes nothing
    /// back, and a peak and a kept figure of two readings are added.
    #[test]
    fn the_most_seen_of_each_counter_stands() {
        let watch = MemoryWatch::new(LOADS[0].planned());
        assert!(watch.report().seen.is_err(), "nothing is claimed unread");
        watch.note(stats(10, 7));
        watch.note(stats(12, 3));
        let seen = MemorySeen {
            peak_active_bytes: 12,
            kept_bytes: 7,
        };
        assert_eq!(watch.report().seen, Ok(seen));
    }

    #[test]
    fn a_peak_below_the_parts_is_a_need_below_zero_and_no_input_wraps() {
        let parts = |n| PlannedMemory {
            weights_bytes: n,
            page_pool_bytes: n,
            snapshot_store_bytes: n,
            states_outside_pool_bytes: n,
            working_reserve_bytes: 0,
        };
        assert_eq!(parts(5).need(13, 4), -3);
        assert!(!parts(5).passes_reserve(-3));
        let most = i128::from(u64::MAX);
        assert_eq!(parts(u64::MAX).need(0, 0), -4 * most);
        assert_eq!(parts(0).need(u64::MAX, u64::MAX), 2 * most);
    }

    /// An engine that is not MLX answers UNSUPPORTED: its words stand in the
    /// place of a figure, and are said once.
    #[test]
    fn an_engine_that_cannot_be_read_is_named_and_gives_no_figure() {
        let watch = MemoryWatch::new(LOADS[0].planned());
        let refused = || Err(OmError::Refused("engine.memory: (UNSUPPORTED)".into()));
        let line = watch.note(refused()).unwrap();
        assert!(line.contains("UNSUPPORTED"), "{line}");
        assert_eq!(watch.note(refused()), None);
        let why = watch.report().seen.unwrap_err();
        assert!(why.contains("UNSUPPORTED"), "{why}");
    }
}
