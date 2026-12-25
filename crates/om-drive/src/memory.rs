//! The working memory a run has needed, beside the reserve it was planned
//! with (packet AIN-8, evidence/crate-audit/om-intel/PREREG-FIX.txt).
//!
//! Provenance: written in this repository (2026-12-25, packet AIN-8). No
//! source file is carried.
//!
//! The reserve is the operator's statement and nothing sizes it, so a run
//! measures what it takes: the most bytes the engine's arrays have used, less
//! every part the plan counts on its own ([`PlannedMemory::need`]).
//!
//! What the figure is and is not:
//!
//! - MLX has one allocator a process, so the counters are the whole process's
//!   and not one engine's.
//! - The peak is MLX's own high mark, so no reading can miss it.
//! - What MLX keeps for reuse is shown beside the need and is not in it: on
//!   Metal it grows towards the working set and is given back when an
//!   allocation runs short (ONE_MIND.md §8.4.22), so it takes no room a run
//!   lacks. It is a figure of the moment: the most seen at the readings, one
//!   after each step.
//! - The states the plan counts outside the pool are those of every sequence
//!   it admits. While fewer run, the need is smaller by the states not there,
//!   and is below zero where the plan's own parts were never filled.
//! - The process's other memory is not in it: MLX does not count it.

use om_engine_sys::engine::{Caps, MemoryStats};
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
    /// has to hold. Exact for every input, since five 64-bit numbers cannot
    /// leave 128 bits; below zero when the parts were never filled.
    pub fn need(&self, peak_active_bytes: u64) -> i128 {
        let counted = [
            self.weights_bytes,
            self.page_pool_bytes,
            self.snapshot_store_bytes,
            self.states_outside_pool_bytes,
        ];
        i128::from(peak_active_bytes) - counted.into_iter().map(i128::from).sum::<i128>()
    }

    /// Refuses an engine whose two pools are not the ones planned: every
    /// figure of the plan, and the width it chose, would then be of another
    /// engine.
    pub fn check_pools(&self, caps: &Caps) -> Result<(), OmError> {
        for (pool, planned, each, count) in [
            (
                "page_pool",
                self.page_pool_bytes,
                caps.page_bytes,
                caps.page_count,
            ),
            (
                "snapshot_store",
                self.snapshot_store_bytes,
                caps.snapshot_bytes,
                caps.snapshot_count,
            ),
        ] {
            let engine = u128::from(each) * u128::from(count);
            if engine != u128::from(planned) {
                return Err(OmError::Refused(format!(
                    "drive.open: the memory plan sized a pool the engine did not allocate \
                     (pool={pool}, planned_bytes={planned}, engine_bytes={engine}, \
                     engine_each_bytes={each}, engine_count={count})"
                )));
            }
        }
        Ok(())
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
    /// The largest `cache_bytes` of any reading: what MLX keeps for reuse.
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
    readings: u64,
}

/// Follows a run's memory. The driver thread reads the engine into it and any
/// thread takes the report.
#[derive(Debug)]
pub struct MemoryWatch {
    planned: PlannedMemory,
    /// Says a line. It may block: it is never called on the reading thread.
    say: fn(String),
    state: Mutex<State>,
}

/// A stderr that is closed loses the line; the report has it too.
fn say_on_stderr(line: String) {
    let _ = writeln!(std::io::stderr(), "{line}");
}

impl MemoryWatch {
    pub fn new(planned: PlannedMemory) -> Self {
        Self::saying(planned, say_on_stderr)
    }

    fn saying(planned: PlannedMemory, say: fn(String)) -> Self {
        Self {
            planned,
            say,
            state: Mutex::new(State {
                seen: None,
                said: false,
                readings: 0,
            }),
        }
    }

    /// Takes one reading, and says on stderr what [`MemoryWatch::note`] gives
    /// to say. A write to a pipe that is full and not read waits for good, so
    /// it is made on a thread of its own, at most two a run: no step waits for
    /// it. The process may end before the line is out, and a thread that
    /// cannot start loses it; the report has it too.
    pub fn read(&self, reading: Result<MemoryStats, OmError>) {
        if let Some(line) = self.note(reading) {
            let say = self.say;
            let _ = std::thread::Builder::new()
                .name("om-drive-memory".to_string())
                .spawn(move || say(line));
        }
    }

    /// How many readings were taken: one when the driver opened, one after
    /// each step and one at shutdown.
    pub fn readings(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .readings
    }

    /// Takes one reading. Returns the line to say when this is the first that
    /// puts the need above the reserve, or the first the engine refused.
    pub fn note(&self, reading: Result<MemoryStats, OmError>) -> Option<String> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.readings += 1;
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
        let need = p.need(seen.peak_active_bytes);
        if state.said || !p.passes_reserve(need) {
            return None;
        }
        state.said = true;
        Some(format!(
            "drive.memory: the working memory needed is above the reserve it was planned with; \
             state a larger reserve or run fewer sequences (needed_bytes={need}, \
             working_reserve_bytes={}, peak_active_bytes={}, weights_bytes={}, page_pool_bytes={}, \
             snapshot_store_bytes={}, states_outside_pool_bytes={}; beside it, kept for reuse and \
             freed on demand: kept_bytes={})",
            p.working_reserve_bytes,
            seen.peak_active_bytes,
            p.weights_bytes,
            p.page_pool_bytes,
            p.snapshot_store_bytes,
            p.states_outside_pool_bytes,
            seen.kept_bytes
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
    fn the_recorded_loads_needed_189_and_111_mib() {
        let evidence = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../evidence/crate-audit/om-intel/a1-a2-memory.txt"
        );
        let evidence = std::fs::read_to_string(evidence).unwrap();
        let wants = [(198_522_120, 189), (116_601_440, 111)];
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
            let need = load.planned().need(load.peak);
            assert_eq!(need, bytes);
            assert_eq!((need + (1 << 19)) >> 20, mib);
        }
    }

    #[test]
    fn a_need_one_byte_above_the_reserve_is_said_once_and_one_at_it_is_not() {
        let load = &LOADS[0];
        let need = u64::try_from(load.planned().need(load.peak)).unwrap();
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

    /// What is kept for reuse is freed on demand: alone it passes no reserve,
    /// and it stands in the report.
    #[test]
    fn kept_buffers_above_the_reserve_are_shown_and_not_said() {
        let load = &LOADS[0];
        let watch = MemoryWatch::new(PlannedMemory {
            working_reserve_bytes: 1 << 28,
            ..load.planned()
        });
        assert_eq!(watch.note(stats(load.peak, 1 << 40)), None);
        assert_eq!(watch.report().seen.unwrap().kept_bytes, 1 << 40);
    }

    /// The line is said, and one nobody takes holds up no reading: this
    /// listener never returns.
    #[test]
    fn a_line_nobody_reads_holds_up_no_reading() {
        static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn stuck(line: String) {
            SAID.lock().unwrap().push(line);
            loop {
                std::thread::park();
            }
        }
        let load = &LOADS[0];
        let planned = PlannedMemory {
            working_reserve_bytes: 0,
            ..load.planned()
        };
        let (done, end) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let watch = MemoryWatch::saying(planned, stuck);
            watch.read(stats(LOADS[0].peak, 0));
            watch.read(stats(LOADS[0].peak, 0));
            done.send(watch.readings()).unwrap();
        });
        let minute = std::time::Duration::from_secs(60);
        assert_eq!(end.recv_timeout(minute).expect("a reading waited"), 2);
        let start = std::time::Instant::now();
        while SAID.lock().unwrap().is_empty() && start.elapsed() < minute {
            std::thread::yield_now();
        }
        let said = SAID.lock().unwrap();
        assert_eq!(said.len(), 1);
        assert!(said[0].contains("needed_bytes=198522120"), "{}", said[0]);
    }

    /// The kept figure is of the moment: a later, smaller one takes nothing
    /// back.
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
        assert_eq!(parts(5).need(17), -3);
        assert!(!parts(5).passes_reserve(-3));
        let most = i128::from(u64::MAX);
        assert_eq!(parts(u64::MAX).need(0), -4 * most);
        assert_eq!(parts(0).need(u64::MAX), most);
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
