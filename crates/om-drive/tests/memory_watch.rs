//! Provenance: written here, public memory report checks moved from src/memory.rs.
use om_drive::{MemorySeen, MemoryWatch, PlannedMemory};
use om_engine_sys::engine::MemoryStats;
use om_ir::OmError;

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
