//! `om-report times`: the numbers of the table, held to the log they are from.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

use om_report::ledger::table;
use om_times::{EngineStamps, Held, Side, Stages, Times, What, Writer};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn folder(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-table-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn step(plan: u64, streams: u64) -> What {
    What::Step {
        plan,
        status: 0,
        engine: Some(EngineStamps {
            submit: 1_000,
            start: 4_000,
            exec_end: 13_000,
            done: 15_000,
        }),
        tokens: (1..=streams).map(|t| (t, 1)).collect(),
    }
}

fn stages(plan: u64, unit: u64) -> What {
    What::Stages {
        plan,
        stages: Stages {
            planned: unit,
            submit: 2 * unit,
            wait: 3 * unit,
            record: 4 * unit,
            apply: 5 * unit,
            journal: 6 * unit,
        },
    }
}

fn held(active: u64, used: u32) -> What {
    What::Memory(Held {
        active: Some(active),
        cache: Some(active / 2),
        peak: Some(2 * active),
        pages_used: used,
        pages: 9,
        states_used: 1,
        states: 2,
    })
}

/// One stream: three steps, with gaps far apart so that the middle one is
/// known. Two streams: one step whose stages are longer than its gap.
fn written(tag: &str) -> (PathBuf, Times) {
    let d = folder(tag);
    let mut w = Writer::create(&d, Side::Server, om_harness::sha256(b"run")).unwrap();
    let wait = |ms| std::thread::sleep(Duration::from_millis(ms));
    let mut put = |what: What| {
        w.append(&what).unwrap();
    };
    put(step(0, 1));
    for (plan, ms) in [(1, 2), (2, 40), (3, 9)] {
        wait(ms);
        put(step(plan, 1));
        put(stages(plan, 1_000));
        wait(1);
        put(held(3 << 20 | 1 << 19, plan as u32));
    }
    wait(2);
    put(step(4, 2));
    put(stages(4, 1_000_000_000));
    put(held(1 << 20, 1));
    w.close().unwrap();
    let times = om_times::read(&d).unwrap().unwrap();
    (d, times)
}

/// `at` of every step frame, and of the memory frame after each.
fn ats(times: &Times) -> (Vec<u64>, Vec<u64>) {
    let of = |want: fn(&What) -> bool| {
        let frames = times.frames.iter().filter(|f| want(&f.what));
        frames.map(|f| f.at).collect::<Vec<_>>()
    };
    let steps = of(|w| matches!(w, What::Step { .. }));
    (steps, of(|w| matches!(w, What::Memory(_))))
}

fn near(row: &[&str], at: usize, want: f64) {
    let said: f64 = row[at].trim_end_matches('%').parse().unwrap();
    assert!((said - want).abs() <= 0.051, "column {at}: {said} {want}");
}

#[test]
fn every_column_of_the_table_is_the_logs() {
    let (d, times) = written("columns");
    let text = table(&d).unwrap();
    let rows: Vec<Vec<&str>> = text
        .lines()
        .filter(|l| l.contains('|') && !l.starts_with("streams"))
        .map(|l| l.split_whitespace().filter(|c| *c != "|").collect())
        .collect();
    assert_eq!(rows.len(), 2, "{text}");
    let (steps, held) = ats(&times);

    let one = &rows[0];
    assert_eq!(&one[..2], &["1", "3"], "{text}");
    let mut gaps: Vec<u64> = (1..=3).map(|i| steps[i] - steps[i - 1]).collect();
    let gap = gaps.iter().sum::<u64>() as f64 / 3000.0;
    gaps.sort_unstable();
    near(one, 2, gap);
    near(one, 3, gaps[1] as f64 / 1000.0);
    near(one, 4, gaps[1] as f64 / 1000.0);
    assert_eq!(&one[5..11], &["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"]);
    near(one, 11, gap - 21.0);
    near(one, 12, 100.0 * 21.0 / gap);
    let ledger: u64 = (1..=3).map(|i| held[i - 1] - steps[i] - 11_000).sum();
    near(one, 13, ledger as f64 / 3000.0);
    assert_eq!(&one[14..], &["3.0", "9.0", "2.0"]);

    let two = &rows[1];
    assert_eq!(&two[..2], &["2", "1"], "{text}");
    let gap = (steps[4] - steps[3]) as f64 / 1000.0;
    near(two, 11, gap - 21_000_000.0);
    near(two, 12, 100.0 * 21_000_000.0 / gap);
    assert_eq!(two[13], "0.0");

    for said in [
        "held after a step, over 4 readings",
        "engine bytes in use: 1.0 to 3.5 MB, 1.0 at the end",
        "engine bytes kept for reuse: 0.5 to 1.8 MB, 0.5 at the end",
        "engine bytes, most ever in use: 7.0 MB",
        "pages: at most 3 of 9 in use",
    ] {
        assert!(text.contains(said), "{said}: {text}");
    }
    std::fs::remove_dir_all(d).unwrap();
}

/// A run that is going has no manifest and a log with no end; a closed one
/// has both. Both are read.
#[test]
fn an_open_log_without_a_manifest_and_a_closed_one_with_it_are_read() {
    let (d, _) = written("open");
    std::fs::write(d.join("manifest.bin"), "").unwrap();
    assert!(table(&d).is_ok());
    std::fs::remove_file(d.join("manifest.bin")).unwrap();
    let log = d.join(om_times::FILE_TIMES);
    let bytes = std::fs::read(&log).unwrap();
    std::fs::write(&log, &bytes[..bytes.len() - 1]).unwrap();
    assert!(table(&d).is_ok());
    std::fs::remove_dir_all(d).unwrap();
}

/// The longest stage a reading may be is read.
#[test]
fn a_reading_at_the_limit_is_read() {
    let d = folder("limit");
    let mut w = Writer::create(&d, Side::Server, om_harness::sha256(b"run")).unwrap();
    for what in [step(0, 0), step(1, 0)] {
        w.append(&what).unwrap();
    }
    let mut longest = stages(1, 1);
    if let What::Stages { stages, .. } = &mut longest {
        stages.wait = 1 << 48;
    }
    w.append(&longest).unwrap();
    w.close().unwrap();
    assert!(table(&d).is_ok());
    std::fs::remove_dir_all(d).unwrap();
}

/// The folders under `at` that hold a times.log.
fn logged(at: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(at).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            logged(&path, found);
        } else if path.file_name().is_some_and(|n| n == "times.log") {
            found.push(at.to_path_buf());
        }
    }
}

/// Every table in the `ledger.txt` and `summary.txt` files under `at`, from
/// its first line to its last.
fn committed(at: &Path, found: &mut Vec<(PathBuf, String)>) {
    for entry in std::fs::read_dir(at).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            committed(&path, found);
        } else if path.ends_with("ledger.txt") || path.ends_with("summary.txt") {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let mut table: Option<String> = None;
            for line in text.split_inclusive('\n') {
                if line.starts_with("microseconds a step, means") {
                    table = Some(String::new());
                }
                if let Some(t) = &mut table {
                    *t += line;
                }
                if line.starts_with("  saved states:") {
                    found.extend(table.take().map(|t| (path.clone(), t)));
                }
            }
        }
    }
}

/// A recorded result may not change: each table of the twelve `ledger.txt`
/// and `summary.txt` files under `evidence` is still printed, byte for byte,
/// from a log kept under `evidence`. They were printed before the header got
/// its line on steps run ahead, which is taken out of what is printed now.
/// `state-add` and `tables.txt` hold tables whose logs are not kept.
#[test]
fn every_kept_table_is_still_printed_from_a_kept_log() {
    let evidence = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence");
    let (mut logs, mut kept) = (Vec::new(), Vec::new());
    logged(&evidence, &mut logs);
    committed(&evidence, &mut kept);
    let printed: std::collections::BTreeSet<String> = logs
        .iter()
        .filter_map(|d| table(d).ok())
        .map(|t| {
            let lines = t.split_inclusive('\n');
            lines
                .filter(|l| !l.starts_with("with a step run ahead"))
                .collect()
        })
        .collect();
    let lost: std::collections::BTreeSet<&PathBuf> = kept
        .iter()
        .filter(|(_, table)| !printed.contains(table))
        .map(|(file, _)| file)
        .collect();
    assert_eq!(kept.len(), 144, "the kept tables");
    assert!(lost.is_empty(), "tables no log prints any more: {lost:#?}");
}
