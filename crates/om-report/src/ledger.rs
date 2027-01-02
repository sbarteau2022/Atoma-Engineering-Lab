//! Where a served step's time goes and what is held after it, read from a
//! server's `times.log` (version 2): `om-report times RUN_DIR`.
//!
//! One line for each number of requests a step gave a token to: the time
//! from the step before it, the driver's six stages of it, the engine's own
//! three parts of the wait, what no stage covers, and what writing this
//! account cost. Then the bytes the
//! engine held and the two pools, over the run.
//!
//! The table's means, shares and megabytes are f64, and the crate for that
//! reason does not refuse float arithmetic: tables of this form are kept as
//! results under `evidence/`, and a recorded result may not change. Every
//! machine prints the same text from the same log. The inputs are integers;
//! each number is made of conversions to f64, one multiplication and
//! divisions, each rounded as IEEE 754 says with no other choice, and Rust
//! prints an f64 with its own code, not the C library's.
//!
//! Provenance: written in this repository (packet STEP-LEDGER, 2026-12-28,
//! `evidence/times/step-ledger/PREREG.txt`).

use om_times::{Held, Side, Stages, Times, What};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Nanoseconds, 78 hours.
const LONGEST: u64 = 1 << 48;

/// One step with its stages: every reading in nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// Requests the step gave a token to.
    pub streams: usize,
    /// From the step frame before this one to this one.
    pub gap: u64,
    pub stages: Stages,
    /// The engine's queue, execution and collection, when it stamped them.
    pub engine: Option<[u64; 3]>,
    /// What this account itself cost the step: from the step's frame to the
    /// memory frame after it, less the scheduler's taking of the result and
    /// the journal's checkpoint.
    /// It holds the two frames' writing and the engine's memory call.
    pub ledger: u64,
}

impl Step {
    /// The gap's share no stage covers; negative when the stages overlap it.
    pub fn uncovered(&self) -> i128 {
        i128::from(self.gap)
            - self
                .stages
                .each()
                .iter()
                .map(|v| i128::from(*v))
                .sum::<i128>()
    }
}

/// What a log's memory frames say over the run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bytes {
    pub frames: u64,
    /// Smallest, largest and last of the engine's bytes in use; `None` when
    /// the executor never said.
    pub active: Option<[u64; 3]>,
    pub cache: Option<[u64; 3]>,
    pub peak: Option<u64>,
    /// Most pages and states in use at once, and how many there are.
    pub pages: [u32; 2],
    pub states: [u32; 2],
}

fn span(now: Option<[u64; 3]>, v: Option<u64>) -> Option<[u64; 3]> {
    match (now, v) {
        (None, Some(v)) => Some([v, v, v]),
        (Some([lo, hi, _]), Some(v)) => Some([lo.min(v), hi.max(v), v]),
        (now, None) => now,
    }
}

impl Bytes {
    fn take(&mut self, h: &Held) {
        self.frames += 1;
        self.active = span(self.active, h.active);
        self.cache = span(self.cache, h.cache);
        self.peak = self.peak.max(h.peak);
        self.pages = [self.pages[0].max(h.pages_used), h.pages];
        self.states = [self.states[0].max(h.states_used), h.states];
    }
}

/// Every step of a server's log that has its stages frame, and the bytes.
/// The first step has no step before it and is left out. A log of version
/// 1 holds no stages: no step, and `Bytes::frames` is 0.
pub fn read(times: &Times) -> Result<(Vec<Step>, Bytes), String> {
    if times.side != Side::Server {
        return Err("the times log is a harness's: it holds no step".into());
    }
    let mut stages: BTreeMap<u64, Stages> = BTreeMap::new();
    let mut held_at: BTreeMap<u64, u64> = BTreeMap::new();
    let mut bytes = Bytes::default();
    let mut staged: Option<u64> = None;
    for f in &times.frames {
        match &f.what {
            What::Stages { plan, stages: s } => {
                // Days of one stage in one step: no server gives it, and
                // sums of the readings are made without a check.
                if s.each().iter().any(|ns| *ns > LONGEST) {
                    return Err("the times log has a stage reading beyond any step".into());
                }
                stages.insert(*plan, *s);
                staged = Some(*plan);
            }
            What::Memory(h) => {
                bytes.take(h);
                if let Some(plan) = staged.take() {
                    held_at.insert(plan, f.at);
                }
            }
            What::Admitted { .. }
            | What::Step { .. }
            | What::Ended { .. }
            | What::Call(_)
            | What::Closed => {}
        }
    }
    let mut steps = Vec::new();
    let mut before: Option<u64> = None;
    for f in &times.frames {
        let What::Step {
            plan,
            engine,
            tokens,
            ..
        } = &f.what
        else {
            continue;
        };
        if let (Some(b), Some(s)) = (before, stages.get(plan)) {
            steps.push(Step {
                streams: tokens.iter().filter(|(_, n)| *n > 0).count(),
                gap: f.at - b,
                stages: *s,
                engine: engine.map(|e| {
                    [
                        e.start.saturating_sub(e.submit),
                        e.exec_end.saturating_sub(e.start),
                        e.done.saturating_sub(e.exec_end),
                    ]
                }),
                ledger: held_at.get(plan).map_or(0, |at| {
                    at.saturating_sub(f.at).saturating_sub(s.apply + s.journal)
                }),
            });
        }
        before = Some(f.at);
    }
    Ok((steps, bytes))
}

/// A mean in microseconds of `ns` nanoseconds over `n`.
fn us(ns: i128, n: usize) -> String {
    format!("{:.1}", ns as f64 / n as f64 / 1e3)
}

fn mb(v: u64) -> String {
    format!("{:.1}", v as f64 / (1 << 20) as f64)
}

/// The table of `om-report times`: microseconds a step, means.
pub fn table(dir: &Path) -> Result<String, String> {
    let times = om_times::read(dir)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{} holds no times.log", dir.display()))?;
    // A server run that closed has its manifest, and closed its times log.
    if !times.closed && dir.join("manifest.bin").exists() {
        return Err("the server run closed and its times.log did not: frames were cut".into());
    }
    let (steps, bytes) = read(&times)?;
    if steps.is_empty() {
        return Err(
            "the times log holds no step with its stages (a log of version 1 holds none)".into(),
        );
    }
    let mut by: BTreeMap<usize, Vec<&Step>> = BTreeMap::new();
    for s in &steps {
        by.entry(s.streams).or_default().push(s);
    }
    let mut out = String::from(
        "microseconds a step, means; streams = requests the step gave a token to\n\
         with a step run ahead the engine starts the next step before it answers: `exec` is then what was left of it \
         (evidence/metal4/record-m1)\n\
         streams  steps      gap   p50gap   p99gap     plan   submit     wait   record    apply  journal  uncovered  covered   ledger  | engine: queue     exec  collect\n",
    );
    for (streams, group) in &by {
        let n = group.len();
        let sum = |f: &dyn Fn(&Step) -> i128| group.iter().map(|s| f(s)).sum::<i128>();
        let mut gaps: Vec<u64> = group.iter().map(|s| s.gap).collect();
        gaps.sort_unstable();
        let at = |q: usize| gaps[(n - 1) * q / 100] as f64 / 1e3;
        let gap = sum(&|s| i128::from(s.gap));
        let uncovered = sum(&|s| s.uncovered());
        let _ = write!(
            out,
            "{streams:>7} {n:>6} {:>8} {:>8.1} {:>8.1}",
            us(gap, n),
            at(50),
            at(99)
        );
        for i in 0..6 {
            let _ = write!(
                out,
                " {:>8}",
                us(sum(&|s| i128::from(s.stages.each()[i])), n)
            );
        }
        let covered = 100.0 * (gap - uncovered) as f64 / gap.max(1) as f64;
        let ledger = sum(&|s| i128::from(s.ledger));
        let _ = write!(
            out,
            " {:>10} {covered:>7.1}% {:>8}  |",
            us(uncovered, n),
            us(ledger, n)
        );
        let stamped: Vec<[u64; 3]> = group.iter().filter_map(|s| s.engine).collect();
        if stamped.is_empty() {
            out.push_str(" the engine stamped no step\n");
        } else {
            for i in 0..3 {
                let v = stamped.iter().map(|e| i128::from(e[i])).sum::<i128>();
                let _ = write!(out, " {:>8}", us(v, stamped.len()));
            }
            out.push('\n');
        }
    }
    let _ = writeln!(out, "\nheld after a step, over {} readings", bytes.frames);
    let line = |name: &str, v: Option<[u64; 3]>| match v {
        Some([lo, hi, last]) => format!(
            "  {name}: {} to {} MB, {} at the end\n",
            mb(lo),
            mb(hi),
            mb(last)
        ),
        None => format!("  {name}: the executor did not say\n"),
    };
    out.push_str(&line("engine bytes in use", bytes.active));
    out.push_str(&line("engine bytes kept for reuse", bytes.cache));
    if let Some(p) = bytes.peak {
        let _ = writeln!(out, "  engine bytes, most ever in use: {} MB", mb(p));
    }
    let _ = writeln!(
        out,
        "  pages: at most {} of {} in use\n  saved states: at most {} of {} in use",
        bytes.pages[0], bytes.pages[1], bytes.states[0], bytes.states[1]
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::digest::Digest32;
    use om_times::{EngineStamps, Writer};

    fn log(name: &str, said: &[What]) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("om-ledger-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let mut w = Writer::create(&d, Side::Server, Digest32([1; 32])).unwrap();
        for s in said {
            w.append(s).unwrap();
        }
        w.close().unwrap();
        d
    }

    fn step(plan: u64, tokens: Vec<(u64, u32)>) -> What {
        What::Step {
            plan,
            status: 0,
            engine: Some(EngineStamps {
                submit: 10,
                start: 13,
                exec_end: 20,
                done: 22,
            }),
            tokens,
        }
    }

    fn stages(plan: u64, each: u64) -> What {
        What::Stages {
            plan,
            stages: Stages {
                planned: each,
                submit: each,
                wait: each,
                record: each,
                apply: each,
                journal: each,
            },
        }
    }

    fn held(active: Option<u64>, pages_used: u32) -> What {
        What::Memory(Held {
            active,
            cache: None,
            peak: active,
            pages_used,
            pages: 8,
            states_used: 1,
            states: 2,
        })
    }

    /// A step is read with the stages of its own plan, the first step is
    /// left out, and the bytes are the run's smallest, largest and last.
    #[test]
    fn steps_are_read_with_their_stages_and_the_bytes_with_their_span() {
        let d = log(
            "read",
            &[
                What::Admitted { ticket: 1 },
                What::Admitted { ticket: 2 },
                step(1, vec![(1, 1)]),
                stages(1, 1),
                held(Some(30), 3),
                step(2, vec![(1, 1), (2, 1), (3, 0)]),
                stages(2, 2),
                held(Some(10), 5),
                step(3, vec![]),
                stages(3, 3),
                held(Some(20), 4),
            ],
        );
        let t = om_times::read(&d).unwrap().unwrap();
        let (steps, bytes) = read(&t).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!((steps[0].streams, steps[1].streams), (2, 0));
        assert_eq!(steps[0].stages.each(), [2; 6]);
        assert_eq!(steps[1].stages.each(), [3; 6]);
        assert_eq!(steps[0].engine, Some([3, 7, 2]));
        for s in &steps {
            assert_eq!(
                s.uncovered(),
                i128::from(s.gap) - 6 * i128::from(s.stages.wait)
            );
        }
        assert_eq!(bytes.frames, 3);
        assert_eq!(bytes.active, Some([10, 30, 20]));
        assert_eq!((bytes.cache, bytes.peak), (None, Some(30)));
        assert_eq!((bytes.pages, bytes.states), ([5, 8], [1, 2]));
        let text = table(&d).unwrap();
        assert!(text.contains("pages: at most 5 of 8 in use"), "{text}");
        assert!(
            text.contains("kept for reuse: the executor did not say"),
            "{text}"
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A log with no stages frame (version 1 held none) and a folder with no
    /// log are refused by name.
    #[test]
    fn a_log_without_stages_and_a_folder_without_a_log_are_refused() {
        let d = log("bare", &[step(1, vec![]), step(2, vec![])]);
        let e = table(&d).unwrap_err();
        assert!(e.contains("no step with its stages"), "{e}");
        std::fs::remove_file(d.join(om_times::FILE_TIMES)).unwrap();
        let e = table(&d).unwrap_err();
        assert!(e.contains("holds no times.log"), "{e}");
        std::fs::remove_dir_all(d).unwrap();
    }
}
