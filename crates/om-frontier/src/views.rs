//! GOAL.md and LOG.md: generated views of the log, never read back (C99 a).
//!
//! Provenance: written in this repository for packet PH-3. The owner's goal
//! records on his Mac (`Source of Truth/frontier-loop/`: GOAL.md with steps,
//! gates and blocking decisions, LOG.md with receipts) are the format
//! reference named in ONE_MIND.md §8.4.8; they were not copied. The state is
//! the log: deleting both files loses nothing, and the next run writes them
//! again.

use crate::codec::hex;
use crate::frontier::Progress;
use crate::log::{write_replace, Blobs, FrontierLog};
use crate::types::*;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::Path;

fn text(blobs: &Blobs, d: &Digest32) -> String {
    blobs
        .get(d)
        .map(|b| String::from_utf8_lossy(&b).to_string())
        .unwrap_or_else(|_| format!("(blob {} missing)", hex(d)))
}

fn readings_line(rs: &[GateReading]) -> String {
    rs.iter()
        .map(|r| {
            format!(
                "{}{}={}{}",
                String::from_utf8_lossy(&r.name),
                if r.holdout { " (holdout)" } else { "" },
                if r.passed { "PASS" } else { "FAIL" },
                r.value.map(|v| format!(" {v}")).unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// One line per entry.
pub fn log_lines(log: &FrontierLog, blobs: &Blobs) -> String {
    let mut out = String::from("# LOG (generated from frontier-loop/log.bin; do not edit)\n\n");
    for e in log.entries() {
        let what = match &e.event {
            Event::Open {
                entry,
                max_rounds,
                skills,
                ..
            } => format!(
                "open: entry {entry:?}, max rounds {max_rounds}, skills [{}]",
                skills
                    .iter()
                    .map(|(n, d)| format!("{} {}", String::from_utf8_lossy(n), &hex(d)[..12]))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Event::StageAttempt {
                stage,
                attempt,
                check,
                sources,
                ..
            } => {
                format!(
                    "{} attempt {attempt}: {check:?}, {} sources",
                    stage.name(),
                    sources.len()
                )
            }
            Event::Decision {
                stage,
                attempt,
                approval,
            } => match approval {
                Approval::Approved => {
                    format!("{} attempt {attempt}: approved by the owner", stage.name())
                }
                Approval::Rejected(d) => format!(
                    "{} attempt {attempt}: rejected: {}",
                    stage.name(),
                    text(blobs, d)
                ),
            },
            Event::Pinned { document, .. } => {
                format!("preregistration pinned at {}", hex(document))
            }
            Event::Baseline { readings } => format!("baseline: {}", readings_line(readings)),
            Event::CycleStart { round, readings } => {
                format!("round {round} start: {}", readings_line(readings))
            }
            Event::Redesign { round, .. } => {
                format!("round {round}: redesign appended to DESIGN.md")
            }
            Event::Plan {
                round,
                attempt,
                orders,
                refused,
                ..
            } => match refused {
                None => format!("round {round} plan {attempt}: {} orders", orders.len()),
                Some(d) => format!("round {round} plan {attempt}: refused: {}", text(blobs, d)),
            },
            Event::MergeIntent { round, order, .. } => format!(
                "round {round} order {}: merging",
                String::from_utf8_lossy(order)
            ),
            Event::OrderDone {
                round,
                order,
                verdict,
                ..
            } => {
                let detail = match verdict {
                    OrderVerdict::Blocked(d)
                    | OrderVerdict::Failed(d)
                    | OrderVerdict::VoidPaths(d)
                    | OrderVerdict::Rejected(d)
                    | OrderVerdict::RolledBack(d) => format!(": {}", text(blobs, d)),
                    OrderVerdict::GateFailed(n) => format!(": {}", String::from_utf8_lossy(n)),
                    _ => String::new(),
                };
                format!(
                    "round {round} order {}: {}{detail}",
                    String::from_utf8_lossy(order),
                    verdict.label()
                )
            }
            Event::CycleEnd { round, strikes } => format!("round {round} end: strikes {strikes}"),
            Event::Close { status } => match status {
                Status::Blocked(d) => format!("closed BLOCKED: {}", text(blobs, d)),
                s => format!("closed {s:?}"),
            },
        };
        out.push_str(&format!("- {} `{}` {what}\n", e.seq, &hex(&e.digest)[..12]));
    }
    out
}

/// The goal page: goal, status, stages, gates, the decision needed.
pub fn goal_page(log: &FrontierLog, blobs: &Blobs) -> String {
    let p = Progress::fold(log.entries());
    let mut out = String::from("# GOAL (generated from frontier-loop/log.bin; do not edit)\n\n");
    if let Some(g) = &p.goal {
        out.push_str(&format!("{}\n\n", text(blobs, g)));
    }
    let status = match &p.closed {
        None => "open".to_string(),
        Some(Status::Blocked(d)) => format!("BLOCKED: {}", text(blobs, d)),
        Some(s) => format!("{s:?}"),
    };
    out.push_str(&format!(
        "Status: {status}\n\nHead: `{}`\n\n## Stages\n\n",
        hex(&log.head())
    ));
    for st in Stage::ALL {
        let s = &p.stages[st as usize];
        let state = if s.approved.is_some() {
            "approved".to_string()
        } else if s.awaiting.is_some() {
            "waiting for the owner".to_string()
        } else if s.attempts == 0 {
            "not started".to_string()
        } else {
            format!("{} attempts, {} failed", s.attempts, s.failed)
        };
        out.push_str(&format!("- {}: {state}\n", st.name()));
    }
    out.push_str(&format!(
        "\n## Cycles\n\nRound {} of {}, strikes {}, used {} tokens and {} ms.\n\nLatest gates: {}\n",
        p.round,
        p.max_rounds,
        p.strikes,
        p.used.tokens,
        p.used.millis,
        readings_line(&p.reference)
    ));
    out
}

pub fn write_views(dir: &Path, log: &FrontierLog, blobs: &Blobs) -> Result<(), OmError> {
    write_replace(&dir.join("GOAL.md"), goal_page(log, blobs).as_bytes(), None)?;
    write_replace(&dir.join("LOG.md"), log_lines(log, blobs).as_bytes(), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EntryReason, GateEnd, Usage};
    use om_ir::digest::Digest32;

    #[test]
    fn the_views_show_readings_verdicts_and_stages() {
        let d = std::env::temp_dir().join(format!("om-frontier-views-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let open = Event::Open {
            goal: Digest32::ZERO,
            entry: EntryReason::Owner,
            max_rounds: 1,
            max_tokens: 0,
            max_millis: 0,
            skills: Vec::new(),
        };
        let mut log = FrontierLog::create(&d, open).unwrap();
        let blobs = Blobs::open(&d).unwrap();
        let reading = |name: &str, holdout, passed, value| GateReading {
            name: name.into(),
            holdout,
            passed,
            value,
            noise: 0.0,
            output: Digest32::ZERO,
            ended: GateEnd::Exited(0),
        };
        let line = readings_line(&[
            reading("a", false, true, Some(2.0)),
            reading("b", true, false, None),
        ]);
        assert!(line.contains("a=PASS 2"), "{line}");
        assert!(line.contains("b (holdout)=FAIL"), "{line}");
        log.append(Event::OrderDone {
            round: 1,
            order: b"o1".to_vec(),
            signature: Digest32::ZERO,
            contract: Digest32::ZERO,
            verdict: OrderVerdict::GateFailed(b"the-gate".to_vec()),
            usage: Usage::default(),
            readings: Vec::new(),
        })
        .unwrap();
        assert!(log_lines(&log, &blobs).contains(": the-gate\n"));
        let page = goal_page(&log, &blobs);
        assert!(page.contains("Status: open"), "{page}");
        assert!(page.contains("research: not started"), "{page}");
        let why = blobs.put(b"the reason").unwrap();
        log.append(Event::Close {
            status: Status::Blocked(why),
        })
        .unwrap();
        assert!(goal_page(&log, &blobs).contains("Status: BLOCKED: the reason"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
