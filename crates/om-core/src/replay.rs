//! Replay: a recorded log compared with the log a fresh run recomputed.
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! [`compare`] answers one question: did the second run reproduce the
//! deterministic part of the first, entry for entry? It names the first entry
//! that differs and the first deterministic field of that entry that differs
//! (in the encoding order of the field lists). It never looks at a measured
//! part: durations differ between runs and are not evidence either way. It
//! counts how many entries' measured parts differ, so a reader can see that
//! the comparison saw them and ignored them.
//!
//! Two logs under different identities, or different numeric profiles, are
//! not compared: a different model or a different kernel family is a refusal
//! naming the component, because equal or unequal tokens from them say
//! nothing about replay. Two logs that digest their states differently
//! ([`crate::StateScheme`]) are refused too.

use crate::ir::{RequestField, StepField};
use crate::log::CoreLog;
use crate::receipt::{Entry, EntryKind};
use om_ir::OmError;
use std::fmt;

/// Where two logs first part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Difference {
    /// Entry `entry` is a step in one log and a request receipt in the other.
    Kind {
        entry: usize,
        recorded: EntryKind,
        recomputed: EntryKind,
    },
    /// Both entries are steps; `fields` are the deterministic fields that
    /// differ, first in encoding order.
    Step {
        entry: usize,
        request_id: u64,
        step_index: u32,
        fields: Vec<StepField>,
    },
    /// Both entries are request receipts.
    Request {
        entry: usize,
        request_id: u64,
        fields: Vec<RequestField>,
    },
    /// One log is a prefix of the other.
    Length { recorded: usize, recomputed: usize },
}

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Difference::Kind {
                entry,
                recorded,
                recomputed,
            } => write!(
                f,
                "entry={entry}: recorded {recorded:?}, recomputed {recomputed:?}"
            ),
            Difference::Step {
                entry,
                request_id,
                step_index,
                fields,
            } => write!(
                f,
                "entry={entry} request_id={request_id} step_index={step_index}: field={} (differing={})",
                fields[0],
                join(fields.iter().map(|x| x.name()))
            ),
            Difference::Request {
                entry,
                request_id,
                fields,
            } => write!(
                f,
                "entry={entry} request_id={request_id}: field={} (differing={})",
                fields[0],
                join(fields.iter().map(|x| x.name()))
            ),
            Difference::Length {
                recorded,
                recomputed,
            } => write!(f, "recorded has {recorded} entries, recomputed has {recomputed}"),
        }
    }
}

fn join<'a>(names: impl Iterator<Item = &'a str>) -> String {
    names.collect::<Vec<_>>().join("+")
}

/// The result of comparing two logs under the same identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// Entries compared, in order, up to and including the first that
    /// differs; with no such entry, the length of the shorter log.
    pub entries_compared: usize,
    /// Entries (up to the first difference or the end) whose measured part
    /// differs. They are never a difference.
    pub measured_differing: usize,
    /// The first difference: none when the deterministic parts agree entry for
    /// entry and the logs have the same length.
    pub first_difference: Option<Difference>,
}

/// Compares `recorded` with `recomputed`.
///
/// Refuses, naming the log, one that is not whole ([`CoreLog::whole`]).
/// Refuses, naming the identity component, when the two logs were not made
/// under the same identity (this includes the numeric profile), or digest
/// their states under different schemes.
pub fn compare(recorded: &CoreLog, recomputed: &CoreLog) -> Result<Report, OmError> {
    for (name, log) in [("recorded", recorded), ("recomputed", recomputed)] {
        log.whole().map_err(|e| {
            OmError::Refused(format!(
                "core.replay: a log that is not whole is not compared; log={name}, {e}"
            ))
        })?;
    }
    recorded
        .identity()
        .check(recomputed.identity())
        .map_err(|e| match e {
            OmError::Refused(m) => OmError::Refused(format!(
                "core.replay: the logs were made under different identities, so they are not \
                 compared; {m}"
            )),
            other => other,
        })?;
    if recorded.states() != recomputed.states() {
        return Err(OmError::Refused(format!(
            "core.replay: the logs digest their states differently, so they are not compared \
             (recorded={:?}, recomputed={:?})",
            recorded.states(),
            recomputed.states()
        )));
    }
    let a = recorded.entries();
    let b = recomputed.entries();
    let mut measured_differing = 0usize;
    let mut compared = 0usize;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let difference = match (x, y) {
            (Entry::Step(s), Entry::Step(t)) => {
                if s.measured() != t.measured() {
                    measured_differing += 1;
                }
                let fields = s.body().differing_fields(t.body());
                if fields.is_empty() {
                    None
                } else {
                    Some(Difference::Step {
                        entry: i,
                        request_id: s.body().request_id,
                        step_index: s.body().step_index,
                        fields,
                    })
                }
            }
            (Entry::Request(s), Entry::Request(t)) => {
                if s.measured() != t.measured() {
                    measured_differing += 1;
                }
                let fields = s.body().differing_fields(t.body());
                if fields.is_empty() {
                    None
                } else {
                    Some(Difference::Request {
                        entry: i,
                        request_id: s.body().request_id,
                        fields,
                    })
                }
            }
            (x, y) => Some(Difference::Kind {
                entry: i,
                recorded: x.kind(),
                recomputed: y.kind(),
            }),
        };
        if let Some(d) = difference {
            return Ok(Report {
                entries_compared: compared + 1,
                measured_differing,
                first_difference: Some(d),
            });
        }
        compared += 1;
    }
    let first_difference = (a.len() != b.len()).then_some(Difference::Length {
        recorded: a.len(),
        recomputed: b.len(),
    });
    Ok(Report {
        entries_compared: compared,
        measured_differing,
        first_difference,
    })
}
