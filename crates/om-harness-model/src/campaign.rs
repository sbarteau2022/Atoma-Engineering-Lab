//! The campaign judges asked of one `om-loop` run (packet HW-1,
//! `evidence/review/harness-r22.txt` section 7; the judges are packet PH-2,
//! [`om_harness::agent::judges`]).
//!
//! Provenance: written in this repository (packet HW-1, 2026-12-18). No
//! source is carried.
//!
//! The judges are the admission rules of the PLE campaign preregistration;
//! they read a [`CampaignReceipt`]. [`campaign_receipt`] builds that receipt
//! from what the run's own record holds, and from nothing else:
//!
//! | field | from |
//! |---|---|
//! | `schema_version` | 1, the only version the judges read |
//! | `run_id` | the loop log's head digest |
//! | `campaign` | `--campaign`, else missing |
//! | `harness` | `om-loop`, this crate's version, and the SHA-256 of the program file that ran (missing if it could not be read) |
//! | `model.id` | `--model` |
//! | `model.endpoint_class` | `local` when the endpoint's host is a loopback name or address, else missing |
//! | `model.response_ids` | the `id` member of every 200 response body, in order |
//! | `task` | the SHA-256 of the task text |
//! | `seed`, `config` | `--seed` (null when none; as text above `i64::MAX`), and the plan digest |
//! | `timing` | the system clock read before and after the loop, UTC |
//! | `live` | true: the replies came from the endpoint during this run |
//! | `exit` | `complete` and no unresolved error for `Finished`; otherwise the outcome's name in both; the count of finishes the checker refused |
//! | `judges` | one row for each answer of the finish checker (`--verifier`): its name, passed or not, its receipt digest; missing when the plan names no checker |
//! | `tools.calls` | calls handed to an executor |
//! | `tokens.max_context` | the context window the run used |
//! | `memory.enabled` | whether the plan names a memory (`--memory`); the counts of its use are missing |
//!
//! Every other field is left **missing**, never filled with a stand-in. The
//! record has no per-call latency, no resident memory, no cached-token
//! count, no deliverable list, no cost and no mind; a judge that needs one
//! of them refuses and names it (`latency missing fields: ...`). That is the
//! state of the harness, stated by the judges themselves.
//!
//! Three of the nine judges compare two receipts (`manifest_parity`,
//! `mind_ab_parity`, `mind_rescue`). `om-loop` judges the one run it made;
//! [`Judge::parse`] refuses those names and says so.

use om_harness::agent::judges::{
    final_table_closed, mind_closed, run_closed, source_receipt, task_passed, telemetry_complete,
    AdmissionError, Calls, CampaignReceipt, ConfigValue, Exit, HarnessId, Latency, Memory, ModelId,
    NullOr, Process, Timing, Tokens, Tools,
};
use om_harness::ir::harness_loop::{Disposition, EntryKind, LoopOutcome, LoopPlan, MemoryRef};
use om_harness::LoopLog;
use om_ir::digest::Digest32;
use std::time::{SystemTime, UNIX_EPOCH};

/// A judge `om-loop` can ask of its run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    SourceReceipt,
    RunClosed,
    TaskPassed,
    TelemetryComplete,
    MindClosed,
    FinalTableClosed,
}

impl Judge {
    /// The judge called `name`, or why there is none.
    pub fn parse(name: &str) -> Result<Judge, String> {
        Ok(match name {
            "source_receipt" => Judge::SourceReceipt,
            "run_closed" => Judge::RunClosed,
            "task_passed" => Judge::TaskPassed,
            "telemetry_complete" => Judge::TelemetryComplete,
            "mind_closed" => Judge::MindClosed,
            "final_table_closed" => Judge::FinalTableClosed,
            "manifest_parity" | "mind_ab_parity" | "mind_rescue" => {
                return Err(format!(
                "the judge {name} compares two receipts, and om-loop judges the one run it makes"
            ))
            }
            other => {
                return Err(format!(
                    "no judge is called {other:?} (source_receipt, run_closed, task_passed, \
                     telemetry_complete, mind_closed, final_table_closed)"
                ))
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Judge::SourceReceipt => "source_receipt",
            Judge::RunClosed => "run_closed",
            Judge::TaskPassed => "task_passed",
            Judge::TelemetryComplete => "telemetry_complete",
            Judge::MindClosed => "mind_closed",
            Judge::FinalTableClosed => "final_table_closed",
        }
    }

    pub fn ask(self, receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
        match self {
            Judge::SourceReceipt => source_receipt(receipt),
            Judge::RunClosed => run_closed(receipt),
            Judge::TaskPassed => task_passed(receipt),
            Judge::TelemetryComplete => telemetry_complete(receipt),
            Judge::MindClosed => mind_closed(receipt),
            Judge::FinalTableClosed => final_table_closed(receipt),
        }
    }
}

/// What a closed run hands to [`campaign_receipt`].
pub struct RunFacts<'a> {
    pub plan: &'a LoopPlan,
    pub log: &'a LoopLog,
    pub outcome: LoopOutcome,
    pub tool_calls: u32,
    pub campaign: Option<&'a str>,
    pub model: &'a str,
    /// The host of the endpoint URL.
    pub endpoint_host: &'a str,
    pub window: Option<u32>,
    pub task: &'a [u8],
    pub seed: Option<u64>,
    /// SHA-256 of the program file that ran, if it could be read.
    pub harness_digest: Option<Digest32>,
    /// The body of every response with status 200, in order.
    pub ok_bodies: Vec<&'a [u8]>,
    pub started: SystemTime,
    pub ended: SystemTime,
}

fn hex(d: Digest32) -> String {
    d.to_string()
}

fn is_loopback(host: &str) -> bool {
    host == "localhost"
        || host == "::1"
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|a| a.is_loopback())
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ`, UTC; `None` before 1970.
pub fn utc(at: SystemTime) -> Option<String> {
    let since = at.duration_since(UNIX_EPOCH).ok()?;
    let secs = since.as_secs() as i64;
    let (days, rest) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60,
        since.subsec_millis()
    ))
}

/// The receipt's memory: enabled when the plan names one. The record keeps
/// no count of recalls, atoms or trajectories, so those stay missing.
fn memory_of(memory: Option<&MemoryRef>) -> Memory {
    Memory {
        enabled: Some(memory.is_some()),
        recalls: None,
        atom_reads: None,
        minted_atoms: None,
        trajectory_reads: None,
        minted_trajectory: None,
        causal_traces: None,
    }
}

/// The receipt of one closed run, as the table in the module documentation
/// says.
pub fn campaign_receipt(facts: &RunFacts<'_>) -> CampaignReceipt {
    let verifier = facts
        .plan
        .parts()
        .verifier
        .as_ref()
        .map(|v| String::from_utf8_lossy(&v.name).into_owned());
    let mut rows = Vec::new();
    let mut finish_refusals = 0i64;
    for entry in facts.log.entries() {
        let EntryKind::Turn(turn) = &entry.body().kind else {
            continue;
        };
        for call in &turn.calls {
            let (passed, digest) = match call.disposition {
                Disposition::Finished {
                    pass: Some(pass), ..
                } => (true, pass),
                Disposition::FinishRefused { findings } => {
                    finish_refusals += 1;
                    (false, findings)
                }
                _ => continue,
            };
            rows.push(om_harness::agent::judges::JudgeRow {
                id: verifier.clone(),
                passed: Some(passed),
                score: Some(ConfigValue::Null),
                receipt_digest: Some(hex(digest)),
            });
        }
    }
    let finished = facts.outcome == LoopOutcome::Finished;
    let outcome_name = format!("{:?}", facts.outcome);
    let wall_seconds = facts
        .ended
        .duration_since(facts.started)
        .ok()
        .map(|d| d.as_secs_f64());
    CampaignReceipt {
        schema_version: Some(1),
        run_id: Some(hex(facts.log.head())),
        campaign: facts.campaign.map(str::to_string),
        harness: HarnessId {
            id: Some("om-loop".to_string()),
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            source_digest: facts.harness_digest.map(hex),
        },
        model: ModelId {
            id: Some(facts.model.to_string()),
            endpoint_class: is_loopback(facts.endpoint_host).then(|| "local".to_string()),
            response_ids: Some(
                facts
                    .ok_bodies
                    .iter()
                    .filter_map(|b| crate::stream::response_id(b))
                    .collect(),
            ),
        },
        task: Some(hex(om_harness::sha256(facts.task))),
        seed: match facts.seed {
            None => ConfigValue::Null,
            Some(s) => i64::try_from(s).map_or(ConfigValue::Str(s.to_string()), ConfigValue::Int),
        },
        config: ConfigValue::map(vec![(
            "plan_digest",
            ConfigValue::Str(hex(om_harness::sha256(&facts.plan.encode()))),
        )]),
        timing: Timing {
            started_at: utc(facts.started),
            ended_at: utc(facts.ended),
            wall_seconds,
        },
        live: Some(true),
        exit: Exit {
            state: Some(if finished {
                "complete".to_string()
            } else {
                outcome_name.clone()
            }),
            unresolved_error: if finished {
                NullOr::Null
            } else {
                NullOr::Value(outcome_name)
            },
            finish_refusals: Some(finish_refusals),
        },
        judges: verifier.as_ref().map(|_| rows),
        deliverables: None,
        calls: Calls {
            steps: None,
            retries: None,
            no_progress_turns: None,
            replans: None,
        },
        tools: Tools {
            offered: None,
            calls: Some(i64::from(facts.tool_calls)),
            successes: None,
            errors: None,
            by_name: None,
            repeated_cycles: None,
        },
        tokens: Tokens {
            prompt: None,
            output: None,
            cached: None,
            uncached: None,
            max_context: facts.window.map(i64::from),
        },
        latency: Latency {
            ttft_ms: None,
            e2e_ms: None,
            decode_tokens_per_second: None,
        },
        memory: memory_of(facts.plan.parts().policy.memory.as_ref()),
        process: Process {
            peak_rss_bytes: None,
        },
        provider_cost: NullOr::Missing,
        unavailable: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn utc_is_the_civil_date() {
        assert_eq!(utc(UNIX_EPOCH).unwrap(), "1970-01-01T00:00:00.000Z");
        // 2026-12-18T20:28:00.250Z
        let at = UNIX_EPOCH + Duration::from_millis(1_797_625_680_250);
        assert_eq!(utc(at).unwrap(), "2026-12-18T20:28:00.250Z");
        // A leap day.
        let at = UNIX_EPOCH + Duration::from_secs(951_782_400);
        assert_eq!(utc(at).unwrap(), "2000-02-29T00:00:00.000Z");
    }

    #[test]
    fn pair_judges_and_unknown_names_are_refused_with_the_reason() {
        let e = Judge::parse("mind_rescue").unwrap_err();
        assert!(e.contains("compares two receipts"), "{e}");
        let e = Judge::parse("vibes").unwrap_err();
        assert!(e.contains("no judge is called"), "{e}");
        for j in [
            Judge::SourceReceipt,
            Judge::RunClosed,
            Judge::TaskPassed,
            Judge::TelemetryComplete,
            Judge::MindClosed,
            Judge::FinalTableClosed,
        ] {
            assert_eq!(Judge::parse(j.name()).unwrap(), j);
        }
    }

    #[test]
    fn memory_enabled_follows_the_plans_memory() {
        let named = MemoryRef {
            name: b"short_term".to_vec(),
            recall_limit: 5,
        };
        let on = memory_of(Some(&named));
        assert_eq!(on.enabled, Some(true));
        assert!(on.recalls.is_none() && on.minted_atoms.is_none());
        assert_eq!(memory_of(None).enabled, Some(false));
    }

    #[test]
    fn loopback_hosts_are_local_and_others_are_not() {
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("127.3.4.5"));
        assert!(is_loopback("localhost"));
        assert!(is_loopback("::1"));
        assert!(!is_loopback("10.0.0.2"));
        assert!(!is_loopback("example.org"));
    }
}
