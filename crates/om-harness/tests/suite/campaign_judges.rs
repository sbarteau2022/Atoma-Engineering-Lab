//! One planted fault per campaign judge (packet PH-2, ONE_MIND.md §8.4.8).
//! The fault is in the value the test builds. It is not left in the judge.
//!
//! Provenance: the cases follow `tests/test_ablation_receipts.py` of
//! `sbarteau2022/PLE-Harness` at `8dc2ff0`
//! (`/Users/alexbutkovich/dev/src-ple-harness/tests/test_ablation_receipts.py`).

use om_harness::agent::judges::{
    final_table_closed, manifest_parity, mind_ab_parity, mind_closed, mind_rescue, run_closed,
    source_receipt, task_passed, telemetry_complete, Calls, CampaignReceipt, CausalTrace,
    ConfigValue, Deliverable, Exit, HarnessId, JudgeRow, Latency, Memory, ModelId, NullOr, Process,
    Timing, Tokens, Tools,
};

fn valid() -> CampaignReceipt {
    CampaignReceipt {
        schema_version: Some(1),
        run_id: Some("r1".to_string()),
        campaign: Some("c".to_string()),
        harness: HarnessId {
            id: Some("ple".to_string()),
            version: Some("v".to_string()),
            source_digest: Some("a".repeat(64)),
        },
        model: ModelId {
            id: Some("m".to_string()),
            endpoint_class: Some("local".to_string()),
            response_ids: Some(vec!["live-1".to_string()]),
        },
        task: Some("t".to_string()),
        seed: ConfigValue::Int(7),
        config: config(2, true),
        timing: Timing {
            started_at: Some("2026-11-15T00:00:00Z".to_string()),
            ended_at: Some("2026-11-15T00:00:01Z".to_string()),
            wall_seconds: Some(1.0),
        },
        live: Some(true),
        exit: Exit {
            state: Some("complete".to_string()),
            unresolved_error: NullOr::Null,
            finish_refusals: Some(0),
        },
        judges: Some(vec![judge(true)]),
        deliverables: Some(vec![Deliverable {
            path: Some("answer".to_string()),
            sha256: Some("c".repeat(64)),
            bytes: Some(1),
        }]),
        calls: Calls {
            steps: Some(2),
            retries: Some(0),
            no_progress_turns: Some(0),
            replans: Some(0),
        },
        tools: Tools {
            offered: Some(ConfigValue::List(vec![ConfigValue::Str(
                "bash".to_string(),
            )])),
            calls: Some(1),
            successes: Some(1),
            errors: Some(0),
            by_name: Some(ConfigValue::map(vec![("bash", ConfigValue::Int(1))])),
            repeated_cycles: Some(0),
        },
        tokens: Tokens {
            prompt: Some(10),
            output: Some(2),
            cached: Some(0),
            uncached: Some(10),
            max_context: Some(10),
        },
        latency: Latency {
            ttft_ms: Some(ConfigValue::List(vec![ConfigValue::Int(1)])),
            e2e_ms: Some(ConfigValue::List(vec![ConfigValue::Int(2)])),
            decode_tokens_per_second: Some(ConfigValue::List(vec![ConfigValue::Int(2)])),
        },
        memory: Memory {
            enabled: Some(true),
            recalls: Some(1),
            atom_reads: Some(vec!["atom:old".to_string()]),
            minted_atoms: Some(vec!["atom:new".to_string()]),
            trajectory_reads: Some(vec![]),
            minted_trajectory: Some("distilled_trajectory:walk".to_string()),
            causal_traces: Some(vec![]),
        },
        process: Process {
            peak_rss_bytes: Some(1),
        },
        provider_cost: NullOr::Null,
        unavailable: Some(vec!["provider_cost".to_string()]),
    }
}

fn config(steps: i64, mind: bool) -> ConfigValue {
    ConfigValue::map(vec![
        (
            "budgets",
            ConfigValue::map(vec![("steps", ConfigValue::Int(steps))]),
        ),
        (
            "judges",
            ConfigValue::List(vec![ConfigValue::Str("j".to_string())]),
        ),
        ("mind_enabled", ConfigValue::Bool(mind)),
        ("sampling", ConfigValue::map(vec![])),
        (
            "tools",
            ConfigValue::List(vec![ConfigValue::Str("bash".to_string())]),
        ),
    ])
}

fn judge(passed: bool) -> JudgeRow {
    JudgeRow {
        id: Some("j".to_string()),
        passed: Some(passed),
        score: Some(ConfigValue::Int(1)),
        receipt_digest: Some("b".repeat(64)),
    }
}

fn trace(read_step: i64, action_step: i64) -> CausalTrace {
    CausalTrace {
        source_id: "atom:old".to_string(),
        read_step,
        action_step,
        artifact: "answer".to_string(),
        judge_id: "j".to_string(),
    }
}

#[test]
fn source_receipt_refuses_a_digest_that_is_not_lowercase_hex() {
    source_receipt(&valid()).unwrap();
    let mut bad = valid();
    bad.harness.source_digest = Some("A".repeat(64));
    let err = source_receipt(&bad).unwrap_err();
    assert!(err.message.contains("SHA-256"), "{}", err.message);
}

#[test]
fn manifest_parity_refuses_a_budget_change() {
    manifest_parity(&[valid(), valid()]).unwrap();
    let mut bad = valid();
    bad.config = config(3, true);
    let err = manifest_parity(&[valid(), bad]).unwrap_err();
    assert!(
        err.message.contains("manifest parity failed"),
        "{}",
        err.message
    );
}

#[test]
fn run_closed_refuses_a_run_that_did_not_complete() {
    run_closed(&valid()).unwrap();
    let mut bad = valid();
    bad.exit.state = Some("timeout".to_string());
    let err = run_closed(&bad).unwrap_err();
    assert!(err.message.contains("did not close"), "{}", err.message);
}

#[test]
fn task_passed_refuses_a_judge_that_did_not_pass() {
    task_passed(&valid()).unwrap();
    let mut bad = valid();
    bad.judges = Some(vec![judge(false)]);
    let err = task_passed(&bad).unwrap_err();
    assert!(err.message.contains("must pass"), "{}", err.message);
}

#[test]
fn telemetry_complete_refuses_a_run_with_no_tool_call() {
    telemetry_complete(&valid()).unwrap();
    let mut bad = valid();
    bad.tools.calls = Some(0);
    let err = telemetry_complete(&bad).unwrap_err();
    assert!(
        err.message.contains("at least one real tool execution"),
        "{}",
        err.message
    );
}

#[test]
fn mind_closed_refuses_a_trajectory_that_does_not_match() {
    mind_closed(&valid()).unwrap();
    let mut bad = valid();
    bad.memory.minted_trajectory = Some("nope".to_string());
    let err = mind_closed(&bad).unwrap_err();
    assert!(err.message.contains("minted trajectory"), "{}", err.message);
}

#[test]
fn final_table_closed_refuses_a_run_that_was_not_live() {
    final_table_closed(&valid()).unwrap();
    let mut bad = valid();
    bad.live = Some(false);
    let err = final_table_closed(&bad).unwrap_err();
    assert!(err.message.contains("inadmissible"), "{}", err.message);
}

#[test]
fn mind_ab_parity_refuses_a_field_other_than_mind_enabled() {
    let mut off = valid();
    off.config = config(2, false);
    mind_ab_parity(&off, &valid()).unwrap();
    let mut bad = valid();
    bad.config = config(3, true);
    let err = mind_ab_parity(&off, &bad).unwrap_err();
    assert!(
        err.message.contains("other than mind availability"),
        "{}",
        err.message
    );
}

#[test]
fn mind_rescue_refuses_a_trace_that_was_not_read_first() {
    let mut off = valid();
    off.config = config(2, false);
    off.exit.state = Some("budget_exhausted".to_string());
    off.judges = Some(vec![judge(false)]);
    let mut on = valid();
    on.memory.causal_traces = Some(vec![trace(1, 2)]);
    mind_rescue(&off, &on).unwrap();
    on.memory.causal_traces = Some(vec![trace(1, 1)]);
    let err = mind_rescue(&off, &on).unwrap_err();
    assert!(err.message.contains("read before"), "{}", err.message);
}
