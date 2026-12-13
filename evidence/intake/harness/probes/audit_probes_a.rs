// Audit probes for IR-C-HAR-01 slice (a). Ours, not source. Each probe passes when the unchanged
// source behaves as the finding named in its comment says (finding ids are those of AUDIT.txt).
// Run by copying this file to tests/ of a byte-identical copy of
// sandbox/harness/research-grade-harness that lives OUTSIDE the repository (the sandbox copy cannot
// build in place, see AUDIT.txt section 2), then:
//   cargo test --locked --test audit_probes_a -- --nocapture --test-threads=1
use rgah::capability::CapabilityGate;
use rgah::energy::EnergyBudget;
use rgah::engine::Engine;
use rgah::gate::{InformationNeed, ResearchRecord, research_gate};
use rgah::judge::{Judge, JudgeKind};
use rgah::mcp_client::McpChild;
use rgah::receipt::ReceiptLog;
use rgah::runbook::{JudgeRef, Packet, PacketStatus, Plan, RetryPolicy, ToolCall};
use rgah::session::{SessionEventKind, SessionLog};
use rgah::sqlite_sink::TelemetrySink;

fn pk(id: &str, deps: &[&str], calls: Vec<ToolCall>) -> Packet {
    Packet {
        id: id.into(),
        task: "t".into(),
        depends_on: deps.iter().map(|s| s.to_string()).collect(),
        declared_context_tokens: 10,
        tool_calls: calls,
        judges: vec![JudgeRef { id: "j".into(), kind: "contains".into() }],
        branch: None,
        retry_policy: RetryPolicy { max_rounds: 2, material_change_required: true },
        status: PacketStatus::Pending,
        attempts: 0,
        judge_joined: false,
    }
}

fn engine() -> Engine {
    let mut e = Engine::new();
    e.register_judge(Judge { id: "j".into(), kind: JudgeKind::Contains { needle: "x".into() } });
    e
}

fn tmp_db(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("rgah-audit-probe-{}-{}.sqlite3", std::process::id(), tag));
    let _ = std::fs::remove_file(&p);
    p
}

// H8: two escalated parents of one child count the child as skipped twice, the "all packets
// accounted for" test fires early, and an independent packet that was never tried is marked Skipped.
#[test]
fn probe_h8_diamond_skips_unrun_packet() {
    let mut plan = Plan {
        id: "p".into(),
        objective: "o".into(),
        packets: vec![pk("A", &[], vec![]), pk("B", &[], vec![]), pk("C", &["A", "B"], vec![]), pk("D", &[], vec![])],
    };
    let mut receipts = ReceiptLog::default();
    let mut budget = EnergyBudget::new(10.0);
    let r = engine().run_sequential(&mut plan, &mut receipts, &mut budget);
    println!("H8 escalated={:?} skipped={:?} receipts={}", r.escalated, r.skipped, receipts.entries.len());
    assert_eq!(r.escalated, vec!["A".to_string(), "B".to_string()]);
    assert_eq!(r.skipped, vec!["C".to_string(), "C".to_string(), "D".to_string()]);
    assert_eq!(receipts.entries.len(), 2);
    assert_eq!(plan.packets[3].attempts, 0);
}

// H9: after a failure in run_parallel the dependent stays Pending and is in no report list.
#[test]
fn probe_h9_parallel_dependent_unreported() {
    let mut plan = Plan {
        id: "p".into(),
        objective: "o".into(),
        packets: vec![pk("a", &[], vec![]), pk("b", &["a"], vec![])],
    };
    let mut receipts = ReceiptLog::default();
    let mut budget = EnergyBudget::new(10.0);
    let r = engine().run_parallel(&mut plan, &mut receipts, &mut budget);
    println!("H9 failed={:?} skipped={:?} passed={:?} escalated={:?} b_status={:?}", r.failed, r.skipped, r.passed, r.escalated, plan.packets[1].status);
    assert_eq!(r.failed, vec!["a".to_string()]);
    assert!(r.skipped.is_empty() && r.passed.is_empty() && r.escalated.is_empty());
    assert_eq!(plan.packets[1].status, PacketStatus::Pending);
}

// H9 (sequential form): only direct dependents of an escalated packet are marked Skipped; a packet
// two steps below stays Pending and is in no report list.
#[test]
fn probe_h9_sequential_transitive_dependent_unreported() {
    let mut plan = Plan {
        id: "p".into(),
        objective: "o".into(),
        packets: vec![pk("A", &[], vec![]), pk("B", &["A"], vec![]), pk("C", &["B"], vec![])],
    };
    let mut receipts = ReceiptLog::default();
    let mut budget = EnergyBudget::new(10.0);
    let r = engine().run_sequential(&mut plan, &mut receipts, &mut budget);
    println!("H9 sequential escalated={:?} skipped={:?} c_status={:?}", r.escalated, r.skipped, plan.packets[2].status);
    assert_eq!(r.escalated, vec!["A".to_string()]);
    assert_eq!(r.skipped, vec!["B".to_string()]);
    assert_eq!(plan.packets[2].status, PacketStatus::Pending);
}

// H10: a gate denial is retried identically (attempt 2), the failed attempt 1 has no receipt in the
// ReceiptLog (the sink holds both verdicts). Uses the source's own stand-in
// child (/usr/bin/true), which the gate denial never reaches.
#[test]
fn probe_h10_identical_retry_and_missing_fail_receipt() {
    let gate = CapabilityGate::from_manifest("[]").expect("empty manifest loads");
    let mut plan = Plan {
        id: "p".into(),
        objective: "o".into(),
        packets: vec![pk("a", &[], vec![ToolCall { tool: "map.query".into(), args_json: "{}".into(), declared: true }])],
    };
    let mut receipts = ReceiptLog::default();
    let mut budget = EnergyBudget::new(10.0);
    let db = tmp_db("h10");
    let mut sink = TelemetrySink::open(&db).expect("open");
    let mut mcp = McpChild::spawn("/usr/bin/true", "/tmp").expect("spawn");
    let r = engine().run_sequential_n3(&mut plan, &mut receipts, &mut budget, &mut mcp, &mut sink, &gate, "s");
    mcp.close();
    let ev = sink.replay_from(0).unwrap();
    let kinds: Vec<String> = ev.iter().map(|e| format!("{}:{}:{}", e.kind, e.packet_id, e.outcome)).collect();
    println!("H10 escalated={:?} attempts={} receipts={:?} sink={:?}", r.escalated, plan.packets[0].attempts, receipts.entries.iter().map(|x| (x.attempt, x.outcome.clone())).collect::<Vec<_>>(), kinds);
    assert_eq!(plan.packets[0].attempts, 2);
    assert_eq!(receipts.entries.len(), 1);
    assert_eq!((receipts.entries[0].attempt, receipts.entries[0].outcome.as_str()), (2, "ESCALATE"));
    assert_eq!(ev.iter().filter(|e| e.kind == "verdict").count(), 2);
    let _ = std::fs::remove_file(&db);
}

// H14: the session hash has no field separators.
#[test]
fn probe_h14_session_hash_ambiguity() {
    let mut a = SessionLog::new("s");
    let mut b = SessionLog::new("s");
    let ha = a.append("Fork", SessionEventKind::Fork, "", 1).event_hash.clone();
    let hb = b.append("", SessionEventKind::Fork, "Fork", 2).event_hash.clone();
    println!("H14 {} {}", ha, hb);
    assert_eq!(ha, hb);
    assert!(a.verify_chain().is_none() && b.verify_chain().is_none());
}

// H15: the sink payload is "|"-joined with no escaping; two different calls give one event hash.
#[test]
fn probe_h15_sink_payload_ambiguity() {
    let da = tmp_db("h15a");
    let db = tmp_db("h15b");
    let mut sa = TelemetrySink::open(&da).unwrap();
    let mut sb = TelemetrySink::open(&db).unwrap();
    sa.record_call("k", "a|b", "c", 5, true, None).unwrap();
    sb.record_call("k", "a", "b|c", 5, true, None).unwrap();
    let ea = sa.replay_from(0).unwrap();
    let eb = sb.replay_from(0).unwrap();
    println!("H15 {} {} tools={:?} {:?}", ea[0].event_hash, eb[0].event_hash, ea[0].tool, eb[0].tool);
    assert_ne!(ea[0].tool, eb[0].tool);
    assert_eq!(ea[0].event_hash, eb[0].event_hash);
    assert!(sa.verify().is_ok() && sb.verify().is_ok());
    let _ = (std::fs::remove_file(&da), std::fs::remove_file(&db));
}

// H17: an empty idempotency key can be used once only (the lookup is skipped, the unique index is not).
#[test]
fn probe_h17_empty_key_once_only() {
    let dc = tmp_db("h17");
    let mut sc = TelemetrySink::open(&dc).unwrap();
    sc.record_verdict("", "p", "PASS", "j").unwrap();
    let second = sc.record_verdict("", "p2", "PASS", "j");
    println!("H17 second empty-key insert: {:?}", second);
    assert!(second.is_err());
    // same key, different payload: the second write is dropped and the first seq is returned
    let a = sc.record_verdict("k", "p3", "PASS", "j").unwrap();
    let b = sc.record_verdict("k", "p3", "FAIL", "j").unwrap();
    let ev = sc.replay_from(0).unwrap();
    println!("H17 same key twice: seq {} then {}; stored outcome of seq {} = {}", a, b, a, ev[a as usize].outcome);
    assert_eq!(a, b);
    assert_eq!(ev[a as usize].outcome, "PASS");
    let _ = std::fs::remove_file(&dc);
}

// H15: tampering with a column the hash does not cover (ok, on a verdict row) is not detected.
#[test]
fn probe_h15_uncovered_columns() {
    let d = tmp_db("h15c");
    let mut s = TelemetrySink::open(&d).unwrap();
    s.record_verdict("v", "p", "FAIL", "j").unwrap();
    s.close().unwrap();
    {
        let c = rusqlite::Connection::open(&d).unwrap();
        c.execute("UPDATE events SET ok = 1, dt_ns = 99, idempotency_key = 'other'", []).unwrap();
    }
    let s2 = TelemetrySink::open(&d).unwrap();
    let v = s2.verify();
    let e = s2.replay_from(0).unwrap();
    println!("H15 columns verify={:?} ok={} dt_ns={}", v, e[0].ok, e[0].dt_ns);
    assert_eq!(v, Ok(1));
    assert!(e[0].ok && e[0].dt_ns == 99);
    let _ = std::fs::remove_file(&d);
}

// H21: the refusal text of research_gate always opens with a coverage line, even when coverage is fine.
#[test]
fn probe_h21_gate_message_misleads() {
    let mut log = SessionLog::new("s");
    log.append("w", SessionEventKind::ContextInject, "x", 1);
    let need = InformationNeed { packet_id: "p".into(), required_terms: vec!["alpha".into()], min_depth: 1 };
    let rec = ResearchRecord { packet_id: "p".into(), covered_terms: vec![], depth_reached: 3, rag_coverage: 0.95 };
    let err = research_gate(&log, &need, &[rec], 0.8).unwrap_err();
    println!("H21 {:?}", err);
    assert_eq!(err[0], "coverage 0.95 < theta 0.80");
}

// H16: a log cut short still verifies: nothing records how many events there should be.
#[test]
fn probe_h16_truncated_tail_verifies() {
    let mut log = SessionLog::new("s");
    for i in 0..4 {
        log.append("w", SessionEventKind::ToolCall, &format!("{}", i), i);
    }
    log.events.truncate(2);
    println!("H16 events={} verify_chain={:?}", log.events.len(), log.verify_chain());
    assert_eq!(log.verify_chain(), None);
}
