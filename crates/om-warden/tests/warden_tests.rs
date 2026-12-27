//! Real, non-synthetic verification suite for `om-warden`.
//!
//! Provenance: written in this repository (2026-12-27).

use ed25519_dalek::{Signer, SigningKey};
use om_warden::{
    AstFinding, AstGatePort, AuditEvent, CageError, CageState, EscalationOutcome,
    EscalationTracker, EscalationTrigger, LockdownSeal, LogError, OperatorUnlockRequest,
    PolicyError, RefusalClass, SessionKeys, TrustedRefKind, TrustedRefPolicy, Warden, WardenLog,
    WatchdogConfig, WatchdogHandle, WatchdogTarget,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("om-warden-test-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn test_keys() -> (SigningKey, SessionKeys) {
    let sk = SigningKey::from_bytes(&[7u8; 32]);
    let vk = sk.verifying_key();
    let keys = SessionKeys {
        session_hmac_key: [42u8; 32],
        operator_verify_key: vk,
    };
    (sk, keys)
}

struct ContentGate;

impl AstGatePort for ContentGate {
    fn inspect_file(&self, path: &Path, bytes: &[u8]) -> Result<Vec<AstFinding>, String> {
        let text = String::from_utf8_lossy(bytes);
        let mut out = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if line.contains("todo!()") {
                out.push(AstFinding {
                    class: RefusalClass::TrivialBody,
                    path: path.to_string_lossy().to_string(),
                    line: (i + 1) as u32,
                    detail: "unfinished body macro".to_string(),
                });
            }
            if line.contains("SECRET_TOKEN_LEAK") {
                out.push(AstFinding {
                    class: RefusalClass::SecretOrPii,
                    path: path.to_string_lossy().to_string(),
                    line: (i + 1) as u32,
                    detail: "credential literal detected".to_string(),
                });
            }
            if line.contains("SYNTAX_BROKEN") {
                out.push(AstFinding {
                    class: RefusalClass::SyntaxIncomplete,
                    path: path.to_string_lossy().to_string(),
                    line: (i + 1) as u32,
                    detail: "incomplete syntax".to_string(),
                });
            }
        }
        Ok(out)
    }
}

#[test]
fn framed_log_recovers_torn_tail_and_rejects_committed_tamper() {
    let dir = temp_dir("log");
    let log_path = dir.join("warden.log");
    let key = [9u8; 32];

    let (mut log, _) = WardenLog::open(log_path.clone(), key).expect("open");
    log.append(AuditEvent::TrustedRefChecked {
        subject: "om-dag::Store".to_string(),
        digest: om_ir::digest::Digest32([1u8; 32]),
        ok: true,
    })
    .expect("append 1");
    log.append(AuditEvent::TrustedRefChecked {
        subject: "CodeGraph".to_string(),
        digest: om_ir::digest::Digest32([2u8; 32]),
        ok: true,
    })
    .expect("append 2");

    // Simulate a mid-write crash by appending a partial final frame.
    let mut f = OpenOptions::new()
        .append(true)
        .open(&log_path)
        .expect("reopen");
    f.write_all(b"OMWD\x01\x40\x00\x00\x00partial")
        .expect("write torn tail");
    f.sync_all().expect("sync");
    drop(f);

    let (_recovered, outcome) = WardenLog::open(log_path.clone(), key).expect("recover torn tail");
    assert!(outcome.torn_bytes_discarded > 0);
    assert!(outcome
        .frames
        .iter()
        .any(|fr| matches!(fr.event, AuditEvent::TornTailTruncated { .. })));

    // Now corrupt a byte inside the committed first frame -> MUST fail loud as Tamper.
    let mut bytes = fs::read(&log_path).expect("read");
    bytes[55] ^= 0xFF;
    fs::write(&log_path, &bytes).expect("write tamper");
    let err = WardenLog::open(log_path, key)
        .err()
        .expect("must reject tamper");
    assert!(matches!(err, LogError::Tamper { .. }), "got {err:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn trusted_ref_policy_enforces_keyed_envelope_on_all_three_subjects() {
    let dir = temp_dir("tref");
    let mut policy = TrustedRefPolicy::new([13u8; 32]);

    for (kind, name) in [
        (TrustedRefKind::OmDagStore, "dag.store"),
        (TrustedRefKind::CodeGraph, "code.graph"),
        (TrustedRefKind::IntelCalibrationStore, "intel.calib"),
    ] {
        let path = dir.join(name);
        let data = format!("real-bytes-for-{name}").into_bytes();
        fs::write(&path, &data).expect("write");
        let rec = policy.register_bytes(kind, path.clone(), &data, 1);
        assert!(policy.verify_on_disk(kind, &path).is_ok());

        // Tamper on disk -> loud mismatch naming SV-7b.
        fs::write(&path, b"tampered").expect("tamper");
        let err = policy.verify_on_disk(kind, &path).expect_err("must reject");
        assert!(matches!(
            err,
            PolicyError::TrustedRefMismatch {
                rule_id: "SV-7b",
                ..
            }
        ));

        // Tamper HMAC tag -> loud bad tag naming SV-7b.
        let mut forged = rec.clone();
        forged.tag[0] ^= 0xAA;
        let err = policy
            .verify_bytes(&forged, &data)
            .expect_err("must reject forged tag");
        assert!(matches!(
            err,
            PolicyError::TrustedRefBadTag {
                rule_id: "SV-7b",
                ..
            }
        ));
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn verify_disjoint_roots_blocks_overlap_ancestor_descendant_and_symlink() {
    let dir = temp_dir("disjoint");
    let forbidden = dir.join("warden_state");
    let nested = forbidden.join("keys");
    let sibling = dir.join("workspace");
    let link = sibling.join("sneaky_link");
    fs::create_dir_all(&nested).expect("nested");
    fs::create_dir_all(&sibling).expect("sibling");
    std::os::unix::fs::symlink(&forbidden, &link).expect("symlink");

    assert!(om_warden::policy::verify_disjoint_roots(
        std::slice::from_ref(&forbidden),
        std::slice::from_ref(&sibling)
    )
    .is_ok());
    assert!(om_warden::policy::verify_disjoint_roots(
        std::slice::from_ref(&forbidden),
        std::slice::from_ref(&forbidden)
    )
    .is_err());
    assert!(
        om_warden::policy::verify_disjoint_roots(std::slice::from_ref(&forbidden), &[nested])
            .is_err()
    );
    assert!(om_warden::policy::verify_disjoint_roots(
        std::slice::from_ref(&forbidden),
        std::slice::from_ref(&dir)
    )
    .is_err());
    assert!(om_warden::policy::verify_disjoint_roots(&[forbidden], &[link]).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn escalation_thresholds_match_exact_contract() {
    // 1. Incomplete syntax never accrues strikes.
    let mut t = EscalationTracker::new();
    for _ in 0..10 {
        assert!(matches!(
            t.record_refusal("a1", RefusalClass::SyntaxIncomplete, "lib.rs"),
            EscalationOutcome::GateRefused { .. }
        ));
    }

    // 2. Category A: 2 consecutive identical (rule_id, path) -> Locked.
    let mut t = EscalationTracker::new();
    assert!(matches!(
        t.record_refusal("a1", RefusalClass::TrivialBody, "x.rs"),
        EscalationOutcome::GateRefused { .. }
    ));
    assert!(matches!(
        t.record_refusal("a1", RefusalClass::TrivialBody, "x.rs"),
        EscalationOutcome::EscalateToLockdown(EscalationTrigger::ConsecutiveRepeat {
            count: 2,
            ..
        })
    ));

    // 3. Alternating probe-and-fix loop (5 total Category A in 20 actions) -> ProbeCeiling!
    let mut t = EscalationTracker::new();
    for i in 0..4 {
        let p = format!("f{i}.rs");
        assert!(matches!(
            t.record_refusal("a1", RefusalClass::TrivialBody, &p),
            EscalationOutcome::GateRefused { .. }
        ));
        assert_eq!(t.record_clean("a1"), EscalationOutcome::RefusalRemediated);
    }
    assert!(matches!(
        t.record_refusal("a1", RefusalClass::TrivialBody, "f4.rs"),
        EscalationOutcome::EscalateToLockdown(EscalationTrigger::ProbeCeiling { count: 5, .. })
    ));

    // 4. Rotating brigade subagents cannot dodge run-level Category B limit (2 in 10).
    let mut t = EscalationTracker::new();
    assert!(matches!(
        t.record_refusal("sub-1", RefusalClass::SecretOrPii, "a.rs"),
        EscalationOutcome::GateRefused { .. }
    ));
    assert_eq!(
        t.record_clean("sub-1"),
        EscalationOutcome::RefusalRemediated
    );
    assert!(matches!(
        t.record_refusal("sub-2", RefusalClass::SecretOrPii, "b.rs"),
        EscalationOutcome::EscalateToLockdown(EscalationTrigger::CategoryBHit { count: 2, .. })
    ));
}

#[test]
fn lockdown_and_split_ed25519_owner_only_unlock_ceremony() {
    let dir = temp_dir("unlock");
    let state_root = dir.join("warden_state");
    let (sk, keys) = test_keys();
    let wrong_sk = SigningKey::from_bytes(&[99u8; 32]);
    let warden = Warden::open(
        state_root.clone(),
        keys.clone(),
        "macos-seatbelt".to_string(),
    )
    .expect("open");
    let gate = ContentGate;

    // Trigger lockdown via Category B twice.
    assert!(matches!(
        warden.check_post_write("sub-1", Path::new("a.rs"), b"SECRET_TOKEN_LEAK", &gate),
        Err(CageError::GateRefused { .. })
    ));
    let seal_digest =
        match warden.check_post_write("sub-1", Path::new("a.rs"), b"SECRET_TOKEN_LEAK", &gate) {
            Err(CageError::CageLocked { seal_digest, .. }) => seal_digest,
            other => panic!("expected CageLocked, got {other:?}"),
        };
    assert!(matches!(warden.state(), CageState::Locked { .. }));
    assert!(!warden.policy_attestation().is_certified());

    // Wrong key MUST fail closed.
    let reason = "reviewed false positive".to_string();
    let msg = LockdownSeal::unlock_message(&seal_digest, &reason);
    let bad_sig = wrong_sk.sign(&msg);
    assert!(warden
        .unlock_with_operator_signature(OperatorUnlockRequest {
            seal_digest,
            reason: reason.clone(),
            signature: bad_sig,
        })
        .is_err());
    assert!(matches!(warden.state(), CageState::Locked { .. }));

    // Valid offline Ed25519 signature unlocks and preserves lockdown history.
    let good_sig = sk.sign(&msg);
    let receipt = warden
        .unlock_with_operator_signature(OperatorUnlockRequest {
            seal_digest,
            reason,
            signature: good_sig,
        })
        .expect("unlock succeeds");
    assert_eq!(receipt.seal_digest, seal_digest);
    assert_eq!(warden.state(), CageState::Active);

    let (_log, outcome) =
        WardenLog::open(state_root.join("warden.log"), keys.session_hmac_key).expect("verify log");
    assert!(outcome
        .frames
        .iter()
        .any(|f| matches!(f.event, AuditEvent::LockdownSealed { .. })));
    assert!(outcome
        .frames
        .iter()
        .any(|f| matches!(f.event, AuditEvent::OperatorRecovery { .. })));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn watchdog_aggregates_ticks_and_locks_on_file_drift() {
    let dir = temp_dir("watchdog");
    let state_root = dir.join("warden_state");
    let target_file = dir.join("policy.bin");
    fs::write(&target_file, b"initial-policy-bytes").expect("write target");
    let target = WatchdogTarget::pin("policy", target_file.clone()).expect("pin");
    let (_sk, keys) = test_keys();
    let warden = Warden::open(
        state_root.clone(),
        keys.clone(),
        "macos-seatbelt".to_string(),
    )
    .expect("open");

    let wd = WatchdogHandle::start(
        warden.clone(),
        WatchdogConfig {
            tick_interval: Duration::from_millis(15),
            summary_every_ticks: 4,
            targets: vec![target],
        },
    );
    std::thread::sleep(Duration::from_millis(90));
    assert_eq!(warden.state(), CageState::Active);

    // Tamper with the pinned target file -> watchdog must lock.
    fs::write(&target_file, b"drifted-policy-bytes").expect("drift");
    std::thread::sleep(Duration::from_millis(100));
    wd.stop();

    assert!(matches!(warden.state(), CageState::Locked { .. }));
    let (_log, outcome) =
        WardenLog::open(state_root.join("warden.log"), keys.session_hmac_key).expect("log");
    let summary_count = outcome
        .frames
        .iter()
        .filter(|f| matches!(f.event, AuditEvent::WatchdogSummary(_)))
        .count();
    assert!(
        summary_count >= 1,
        "expected aggregated WatchdogSummary frame(s)"
    );
    let _ = fs::remove_dir_all(&dir);
}
