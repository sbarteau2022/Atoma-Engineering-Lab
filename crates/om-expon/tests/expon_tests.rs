//! Real, non-synthetic verification suite for `om-expon`.
//!
//! Provenance: written in this repository (2026-12-27).

use om_expon::{
    all_plugins, compile_review_sitrep, export_plugin_bundle, graph::scan_determinism,
    run_mutation_audit, AdvisoryIndex, AdvisoryStatus, ExponAstGate, GraphEdgeKind, MutationError,
    MutationRequest, RecurrentGraph, ReviewRequest, SitrepError,
};
use om_ir::digest::Digest32;
use om_warden::{AstGatePort, RefusalClass, WardenPolicyAttestation};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("om-expon-test-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn certified_attestation() -> WardenPolicyAttestation {
    WardenPolicyAttestation {
        brigade_isolated_workspaces: true,
        subagent_shell_denied: true,
        least_privilege_enforced: true,
        cage_active: true,
        cage_backend_tag: "macos-seatbelt".to_string(),
        active_policy_digest: Digest32([1u8; 32]),
    }
}

#[test]
fn recurrent_graph_detects_scc_cycles_slices_and_blast_radius_deterministically() {
    let units = vec![
        (
            "a.rs".to_string(),
            r#"
            extern "C" { fn native_step(); }
            pub fn alpha() { beta(); }
            pub fn beta() { alpha(); native_step(); }
            #[test]
            fn tests_beta() { beta(); }
            "#
            .to_string(),
        ),
        ("b.rs".to_string(), "pub fn leaf() { alpha(); }".to_string()),
    ];
    let g1 = RecurrentGraph::from_rust_units(&units).expect("graph 1");
    let mut rev = units.clone();
    rev.reverse();
    let g2 = RecurrentGraph::from_rust_units(&rev).expect("graph 2");
    assert_eq!(
        g1.digest, g2.digest,
        "graph digest must be order-independent"
    );
    assert_eq!(g1.cycles.len(), 1);
    assert!(g1
        .edges
        .iter()
        .any(|e| e.kind == GraphEdgeKind::RecurrentBackEdge));
    assert!(g1
        .edges
        .iter()
        .any(|e| e.kind == GraphEdgeKind::CrossesBoundary));

    let slice = g1.slice_symbol("alpha", 1).expect("slice alpha");
    assert!(slice.nodes.iter().any(|n| n.name == "beta"));

    let blast = g1.blast_radius(&["a.rs".to_string()]);
    assert!(blast
        .affected_tests
        .iter()
        .any(|t| t.contains("tests_beta")));
    assert!(blast.boundary_crossings >= 1);

    let det = scan_determinism(
        "x.rs",
        "let m: HashMap<u8,u8> = HashMap::new(); v.sort_unstable();",
    );
    assert_eq!(det.len(), 2);
}

#[test]
fn sitrep_fails_closed_and_loud_on_missing_or_stale_advisory_snapshot() {
    let dir = temp_dir("adv");
    let snap = dir.join("advisories.omav");
    let units = vec![("lib.rs".to_string(), "pub fn ok() -> u8 { 1 }".to_string())];

    let req = ReviewRequest {
        objective: "audit clean crate".to_string(),
        scope_label: "test-crate".to_string(),
        snapshot_digest: Digest32([3u8; 32]),
        units: units.clone(),
        lockfile_packages: vec!["sha2".to_string()],
        advisory_snapshot_path: snap.clone(),
        now_unix: 1000,
        max_advisory_age_secs: 60,
        attestation: certified_attestation(),
    };

    // Missing snapshot -> fail closed AND fail loud.
    let err = compile_review_sitrep(&req).expect_err("must fail when missing");
    assert!(matches!(
        err,
        SitrepError::AdvisorySnapshotMissing {
            rule_id: "EX-ADV-MISSING",
            ..
        }
    ));

    // Stale snapshot -> fail closed AND fail loud.
    let stale_idx = AdvisoryIndex {
        generated_unix: 100,
        entries: BTreeMap::new(),
        digest: Digest32([0u8; 32]),
    };
    fs::write(&snap, stale_idx.encode()).expect("write stale");
    let err = compile_review_sitrep(&req).expect_err("must fail when stale");
    assert!(matches!(
        err,
        SitrepError::AdvisorySnapshotStale {
            rule_id: "EX-ADV-STALE",
            ..
        }
    ));

    // Fresh snapshot with advisory hit -> Vulnerable + reduced security score.
    let mut entries = BTreeMap::new();
    entries.insert("vuln-pkg".to_string(), "RUSTSEC-2026-0001".to_string());
    let fresh_idx = AdvisoryIndex {
        generated_unix: 990,
        entries,
        digest: Digest32([0u8; 32]),
    };
    fs::write(&snap, fresh_idx.encode()).expect("write fresh");
    let mut req2 = req.clone();
    req2.lockfile_packages = vec!["vuln-pkg".to_string()];
    let receipt = compile_review_sitrep(&req2).expect("compile");
    assert!(matches!(
        receipt.report.advisory_status,
        AdvisoryStatus::Vulnerable { .. }
    ));
    assert!(!receipt.passes_default_gates(7));
    assert!(receipt.report.security_score <= 8);

    // Clean snapshot + clean code -> Certified.
    req2.lockfile_packages = vec!["sha2".to_string()];
    let clean = compile_review_sitrep(&req2).expect("clean compile");
    assert!(matches!(
        clean.report.advisory_status,
        AdvisoryStatus::Certified { .. }
    ));
    assert!(clean.passes_default_gates(7));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn r15_mutation_audit_requires_matching_review_receipt_and_tracks_survivors() {
    let dir = temp_dir("mut");
    let snap = dir.join("advisories.omav");
    let idx = AdvisoryIndex {
        generated_unix: 1000,
        entries: BTreeMap::new(),
        digest: Digest32([0u8; 32]),
    };
    fs::write(&snap, idx.encode()).expect("write");

    let snap_digest = Digest32([5u8; 32]);
    let other_digest = Digest32([6u8; 32]);
    let src = "pub fn check(a: u32, b: u32) -> bool {\n    a == b\n}\n".to_string();
    let review = compile_review_sitrep(&ReviewRequest {
        objective: "r15 check".to_string(),
        scope_label: "mod.rs".to_string(),
        snapshot_digest: snap_digest,
        units: vec![("mod.rs".to_string(), src.clone())],
        lockfile_packages: vec![],
        advisory_snapshot_path: snap,
        now_unix: 1000,
        max_advisory_age_secs: 60,
        attestation: certified_attestation(),
    })
    .expect("review");

    // Wrong snapshot digest MUST be refused by R15 guard.
    let bad = run_mutation_audit(
        &MutationRequest {
            prior_review: review.clone(),
            snapshot_digest: other_digest,
            target_path: "mod.rs".to_string(),
            target_source: src.clone(),
            target_lines: vec![2],
        },
        |_m, _s| true,
    )
    .expect_err("must reject snapshot mismatch");
    assert!(matches!(bad, MutationError::ReviewSnapshotMismatch { .. }));

    // Matching receipt runs diff-scoped mutant and counts kill/survivor.
    let ok = run_mutation_audit(
        &MutationRequest {
            prior_review: review,
            snapshot_digest: snap_digest,
            target_path: "mod.rs".to_string(),
            target_source: src,
            target_lines: vec![2],
        },
        |_m, patched| patched.contains("!="),
    )
    .expect("mutation run");
    assert_eq!(ok.generated, 1);
    assert_eq!(ok.killed, 1);
    assert!(ok.survived.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn expon_ast_gate_and_plugin_bundle_export_work() {
    let gate = ExponAstGate::new(vec!["bannedword".to_string()]);
    let findings = gate
        .inspect_file(
            Path::new("x.rs"),
            b"pub fn f() { let _ = \"bannedword\"; todo!(); }",
        )
        .expect("inspect");
    assert!(findings
        .iter()
        .any(|f| f.class == RefusalClass::DisallowedToken));
    assert!(findings
        .iter()
        .any(|f| f.class == RefusalClass::TrivialBody));

    let plugins = all_plugins();
    assert_eq!(plugins.len(), 3);
    let names: Vec<&str> = plugins.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        vec!["atoma-interrogate", "atoma-audit", "atoma-brigade"]
    );

    let dir = temp_dir("plugins");
    let count = export_plugin_bundle(&dir).expect("export");
    assert_eq!(count, 12);
    assert!(dir
        .join("atoma-audit/skills/expon-sitrep-review/SKILL.md")
        .is_file());
    let _ = fs::remove_dir_all(&dir);
}
