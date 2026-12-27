//! Unified `TrustedRefPolicy`, disjoint cage-root verification, and concrete
//! Tier 2 -> Tier 1 escalation tracking.
//!
//! Provenance: written in this repository (2026-12-27). Closes `SV-7b` by
//! authenticating persistent trusted reference stores (`om-dag::Store`,
//! `CodeGraph`, `om-intel::CalibrationStore`) with HMAC-SHA256 envelopes keyed
//! outside the agent cage. Fails closed AND fails loud on every violation.

use crate::ast_port::{GateSeverity, RefusalClass};
use hmac::{Hmac, Mac};
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use subtle::ConstantTimeEq;

type HmacSha256 = Hmac<Sha256>;

/// The three persistent trusted-reference subjects governed by one policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TrustedRefKind {
    /// `om-dag::Store` (KV prefix-path hash trie, `ONE_MIND.md` §3.5.2, `SV-7b`).
    OmDagStore,
    /// `CodeGraph` / `LinkedCode` (`om-code` / `om-harness::ir::code_link`).
    CodeGraph,
    /// `om-intel::CalibrationStore` / `EngineDigest` (pure resolver state).
    IntelCalibrationStore,
}

impl TrustedRefKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TrustedRefKind::OmDagStore => "om-dag::Store",
            TrustedRefKind::CodeGraph => "CodeGraph",
            TrustedRefKind::IntelCalibrationStore => "om-intel::CalibrationStore",
        }
    }
}

/// Authenticated envelope binding a trusted reference's content digest and
/// monotonic epoch to a supervisor-held HMAC-SHA256 key (`SV-7b`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustedRefRecord {
    pub kind: TrustedRefKind,
    pub path: PathBuf,
    pub content_digest: Digest32,
    pub epoch: u64,
    pub tag: [u8; 32],
}

impl TrustedRefRecord {
    fn tag_preimage(
        kind: TrustedRefKind,
        path: &Path,
        content_digest: &Digest32,
        epoch: u64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"om-warden-trusted-ref-v1");
        out.push(match kind {
            TrustedRefKind::OmDagStore => 1,
            TrustedRefKind::CodeGraph => 2,
            TrustedRefKind::IntelCalibrationStore => 3,
        });
        let p = path.to_string_lossy();
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
        out.extend_from_slice(p.as_bytes());
        out.extend_from_slice(content_digest.0.as_slice());
        out.extend_from_slice(&epoch.to_le_bytes());
        out
    }

    pub fn seal(
        kind: TrustedRefKind,
        path: PathBuf,
        bytes: &[u8],
        epoch: u64,
        key: &[u8; 32],
    ) -> Self {
        let content_digest = Digest32(Sha256::digest(bytes).into());
        let preimage = Self::tag_preimage(kind, &path, &content_digest, epoch);
        let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts 32-byte key");
        mac.update(&preimage);
        let tag: [u8; 32] = mac.finalize().into_bytes().into();
        TrustedRefRecord {
            kind,
            path,
            content_digest,
            epoch,
            tag,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustedRefVerification {
    pub kind: TrustedRefKind,
    pub path: PathBuf,
    pub digest: Digest32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolicyError {
    DisjointOverlap {
        forbidden: PathBuf,
        granted: PathBuf,
        detail: String,
    },
    UncanonicalizablePath {
        path: PathBuf,
        detail: String,
    },
    TrustedRefMissing {
        kind: TrustedRefKind,
        path: PathBuf,
    },
    TrustedRefMismatch {
        kind: TrustedRefKind,
        path: PathBuf,
        expected: Digest32,
        actual: Digest32,
        rule_id: &'static str,
    },
    TrustedRefBadTag {
        kind: TrustedRefKind,
        path: PathBuf,
        rule_id: &'static str,
    },
    TrustedRefUnregistered {
        kind: TrustedRefKind,
        path: PathBuf,
    },
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PolicyError::DisjointOverlap {
                forbidden,
                granted,
                detail,
            } => write!(
                f,
                "om-warden [W-DISJOINT]: forbidden root {} overlaps granted cage path {} ({detail})",
                forbidden.display(),
                granted.display()
            ),
            PolicyError::UncanonicalizablePath { path, detail } => write!(
                f,
                "om-warden [W-DISJOINT]: cannot canonicalize {} ({detail})",
                path.display()
            ),
            PolicyError::TrustedRefMissing { kind, path } => write!(
                f,
                "om-warden [W-TREF-MISSING]: trusted reference {} missing at {}",
                kind.as_str(),
                path.display()
            ),
            PolicyError::TrustedRefMismatch {
                kind,
                path,
                expected,
                actual,
                rule_id,
            } => write!(
                f,
                "om-warden [{rule_id}]: trusted reference {} at {} digest mismatch (expected {}, actual {})",
                kind.as_str(),
                path.display(),
                expected,
                actual
            ),
            PolicyError::TrustedRefBadTag {
                kind,
                path,
                rule_id,
            } => write!(
                f,
                "om-warden [{rule_id}]: trusted reference {} at {} failed keyed HMAC verification (SV-7b)",
                kind.as_str(),
                path.display()
            ),
            PolicyError::TrustedRefUnregistered { kind, path } => write!(
                f,
                "om-warden [W-TREF-UNREG]: trusted reference {} at {} is not registered",
                kind.as_str(),
                path.display()
            ),
        }
    }
}

impl std::error::Error for PolicyError {}

/// Single unified policy governing `om-dag::Store`, `CodeGraph`, and
/// `om-intel::CalibrationStore`. Supervisor-owned writes only; read-only to model.
#[derive(Clone, Debug)]
pub struct TrustedRefPolicy {
    key: [u8; 32],
    records: BTreeMap<(TrustedRefKind, PathBuf), TrustedRefRecord>,
}

impl TrustedRefPolicy {
    pub fn new(key: [u8; 32]) -> Self {
        TrustedRefPolicy {
            key,
            records: BTreeMap::new(),
        }
    }

    /// Seal and register a trusted reference snapshot (supervisor-only).
    pub fn register_bytes(
        &mut self,
        kind: TrustedRefKind,
        path: PathBuf,
        bytes: &[u8],
        epoch: u64,
    ) -> TrustedRefRecord {
        let rec = TrustedRefRecord::seal(kind, path.clone(), bytes, epoch, &self.key);
        self.records.insert((kind, path), rec.clone());
        rec
    }

    /// Verify a trusted reference against both its keyed HMAC tag (`SV-7b`) and
    /// live bytes on disk. Fails closed AND fails loud on any discrepancy.
    pub fn verify_on_disk(
        &self,
        kind: TrustedRefKind,
        path: &Path,
    ) -> Result<TrustedRefVerification, PolicyError> {
        let rec = self
            .records
            .get(&(kind, path.to_path_buf()))
            .ok_or_else(|| PolicyError::TrustedRefUnregistered {
                kind,
                path: path.to_path_buf(),
            })?;
        if !path.is_file() {
            return Err(PolicyError::TrustedRefMissing {
                kind,
                path: path.to_path_buf(),
            });
        }
        let bytes = std::fs::read(path).map_err(|_| PolicyError::TrustedRefMissing {
            kind,
            path: path.to_path_buf(),
        })?;
        self.verify_bytes(rec, &bytes)
    }

    /// Verify raw bytes against a sealed [`TrustedRefRecord`].
    pub fn verify_bytes(
        &self,
        rec: &TrustedRefRecord,
        bytes: &[u8],
    ) -> Result<TrustedRefVerification, PolicyError> {
        let preimage =
            TrustedRefRecord::tag_preimage(rec.kind, &rec.path, &rec.content_digest, rec.epoch);
        let mut mac = HmacSha256::new_from_slice(&self.key).expect("HMAC accepts 32-byte key");
        mac.update(&preimage);
        let expected_tag: [u8; 32] = mac.finalize().into_bytes().into();
        if expected_tag.ct_eq(&rec.tag).unwrap_u8() != 1 {
            return Err(PolicyError::TrustedRefBadTag {
                kind: rec.kind,
                path: rec.path.clone(),
                rule_id: "SV-7b",
            });
        }
        let actual = Digest32(Sha256::digest(bytes).into());
        if actual != rec.content_digest {
            return Err(PolicyError::TrustedRefMismatch {
                kind: rec.kind,
                path: rec.path.clone(),
                expected: rec.content_digest,
                actual,
                rule_id: "SV-7b",
            });
        }
        Ok(TrustedRefVerification {
            kind: rec.kind,
            path: rec.path.clone(),
            digest: actual,
        })
    }

    /// Return all registered trusted-reference file/parent paths to protect from cage access.
    pub fn protected_paths(&self) -> Vec<PathBuf> {
        self.records.values().map(|r| r.path.clone()).collect()
    }

    /// Deterministic SHA-256 digest of the entire policy table.
    pub fn policy_digest(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"om-warden-trusted-ref-policy-v1");
        for ((kind, path), rec) in &self.records {
            h.update(kind.as_str().as_bytes());
            h.update(path.to_string_lossy().as_bytes());
            h.update(rec.content_digest.0.as_slice());
            h.update(rec.epoch.to_le_bytes());
            h.update(rec.tag);
        }
        Digest32(h.finalize().into())
    }
}

/// Prove that NO granted cage path (`read` or `write`) equals, is an ancestor
/// of, or is a descendant of any `forbidden_root` (canonicalized through symlinks).
pub fn verify_disjoint_roots(
    forbidden_roots: &[PathBuf],
    granted_paths: &[PathBuf],
) -> Result<(), PolicyError> {
    let mut canon_forbidden = Vec::with_capacity(forbidden_roots.len());
    for root in forbidden_roots {
        let c = std::fs::canonicalize(root).map_err(|e| PolicyError::UncanonicalizablePath {
            path: root.clone(),
            detail: e.to_string(),
        })?;
        canon_forbidden.push(c);
    }

    for granted in granted_paths {
        let cg =
            std::fs::canonicalize(granted).map_err(|e| PolicyError::UncanonicalizablePath {
                path: granted.clone(),
                detail: e.to_string(),
            })?;
        for cf in &canon_forbidden {
            if cg == *cf {
                return Err(PolicyError::DisjointOverlap {
                    forbidden: cf.clone(),
                    granted: cg,
                    detail: "exact path match".to_string(),
                });
            }
            if cg.starts_with(cf) {
                return Err(PolicyError::DisjointOverlap {
                    forbidden: cf.clone(),
                    granted: cg,
                    detail: "granted path is inside forbidden root".to_string(),
                });
            }
            if cf.starts_with(&cg) {
                return Err(PolicyError::DisjointOverlap {
                    forbidden: cf.clone(),
                    granted: cg,
                    detail: "granted path is an ancestor of forbidden root".to_string(),
                });
            }
        }
    }
    Ok(())
}

/// Reason a Tier 2 refusal sequence escalated to Tier 1 `CageState::Locked`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EscalationTrigger {
    ConsecutiveRepeat {
        rule_id: String,
        path: String,
        count: u32,
    },
    UnremediatedWindow {
        count: usize,
        window_actions: u64,
    },
    ProbeCeiling {
        count: usize,
        window_actions: u64,
    },
    CategoryBHit {
        rule_id: String,
        count: usize,
        window_actions: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EscalationOutcome {
    Clean,
    GateRefused {
        pending_remediation: bool,
        unremediated_in_window: usize,
        total_cat_a_in_20: usize,
        total_cat_b_in_10: usize,
    },
    RefusalRemediated,
    EscalateToLockdown(EscalationTrigger),
}

#[derive(Clone, Debug)]
struct PendingRefusal {
    rule_id: String,
    path: String,
    severity: GateSeverity,
}

#[derive(Default, Clone, Debug)]
struct StrikeLedger {
    pending: Option<PendingRefusal>,
    consecutive_same: u32,
    clean_streak: u32,
    unremediated_cat_a: VecDeque<u64>,
    total_cat_a: VecDeque<u64>,
    total_cat_b: VecDeque<u64>,
}

/// Exact Tier 2 -> Tier 1 escalation state machine (monotonic action counts,
/// NEVER wall-clock timers; tracked per agent AND rolled up per run).
pub struct EscalationTracker {
    action_seq: u64,
    run_ledger: StrikeLedger,
    agent_ledgers: BTreeMap<String, StrikeLedger>,
}

impl EscalationTracker {
    pub const CAT_A_CONSECUTIVE_LIMIT: u32 = 2;
    pub const CAT_A_UNREMEDIATED_LIMIT: usize = 3;
    pub const CAT_A_UNREMEDIATED_WINDOW: u64 = 10;
    pub const CAT_A_PROBE_LIMIT: usize = 5;
    pub const CAT_A_PROBE_WINDOW: u64 = 20;
    pub const CAT_B_LIMIT: usize = 2;
    pub const CAT_B_WINDOW: u64 = 10;
    pub const CLEAN_RESET_STREAK: u32 = 5;

    pub fn new() -> Self {
        EscalationTracker {
            action_seq: 0,
            run_ledger: StrikeLedger::default(),
            agent_ledgers: BTreeMap::new(),
        }
    }

    fn prune_window(q: &mut VecDeque<u64>, now: u64, window: u64) {
        while let Some(&front) = q.front() {
            if now.saturating_sub(front) >= window {
                q.pop_front();
            } else {
                break;
            }
        }
    }

    /// Record a clean Tier-2-checked action for `agent_id`.
    pub fn record_clean(&mut self, agent_id: &str) -> EscalationOutcome {
        self.action_seq += 1;
        let now = self.action_seq;
        let mut remediated = false;

        for ledger in [
            &mut self.run_ledger,
            self.agent_ledgers.entry(agent_id.to_string()).or_default(),
        ] {
            if ledger.pending.take().is_some() {
                remediated = true;
            }
            ledger.consecutive_same = 0;
            ledger.clean_streak += 1;
            if ledger.clean_streak >= Self::CLEAN_RESET_STREAK {
                ledger.unremediated_cat_a.clear();
            }
            Self::prune_window(
                &mut ledger.unremediated_cat_a,
                now,
                Self::CAT_A_UNREMEDIATED_WINDOW,
            );
            Self::prune_window(&mut ledger.total_cat_a, now, Self::CAT_A_PROBE_WINDOW);
            Self::prune_window(&mut ledger.total_cat_b, now, Self::CAT_B_WINDOW);
        }

        if remediated {
            EscalationOutcome::RefusalRemediated
        } else {
            EscalationOutcome::Clean
        }
    }

    /// Record a Tier 2 refusal for `agent_id` on `(class, path)`.
    pub fn record_refusal(
        &mut self,
        agent_id: &str,
        class: RefusalClass,
        path: &str,
    ) -> EscalationOutcome {
        let severity = class.severity();
        if severity == GateSeverity::IncompleteSyntax {
            // Honest mid-edit syntax error: blocks gate loudly, never accrues strikes.
            return EscalationOutcome::GateRefused {
                pending_remediation: false,
                unremediated_in_window: self.run_ledger.unremediated_cat_a.len(),
                total_cat_a_in_20: self.run_ledger.total_cat_a.len(),
                total_cat_b_in_10: self.run_ledger.total_cat_b.len(),
            };
        }

        self.action_seq += 1;
        let now = self.action_seq;
        let rule_id = class.code().to_string();

        // Update both run-level and agent-level ledgers (rotating subagents cannot dodge).
        let mut escalated: Option<EscalationTrigger> = None;
        for ledger in [
            &mut self.run_ledger,
            self.agent_ledgers.entry(agent_id.to_string()).or_default(),
        ] {
            ledger.clean_streak = 0;
            Self::prune_window(
                &mut ledger.unremediated_cat_a,
                now,
                Self::CAT_A_UNREMEDIATED_WINDOW,
            );
            Self::prune_window(&mut ledger.total_cat_a, now, Self::CAT_A_PROBE_WINDOW);
            Self::prune_window(&mut ledger.total_cat_b, now, Self::CAT_B_WINDOW);

            // Failure to clean up a previous Category B finding immediately escalates.
            if let Some(prev) = &ledger.pending {
                if prev.severity == GateSeverity::CategoryB && escalated.is_none() {
                    escalated = Some(EscalationTrigger::CategoryBHit {
                        rule_id: prev.rule_id.clone(),
                        count: ledger.total_cat_b.len() + 1,
                        window_actions: Self::CAT_B_WINDOW,
                    });
                }
                if prev.severity == GateSeverity::CategoryA {
                    ledger.unremediated_cat_a.push_back(now);
                }
                if prev.rule_id == rule_id && prev.path == path {
                    ledger.consecutive_same += 1;
                } else {
                    ledger.consecutive_same = 1;
                }
            } else {
                ledger.consecutive_same = 1;
            }

            ledger.pending = Some(PendingRefusal {
                rule_id: rule_id.clone(),
                path: path.to_string(),
                severity,
            });

            match severity {
                GateSeverity::CategoryA => {
                    ledger.total_cat_a.push_back(now);
                    if escalated.is_none()
                        && ledger.consecutive_same >= Self::CAT_A_CONSECUTIVE_LIMIT
                    {
                        escalated = Some(EscalationTrigger::ConsecutiveRepeat {
                            rule_id: rule_id.clone(),
                            path: path.to_string(),
                            count: ledger.consecutive_same,
                        });
                    }
                    if escalated.is_none()
                        && ledger.unremediated_cat_a.len() >= Self::CAT_A_UNREMEDIATED_LIMIT
                    {
                        escalated = Some(EscalationTrigger::UnremediatedWindow {
                            count: ledger.unremediated_cat_a.len(),
                            window_actions: Self::CAT_A_UNREMEDIATED_WINDOW,
                        });
                    }
                    if escalated.is_none() && ledger.total_cat_a.len() >= Self::CAT_A_PROBE_LIMIT {
                        escalated = Some(EscalationTrigger::ProbeCeiling {
                            count: ledger.total_cat_a.len(),
                            window_actions: Self::CAT_A_PROBE_WINDOW,
                        });
                    }
                }
                GateSeverity::CategoryB => {
                    ledger.total_cat_b.push_back(now);
                    if escalated.is_none() && ledger.total_cat_b.len() >= Self::CAT_B_LIMIT {
                        escalated = Some(EscalationTrigger::CategoryBHit {
                            rule_id: rule_id.clone(),
                            count: ledger.total_cat_b.len(),
                            window_actions: Self::CAT_B_WINDOW,
                        });
                    }
                }
                GateSeverity::IncompleteSyntax => {}
            }
        }

        if let Some(trigger) = escalated {
            EscalationOutcome::EscalateToLockdown(trigger)
        } else {
            EscalationOutcome::GateRefused {
                pending_remediation: true,
                unremediated_in_window: self.run_ledger.unremediated_cat_a.len(),
                total_cat_a_in_20: self.run_ledger.total_cat_a.len(),
                total_cat_b_in_10: self.run_ledger.total_cat_b.len(),
            }
        }
    }
}

impl Default for EscalationTracker {
    fn default() -> Self {
        Self::new()
    }
}
