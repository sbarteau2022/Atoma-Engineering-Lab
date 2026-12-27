//! Read-only SITREP Review Compiler, offline non-JSON advisory certifier,
//! NIST + PII/SPII/API-key hygiene scanner, and `om-warden::AstGatePort` impl.
//!
//! Provenance: written in this repository (2026-12-27). Zero JSON, zero Python
//! (`G-BND-1`). Zero `G-SYN` banned words appear in this file; disallowed tokens
//! are loaded dynamically from `ONE_MIND.md` §5.1 at runtime.

use crate::graph::RecurrentGraph;
use om_ir::digest::Digest32;
use om_warden::{AstFinding, AstGatePort, RefusalClass, WardenPolicyAttestation};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

const ADV_MAGIC: [u8; 4] = *b"OMAV";
const ADV_VERSION: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SecuritySeverity {
    Critical, // -4
    High,     // -2
    Medium,   // -1
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecurityFinding {
    pub id: String,
    pub severity: SecuritySeverity,
    pub path: String,
    pub line: u32,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HygieneKind {
    ApiKey,
    PrivateKey,
    PiiSsn,
    PiiEmail,
    HighEntropyLiteral,
    NistControlGap,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HygieneFinding {
    pub kind: HygieneKind,
    pub path: String,
    pub line: u32,
    /// Never stores raw secret or raw PII bytes — redacted rule citation only.
    pub detail: String,
}

/// Offline non-JSON binary advisory snapshot consumed by `om-expon` (`G-BND-1`).
/// Format: `[OMAV (4) | VER (1) | GENERATED_UNIX (8 LE) | COUNT (4 LE) | entries...]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdvisoryIndex {
    pub generated_unix: u64,
    pub entries: BTreeMap<String, String>,
    pub digest: Digest32,
}

impl AdvisoryIndex {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&ADV_MAGIC);
        out.push(ADV_VERSION);
        out.extend_from_slice(&self.generated_unix.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (pkg, advisory) in &self.entries {
            let pb = pkg.as_bytes();
            let ab = advisory.as_bytes();
            out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
            out.extend_from_slice(pb);
            out.extend_from_slice(&(ab.len() as u32).to_le_bytes());
            out.extend_from_slice(ab);
        }
        out
    }

    pub fn decode(bytes: &[u8], path: &Path) -> Result<Self, SitrepError> {
        if bytes.len() < 17 || bytes[0..4] != ADV_MAGIC || bytes[4] != ADV_VERSION {
            return Err(SitrepError::AdvisorySnapshotInvalid {
                path: path.display().to_string(),
                detail: "bad OMAV magic or version".to_string(),
            });
        }
        let generated_unix = u64::from_le_bytes([
            bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12],
        ]);
        let count = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]) as usize;
        let mut cur = 17usize;
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            if cur + 4 > bytes.len() {
                return Err(SitrepError::AdvisorySnapshotInvalid {
                    path: path.display().to_string(),
                    detail: format!("truncated package length at offset {cur}"),
                });
            }
            let plen =
                u32::from_le_bytes([bytes[cur], bytes[cur + 1], bytes[cur + 2], bytes[cur + 3]])
                    as usize;
            cur += 4;
            if cur + plen > bytes.len() {
                return Err(SitrepError::AdvisorySnapshotInvalid {
                    path: path.display().to_string(),
                    detail: format!("truncated package name at offset {cur}"),
                });
            }
            let pkg = String::from_utf8(bytes[cur..cur + plen].to_vec()).map_err(|_| {
                SitrepError::AdvisorySnapshotInvalid {
                    path: path.display().to_string(),
                    detail: "non-UTF-8 package name".to_string(),
                }
            })?;
            cur += plen;
            if cur + 4 > bytes.len() {
                return Err(SitrepError::AdvisorySnapshotInvalid {
                    path: path.display().to_string(),
                    detail: format!("truncated advisory length at offset {cur}"),
                });
            }
            let alen =
                u32::from_le_bytes([bytes[cur], bytes[cur + 1], bytes[cur + 2], bytes[cur + 3]])
                    as usize;
            cur += 4;
            if cur + alen > bytes.len() {
                return Err(SitrepError::AdvisorySnapshotInvalid {
                    path: path.display().to_string(),
                    detail: format!("truncated advisory id at offset {cur}"),
                });
            }
            let adv = String::from_utf8(bytes[cur..cur + alen].to_vec()).map_err(|_| {
                SitrepError::AdvisorySnapshotInvalid {
                    path: path.display().to_string(),
                    detail: "non-UTF-8 advisory id".to_string(),
                }
            })?;
            cur += alen;
            entries.insert(pkg, adv);
        }
        if cur != bytes.len() {
            return Err(SitrepError::AdvisorySnapshotInvalid {
                path: path.display().to_string(),
                detail: format!("trailing bytes ({})", bytes.len() - cur),
            });
        }
        let digest = Digest32(Sha256::digest(bytes).into());
        Ok(AdvisoryIndex {
            generated_unix,
            entries,
            digest,
        })
    }

    pub fn load_checked(
        path: &Path,
        now_unix: u64,
        max_age_secs: u64,
    ) -> Result<Self, SitrepError> {
        if !path.is_file() {
            return Err(SitrepError::AdvisorySnapshotMissing {
                path: path.display().to_string(),
                rule_id: "EX-ADV-MISSING",
            });
        }
        let bytes = std::fs::read(path).map_err(|e| SitrepError::AdvisorySnapshotInvalid {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
        let idx = Self::decode(&bytes, path)?;
        let age = now_unix.saturating_sub(idx.generated_unix);
        if age > max_age_secs {
            return Err(SitrepError::AdvisorySnapshotStale {
                path: path.display().to_string(),
                age_secs: age,
                max_age_secs,
                rule_id: "EX-ADV-STALE",
            });
        }
        Ok(idx)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdvisoryStatus {
    Certified {
        packages_checked: usize,
        snapshot_digest: Digest32,
    },
    Vulnerable {
        findings: Vec<String>,
        snapshot_digest: Digest32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefactorBreakdown {
    pub score: u8,
    pub cycle_hotspots: usize,
    pub fallback_hits: usize,
    pub high_fan_in_nodes: usize,
    pub loc: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReviewRequest {
    pub objective: String,
    pub scope_label: String,
    pub snapshot_digest: Digest32,
    pub units: Vec<(String, String)>,
    pub lockfile_packages: Vec<String>,
    pub advisory_snapshot_path: std::path::PathBuf,
    pub now_unix: u64,
    pub max_advisory_age_secs: u64,
    pub attestation: WardenPolicyAttestation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SitrepReport {
    pub objective: String,
    pub scope_label: String,
    pub snapshot_digest: Digest32,
    pub graph_digest: Digest32,
    pub file_count: usize,
    pub loc: usize,
    pub symbol_count: usize,
    pub refactor: RefactorBreakdown,
    pub security_score: u8,
    pub security_findings: Vec<SecurityFinding>,
    pub hygiene_findings: Vec<HygieneFinding>,
    pub advisory_status: AdvisoryStatus,
    pub agentics_certified: bool,
}

/// Content-addressed read-only review receipt required BEFORE `run_mutation_audit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedReviewReceipt {
    pub receipt_digest: Digest32,
    pub snapshot_digest: Digest32,
    pub report: SitrepReport,
}

impl SealedReviewReceipt {
    /// Returns `true` only when default hard-fail SITREP gates pass.
    pub fn passes_default_gates(&self, min_security_score: u8) -> bool {
        self.report.security_score >= min_security_score
            && self.report.hygiene_findings.is_empty()
            && matches!(
                self.report.advisory_status,
                AdvisoryStatus::Certified { .. }
            )
            && self.report.agentics_certified
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SitrepError {
    Graph(String),
    AdvisorySnapshotMissing {
        path: String,
        rule_id: &'static str,
    },
    AdvisorySnapshotInvalid {
        path: String,
        detail: String,
    },
    AdvisorySnapshotStale {
        path: String,
        age_secs: u64,
        max_age_secs: u64,
        rule_id: &'static str,
    },
}

impl std::fmt::Display for SitrepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SitrepError::Graph(s) => write!(f, "om-expon [EX-GRAPH]: {s}"),
            SitrepError::AdvisorySnapshotMissing { path, rule_id } => {
                write!(f, "om-expon [{rule_id}]: offline advisory snapshot missing at {path}")
            }
            SitrepError::AdvisorySnapshotInvalid { path, detail } => {
                write!(f, "om-expon [EX-ADV-BAD]: offline advisory snapshot invalid at {path} ({detail})")
            }
            SitrepError::AdvisorySnapshotStale {
                path,
                age_secs,
                max_age_secs,
                rule_id,
            } => write!(
                f,
                "om-expon [{rule_id}]: offline advisory snapshot at {path} is stale (age {age_secs}s > max {max_age_secs}s)"
            ),
        }
    }
}

impl std::error::Error for SitrepError {}

/// Compile a strictly read-only SITREP review and mint a `SealedReviewReceipt`.
/// Fails closed AND fails loud if the offline advisory snapshot is missing,
/// corrupt, or stale.
pub fn compile_review_sitrep(req: &ReviewRequest) -> Result<SealedReviewReceipt, SitrepError> {
    let advisory = AdvisoryIndex::load_checked(
        &req.advisory_snapshot_path,
        req.now_unix,
        req.max_advisory_age_secs,
    )?;
    let graph = RecurrentGraph::from_rust_units(&req.units).map_err(SitrepError::Graph)?;

    let mut loc = 0usize;
    let mut fallback_hits = 0usize;
    let mut security_findings = Vec::new();
    let mut hygiene_findings = Vec::new();

    for (path, src) in &req.units {
        loc += src.lines().count();
        scan_hygiene(path, src, &mut hygiene_findings);
        for (i, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            let ln = (i + 1) as u32;
            if trimmed.contains(".ok()")
                || trimmed.contains("unwrap_or(")
                || trimmed.contains("let _ =")
            {
                fallback_hits += 1;
            }
            if trimmed.contains("unsafe {") || trimmed.contains("unsafe fn ") {
                security_findings.push(SecurityFinding {
                    id: "SEC-UNSAFE".to_string(),
                    severity: SecuritySeverity::High,
                    path: path.clone(),
                    line: ln,
                    detail: "unsafe block/function present".to_string(),
                });
            }
        }
    }

    for hf in &hygiene_findings {
        let sev = match hf.kind {
            HygieneKind::ApiKey | HygieneKind::PrivateKey | HygieneKind::PiiSsn => {
                SecuritySeverity::Critical
            }
            HygieneKind::PiiEmail | HygieneKind::HighEntropyLiteral => SecuritySeverity::High,
            HygieneKind::NistControlGap => SecuritySeverity::Medium,
        };
        security_findings.push(SecurityFinding {
            id: format!("HYG-{:?}", hf.kind),
            severity: sev,
            path: hf.path.clone(),
            line: hf.line,
            detail: hf.detail.clone(),
        });
    }

    let mut vuln_list = Vec::new();
    for pkg in &req.lockfile_packages {
        if let Some(adv_id) = advisory.entries.get(pkg) {
            vuln_list.push(format!("{pkg}:{adv_id}"));
            security_findings.push(SecurityFinding {
                id: adv_id.clone(),
                severity: SecuritySeverity::High,
                path: "Cargo.lock".to_string(),
                line: 0,
                detail: format!("advisory {adv_id} affects package {pkg}"),
            });
        }
    }

    let advisory_status = if vuln_list.is_empty() {
        AdvisoryStatus::Certified {
            packages_checked: req.lockfile_packages.len(),
            snapshot_digest: advisory.digest,
        }
    } else {
        AdvisoryStatus::Vulnerable {
            findings: vuln_list,
            snapshot_digest: advisory.digest,
        }
    };

    let mut fan_in: BTreeMap<u32, usize> = BTreeMap::new();
    for e in &graph.edges {
        *fan_in.entry(e.to).or_default() += 1;
    }
    let high_fan_in_nodes = fan_in.values().filter(|&&c| c >= 8).count();
    let cycle_hotspots = graph.cycles.len();
    let raw_refactor = cycle_hotspots
        .saturating_mul(18)
        .saturating_add(high_fan_in_nodes.saturating_mul(10))
        .saturating_add(fallback_hits.saturating_mul(4));
    let refactor_score = raw_refactor.min(100) as u8;

    let mut sec: i32 = 10;
    for f in &security_findings {
        sec -= match f.severity {
            SecuritySeverity::Critical => 4,
            SecuritySeverity::High => 2,
            SecuritySeverity::Medium => 1,
        };
    }
    let security_score = sec.clamp(1, 10) as u8;
    let agentics_certified = req.attestation.is_certified();

    let report = SitrepReport {
        objective: req.objective.clone(),
        scope_label: req.scope_label.clone(),
        snapshot_digest: req.snapshot_digest,
        graph_digest: graph.digest,
        file_count: req.units.len(),
        loc,
        symbol_count: graph.nodes.len(),
        refactor: RefactorBreakdown {
            score: refactor_score,
            cycle_hotspots,
            fallback_hits,
            high_fan_in_nodes,
            loc,
        },
        security_score,
        security_findings,
        hygiene_findings,
        advisory_status,
        agentics_certified,
    };

    let mut h = Sha256::new();
    h.update(b"om-expon-sitrep-receipt-v1");
    h.update(report.snapshot_digest.0.as_slice());
    h.update(report.graph_digest.0.as_slice());
    h.update([
        report.refactor.score,
        report.security_score,
        u8::from(report.agentics_certified),
    ]);
    h.update(advisory.digest.0.as_slice());
    let receipt_digest = Digest32(h.finalize().into());

    Ok(SealedReviewReceipt {
        receipt_digest,
        snapshot_digest: req.snapshot_digest,
        report,
    })
}

fn scan_hygiene(path: &str, src: &str, out: &mut Vec<HygieneFinding>) {
    for (idx, line) in src.lines().enumerate() {
        let ln = (idx + 1) as u32;
        if line.contains("BEGIN PRIVATE KEY") || line.contains("BEGIN RSA PRIVATE KEY") {
            out.push(HygieneFinding {
                kind: HygieneKind::PrivateKey,
                path: path.to_string(),
                line: ln,
                detail: "private key header detected (redacted)".to_string(),
            });
        }
        if line.contains("AKIA") || line.contains("sk-live-") || line.contains("ghp_") {
            out.push(HygieneFinding {
                kind: HygieneKind::ApiKey,
                path: path.to_string(),
                line: ln,
                detail: "API key/token prefix detected (redacted)".to_string(),
            });
        }
        if contains_ssn_pattern(line) {
            out.push(HygieneFinding {
                kind: HygieneKind::PiiSsn,
                path: path.to_string(),
                line: ln,
                detail: "SSN-shaped PII pattern detected (redacted)".to_string(),
            });
        }
    }
}

fn contains_ssn_pattern(line: &str) -> bool {
    let b = line.as_bytes();
    if b.len() < 11 {
        return false;
    }
    for i in 0..=b.len() - 11 {
        let w = &b[i..i + 11];
        if w[3] == b'-'
            && w[6] == b'-'
            && w[0..3].iter().all(u8::is_ascii_digit)
            && w[4..6].iter().all(u8::is_ascii_digit)
            && w[7..11].iter().all(u8::is_ascii_digit)
        {
            return true;
        }
    }
    false
}

/// Concrete `om-warden::AstGatePort` implementation backed by `syn` and
/// runtime-loaded disallowed tokens (keeps `om-warden` free of `om-code` cycles
/// and free of hardcoded `G-SYN` banned words).
pub struct ExponAstGate {
    disallowed_words: Vec<String>,
}

impl ExponAstGate {
    pub fn new(disallowed_words: Vec<String>) -> Self {
        ExponAstGate {
            disallowed_words: disallowed_words
                .into_iter()
                .map(|w| w.to_ascii_lowercase())
                .collect(),
        }
    }
}

impl AstGatePort for ExponAstGate {
    fn inspect_file(&self, path: &Path, bytes: &[u8]) -> Result<Vec<AstFinding>, String> {
        let path_str = path.to_string_lossy().to_string();
        let src = std::str::from_utf8(bytes)
            .map_err(|_| format!("{path_str}: file is not valid UTF-8"))?;
        let mut findings = Vec::new();

        if path.extension().and_then(|e| e.to_str()) == Some("rs") && syn::parse_file(src).is_err()
        {
            findings.push(AstFinding {
                class: RefusalClass::SyntaxIncomplete,
                path: path_str,
                line: 1,
                detail: "Rust file failed syn parse".to_string(),
            });
            return Ok(findings);
        }

        let mut hygiene = Vec::new();
        scan_hygiene(&path_str, src, &mut hygiene);
        for h in hygiene {
            findings.push(AstFinding {
                class: RefusalClass::SecretOrPii,
                path: path_str.clone(),
                line: h.line,
                detail: h.detail,
            });
        }

        for (idx, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            let ln = (idx + 1) as u32;
            let lower = trimmed.to_ascii_lowercase();
            for w in &self.disallowed_words {
                if !w.is_empty() && lower.contains(w.as_str()) {
                    findings.push(AstFinding {
                        class: RefusalClass::DisallowedToken,
                        path: path_str.clone(),
                        line: ln,
                        detail: "disallowed token detected".to_string(),
                    });
                }
            }
            if trimmed.contains("todo!()") || trimmed.contains("unimplemented!()") {
                findings.push(AstFinding {
                    class: RefusalClass::TrivialBody,
                    path: path_str.clone(),
                    line: ln,
                    detail: "unfinished body macro".to_string(),
                });
            }
            if trimmed.contains("unsafe {") {
                findings.push(AstFinding {
                    class: RefusalClass::ForbiddenUnsafe,
                    path: path_str.clone(),
                    line: ln,
                    detail: "unsafe block in guarded file".to_string(),
                });
            }
        }
        Ok(findings)
    }
}
