//! Inversion port allowing `om-warden` to run AST/zero-disallowed-token checks
//! without depending on `om-code` or `om-harness` (preserving an acyclic crate DAG).
//!
//! Provenance: written in this repository (2026-12-27). Mirrors the `CodePort`
//! inversion pattern from `crates/om-code/src/port.rs`.

use om_ir::digest::Digest32;
use std::path::Path;

/// Severity class feeding the two-tier enforcement state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GateSeverity {
    /// Mid-edit incomplete syntax: blocks commit/handoff loudly, never accrues strikes.
    IncompleteSyntax,
    /// Category A (code quality, boundary, doc, fail-loud, disallowed token).
    CategoryA,
    /// Category B (secret/PII/SPII/API-key or forbidden `unsafe` introduction).
    CategoryB,
}

/// Logical refusal class for telemetry and strike accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalClass {
    SyntaxIncomplete,
    DisallowedToken,
    TrivialBody,
    ConstantReturn,
    SilentFallback,
    BoundaryViolation,
    DocViolation,
    SecretOrPii,
    ForbiddenUnsafe,
}

impl RefusalClass {
    pub fn severity(self) -> GateSeverity {
        match self {
            RefusalClass::SyntaxIncomplete => GateSeverity::IncompleteSyntax,
            RefusalClass::DisallowedToken
            | RefusalClass::TrivialBody
            | RefusalClass::ConstantReturn
            | RefusalClass::SilentFallback
            | RefusalClass::BoundaryViolation
            | RefusalClass::DocViolation => GateSeverity::CategoryA,
            RefusalClass::SecretOrPii | RefusalClass::ForbiddenUnsafe => GateSeverity::CategoryB,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            RefusalClass::SyntaxIncomplete => "W-SYNTAX",
            RefusalClass::DisallowedToken => "G-SYN",
            RefusalClass::TrivialBody => "W-TRIVIAL",
            RefusalClass::ConstantReturn => "W-CONST-RET",
            RefusalClass::SilentFallback => "W-FALLBACK",
            RefusalClass::BoundaryViolation => "G-BND-1",
            RefusalClass::DocViolation => "G-DOC-1",
            RefusalClass::SecretOrPii => "W-SECRET-PII",
            RefusalClass::ForbiddenUnsafe => "W-UNSAFE",
        }
    }
}

/// One deterministic AST/gate finding reported by an [`AstGatePort`] implementation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AstFinding {
    pub class: RefusalClass,
    pub path: String,
    pub line: u32,
    pub detail: String,
}

/// Trait implemented outside `om-warden` (e.g. by `om-expon`) to inspect written
/// files without introducing a Cargo dependency cycle.
pub trait AstGatePort: Send + Sync {
    /// Inspect `path` containing `bytes` and return all deterministic findings.
    fn inspect_file(&self, path: &Path, bytes: &[u8]) -> Result<Vec<AstFinding>, String>;
}

/// Read-only policy attestation exposed to `om-expon::sitrep::agentics` so it
/// can certify brigade isolation without gaining write or unlock access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WardenPolicyAttestation {
    pub brigade_isolated_workspaces: bool,
    pub subagent_shell_denied: bool,
    pub least_privilege_enforced: bool,
    pub cage_active: bool,
    pub cage_backend_tag: String,
    pub active_policy_digest: Digest32,
}

impl WardenPolicyAttestation {
    /// Returns `true` only when every brigade safety invariant holds.
    pub fn is_certified(&self) -> bool {
        self.brigade_isolated_workspaces
            && self.subagent_shell_denied
            && self.least_privilege_enforced
            && self.cage_active
    }
}
