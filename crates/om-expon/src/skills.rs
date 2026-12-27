//! Compiled, SHA-256-locked `SkillSpec` registry grouped into 3 native Plane 2
//! plugin packages (`atoma-interrogate`, `atoma-audit`, `atoma-brigade`).
//!
//! Provenance: written in this repository (2026-12-27). Stored as Rust modules
//! to satisfy `G-DOC-1` (no `.md` files inside `crates/*` except `README.md`).
//! Plane 1 (`om-warden`, `om-jail`, `om-warden-ctl`) is NEVER packaged as an
//! agent plugin.

use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::path::Path;

/// Explicitly separates harness-controlled subprocesses from agent-callable tools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionContext {
    /// Executed exclusively by the trusted harness supervisor; agent has NO control.
    HarnessSubprocess,
    /// Executed via typed native tool port (or local developer CLI script).
    AgentTypedPortOrScript,
    /// Hybrid: agent invokes via typed port, supervisor runs isolated subprocess.
    SupervisorIsolatedSubprocess,
}

impl ExecutionContext {
    pub fn as_str(self) -> &'static str {
        match self {
            ExecutionContext::HarnessSubprocess => "harness-subprocess (agent has NO control)",
            ExecutionContext::AgentTypedPortOrScript => "agent-typed-port-or-script",
            ExecutionContext::SupervisorIsolatedSubprocess => {
                "supervisor-isolated-subprocess (agent requests via typed port)"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillSpec {
    pub id: &'static str,
    pub tool_name: &'static str,
    pub context: ExecutionContext,
    pub description: &'static str,
    pub protocol: &'static str,
    pub gate_contract: &'static str,
}

impl SkillSpec {
    pub fn digest(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"om-expon-skill-v1");
        h.update(self.id.as_bytes());
        h.update(self.tool_name.as_bytes());
        h.update(self.context.as_str().as_bytes());
        h.update(self.description.as_bytes());
        h.update(self.protocol.as_bytes());
        h.update(self.gate_contract.as_bytes());
        Digest32(h.finalize().into())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginPackage {
    pub name: &'static str,
    pub summary: &'static str,
    pub skills: Vec<SkillSpec>,
}

/// Returns the 3 Plane 2 native plugin packages (Plane 1 is NEVER included).
pub fn all_plugins() -> Vec<PluginPackage> {
    vec![
        PluginPackage {
            name: "atoma-interrogate",
            summary: "Structural code interrogation, recurrent DAG SCC cycles, minimal slicing, and determinism radar.",
            skills: vec![
                SkillSpec {
                    id: "expon-graph-scc",
                    tool_name: "expon.graph_scc",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Compile the deterministic recurrent typed-IR codebase graph and tag Tarjan SCC cycles and feedback edges.",
                    protocol: "Call before broad edits. Read only the returned SCC clusters and ProvenLink/ClaimedLink edges.",
                    gate_contract: "Read-only over TrustedRefPolicy CodeGraph snapshot; byte-identical digest required.",
                },
                SkillSpec {
                    id: "expon-minimal-slice",
                    tool_name: "expon.minimal_slice",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Extract the closed dependency subgraph around a symbol within N hops instead of reading whole files.",
                    protocol: "Start at depth=1 and expand only when an edge crosses a boundary or trait impl.",
                    gate_contract: "Read-only; never mutates source or graph.",
                },
                SkillSpec {
                    id: "expon-seam-blast",
                    tool_name: "expon.seam_blast",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Calculate reverse blast radius, FFI boundary crossings, and minimal affected test set for changed paths.",
                    protocol: "Run prior to assigning brigade write leases or running targeted crate tests.",
                    gate_contract: "Read-only; lists every affected test target deterministically.",
                },
                SkillSpec {
                    id: "expon-determinism-radar",
                    tool_name: "expon.determinism_radar",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Scan Rust source for unordered hash collections, unstable sorts, and tie-order traps.",
                    protocol: "Run on every crate touching receipts, ledgers, or canonical IR.",
                    gate_contract: "Fails loud with exact file:line findings.",
                },
            ],
        },
        PluginPackage {
            name: "atoma-audit",
            summary: "R15-separated SITREP review, diff-scoped AST mutation, offline advisory cert, and PII/secret hygiene.",
            skills: vec![
                SkillSpec {
                    id: "expon-sitrep-review",
                    tool_name: "expon.sitrep_review",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Compile a deterministic, read-only SITREP review with Refactor 0..=100, Security 1..=10, advisory cert, brigade isolation cert, and hygiene scan.",
                    protocol: "Run BEFORE any mutation audit to mint a SealedReviewReceipt.",
                    gate_contract: "Default hard-block: Security >= 7, zero hygiene findings, Certified offline advisory snapshot, certified brigade isolation.",
                },
                SkillSpec {
                    id: "expon-diff-mutate",
                    tool_name: "expon.diff_mutate",
                    context: ExecutionContext::SupervisorIsolatedSubprocess,
                    description: "Run diff-scoped AST mutations strictly inside a supervisor-isolated worktree requiring a prior SealedReviewReceipt.",
                    protocol: "Pass the SealedReviewReceipt digest from expon.sitrep_review; kill every surviving mutant.",
                    gate_contract: "R15 hard precondition: refused if receipt snapshot_digest != target snapshot_digest.",
                },
                SkillSpec {
                    id: "expon-hygiene-scan",
                    tool_name: "expon.hygiene_scan",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Scan code for API keys, private keys, SSN-shaped PII, and NIST AC-6/AU-9/SI-7 gaps without leaking raw secrets.",
                    protocol: "Run on staged diffs; findings report redacted rule citations only.",
                    gate_contract: "Category B escalation in om-warden: 2 hits in 10 actions locks the cage.",
                },
                SkillSpec {
                    id: "expon-version-cert",
                    tool_name: "expon.version_cert",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Verify lockfile packages offline against the pinned non-JSON OMAV binary advisory snapshot.",
                    protocol: "Refresh snapshot out-of-band at the CLI edge when stale.",
                    gate_contract: "Fails closed AND fails loud if missing, corrupt, or stale (never an Unverified badge).",
                },
            ],
        },
        PluginPackage {
            name: "atoma-brigade",
            summary: "Long-horizon brigade coordination, disjoint write leases, dead-end tracking, and R22 replay protocols.",
            skills: vec![
                SkillSpec {
                    id: "expon-lease-planner",
                    tool_name: "expon.lease_planner",
                    context: ExecutionContext::SupervisorIsolatedSubprocess,
                    description: "Partition a batch into disjoint write-lease packets and register leases with om-warden.",
                    protocol: "Verify zero overlapping files via seam_blast before dispatching subagents.",
                    gate_contract: "Brigade subagents are denied shell access and confined to assigned workspaces.",
                },
                SkillSpec {
                    id: "expon-dead-end-graveyard",
                    tool_name: "expon.dead_end_graveyard",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Query failed diffs and falsified hypotheses indexed by (symbol_digest, error_signature).",
                    protocol: "Check before retrying any failed approach to avoid repeat-strike escalation.",
                    gate_contract: "Read-only negative knowledge index backed by real failure receipts.",
                },
                SkillSpec {
                    id: "expon-compaction-anchor",
                    tool_name: "expon.compaction_anchor",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Emit a lossless typed-IR state checkpoint (receipt heads, slice digests, open predicates, active leases).",
                    protocol: "Use at horizon compaction boundaries instead of lossy prose summaries.",
                    gate_contract: "Every referenced receipt head must verify against DirStore.",
                },
                SkillSpec {
                    id: "expon-r22-prereg",
                    tool_name: "expon.r22_prereg",
                    context: ExecutionContext::AgentTypedPortOrScript,
                    description: "Bind hypothesis, arms, acceptance judges, and replay commands before implementation begins.",
                    protocol: "Freeze before edits; re-verify byte equality on replay.",
                    gate_contract: "Refuses unreceipted claims (prove-it / G-DOC-3).",
                },
            ],
        },
    ]
}

/// Render a single `SkillSpec` into a portable `SKILL.md` document.
pub fn render_skill_md(spec: &SkillSpec) -> String {
    format!(
        "---\nname: {id}\ndescription: {desc}\ntool: {tool}\nexecution_context: {ctx}\ndigest: {dig}\n---\n\n# `{tool}`\n\n- **Execution Context:** `{ctx}`\n- **Locked Spec Digest:** `{dig}`\n\n## Protocol\n{proto}\n\n## Gate Contract\n{gate}\n",
        id = spec.id,
        desc = spec.description,
        tool = spec.tool_name,
        ctx = spec.context.as_str(),
        dig = spec.digest().to_string(),
        proto = spec.protocol,
        gate = spec.gate_contract,
    )
}

/// Export all 3 native plugin packages as `SKILL.md` directories strictly
/// OUTSIDE any `Atoma-Engineering-Lab` repo root (preserving `G-DOC-1`).
pub fn export_plugin_bundle(dest_root: &Path) -> Result<usize, String> {
    if dest_root.join("ONE_MIND.md").is_file() && dest_root.join("Cargo.toml").is_file() {
        return Err(format!(
            "refusing to export SKILL.md bundle inside repo root {} (G-DOC-1)",
            dest_root.display()
        ));
    }
    let mut written = 0usize;
    for pkg in all_plugins() {
        for skill in &pkg.skills {
            let dir = dest_root.join(pkg.name).join("skills").join(skill.id);
            std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
            let out_path = dir.join("SKILL.md");
            std::fs::write(&out_path, render_skill_md(skill))
                .map_err(|e| format!("write {}: {e}", out_path.display()))?;
            written += 1;
        }
    }
    Ok(written)
}
