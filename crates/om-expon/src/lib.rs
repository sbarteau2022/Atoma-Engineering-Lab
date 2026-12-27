//! Plane 2 native Model Exponentiators and compiled `SkillSpec` plugin library.
//!
//! Provenance: written in this repository (2026-12-27). Implements the
//! certified Plane 2 design (`evidence/review/two-plane-design/om-expon-design.md`).
//! Zero JSON, zero Python (`G-BND-1`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub mod graph;
pub mod mutate;
pub mod sitrep;
pub mod skills;

pub use graph::{
    BlastRadiusReport, DeterminismFinding, DeterminismKind, GraphEdge, GraphEdgeKind, GraphNode,
    GraphNodeKind, MinimalSlice, RecurrentCycle, RecurrentGraph,
};
pub use mutate::{
    run_mutation_audit, Mutant, MutantKind, MutationError, MutationReceipt, MutationRequest,
    MutationResult,
};
pub use sitrep::{
    compile_review_sitrep, AdvisoryIndex, AdvisoryStatus, ExponAstGate, HygieneFinding,
    HygieneKind, RefactorBreakdown, ReviewRequest, SealedReviewReceipt, SecurityFinding,
    SecuritySeverity, SitrepError, SitrepReport,
};
pub use skills::{
    all_plugins, export_plugin_bundle, render_skill_md, ExecutionContext, PluginPackage, SkillSpec,
};
