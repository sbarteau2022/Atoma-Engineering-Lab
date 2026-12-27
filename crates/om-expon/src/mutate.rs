//! R15-separated diff-scoped AST mutation engine (`Reviewer != Author`).
//!
//! Provenance: written in this repository (2026-12-27). Requires a valid prior
//! [`SealedReviewReceipt`] digest matching the snapshot before generating or
//! scoring any mutants. Never modifies the reviewed workspace.

use crate::sitrep::SealedReviewReceipt;
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutantKind {
    FlipComparison,
    FlipBoolOp,
    NegateCondition,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mutant {
    pub id: u32,
    pub path: String,
    pub line: u32,
    pub kind: MutantKind,
    pub original: String,
    pub mutated: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutationRequest {
    pub prior_review: SealedReviewReceipt,
    pub snapshot_digest: Digest32,
    pub target_path: String,
    pub target_source: String,
    pub target_lines: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutationResult {
    pub mutant: Mutant,
    pub killed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutationReceipt {
    pub receipt_digest: Digest32,
    pub prior_review_digest: Digest32,
    pub generated: usize,
    pub killed: usize,
    pub survived: Vec<Mutant>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MutationError {
    ReviewSnapshotMismatch {
        expected: Digest32,
        actual: Digest32,
    },
    EmptyTargetLines,
}

impl std::fmt::Display for MutationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MutationError::ReviewSnapshotMismatch { expected, actual } => write!(
                f,
                "om-expon [EX-R15-REFUSED]: prior SealedReviewReceipt covers {}, requested snapshot is {}",
                expected,
                actual
            ),
            MutationError::EmptyTargetLines => {
                write!(f, "om-expon [EX-MUT-EMPTY]: no diff-touched target lines provided")
            }
        }
    }
}

impl std::error::Error for MutationError {}

/// Generate deterministic diff-scoped mutants and evaluate each via the
/// caller-supplied `runner` executing tests strictly inside an isolated worktree.
pub fn run_mutation_audit<F>(
    req: &MutationRequest,
    mut runner: F,
) -> Result<MutationReceipt, MutationError>
where
    F: FnMut(&Mutant, &str) -> bool,
{
    if req.prior_review.snapshot_digest != req.snapshot_digest {
        return Err(MutationError::ReviewSnapshotMismatch {
            expected: req.prior_review.snapshot_digest,
            actual: req.snapshot_digest,
        });
    }
    if req.target_lines.is_empty() {
        return Err(MutationError::EmptyTargetLines);
    }

    let lines: Vec<&str> = req.target_source.lines().collect();
    let mut mutants = Vec::new();
    let mut next_id = 0u32;

    for &ln in &req.target_lines {
        let Some(&orig_line) = lines.get(ln.saturating_sub(1) as usize) else {
            continue;
        };
        let replacements = [
            ("==", "!=", MutantKind::FlipComparison),
            ("!=", "==", MutantKind::FlipComparison),
            ("<=", ">", MutantKind::FlipComparison),
            (">=", "<", MutantKind::FlipComparison),
            ("&&", "||", MutantKind::FlipBoolOp),
            ("||", "&&", MutantKind::FlipBoolOp),
        ];
        for (from, to, kind) in replacements {
            if orig_line.contains(from) {
                let mutated = orig_line.replacen(from, to, 1);
                mutants.push(Mutant {
                    id: next_id,
                    path: req.target_path.clone(),
                    line: ln,
                    kind,
                    original: orig_line.trim().to_string(),
                    mutated: mutated.trim().to_string(),
                });
                next_id += 1;
                break;
            }
        }
    }

    let mut killed = 0usize;
    let mut survived = Vec::new();
    for m in &mutants {
        let mut patched = lines.clone();
        patched[(m.line - 1) as usize] = &m.mutated;
        let candidate_src = patched.join("\n");
        if runner(m, &candidate_src) {
            killed += 1;
        } else {
            survived.push(m.clone());
        }
    }

    let mut h = Sha256::new();
    h.update(b"om-expon-mutation-receipt-v1");
    h.update(req.prior_review.receipt_digest.0.as_slice());
    h.update((mutants.len() as u64).to_le_bytes());
    h.update((killed as u64).to_le_bytes());
    let receipt_digest = Digest32(h.finalize().into());

    Ok(MutationReceipt {
        receipt_digest,
        prior_review_digest: req.prior_review.receipt_digest,
        generated: mutants.len(),
        killed,
        survived,
    })
}
