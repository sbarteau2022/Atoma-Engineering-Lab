//! Sourced statements: what a model takes from a paper, held to the paper's
//! words (packet CITE-1, ONE_MIND.md §8.4.87).
//!
//! - [`papers`]: the pinned paper library of a run and the two calls over it.
//!   `paper` shows lines of a text; `cite` records a statement only when its
//!   quote stands byte for byte in one line of the text, cuts no word and no
//!   number there, and writes every number of the statement as it is written.
//! - [`judge`]: the second reader of a run's sourced statements: the items
//!   file, the judge's task and its one call `verdict`.
//!
//! Both are tool transports of `om-harness` and know nothing of the loop
//! that offers them. `om-harness-model` offers them to a run (`om-loop
//! --papers`, `--cite-judge`) and turns a judged statement into an atom
//! (`om-harness-model::enrol`). They stand in their own crate so that a
//! change here tests this crate and the harness command, and not every
//! crate that depends on the command (ONE_MIND.md §3.3).
//!
//! What neither the rule nor the judge is held to see: a space as a separator
//! of thousands reads as two numbers, and a list written `3,100` as 3100. A
//! quote of whole words may leave out a `not` before it, or the `non-` that a
//! hyphen joins to its first word. A line separator (U+2028) or an order in a
//! statement or a quote reaches the judge as it stands, with every item of
//! the run in one task.
//!
//! Provenance: written in this repository (2026-12-29). No source file is
//! carried.
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

use om_harness::ir::harness_loop::{ParamDecl, ParamType};
use om_ir::OmError;

pub mod judge;
pub mod papers;

fn refusal(scope: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.{scope}: {what} ({detail})"))
}

/// The members of a call's arguments: the loop sends the one canonical JSON
/// object of a call it has already checked against the tool's parameters.
fn args(scope: &str, arguments: &[u8]) -> Result<om_json::Node, OmError> {
    om_json::parse(arguments).map_err(|e| refusal(scope, "the arguments are not JSON", e))
}

fn param(name: &str, ty: ParamType, about: &str) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: about.as_bytes().to_vec(),
        required: true,
        default: None,
        format: None,
    }
}
