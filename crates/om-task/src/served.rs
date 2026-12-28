//! One call as the server that answered it timed it.
//!
//! Provenance: split from `crates/om-report` (packet REPORT, 2026-12-25) on
//! 2026-12-28. No source file is carried.

use crate::agent::spread;
use crate::json::Json;

/// One call on the server's own clock, in nanoseconds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Served {
    pub ticket: u64,
    /// Admitted to the first step that gave it a token.
    pub first: Option<u64>,
    /// Between one step that gave it tokens and the next.
    pub gaps: Vec<u64>,
    /// Admitted to the end of its last step.
    pub ended: Option<u64>,
    /// The tokens all its steps gave it.
    pub tokens: u64,
}

impl Served {
    pub(crate) fn json(&self) -> Json {
        let none = |what: &str| format!("the server's record holds no {what} for it");
        Json::Obj(vec![
            ("ticket", self.ticket.into()),
            ("tokens", self.tokens.into()),
            (
                "first_token_ns",
                self.first.ok_or_else(|| none("token")).into(),
            ),
            ("ended_ns", self.ended.ok_or_else(|| none("end")).into()),
            (
                "gap_ns",
                spread(self.gaps.clone(), || {
                    "fewer than two steps gave it tokens".into()
                }),
            ),
        ])
    }
}
