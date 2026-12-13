//! Typed spans over ids (ONE_MIND.md section 3.4.6, item 5).
//!
//! Every id the transducer produces belongs to exactly one [`Span`]: a kind
//! from the closed set of the context-trie design and a half-open range of
//! id positions. The spans tile the ids. A span's identity is a [`SpanId`],
//! computed in `om-transduce` (this crate has no hash function) by the
//! source's chain; the layout is stated there.
//!
//! Provenance: the ten kinds and their order are `NodeKind` in
//! `Rust-TS-Tokio-Inference-Engine` `src/rt/ctx_trie.rs` lines 31 to 77 at
//! commit 023d4c98d6e1af65950601e0bea88a432ca6e1db, and
//! `docs/RT_CONTEXT_TRIE_DESIGN.md` section L1. The order is part of the
//! identity (the kind enters it by its position), so it is not changed.

use std::fmt;

use crate::error::OmError;

/// The closed set of span kinds. Adding one changes identities and needs an
/// amendment of the design, so there is no catch-all variant besides
/// [`SpanKind::Span`], which is the design's own "untyped fallback".
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpanKind {
    System,
    ToolSchema,
    Document,
    UserTurn,
    AssistantTurn,
    ToolCall,
    ToolResult,
    Code,
    MediaRef,
    /// Raw text with no further type: the whole of a plain completion prompt.
    Span,
}

impl SpanKind {
    /// Every kind, in the order that fixes [`SpanKind::index`].
    pub const ALL: [SpanKind; 10] = [
        SpanKind::System,
        SpanKind::ToolSchema,
        SpanKind::Document,
        SpanKind::UserTurn,
        SpanKind::AssistantTurn,
        SpanKind::ToolCall,
        SpanKind::ToolResult,
        SpanKind::Code,
        SpanKind::MediaRef,
        SpanKind::Span,
    ];

    /// The position of the kind in [`SpanKind::ALL`]: the number that enters
    /// a span's identity.
    pub const fn index(self) -> u32 {
        match self {
            SpanKind::System => 0,
            SpanKind::ToolSchema => 1,
            SpanKind::Document => 2,
            SpanKind::UserTurn => 3,
            SpanKind::AssistantTurn => 4,
            SpanKind::ToolCall => 5,
            SpanKind::ToolResult => 6,
            SpanKind::Code => 7,
            SpanKind::MediaRef => 8,
            SpanKind::Span => 9,
        }
    }

    /// The name the design gives the kind.
    pub const fn name(self) -> &'static str {
        match self {
            SpanKind::System => "system",
            SpanKind::ToolSchema => "tool_schema",
            SpanKind::Document => "document",
            SpanKind::UserTurn => "user_turn",
            SpanKind::AssistantTurn => "assistant_turn",
            SpanKind::ToolCall => "tool_call",
            SpanKind::ToolResult => "tool_result",
            SpanKind::Code => "code",
            SpanKind::MediaRef => "media_ref",
            SpanKind::Span => "span",
        }
    }
}

/// A typed range of id positions: ids `start..end` of one transduced text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub kind: SpanKind,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const fn len(&self) -> u32 {
        self.end - self.start
    }

    pub const fn is_empty(&self) -> bool {
        self.end == self.start
    }
}

/// The identity of a span: 32 bytes, chained over the spans before it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpanId(pub [u8; 32]);

impl SpanId {
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lower-case hexadecimal, 64 characters.
    pub fn to_hex(&self) -> String {
        self.0.iter().map(|b| format!("{b:02x}")).collect()
    }
}

impl fmt::Debug for SpanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpanId({})", self.to_hex())
    }
}

fn refuse(what: &str, detail: String) -> OmError {
    OmError::Refused(format!("spans: {what} ({detail})"))
}

/// Checks that `spans` tile `id_count` ids: the first starts at 0, each starts
/// where the one before ended, none is empty, and the last ends at the last
/// id. Together that is "every id belongs to exactly one span". No spans tile
/// no ids.
pub fn check_tiling(spans: &[Span], id_count: usize) -> Result<(), OmError> {
    let mut at: u64 = 0;
    for (i, s) in spans.iter().enumerate() {
        if s.start as u64 != at {
            return Err(refuse(
                "a span does not start where the one before it ended",
                format!("span={i}, start={}, expected={at}", s.start),
            ));
        }
        if s.end <= s.start {
            return Err(refuse(
                "a span is empty or ends before it starts",
                format!("span={i}, start={}, end={}", s.start, s.end),
            ));
        }
        at = s.end as u64;
    }
    if at != id_count as u64 {
        return Err(refuse(
            "the spans do not end at the last id",
            format!("end={at}, ids={id_count}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(kind: SpanKind, start: u32, end: u32) -> Span {
        Span { kind, start, end }
    }

    fn refusal(spans: &[Span], ids: usize) -> String {
        match check_tiling(spans, ids) {
            Err(OmError::Refused(why)) => why,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_ten_kinds_are_in_the_designs_order_with_the_designs_names() {
        let names: Vec<&str> = SpanKind::ALL.iter().map(|k| k.name()).collect();
        assert_eq!(
            names,
            [
                "system",
                "tool_schema",
                "document",
                "user_turn",
                "assistant_turn",
                "tool_call",
                "tool_result",
                "code",
                "media_ref",
                "span"
            ]
        );
        for (i, k) in SpanKind::ALL.iter().enumerate() {
            assert_eq!(k.index() as usize, i, "{}", k.name());
        }
    }

    #[test]
    fn spans_that_follow_one_another_and_reach_the_last_id_tile_the_ids() {
        let spans = [
            span(SpanKind::System, 0, 3),
            span(SpanKind::UserTurn, 3, 4),
            span(SpanKind::AssistantTurn, 4, 9),
        ];
        assert_eq!(check_tiling(&spans, 9), Ok(()));
        assert_eq!(check_tiling(&[], 0), Ok(()));
        assert_eq!(spans[2].len(), 5);
        assert!(!spans[2].is_empty());
    }

    #[test]
    fn a_gap_an_overlap_an_empty_span_and_a_short_tiling_are_each_refused_with_the_span() {
        let a = span(SpanKind::System, 0, 3);
        assert_eq!(
            refusal(&[a, span(SpanKind::UserTurn, 4, 6)], 6),
            "spans: a span does not start where the one before it ended (span=1, start=4, expected=3)"
        );
        assert_eq!(
            refusal(&[a, span(SpanKind::UserTurn, 2, 6)], 6),
            "spans: a span does not start where the one before it ended (span=1, start=2, expected=3)"
        );
        assert_eq!(
            refusal(&[a, span(SpanKind::UserTurn, 3, 3)], 3),
            "spans: a span is empty or ends before it starts (span=1, start=3, end=3)"
        );
        assert_eq!(
            refusal(&[span(SpanKind::UserTurn, 1, 3)], 3),
            "spans: a span does not start where the one before it ended (span=0, start=1, expected=0)"
        );
        assert_eq!(
            refusal(&[a], 5),
            "spans: the spans do not end at the last id (end=3, ids=5)"
        );
        assert_eq!(
            refusal(&[a], 2),
            "spans: the spans do not end at the last id (end=3, ids=2)"
        );
        assert_eq!(
            refusal(&[], 1),
            "spans: the spans do not end at the last id (end=0, ids=1)"
        );
    }

    #[test]
    fn a_span_identity_prints_as_its_64_hex_digits() {
        let mut b = [0u8; 32];
        b[0] = 0xab;
        b[31] = 0x01;
        let id = SpanId(b);
        assert_eq!(
            id.to_hex(),
            "ab00000000000000000000000000000000000000000000000000000000000001"
        );
        assert_eq!(
            format!("{id:?}"),
            "SpanId(ab00000000000000000000000000000000000000000000000000000000000001)"
        );
    }
}
