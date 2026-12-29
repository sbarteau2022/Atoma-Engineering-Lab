//! The small vocabulary and chat template the tests serve text with: a test
//! module of `http.rs`, and taken by `tests/common` too.
//!
//! Provenance: written in this repository (split from `mod.rs` for the crate
//! audit).

use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SpanKind, SplitPattern,
    Template, TemplateParts, TurnLayout, TurnPiece, Vocabulary, VocabularyParts,
};

/// Byte-level vocabulary: every byte is a piece, "ab" 256, "abc" 257, "aa"
/// 258, and "<x>" is the special token 259, the end of sequence.
pub fn vocabulary() -> Vocabulary {
    let mut piece_bytes: Vec<u8> = (0..=255u8).collect();
    let mut piece_ends: Vec<u32> = (1..=256).collect();
    for piece in [&b"ab"[..], b"abc", b"aa"] {
        piece_bytes.extend_from_slice(piece);
        piece_ends.push(piece_bytes.len() as u32);
    }
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let merge = |first, second, merged| Merge {
        first,
        second,
        merged,
    };
    let parts = VocabularyParts {
        piece_bytes,
        piece_ends,
        merges: vec![merge(a, b, 256), merge(256, c, 257), merge(a, a, 258)],
        normalizer: vec![NormalizerStep::Nfc],
        pre_tokenizer: vec![
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel,
        ],
        model: ModelKind::BytePairOverBytes,
        added: vec![AddedToken {
            id: 259,
            content: b"<x>".to_vec(),
            special: true,
        }],
        bos: None,
        eos: Some(259),
        pad: None,
    };
    let digest = om_discover::vocab_digest(&parts);
    Vocabulary::new(parts, digest).unwrap()
}

/// A chat template small enough to check by hand: every turn opens with the
/// added token `<x>`. (The real template's typed form needs the real
/// tokenizer's added tokens; the ignored tests use that one.)
pub fn template() -> Template {
    Template::new(template_parts()).unwrap()
}

/// The parts of [`template`].
pub fn template_parts() -> TemplateParts {
    let lit = |s: &str| TurnPiece::Literal(s.into());
    let turn = |kind, head: &str| TurnLayout {
        kind,
        pieces: vec![lit(head), TurnPiece::Content, lit(";")],
    };
    TemplateParts {
        source_digest: [1; 32],
        system: turn(SpanKind::System, "<x>s:"),
        user: turn(SpanKind::UserTurn, "<x>u:"),
        assistant: turn(SpanKind::AssistantTurn, "<x>a:"),
        assistant_after_query: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![
                lit("<x>A:"),
                TurnPiece::Reasoning,
                lit("|"),
                TurnPiece::Content,
                lit(";"),
            ],
        },
        generation_prompt: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![lit("<x>a:")],
        },
        reasoning_open: "(".into(),
        reasoning_close: ")".into(),
        response_open: "{".into(),
        response_close: "}".into(),
        tools: None,
    }
}
