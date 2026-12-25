//! Behaviour of this crate that another crate relies on.
//!
//! Provenance: written in this repository (2026-12-24, packet IR-3456). No
//! source file is carried.

use om_ir::lane::{Lane, LaneClass, LANE_MAX_BYTES};
use om_ir::q32::Q32_31;
use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SpanKind, SplitPattern,
    Template, TemplateParts, TurnLayout, TurnPiece, Vocabulary, VocabularyParts,
};
use om_ir::OmError;
use std::num::NonZeroU64;

/// `om-sched` reads a lane out of the middle of a record and passes the
/// refusal on, so the offset must be the field's place in the record.
#[test]
fn a_lane_refusal_gives_the_offset_of_the_field_in_the_whole_record() {
    let agent = [2, 5, 0, 0, 0, 0, 0, 0, 0];
    let behind_agent = |tail: &[u8]| [&[1u8], &agent[..], tail].concat();
    let cases: [(Vec<u8>, &str); 9] = [
        (vec![], "input ends inside the lane class (offset=100)"),
        (
            vec![8],
            "the class rank is above the most a lane may have (offset=100, class=8, max=7)",
        ),
        (vec![1], "input ends inside the agent tag (offset=101)"),
        (vec![1, 9], "unknown agent tag 0x09 (offset=101)"),
        (
            vec![1, 2, 5, 0],
            "input ends inside the agent id (offset=102)",
        ),
        (
            [&[1u8, 2][..], &[0; 8]].concat(),
            "the agent id is 0 under the some tag; none is tag 0x01 (offset=102)",
        ),
        (
            behind_agent(&[]),
            "input ends inside the workflow tag (offset=110)",
        ),
        (
            behind_agent(&[2, 7]),
            "input ends inside the workflow id (offset=111)",
        ),
        (
            behind_agent(&[2, 0, 0, 0, 0, 0, 0, 0, 0]),
            "the workflow id is 0 under the some tag; none is tag 0x01 (offset=111)",
        ),
    ];
    for (bytes, want) in cases {
        assert_eq!(
            Lane::decode_prefix(&bytes, 100),
            Err(OmError::Refused(format!("lane.decode: {want}"))),
            "{bytes:?}"
        );
    }
}

/// `om-sched` sizes the buffer it hashes a lane from by this constant.
#[test]
fn a_lane_with_both_ids_takes_exactly_the_most_bytes() {
    let lane = Lane {
        class: LaneClass::MAX,
        agent: NonZeroU64::new(1),
        workflow: NonZeroU64::new(2),
    };
    assert_eq!(lane.encode().len(), LANE_MAX_BYTES);
}

/// Every report and every tolerance test of the fixed-point crates reads a
/// word through `to_f64`.
#[test]
fn a_q32_31_word_reads_as_its_raw_value_over_two_to_the_31() {
    assert_eq!(Q32_31::ZERO.to_f64(), 0.0);
    assert_eq!(Q32_31::HALF.to_f64(), 0.5);
    assert_eq!(Q32_31::ONE.to_f64(), 1.0);
    assert_eq!(Q32_31(-5 * Q32_31::HALF.0).to_f64(), -2.5);
    assert_eq!(Q32_31(1).to_f64(), 2f64.powi(-31));
}

/// The edge accepts a tokenizer file only if its rule is this text, and the
/// text enters the vocabulary digest.
#[test]
fn the_split_rule_is_its_seven_documented_alternatives_in_order() {
    let alternatives = [
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
        r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
        r"\p{N}",
        r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ];
    assert_eq!(
        SplitPattern::ContractionWordDigitPunctSpace.source_text(),
        alternatives.join("|")
    );
}

/// The edge digests the parts and the compiler reads them back from the
/// vocabulary, so a part lost between them would run a program the digest
/// does not name.
#[test]
fn a_vocabulary_gives_back_every_part_its_digest_was_taken_over() {
    let parts = VocabularyParts {
        piece_bytes: b"abab".to_vec(),
        piece_ends: vec![1, 2, 4],
        merges: vec![Merge {
            first: 0,
            second: 1,
            merged: 2,
        }],
        normalizer: vec![NormalizerStep::Nfc],
        pre_tokenizer: vec![
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel,
        ],
        model: ModelKind::BytePairOverBytes,
        added: vec![AddedToken {
            id: 3,
            content: b"<x>".to_vec(),
            special: true,
        }],
        bos: Some(1),
        eos: Some(3),
        pad: Some(2),
    };
    let v = Vocabulary::new(parts.clone(), [7; 32]).unwrap();
    let read_back = VocabularyParts {
        piece_bytes: v.piece_bytes().to_vec(),
        piece_ends: v.piece_ends().to_vec(),
        merges: v.merges().to_vec(),
        normalizer: v.normalizer().to_vec(),
        pre_tokenizer: v.pre_tokenizer().to_vec(),
        model: v.model(),
        added: v.added().to_vec(),
        bos: v.bos(),
        eos: v.eos(),
        pad: v.pad(),
    };
    assert_eq!(read_back, parts);
}

/// A span starts where its turn's first literal does, so an empty first
/// literal is refused as a turn with no start.
#[test]
fn a_turn_whose_first_literal_is_empty_is_refused_as_having_no_start() {
    let turn = |kind, first: &str| TurnLayout {
        kind,
        pieces: vec![TurnPiece::Literal(first.into()), TurnPiece::Content],
    };
    let refused = Template::new(TemplateParts {
        source_digest: [9; 32],
        system: turn(SpanKind::System, ""),
        user: turn(SpanKind::UserTurn, "<u>"),
        assistant: turn(SpanKind::AssistantTurn, "<a>"),
        assistant_after_query: turn(SpanKind::AssistantTurn, "<a>"),
        generation_prompt: turn(SpanKind::AssistantTurn, "<a>"),
        reasoning_open: "<t>".into(),
        reasoning_close: "</t>".into(),
        response_open: "<r>".into(),
        response_close: "</r>".into(),
        tools: None,
    });
    assert_eq!(
        refused,
        Err(OmError::Refused(
            "template: a turn layout must start with literal text, where its span starts (layout=system)"
                .into()
        ))
    );
}
