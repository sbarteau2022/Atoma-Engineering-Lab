//! The small model the in-process server tests serve (packet SEAL, moved
//! here for packet SYS so the seal and system gate tests share one copy):
//! the dense checkpoint om-server's own tests use (a case of the format, not
//! a trained model), its byte vocabulary with `<x>` as added token 259, and
//! a template whose tool layout is made of short `<x>`-led marks. The
//! checkpoint, vocabulary and template are those of
//! crates/om-server/tests/common/mod.rs, kept here as the shortest copy that
//! builds (a test crate cannot import another's test module).
//!
//! Provenance: written in this repository (packet SEAL, 2026-12-24).

use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SpanKind, SplitPattern,
    Template, TemplateParts, ToolLayout, TurnLayout, TurnPiece, Vocabulary, VocabularyParts,
};
use std::path::Path;

/// Writes the checkpoint into `dir`.
pub fn write_model(dir: &Path) {
    std::fs::write(dir.join("config.json"), config_json(260)).unwrap();
    std::fs::write(dir.join("model.safetensors"), weight_file()).unwrap();
}

pub fn config_json(vocab: u32) -> String {
    serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": vocab,
        "intermediate_size": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "torch_dtype": "float32",
        "max_position_embeddings": 8192
    })
    .to_string()
}

pub fn weight_file() -> Vec<u8> {
    let header =
        r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend((0..16u8).map(|i| i.wrapping_mul(7).wrapping_add(1)));
    out
}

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

pub fn template() -> Template {
    let lit = |s: &str| TurnPiece::Literal(s.into());
    let turn = |kind, head: &str| TurnLayout {
        kind,
        pieces: vec![lit(head), TurnPiece::Content, lit(";")],
    };
    Template::new(TemplateParts {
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
        // A tool layout of short marks, so the harness's tool list renders
        // (om-server's own small template has none).
        tools: Some(ToolLayout {
            schema_open: "<x>[t".into(),
            schema_item: "|".into(),
            schema_close: "t]".into(),
            schema_system: "s".into(),
            schema_end: ";".into(),
            call_open: "[c".into(),
            call_name_end: ":".into(),
            argument_open: "(".into(),
            argument_name_end: "=".into(),
            argument_close: ")".into(),
            call_close: "c]".into(),
            call_after_text: " ".into(),
            call_between: ",".into(),
            result_header: "<x>r".into(),
            result_lead: ":".into(),
            result_open: "[r".into(),
            result_close: "r]".into(),
            result_end: ";".into(),
        }),
    })
    .unwrap()
}
