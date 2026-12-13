//! Recognises a checkpoint's chat template by the digest of its text and
//! gives the typed [`Template`] built in code for that digest (ONE_MIND.md
//! section 3.4.6 item 3; Q15, recorded as reversible).
//!
//! No template language is interpreted. A `chat_template.jinja` is hashed
//! (SHA-256 of its bytes) and the digest is looked up in the table below. A
//! digest that is not in the table is refused, naming the digest and the hole
//! `H-TOKENIZER-01`: adding a template means reading its text, building its
//! layouts here, and proving them against the reference (the criterion is
//! `evidence/intake/tokenizer/template-parity/CRITERION.txt`).
//!
//! The one entry is the template of Qwen3.5-0.8B (the 8-bit and 4-bit
//! folders hold the same file). What it can do, and which of that the typed
//! template carries:
//!
//! - a system message first, rendered once: carried;
//! - user messages: carried; assistant messages with the reasoning split:
//!   carried; the last-user-query rule with the tool-response wrapper
//!   exception: carried (the marks `<tool_response>` and `</tool_response>`);
//! - the generation prompt with the empty reasoning block: carried;
//! - a tool list (the `tool_schema` block), tool calls, tool result messages,
//!   images and videos in a content list, `enable_thinking`, a
//!   `reasoning_content` field, content given as a list of parts: not
//!   carried; the renderer in `om-transduce` refuses each by name.
//!
//! Provenance: ours. The layouts are the literal strings of that template.

use std::path::Path;

use om_ir::text::{SpanKind, Template, TemplateParts, TurnLayout, TurnPiece};
use om_ir::OmError;
use sha2::{Digest, Sha256};

use crate::cfg::refuse;

/// SHA-256 of the `chat_template.jinja` of Qwen3.5-0.8B (and of its 8-bit and
/// 4-bit folders, which hold the same file).
pub const QWEN35_CHAT_TEMPLATE_SHA256: [u8; 32] = [
    0x27, 0x3d, 0x8e, 0x0e, 0x68, 0x3b, 0x88, 0x50, 0x71, 0xfb, 0x17, 0xe0, 0x8d, 0x71, 0xe5, 0xf2,
    0xa5, 0xdd, 0xfb, 0x53, 0x09, 0x75, 0x61, 0x81, 0x68, 0x1d, 0xe4, 0xf5, 0xa1, 0x82, 0x2d, 0x80,
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of a chat template's text.
pub fn template_digest(text: &[u8]) -> [u8; 32] {
    Sha256::digest(text).into()
}

fn lit(s: &str) -> TurnPiece {
    TurnPiece::Literal(s.into())
}

fn qwen35(source_digest: [u8; 32]) -> Result<Template, OmError> {
    Template::new(TemplateParts {
        source_digest,
        system: TurnLayout {
            kind: SpanKind::System,
            pieces: vec![
                lit("<|im_start|>system\n"),
                TurnPiece::Content,
                lit("<|im_end|>\n"),
            ],
        },
        user: TurnLayout {
            kind: SpanKind::UserTurn,
            pieces: vec![
                lit("<|im_start|>user\n"),
                TurnPiece::Content,
                lit("<|im_end|>\n"),
            ],
        },
        assistant: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![
                lit("<|im_start|>assistant\n"),
                TurnPiece::Content,
                lit("<|im_end|>\n"),
            ],
        },
        assistant_after_query: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![
                lit("<|im_start|>assistant\n<think>\n"),
                TurnPiece::Reasoning,
                lit("\n</think>\n\n"),
                TurnPiece::Content,
                lit("<|im_end|>\n"),
            ],
        },
        generation_prompt: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![lit("<|im_start|>assistant\n<think>\n\n</think>\n\n")],
        },
        reasoning_open: "<think>".into(),
        reasoning_close: "</think>".into(),
        response_open: "<tool_response>".into(),
        response_close: "</tool_response>".into(),
    })
}

/// The typed template for a template digest, or the refusal naming the digest
/// and `H-TOKENIZER-01`.
pub fn template_for_digest(digest: &[u8; 32]) -> Result<Template, OmError> {
    if *digest == QWEN35_CHAT_TEMPLATE_SHA256 {
        return qwen35(*digest);
    }
    Err(refuse(
        "chat_template.jinja",
        "the template text is not one this build knows",
        format!("hole=H-TOKENIZER-01, sha256={}", hex(digest)),
    ))
}

/// The typed template for the text of a `chat_template.jinja`.
pub fn template_from_source(text: &[u8]) -> Result<Template, OmError> {
    template_for_digest(&template_digest(text))
}

/// Reads `chat_template.jinja` of the checkpoint in `dir` and returns its
/// typed template.
pub fn template(dir: &Path) -> Result<Template, OmError> {
    let path = dir.join("chat_template.jinja");
    let text = std::fs::read(&path).map_err(|e| {
        refuse(
            "chat_template.jinja",
            "cannot be read",
            format!("path={}, error={e}", path.display()),
        )
    })?;
    template_from_source(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_known_digest_is_the_one_in_the_packet_in_hex() {
        assert_eq!(
            hex(&QWEN35_CHAT_TEMPLATE_SHA256),
            "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
        );
    }
}
