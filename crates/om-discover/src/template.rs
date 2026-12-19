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
//! - a tool list (the `tool_schema` block), tool calls and tool result
//!   messages: carried since 2026-12-17 (packet A-1; the criterion is
//!   `evidence/intake/tokenizer/tool-parity/CRITERION.txt`);
//! - an assistant message's `reasoning_content` field: carried since
//!   2026-12-19 (packet HAR-LIVE), by the renderer in `om-transduce`, which
//!   takes it as the turn's reasoning in place of the split;
//! - images and videos in a content list, `enable_thinking`, content given
//!   as a list of parts: not carried; the renderer in `om-transduce`
//!   refuses each by name.
//!
//! Provenance: ours. The layouts are the literal strings of that template.

use std::path::Path;

use om_ir::text::{SpanKind, Template, TemplateParts, ToolLayout, TurnLayout, TurnPiece};
use om_ir::OmError;
use sha2::{Digest, Sha256};

use crate::cfg::refuse;

/// SHA-256 of the `chat_template.jinja` of Qwen3.5-0.8B (and of its 8-bit and
/// 4-bit folders, which hold the same file).
pub const QWEN35_CHAT_TEMPLATE_SHA256: [u8; 32] = [
    0x27, 0x3d, 0x8e, 0x0e, 0x68, 0x3b, 0x88, 0x50, 0x71, 0xfb, 0x17, 0xe0, 0x8d, 0x71, 0xe5, 0xf2,
    0xa5, 0xdd, 0xfb, 0x53, 0x09, 0x75, 0x61, 0x81, 0x68, 0x1d, 0xe4, 0xf5, 0xa1, 0x82, 0x2d, 0x80,
];

/// What the template writes after its tool list.
const QWEN35_TOOLS_CLOSE: &str = "\
\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within \
<tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell \
the user about function calls\n</IMPORTANT>";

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
        tools: Some(ToolLayout {
            schema_open: "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>".into(),
            schema_item: "\n".into(),
            schema_close: QWEN35_TOOLS_CLOSE.into(),
            schema_system: "\n\n".into(),
            schema_end: "<|im_end|>\n".into(),
            call_open: "<tool_call>\n<function=".into(),
            call_name_end: ">\n".into(),
            argument_open: "<parameter=".into(),
            argument_name_end: ">\n".into(),
            argument_close: "\n</parameter>\n".into(),
            call_close: "</function>\n</tool_call>".into(),
            call_after_text: "\n\n".into(),
            call_between: "\n".into(),
            result_header: "<|im_start|>user".into(),
            result_lead: "\n".into(),
            result_open: "<tool_response>\n".into(),
            result_close: "\n</tool_response>".into(),
            result_end: "<|im_end|>\n".into(),
        }),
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
