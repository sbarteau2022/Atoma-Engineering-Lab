//! Receipts for transducer ingress and egress.
//!
//! Each call returns counts, never a silent change (ONE_MIND.md §3.4.6 item 6).
//! Ingress: bytes in, ids out, special tokens added and where, ids with no bytes.
//! Egress: ids in, bytes out, bytes held back (incomplete UTF-8).

use om_ir::OmError;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Receipt for ingress (text -> ids).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngressReceipt {
    /// Number of UTF-8 bytes consumed from input.
    pub bytes_in: usize,
    /// Number of token ids produced.
    pub ids_out: usize,
    /// Number of special tokens added (BOS, EOS, etc).
    pub special_tokens_added: usize,
    /// Offsets where special tokens were added (in the output id stream).
    pub special_token_offsets: Vec<usize>,
    /// Number of ids that have no corresponding bytes (e.g., special tokens).
    pub ids_without_bytes: usize,
    /// Whether NFC normalization changed the input.
    pub nfc_changed: bool,
    /// Number of codepoints changed by NFC.
    pub nfc_changes: usize,
    /// Whether any step was refused (invalid UTF-8, unknown id, etc).
    pub refused: bool,
    /// Refusal reason if refused.
    pub refusal_reason: Option<String>,
}

impl IngressReceipt {
    pub fn new() -> Self {
        Self {
            bytes_in: 0,
            ids_out: 0,
            special_tokens_added: 0,
            special_token_offsets: Vec::new(),
            ids_without_bytes: 0,
            nfc_changed: false,
            nfc_changes: 0,
            refused: false,
            refusal_reason: None,
        }
    }

    pub fn refused(reason: String) -> Self {
        Self {
            refused: true,
            refusal_reason: Some(reason),
            ..Default::default()
        }
    }
}

impl Default for IngressReceipt {
    fn default() -> Self {
        Self::new()
    }
}

/// Receipt for egress (ids -> bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgressReceipt {
    /// Number of token ids consumed.
    pub ids_in: usize,
    /// Number of UTF-8 bytes produced.
    pub bytes_out: usize,
    /// Number of bytes held back (incomplete UTF-8 sequence at end).
    pub bytes_held_back: usize,
    /// Whether any id was outside vocabulary.
    pub refused: bool,
    /// Refusal reason if refused (unknown id).
    pub refusal_reason: Option<String>,
}

impl EgressReceipt {
    pub fn new() -> Self {
        Self {
            ids_in: 0,
            bytes_out: 0,
            bytes_held_back: 0,
            refused: false,
            refusal_reason: None,
        }
    }

    pub fn refused(reason: String) -> Self {
        Self {
            refused: true,
            refusal_reason: Some(reason),
            ..Default::default()
        }
    }
}

impl Default for EgressReceipt {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of ingress transduction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transduced {
    /// Token ids produced.
    pub ids: Vec<u32>,
    /// Spans for each id (for future use with P2-31).
    pub spans: Vec<Span>,
    /// Ingress receipt.
    pub receipt: IngressReceipt,
}

/// Result of egress transduction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded {
    /// UTF-8 bytes produced.
    pub bytes: Vec<u8>,
    /// Egress receipt.
    pub receipt: EgressReceipt,
}

/// A typed span (placeholder for P2-31 integration).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub kind: SpanKind,
    pub start: usize,
    pub end: usize,
}

/// Span kinds (closed set from context-trie design).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
    Span,
}

impl fmt::Display for SpanKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpanKind::System => f.write_str("system"),
            SpanKind::ToolSchema => f.write_str("tool_schema"),
            SpanKind::Document => f.write_str("document"),
            SpanKind::UserTurn => f.write_str("user_turn"),
            SpanKind::AssistantTurn => f.write_str("assistant_turn"),
            SpanKind::ToolCall => f.write_str("tool_call"),
            SpanKind::ToolResult => f.write_str("tool_result"),
            SpanKind::Code => f.write_str("code"),
            SpanKind::MediaRef => f.write_str("media_ref"),
            SpanKind::Span => f.write_str("span"),
        }
    }
}

impl From<IngressReceipt> for OmError {
    fn from(r: IngressReceipt) -> Self {
        if r.refused {
            OmError::Refused(
                r.refusal_reason
                    .unwrap_or_else(|| "transducer ingress refused".into()),
            )
        } else {
            OmError::Invalid("transducer ingress produced refused receipt without reason".into())
        }
    }
}

impl From<EgressReceipt> for OmError {
    fn from(r: EgressReceipt) -> Self {
        if r.refused {
            OmError::Refused(
                r.refusal_reason
                    .unwrap_or_else(|| "transducer egress refused".into()),
            )
        } else {
            OmError::Invalid("transducer egress produced refused receipt without reason".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ingress_receipt_default() {
        let r = IngressReceipt::default();
        assert_eq!(r.bytes_in, 0);
        assert_eq!(r.ids_out, 0);
        assert!(!r.refused);
    }

    #[test]
    fn ingress_receipt_refused() {
        let r = IngressReceipt::refused("invalid UTF-8 at offset 5".into());
        assert!(r.refused);
        assert_eq!(r.refusal_reason, Some("invalid UTF-8 at offset 5".into()));
    }

    #[test]
    fn egress_receipt_default() {
        let r = EgressReceipt::default();
        assert_eq!(r.ids_in, 0);
        assert_eq!(r.bytes_out, 0);
        assert!(!r.refused);
    }

    #[test]
    fn egress_receipt_refused() {
        let r = EgressReceipt::refused("unknown token id 99999".into());
        assert!(r.refused);
        assert_eq!(r.refusal_reason, Some("unknown token id 99999".into()));
    }

    #[test]
    fn span_kind_display() {
        assert_eq!(SpanKind::UserTurn.to_string(), "user_turn");
        assert_eq!(SpanKind::System.to_string(), "system");
        assert_eq!(SpanKind::ToolCall.to_string(), "tool_call");
    }
}
