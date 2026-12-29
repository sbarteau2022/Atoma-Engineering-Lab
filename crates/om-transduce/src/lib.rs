//! The boundary transducer (ONE_MIND.md section 3.4.6, items 4 and 6): text in,
//! ids out, and back.
//!
//! There is one implementation. [`compile`] turns a checkpoint's typed
//! [`om_ir::text::Vocabulary`] into a [`TransducerProgram`] (flat arrays: a
//! byte table, the merge table in compressed rows, the added-token index, the
//! piece bytes); [`TransducerProgram::ingress`] and [`Egress`] run it. Nothing
//! here reads a file, parses JSON or interprets a regular expression: a split
//! rule is a member of a closed enum whose matcher is written out in
//! [`split`], and a step the compiler does not have is refused by name with
//! the hole `H-TOKENIZER-01`.
//!
//! The two laws, each tested against a real checkpoint in
//! `tests/real_tokenizer.rs`:
//!
//! - `egress(ingress(b)) = N(b)` for every valid UTF-8 input `b`, where `N`
//!   is the checkpoint's own normalizer, with a receipt that counts the
//!   places `N` changed;
//! - `ingress(egress(i)) = i` for every id sequence `i` that `ingress`
//!   produced.
//!
//! On top of it, [`TransducerProgram::render_chat`] renders typed chat
//! messages with a typed [`om_ir::text::Template`] and cuts the ids into typed
//! spans (the tool list, each turn, each tool call and each tool result),
//! which [`span_identities`] names; the
//! parity of text and ids with the reference's `apply_chat_template` is
//! `tests/template_parity.rs`. Whatever the template carries and the build
//! does not (images, videos, the thinking switch, content as a list) is
//! refused by name with the hole `H-TOKENIZER-01`.
//!
//! In a rendering only the template's own literals give added tokens: a
//! marker a message, a tool result or a tool list holds is read as ordinary
//! text and counted in [`IngressReceipt::held`] (packet GUARD-1). There the
//! ids part from the reference's, by design.
//!
//! Nothing is dropped or replaced: input that is not UTF-8, an id outside the
//! vocabulary, and id bytes that are not UTF-8 are each a refusal that names
//! the offset or the id. So [`compile`] refuses a vocabulary that could break
//! this: a merge whose result does not spell its pair, and an added token
//! whose content is not UTF-8.
//!
//! Provenance: ours. The split, byte-pair and added-token behaviour follow
//! the Hugging Face `tokenizers` library, which is the parity reference
//! (`sandbox/tokenizer/reference/`), not a dependency.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

mod bpe;
mod chat;
mod egress;
mod ingress;
mod program;
pub mod span;
pub mod split;

pub use chat::{jinja_trim, render_text, Cut, RenderedText, Transduced};
pub use egress::{Egress, EgressReceipt, EgressState};
pub use ingress::{AddedMatch, Ingress, IngressReceipt};
pub use program::{compile, TransducerProgram, COMPILER_VERSION, PROGRAM_DIGEST_SCHEME};
pub use span::{span_identities, span_identity};

use om_ir::OmError;

/// `transduce.<site>: <what is wrong> (<key>=<value>, ...)`.
pub(crate) fn refuse(site: &str, what: &str, detail: String) -> OmError {
    OmError::Refused(format!("transduce.{site}: {what} ({detail})"))
}
