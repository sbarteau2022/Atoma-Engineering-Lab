//! Ids to text, one id at a time or all at once.
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6). The source repository has no tokenizer in Rust
//! (§8.4.1, packet P2-23); the parity reference is
//! `sandbox/tokenizer/reference/`, not a dependency. No source file is
//! carried.

use om_ir::text::TokenId;
use om_ir::OmError;

use crate::program::TransducerProgram;
use crate::refuse;

/// The account of an egress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EgressReceipt {
    pub ids_in: usize,
    pub bytes_out: usize,
    /// How many of the ids were special added tokens. Their content is
    /// written out like any other id's; the caller decides what to show.
    pub special_ids: usize,
    /// Bytes of an unfinished UTF-8 sequence not yet returned. Zero after a
    /// successful [`Egress::finish`].
    pub bytes_held: usize,
}

/// The state of an incremental egress, without a borrow of the program: what
/// a long-lived reader (a response stream) keeps between ids.
/// [`EgressState::push`] takes the program; giving a different program between
/// calls is the caller's error and is not detected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EgressState {
    held: Vec<u8>,
    receipt: EgressReceipt,
}

impl EgressState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes one id and returns the text that is now complete, which may be
    /// empty. Refuses an id outside the vocabulary, naming it, and bytes that
    /// cannot be UTF-8, naming the offset. A refused id changes nothing.
    pub fn push(&mut self, program: &TransducerProgram, id: TokenId) -> Result<String, OmError> {
        let bytes = program.bytes_of(id).ok_or_else(|| {
            refuse(
                "egress",
                "an id is outside the vocabulary",
                format!(
                    "id={id}, index={}, ids={}",
                    self.receipt.ids_in,
                    program.id_count()
                ),
            )
        })?;
        let before = self.held.len();
        self.held.extend_from_slice(bytes);
        let ready = match std::str::from_utf8(&self.held) {
            Ok(_) => self.held.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => {
                let at = self.receipt.bytes_out + e.valid_up_to();
                self.held.truncate(before);
                return Err(refuse(
                    "egress",
                    "the ids do not spell UTF-8",
                    format!("offset={at}, id={id}, index={}", self.receipt.ids_in),
                ));
            }
        };
        self.receipt.ids_in += 1;
        if program.is_special(id) {
            self.receipt.special_ids += 1;
        }
        let rest = self.held.split_off(ready);
        let text = String::from_utf8(std::mem::replace(&mut self.held, rest))
            .expect("the prefix up to `ready` was just checked to be UTF-8");
        self.receipt.bytes_out += text.len();
        self.receipt.bytes_held = self.held.len();
        Ok(text)
    }

    /// The account so far. `bytes_held` is not zero while a character is
    /// unfinished.
    pub fn receipt(&self) -> EgressReceipt {
        self.receipt
    }

    /// Ends the egress. Refuses if a character is still unfinished.
    pub fn finish(self) -> Result<EgressReceipt, OmError> {
        if !self.held.is_empty() {
            return Err(refuse(
                "egress",
                "the ids end inside a character",
                format!(
                    "offset={}, bytes_held={}",
                    self.receipt.bytes_out,
                    self.held.len()
                ),
            ));
        }
        Ok(self.receipt)
    }
}

/// Incremental egress. A character whose bytes are spread over several ids is
/// held until its last byte arrives, so no call returns half a character.
pub struct Egress<'p> {
    program: &'p TransducerProgram,
    state: EgressState,
}

impl<'p> Egress<'p> {
    pub fn new(program: &'p TransducerProgram) -> Self {
        Egress {
            program,
            state: EgressState::new(),
        }
    }

    /// As [`EgressState::push`], with the program this egress was made for.
    pub fn push(&mut self, id: TokenId) -> Result<String, OmError> {
        self.state.push(self.program, id)
    }

    /// Ends the egress. Refuses if a character is still unfinished.
    pub fn finish(self) -> Result<EgressReceipt, OmError> {
        self.state.finish()
    }
}

impl TransducerProgram {
    /// Turns a whole id sequence into text.
    pub fn egress(&self, ids: &[TokenId]) -> Result<(String, EgressReceipt), OmError> {
        let mut e = Egress::new(self);
        let mut text = String::new();
        for &id in ids {
            text.push_str(&e.push(id)?);
        }
        Ok((text, e.finish()?))
    }
}
