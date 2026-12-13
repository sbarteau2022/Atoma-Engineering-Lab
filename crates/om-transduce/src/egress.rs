//! Ids to text, one id at a time or all at once.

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

/// Incremental egress. A character whose bytes are spread over several ids is
/// held until its last byte arrives, so no call returns half a character.
pub struct Egress<'p> {
    program: &'p TransducerProgram,
    held: Vec<u8>,
    receipt: EgressReceipt,
}

impl<'p> Egress<'p> {
    pub fn new(program: &'p TransducerProgram) -> Self {
        Egress {
            program,
            held: Vec::new(),
            receipt: EgressReceipt::default(),
        }
    }

    /// Takes one id and returns the text that is now complete, which may be
    /// empty. Refuses an id outside the vocabulary, naming it, and bytes that
    /// cannot be UTF-8, naming the offset.
    pub fn push(&mut self, id: TokenId) -> Result<String, OmError> {
        let bytes = self.program.bytes_of(id).ok_or_else(|| {
            refuse(
                "egress",
                "an id is outside the vocabulary",
                format!(
                    "id={id}, index={}, ids={}",
                    self.receipt.ids_in,
                    self.program.id_count()
                ),
            )
        })?;
        self.receipt.ids_in += 1;
        if self.program.is_special(id) {
            self.receipt.special_ids += 1;
        }
        self.held.extend_from_slice(bytes);
        let ready = match std::str::from_utf8(&self.held) {
            Ok(_) => self.held.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => {
                return Err(refuse(
                    "egress",
                    "the ids do not spell UTF-8",
                    format!(
                        "offset={}, id={id}, index={}",
                        self.receipt.bytes_out + e.valid_up_to(),
                        self.receipt.ids_in - 1
                    ),
                ))
            }
        };
        let rest = self.held.split_off(ready);
        let text = String::from_utf8(std::mem::replace(&mut self.held, rest))
            .expect("the prefix up to `ready` was just checked to be UTF-8");
        self.receipt.bytes_out += text.len();
        self.receipt.bytes_held = self.held.len();
        Ok(text)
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
