//! `om-server ids`: the token ids of the head of a text file, written as
//! little-endian `u32`, for a measurement whose protocol names its inputs
//! that way (PR-PAGED-1 in `ONE_MIND.md` section 6).
//!
//! Provenance: written in this repository (2026-12-14, for PR-PAGED-1 in
//! ONE_MIND.md §6). No source file is carried.
//!
//! The text goes through the checkpoint's compiled transducer as it is: no
//! chat template, nothing prepended. A file that yields fewer ids than asked
//! for is refused, so a short input cannot be padded.

use om_ir::digest::hex;
use std::fs;
use std::path::Path;

use om_ir::text::TokenId;
use om_transduce::TransducerProgram;
use sha2::{Digest, Sha256};

/// The first `max_bytes` of `text`, cut back to the last whole UTF-8
/// character. Text that is not UTF-8 before the cut is refused by the
/// transducer, with the offset.
pub fn head(text: &[u8], max_bytes: usize) -> &[u8] {
    let mut end = text.len().min(max_bytes);
    if end == text.len() {
        return text;
    }
    // A continuation byte is 10xxxxxx. Step back until the byte after the
    // cut starts a character; at most three steps in valid UTF-8.
    while end > 0 && (text[end] & 0xC0) == 0x80 {
        end -= 1;
    }
    &text[..end]
}

/// The first `count` ids of the head of `text`.
pub fn token_ids(
    program: &TransducerProgram,
    text: &[u8],
    max_bytes: usize,
    count: usize,
) -> Result<Vec<TokenId>, String> {
    let head = head(text, max_bytes);
    let ingress = program.ingress(head).map_err(|e| e.to_string())?;
    if ingress.ids.len() < count {
        return Err(format!(
            "ids: the first {} byte(s) give {} id(s), and {count} were asked for; \
             raise --max-bytes or name a longer file",
            head.len(),
            ingress.ids.len()
        ));
    }
    Ok(ingress.ids[..count].to_vec())
}

/// The ids as little-endian `u32`, the layout the bench harness reads.
pub fn encode(ids: &[TokenId]) -> Vec<u8> {
    ids.iter().flat_map(|id| id.to_le_bytes()).collect()
}

/// What one run wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Written {
    pub ids: usize,
    /// Bytes of the text that were tokenized, after the cut to a whole
    /// character.
    pub head_bytes: usize,
    /// SHA-256 of the whole text file, not only of its head.
    pub text_sha256: String,
    /// SHA-256 of the file written; printed as `ids_sha256`.
    pub out_sha256: String,
    /// The compiled transducer's digest.
    pub program_digest: String,
}

/// Reads `text_path`, tokenizes its head with the tokenizer in
/// `tokenizer_dir`, and writes `count` ids to `out`.
pub fn write(
    tokenizer_dir: &Path,
    text_path: &Path,
    max_bytes: usize,
    count: usize,
    out: &Path,
) -> Result<Written, String> {
    let vocabulary = om_discover::vocabulary(tokenizer_dir).map_err(|e| e.to_string())?;
    let program = om_transduce::compile(&vocabulary).map_err(|e| e.to_string())?;
    let text = fs::read(text_path).map_err(|e| format!("{}: {e}", text_path.display()))?;
    let ids = token_ids(&program, &text, max_bytes, count)?;
    let bytes = encode(&ids);
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(Written {
        ids: ids.len(),
        head_bytes: head(&text, max_bytes).len(),
        text_sha256: hex(&Sha256::digest(&text)),
        out_sha256: hex(&Sha256::digest(&bytes)),
        program_digest: hex(program.digest()),
    })
}

impl std::fmt::Display for Written {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "ids: {}", self.ids)?;
        writeln!(f, "head_bytes: {}", self.head_bytes)?;
        writeln!(f, "text_sha256: {}", self.text_sha256)?;
        writeln!(f, "ids_sha256: {}", self.out_sha256)?;
        writeln!(f, "transducer_program: {}", self.program_digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_cuts_back_to_a_whole_character() {
        // "aé€" is 61, C3 A9, E2 82 AC.
        let text = "aé€".as_bytes();
        assert_eq!(head(text, 0), b"");
        assert_eq!(head(text, 1), b"a");
        assert_eq!(head(text, 2), b"a");
        assert_eq!(head(text, 3), "aé".as_bytes());
        assert_eq!(head(text, 4), "aé".as_bytes());
        assert_eq!(head(text, 5), "aé".as_bytes());
        assert_eq!(head(text, 6), text);
        assert_eq!(head(text, 99), text);
    }

    #[test]
    fn ids_are_written_little_endian() {
        assert_eq!(encode(&[1, 0x0102_0304]), vec![1, 0, 0, 0, 4, 3, 2, 1]);
    }
}
