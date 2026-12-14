//! Preregistration freezer and the hole checker (ONE_MIND.md §0.3, §0.4, §8.6).
//!
//! `freeze` records the SHA-256 of the bytes between a block's markers.
//! `verify` recomputes every recorded block. `check holes` compares
//! [`om_ir::HoleId`] with the rows of §8.6.
//!
//! Provenance: ours. The freeze file is `preregistrations.freeze` at the
//! repository root, one line per id.

#![forbid(unsafe_code)]

mod freeze;
mod holes;

pub use freeze::{
    block, document_at, enter, find_root, freeze_commit, introducing_commit, parse_freeze,
    sha256_hex, utc_date, verify_root, verify_text, Entry, DOCUMENT, FREEZE_FILE,
};
pub use holes::{check_holes, hole_codes};
