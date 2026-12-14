//! Preregistration freezer, the hole checker, and the mechanical gates of
//! §5.1 (ONE_MIND.md §0.3, §0.4, §8.6; gates added as packets H-1 to H-4).
//!
//! `freeze` records the SHA-256 of the bytes between a block's markers.
//! `verify` recomputes every recorded block. `check holes` compares
//! [`om_ir::HoleId`] with the rows of §8.6. `check intake parity` reads §4
//! for its manifest and parity references and verifies them on disk
//! (packet H-4).
//!
//! Provenance: ours. The freeze file is `preregistrations.freeze` at the
//! repository root, one line per id.

#![forbid(unsafe_code)]

mod freeze;
mod holes;
pub mod intake;

pub use freeze::{
    block, document_at, enter, find_root, freeze_commit, introducing_commit, parse_freeze,
    sha256_hex, utc_date, verify_root, verify_text, Entry, DOCUMENT, FREEZE_FILE,
};
pub use holes::{check_holes, hole_codes};
pub use intake::{
    check_intake_parity, check_intake_parity_with_doc, extract_section_4, find_manifest_references,
    find_parity_references, Finding as IntakeFinding,
};
