//! Preregistration freezer, the hole checker, and the mechanical gates of
//! §5.1 (ONE_MIND.md §0.3, §0.4, §8.6; gates added as packets H-1 to H-4).
//!
//! `freeze` records the SHA-256 of the bytes between a block's markers.
//! `verify` recomputes every recorded block. `check holes` compares
//! [`om_ir::HoleId`] with the rows of §8.6. `check doc` runs the mechanical
//! scan of gates G-DOC-1 and G-DOC-3 (packet H-2).
//!
//! Provenance: ours. The freeze file is `preregistrations.freeze` at the
//! repository root, one line per id.

#![forbid(unsafe_code)]

pub mod doc;
mod freeze;
mod holes;

pub use doc::{
    check_doc, check_doc_with, Finding as DocFinding, ALLOWED_MARKDOWN, ALLOWED_ROOT_DIRS,
    ALLOWED_ROOT_FILES,
};
pub use freeze::{
    block, document_at, enter, find_root, freeze_commit, introducing_commit, parse_freeze,
    sha256_hex, utc_date, verify_root, verify_text, Entry, DOCUMENT, FREEZE_FILE,
};
pub use holes::{check_holes, hole_codes};
