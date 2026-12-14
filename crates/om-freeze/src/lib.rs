//! Preregistration freezer, the hole checker, and the mechanical gates of
//! §5.1 (ONE_MIND.md §0.3, §0.4, §8.6; gates added as packets H-1 to H-4).
//!
//! `freeze` records the SHA-256 of the bytes between a block's markers.
//! `verify` recomputes every recorded block. `check holes` compares
//! [`om_ir::HoleId`] with the rows of §8.6. `check prov syn` scans every
//! `.rs` file under `crates/` and `native/` for a Provenance header and for
//! the forbidden G-SYN words read from §5.1 (packet H-3).
//!
//! Provenance: ours. The freeze file is `preregistrations.freeze` at the
//! repository root, one line per id.

#![forbid(unsafe_code)]

mod freeze;
mod holes;
pub mod prov;

pub use freeze::{
    block, document_at, enter, find_root, freeze_commit, introducing_commit, parse_freeze,
    sha256_hex, utc_date, verify_root, verify_text, Entry, DOCUMENT, FREEZE_FILE,
};
pub use holes::{check_holes, hole_codes};
pub use prov::{
    check_prov_syn, check_prov_syn_with, read_forbidden_words, Finding as ProvFinding, SCAN_ROOTS,
};
