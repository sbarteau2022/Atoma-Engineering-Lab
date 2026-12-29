//! Preregistration freezer, the hole checker, and the mechanical gates of
//! §5.1 (ONE_MIND.md §0.3, §0.4, §8.6; gates added as packets H-1 to H-4).
//!
//! `freeze` records the SHA-256 of the bytes between a block's markers.
//! `verify` recomputes every recorded block. `check holes` compares
//! [`om_ir::HoleId`] with the rows of §8.6. `check boundary` runs the
//! mechanical scan of gate G-BND-1 (packet H-1), `check doc` gates G-DOC-1
//! and G-DOC-3 (H-2), `check prov syn` gates G-PROV and G-SYN (H-3),
//! `check intake parity` gates G-INTAKE and G-PARITY (H-4),
//! `check claims` gate G-CLAIM (R-1), and `check wiring` gate G-WIRE (§8.7).
//! `facts` writes the claims that pass G-CLAIM as one page (R-4). The CI
//! gate (`.github/workflows/gate.yml`) runs `verify` and every `check`.
//!
//! Provenance: ours. The freeze file is `preregistrations.freeze` at the
//! repository root, one line per id.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod boundary;
pub mod claims;
pub mod doc;
mod files;
mod freeze;
mod holes;
pub mod intake;
pub mod prov;
pub mod wiring;

pub use boundary::{
    check_boundary, check_boundary_paths, check_boundary_with_doc, read_layout,
    Finding as BoundaryFinding, Layout as BoundaryLayout, FORBIDDEN_DEPS, FORBIDDEN_EXTS,
};
pub use claims::{
    check_claims, check_claims_from_doc, extract_claims, extract_ledger, facts_sheet, Claim,
    Finding as ClaimsFinding, LedgerRow,
};
pub use doc::{
    check_doc, check_doc_with, Finding as DocFinding, ALLOWED_MARKDOWN, ALLOWED_ROOT_DIRS,
    ALLOWED_ROOT_FILES,
};
pub use freeze::{
    block, document_at, enter, find_root, freeze_commit, hex_lower, parse_freeze, sha256_hex,
    utc_date, verify_root, verify_text, workspace_root, Entry, DOCUMENT, FREEZE_FILE,
};
pub use holes::{check_holes, hole_rows};
pub use intake::{
    check_intake_parity, check_intake_parity_with_doc, extract_section_4, find_parity_references,
    Finding as IntakeFinding,
};
pub use prov::{
    check_prov_syn, check_prov_syn_with, read_forbidden_words, Finding as ProvFinding, SCAN_ROOTS,
};
pub use wiring::{
    check_wiring, check_wiring_with, read_workspace, CrateSrc, Finding as WiringFinding,
};
