//! A measured bound that stands, and what its evidence files hold. The tests of
//! `om-code` read this file too, where a handback or the command carries one.
//!
//! Provenance: moved from the contract tests of `om-code` (packet WHY-1,
//! 2026-12-23), written in this repository; no source carried.

use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};

pub const RUN: &str = "the run\n";
pub const WORLDS: &str = "the worlds\n";

pub fn sha(text: &str) -> Digest32 {
    Digest32(Sha256::digest(text.as_bytes()).into())
}

/// A measured limit, found out and pushed on.
pub fn measured() -> String {
    format!(
        "bound step-phase\nkind measured\ngoal a key that finds files recency misses\n\
         claim the step of the session does not say which file is read\n\
         null 6/200 worlds.txt\npower 43/60 worlds.txt\ncause question\n\
         why the target was any later read, which mixes the steps the key tells apart\n\
         evidence {} run.txt\nevidence {} worlds.txt\napplies PR-MEM-2D\n\
         there its target is any later read too\nredesign question\n\
         approach score the reads of the same step\npredicts an odds ratio above 1\n\
         fails-if the interval holds 1\nfound-on corpus c2\njudged-on corpus c4\n\
         state proposed\nends iterate 1\nend\n",
        sha(RUN),
        sha(WORLDS)
    )
}
