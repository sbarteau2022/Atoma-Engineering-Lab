//! Prints the `ModelFacts` om-discover reads from a checkpoint folder.
//!
//! Provenance: written in this repository, 2026-12-24 (check E4 of
//! evidence/crate-audit/om-engine-ir/PREREG.txt).

fn main() {
    let dir = std::env::args().nth(1).expect("a checkpoint folder");
    let found = om_discover::discover(dir.as_ref()).unwrap_or_else(|e| panic!("{e}"));
    println!("{:#?}", found.description.facts());
}
