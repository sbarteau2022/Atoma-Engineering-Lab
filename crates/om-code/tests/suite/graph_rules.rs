//! The rules a decoded graph is held to, each broken once in a graph the
//! link step made, and the bounds of a count and of a span at the bound and
//! one past it.
//!
//! Provenance: written in this repository, packet of the planted faults, 2026-12-30.

use crate::common::link_files;
use om_code::code_link::{CodeGraph, Hop, MAX_GRAPH_ELEMENTS, MAX_HOPS};

/// The library has no line break at its end, so a symbol ends where the
/// file does.
fn graph() -> CodeGraph {
    link_files(&[
        ("Cargo.toml", "[workspace]\nmembers = [\"k\"]\n"),
        ("k/Cargo.toml", "[package]\nname = \"k\"\n"),
        ("k/src/lib.rs", "pub mod m;\npub fn f() { m::g() }"),
        ("k/src/m.rs", "pub fn g() {}"),
    ])
    .unwrap_or_else(|e| panic!("{e}"))
    .graph
}

fn refused(g: &CodeGraph, what: &str) {
    let e = g.encode().expect_err(what).to_string();
    assert!(e.contains(what), "{what}: {e}");
}

#[test]
fn a_span_may_end_where_its_file_does_and_not_past_it() {
    let g = graph();
    let last = g
        .symbols
        .iter()
        .position(|s| u64::from(s.span.end) == g.units[s.unit as usize].byte_len)
        .expect("a symbol ends at the end of its file");
    let bytes = g.encode().expect("encodes");
    assert_eq!(CodeGraph::decode(&bytes).expect("decodes"), g);
    let mut past = g.clone();
    past.symbols[last].span.end += 1;
    refused(&past, "a span lies outside its unit");
}

#[test]
fn a_link_names_a_symbol_the_graph_holds() {
    let mut g = graph();
    g.proven[0].to = g.symbols.len() as u32;
    refused(&g, "a symbol index is out of range");
}

#[test]
fn crates_are_in_the_order_of_their_roots() {
    let mut g = graph();
    let twin = g.crates[0].clone();
    g.crates.push(twin);
    refused(&g, "crates are not strictly ascending by root");
}

#[test]
fn only_a_crate_root_module_has_no_parent() {
    let root = "a symbol with no parent is not a crate's root module";
    let g = graph();
    let at = |q: &str| {
        g.symbols
            .iter()
            .position(|s| s.qpath == q.as_bytes())
            .expect("the symbol")
    };
    // A module that is not the root: the kind is right and the path is not.
    let mut module = g.clone();
    module.symbols[at("m")].parent = None;
    refused(&module, root);
}

#[test]
fn a_count_is_read_up_to_the_element_bound() {
    let bytes = graph().encode().expect("encodes");
    // The count of units is the first thing after the header.
    let mut header = graph();
    header.units.clear();
    header.crates.clear();
    header.symbols.clear();
    header.proven.clear();
    header.claimed.clear();
    header.holes.clear();
    let empty = header.encode().expect("an empty graph encodes");
    let at = empty.len() - 6 * 4;
    let with = |n: usize| {
        let mut b = bytes[..at].to_vec();
        b.extend_from_slice(&(n as u32).to_le_bytes());
        CodeGraph::decode(&b).expect_err("cut short").to_string()
    };
    assert!(!with(MAX_GRAPH_ELEMENTS).contains("than the limit"));
    let e = with(MAX_GRAPH_ELEMENTS + 1);
    assert!(e.contains("than the limit"), "{e}");
}

#[test]
fn a_child_has_a_path_and_is_not_its_own_parent() {
    let what = "a symbol is its own parent, or a child has an empty path";
    let g = graph();
    let child = g
        .symbols
        .iter()
        .position(|s| s.parent.is_some())
        .expect("a child");
    let mut unnamed = g.clone();
    unnamed.symbols[child].qpath.clear();
    refused(&unnamed, what);
    let mut own = g.clone();
    own.symbols[child].parent = Some(child as u32);
    refused(&own, what);
}

#[test]
fn a_span_may_be_empty_and_not_reversed() {
    let mut g = graph();
    g.symbols[0].span.end = g.symbols[0].span.start;
    let bytes = g.encode().expect("an empty span");
    assert_eq!(CodeGraph::decode(&bytes).expect("decodes"), g);
    g.symbols[0].span.start += 1;
    refused(&g, "a span lies outside its unit");
}

#[test]
fn a_link_passes_through_64_re_exports_at_the_most() {
    let mut g = graph();
    let span = g.proven[0].site.span;
    let hop = Hop {
        unit: g.proven[0].site.unit,
        span,
    };
    g.proven[0].via = vec![hop; MAX_HOPS];
    let bytes = g.encode().expect("64 hops");
    assert_eq!(CodeGraph::decode(&bytes).expect("decodes"), g);
    g.proven[0].via.push(hop);
    let said = match g.encode() {
        Err(e) => e.to_string(),
        Ok(b) => CodeGraph::decode(&b).expect_err("65 hops").to_string(),
    };
    assert!(said.contains("more hops than the limit"), "{said}");
}
