//! Span exactness: every span is a byte range of the file, derived from the
//! lexer's line and character column. Checked three ways: each symbol's
//! bytes re-parse as that item; the symbol spans equal the byte ranges the
//! lexer itself reports for the same items (a separate `syn` walk here);
//! and a source written with non-ASCII text before, inside and between the
//! items slices to exactly the expected strings.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{facts_of, parsed, read, slice};
use om_harness::ir::code_graph::{Place, SymbolKind, UnitFacts};
use std::collections::BTreeSet;
use syn::spanned::Spanned;
use syn::visit::Visit;

const FILES: [&str; 4] = [
    "crates/om-harness/src/agent/sitrep.rs",
    "crates/om-harness/src/ir/harness_loop.rs",
    // Holds non-ASCII text in comments and strings.
    "crates/om-bench/src/graph.rs",
    "crates/om-code/src/rust.rs",
];

/// The byte ranges `proc_macro2` reports for every node that is a symbol.
#[derive(Default)]
struct Ranges(BTreeSet<(usize, usize)>);

impl Ranges {
    fn add(&mut self, s: proc_macro2::Span) {
        let r = s.byte_range();
        self.0.insert((r.start, r.end));
    }
}

impl<'ast> Visit<'ast> for Ranges {
    fn visit_item(&mut self, i: &'ast syn::Item) {
        match i {
            syn::Item::Use(_) | syn::Item::ExternCrate(_) | syn::Item::ForeignMod(_) => {}
            syn::Item::Macro(m) if !(m.ident.is_some() && m.mac.path.is_ident("macro_rules")) => {}
            _ => self.add(i.span()),
        }
        syn::visit::visit_item(self, i);
    }
    fn visit_impl_item(&mut self, i: &'ast syn::ImplItem) {
        if !matches!(i, syn::ImplItem::Macro(_)) {
            self.add(i.span());
        }
        syn::visit::visit_impl_item(self, i);
    }
    fn visit_trait_item(&mut self, i: &'ast syn::TraitItem) {
        if !matches!(i, syn::TraitItem::Macro(_)) {
            self.add(i.span());
        }
        syn::visit::visit_trait_item(self, i);
    }
    fn visit_foreign_item(&mut self, i: &'ast syn::ForeignItem) {
        if !matches!(i, syn::ForeignItem::Macro(_)) {
            self.add(i.span());
        }
        syn::visit::visit_foreign_item(self, i);
    }
    fn visit_variant(&mut self, v: &'ast syn::Variant) {
        self.add(v.span());
        syn::visit::visit_variant(self, v);
    }
}

fn reparses(f: &UnitFacts, i: usize, text: &str) -> Result<(), String> {
    let s = &f.symbols[i];
    let bytes = slice(text, s.span);
    let parent = s.parent.map(|p| f.symbols[p as usize].kind);
    let ok = match (s.kind, parent) {
        (_, Some(SymbolKind::Enum)) => syn::parse_str::<syn::Variant>(bytes).map(|_| ()),
        (_, Some(SymbolKind::Impl)) => syn::parse_str::<syn::ImplItem>(bytes).map(|_| ()),
        (_, Some(SymbolKind::Trait)) => syn::parse_str::<syn::TraitItem>(bytes).map(|_| ()),
        (SymbolKind::ExternFn, _) => syn::parse_str::<syn::ForeignItem>(bytes).map(|_| ()),
        _ => syn::parse_str::<syn::Item>(bytes)
            .map(|_| ())
            .or_else(|_| syn::parse_str::<syn::ForeignItem>(bytes).map(|_| ())),
    };
    ok.map_err(|e| format!("symbol {i} ({:?}) does not re-parse: {e}", s.kind))?;
    if bytes.starts_with(char::is_whitespace) || bytes.ends_with(char::is_whitespace) {
        return Err(format!("symbol {i} span has whitespace at an end"));
    }
    if s.kind != SymbolKind::Impl && !bytes.contains(std::str::from_utf8(&s.name).expect("UTF-8")) {
        return Err(format!("symbol {i} span does not hold its name"));
    }
    Ok(())
}

#[test]
fn span_exactness_symbols_reparse_and_equal_the_lexer_ranges() {
    for path in FILES {
        let bytes = read(path);
        let text = std::str::from_utf8(&bytes).expect("UTF-8");
        let f = facts_of(path, &bytes);
        assert!(!f.symbols.is_empty(), "{path}");
        for i in 0..f.symbols.len() {
            reparses(&f, i, text).unwrap_or_else(|e| panic!("{path}: {e}"));
        }
        let ours: BTreeSet<(usize, usize)> = f
            .symbols
            .iter()
            .map(|s| (s.span.start as usize, s.span.end as usize))
            .collect();
        let file = syn::parse_file(text).expect("parses");
        let mut lexer = Ranges::default();
        lexer.visit_file(&file);
        assert_eq!(
            ours, lexer.0,
            "{path}: symbol spans against the lexer's byte ranges"
        );
        assert_eq!(
            ours.len(),
            f.symbols.len(),
            "{path}: two symbols share a span"
        );
    }
}

#[test]
fn span_exactness_references_slice_to_their_paths() {
    for path in FILES {
        let bytes = read(path);
        let text = std::str::from_utf8(&bytes).expect("UTF-8");
        let f = facts_of(path, &bytes);
        let mut checked = 0;
        for r in &f.references {
            let written: String = slice(text, r.span)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let last = || {
                String::from_utf8(r.path.segments.last().cloned().unwrap_or_default())
                    .expect("UTF-8")
            };
            let want = match &r.place {
                Place::Import { glob: true, .. } => "*".to_string(),
                Place::Import { alias: Some(a), .. } => {
                    format!("{}as{}", last(), String::from_utf8_lossy(a))
                }
                Place::Import { .. } | Place::MethodCallName => last(),
                _ if r.path.qself || written.contains('<') => continue,
                _ => r.path.text(),
            };
            assert_eq!(
                written, want,
                "{path}: reference at {}..{}",
                r.span.start, r.span.end
            );
            checked += 1;
        }
        assert!(checked > 100, "{path}: {checked}");
        for m in &f.matches {
            let t = slice(text, m.span);
            assert!(
                t.starts_with("match") || t.starts_with("matches!") || t.contains("matches!"),
                "{path}: match span {t:?}"
            );
            assert!(
                t.ends_with('}') || t.ends_with(')'),
                "{path}: match span end {t:?}"
            );
        }
        for h in &f.holes {
            let t = slice(text, h.span);
            let name = String::from_utf8_lossy(h.kind_path_last()).to_string();
            assert!(t.contains(&format!("{name}!")), "{path}: hole span {t:?}");
        }
    }
}

trait HoleLast {
    fn kind_path_last(&self) -> &[u8];
}

impl HoleLast for om_harness::ir::code_graph::Hole {
    fn kind_path_last(&self) -> &[u8] {
        match &self.kind {
            om_harness::ir::code_graph::HoleKind::MacroCall { path } => {
                path.segments.last().map_or(&[][..], |s| &s[..])
            }
            om_harness::ir::code_graph::HoleKind::FileFloor { .. } => {
                panic!("a Rust unit has no file-floor hole")
            }
            om_harness::ir::code_graph::HoleKind::LinkageGuard => {
                panic!("a Rust unit has no linkage-guard hole")
            }
        }
    }
}

#[test]
fn span_exactness_with_non_ascii_source() {
    let src = "// héllo 漢字 — ü\n\
               const CAFÉ: &str = \"naïve 漢字\";\n\
               /// doc ü\n\
               enum Ä { Ö, Ü(u8) }\n\
               fn f(s: &str) -> u8 { /* ж */ match s { \"ü\" => Ä::Ö as u8, _ => 0 } }\n\
               impl Ä { fn g(&self) -> Ä { Ä::Ü(1) } }\n";
    let f = parsed(src);
    let by_name = |n: &str| {
        f.symbols
            .iter()
            .find(|s| s.name == n.as_bytes())
            .unwrap_or_else(|| panic!("symbol {n}"))
    };
    assert_eq!(
        slice(src, by_name("CAFÉ").span),
        "const CAFÉ: &str = \"naïve 漢字\";"
    );
    assert_eq!(
        slice(src, by_name("Ä").span),
        "/// doc ü\nenum Ä { Ö, Ü(u8) }"
    );
    assert_eq!(slice(src, by_name("Ö").span), "Ö");
    assert_eq!(slice(src, by_name("Ü").span), "Ü(u8)");
    assert!(slice(src, by_name("f").span).starts_with("fn f(s: &str)"));
    assert!(slice(src, by_name("f").span).ends_with("_ => 0 } }"));
    assert_eq!(
        slice(src, by_name("g").span),
        "fn g(&self) -> Ä { Ä::Ü(1) }"
    );
    assert_eq!(
        slice(src, f.matches[0].span),
        "match s { \"ü\" => Ä::Ö as u8, _ => 0 }"
    );
    let paths: Vec<&str> = f.references.iter().map(|r| slice(src, r.span)).collect();
    assert!(paths.contains(&"Ä::Ö"), "{paths:?}");
    assert!(paths.contains(&"Ä::Ü"), "{paths:?}");
}

#[test]
fn span_exactness_with_bom_and_shebang() {
    let src = "\u{feff}#!/usr/bin/env run-cargo-script\nfn main() { é() }\nfn é() {}\n";
    let f = parsed(src);
    assert_eq!(slice(src, f.symbols[0].span), "fn main() { é() }");
    assert_eq!(slice(src, f.symbols[1].span), "fn é() {}");
    // An inner attribute on the first line is not a shebang.
    let src = "#![allow(dead_code)]\nfn a() {}\n";
    let f = parsed(src);
    assert_eq!(slice(src, f.symbols[0].span), "fn a() {}");
}
