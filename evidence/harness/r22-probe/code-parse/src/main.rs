//! R22 probe for the parsed code graph (card section 21). Not lab code.
//!
//! Usage: `r22-probe-code-parse <repo root> <list of tracked paths>`.
//! The list is one repository-relative path per line (`git ls-files`).
//!
//! It reports, as plain text:
//!   1. how many `.rs` files `syn` parses, and which it refuses;
//!   2. for five named enums, every `match` whose arms name a variant of
//!      that enum, with its file, line, and whether it has a catch-all arm;
//!   3. how many C-family files the tree-sitter C++ grammar parses with no
//!      error node, and how many error nodes the others hold;
//!   4. whether each `extern "C"` function a Rust file declares is declared
//!      by name in a C-family header of the tree.
//! Nothing here resolves names through `use`; the enum is matched by its
//! last path segment before the variant. That limit is stated in the card.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use syn::visit::Visit;

const ENUMS: [&str; 5] = ["EntryKind", "Disposition", "CallRefusal", "SchemaWhy", "LoopOutcome"];

struct MatchSeen {
    line: usize,
    enums: BTreeSet<String>,
    catch_all: bool,
}

#[derive(Default)]
struct RustFacts {
    matches: Vec<MatchSeen>,
    enum_defs: Vec<(String, usize, usize)>, // name, line, variants
    extern_c: Vec<String>,
    items: usize,
    macro_calls: usize,
}

fn pat_paths(p: &syn::Pat, out: &mut BTreeSet<String>, catch_all: &mut bool, top: bool) {
    let mut path = |path: &syn::Path| {
        let n = path.segments.len();
        if n >= 2 {
            out.insert(path.segments[n - 2].ident.to_string());
        }
    };
    match p {
        syn::Pat::Wild(_) if top => *catch_all = true,
        syn::Pat::Ident(i) if top && i.subpat.is_none() => {
            // A bare lower-case binding at the top of an arm catches all.
            let s = i.ident.to_string();
            if s.chars().next().is_some_and(|c| c.is_lowercase() || c == '_') {
                *catch_all = true;
            }
        }
        syn::Pat::Path(x) => path(&x.path),
        syn::Pat::TupleStruct(x) => {
            path(&x.path);
            for e in &x.elems {
                pat_paths(e, out, catch_all, false);
            }
        }
        syn::Pat::Struct(x) => {
            path(&x.path);
            for f in &x.fields {
                pat_paths(&f.pat, out, catch_all, false);
            }
        }
        syn::Pat::Or(x) => {
            for c in &x.cases {
                pat_paths(c, out, catch_all, top);
            }
        }
        syn::Pat::Paren(x) => pat_paths(&x.pat, out, catch_all, top),
        syn::Pat::Reference(x) => pat_paths(&x.pat, out, catch_all, top),
        syn::Pat::Tuple(x) => {
            for e in &x.elems {
                pat_paths(e, out, catch_all, false);
            }
        }
        syn::Pat::Ident(i) => {
            if let Some((_, sub)) = &i.subpat {
                pat_paths(sub, out, catch_all, top);
            }
        }
        _ => {}
    }
}

impl<'ast> Visit<'ast> for RustFacts {
    fn visit_item(&mut self, i: &'ast syn::Item) {
        self.items += 1;
        syn::visit::visit_item(self, i);
    }
    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        self.macro_calls += 1;
        syn::visit::visit_macro(self, m);
    }
    fn visit_item_enum(&mut self, e: &'ast syn::ItemEnum) {
        self.enum_defs.push((e.ident.to_string(), e.ident.span().start().line, e.variants.len()));
        syn::visit::visit_item_enum(self, e);
    }
    fn visit_foreign_item_fn(&mut self, f: &'ast syn::ForeignItemFn) {
        self.extern_c.push(f.sig.ident.to_string());
    }
    fn visit_expr_match(&mut self, m: &'ast syn::ExprMatch) {
        let mut enums = BTreeSet::new();
        let mut catch_all = false;
        for arm in &m.arms {
            // A guarded catch-all does not catch all.
            let mut c = false;
            pat_paths(&arm.pat, &mut enums, &mut c, true);
            if c && arm.guard.is_none() {
                catch_all = true;
            }
        }
        self.matches.push(MatchSeen { line: m.match_token.span.start().line, enums, catch_all });
        syn::visit::visit_expr_match(self, m);
    }
}

fn count_errors(n: tree_sitter::Node, errs: &mut usize, funcs: &mut usize, decls: &mut BTreeSet<String>, src: &[u8]) {
    if n.is_error() || n.is_missing() {
        *errs += 1;
    }
    if n.kind() == "function_definition" {
        *funcs += 1;
    }
    if n.kind() == "function_declarator" {
        if let Some(d) = n.child_by_field_name("declarator") {
            if d.kind() == "identifier" {
                if let Ok(s) = d.utf8_text(src) {
                    decls.insert(s.to_string());
                }
            }
        }
    }
    let mut c = n.walk();
    for ch in n.children(&mut c) {
        count_errors(ch, errs, funcs, decls, src);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = std::path::Path::new(&a[1]);
    let list = std::fs::read_to_string(&a[2]).expect("path list");
    let mut rs: Vec<&str> = Vec::new();
    let mut cf: Vec<&str> = Vec::new();
    for p in list.lines() {
        if p.ends_with(".rs") {
            rs.push(p);
        } else if [".cpp", ".cc", ".h", ".hpp", ".mm", ".metal"].iter().any(|e| p.ends_with(e)) {
            cf.push(p);
        }
    }

    // 1 and 2: Rust.
    let t = Instant::now();
    let (mut ok, mut bytes, mut items, mut macros) = (0usize, 0usize, 0usize, 0usize);
    let mut refused: Vec<(String, String)> = Vec::new();
    let mut by_enum: BTreeMap<&str, Vec<(String, usize, bool)>> = BTreeMap::new();
    let mut defs: Vec<(String, String, usize, usize)> = Vec::new();
    let mut extern_c: BTreeMap<String, String> = BTreeMap::new();
    let mut all_matches = 0usize;
    for p in &rs {
        let text = match std::fs::read_to_string(root.join(p)) {
            Ok(t) => t,
            Err(e) => {
                refused.push((p.to_string(), format!("read: {e}")));
                continue;
            }
        };
        bytes += text.len();
        match syn::parse_file(&text) {
            Ok(file) => {
                ok += 1;
                let mut f = RustFacts::default();
                f.visit_file(&file);
                items += f.items;
                macros += f.macro_calls;
                all_matches += f.matches.len();
                for m in &f.matches {
                    for e in ENUMS {
                        if m.enums.contains(e) {
                            by_enum.entry(e).or_default().push((p.to_string(), m.line, m.catch_all));
                        }
                    }
                }
                for (n, line, v) in f.enum_defs {
                    if ENUMS.contains(&n.as_str()) {
                        defs.push((n, p.to_string(), line, v));
                    }
                }
                for n in f.extern_c {
                    extern_c.insert(n, p.to_string());
                }
            }
            Err(e) => refused.push((p.to_string(), format!("line {}: {e}", e.span().start().line))),
        }
    }
    let rust_ms = t.elapsed().as_millis();
    println!("RUST files {} parsed {} refused {} bytes {} items {} macro_calls {} matches {} ms {}", rs.len(), ok, refused.len(), bytes, items, macros, all_matches, rust_ms);
    for (p, why) in &refused {
        println!("  refused {p}: {why}");
    }
    for (n, p, line, v) in &defs {
        println!("ENUM {n} defined {p}:{line} variants {v}");
    }
    for e in ENUMS {
        let v = by_enum.get(e).cloned().unwrap_or_default();
        let hard = v.iter().filter(|x| !x.2).count();
        let files: BTreeSet<&str> = v.iter().map(|x| x.0.as_str()).collect();
        println!("MATCHES_ON {e}: {} matches in {} files, {} with no catch-all arm", v.len(), files.len(), hard);
        let mut per: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (p, _, c) in &v {
            let s = per.entry(p.as_str()).or_default();
            s.0 += 1;
            if !c {
                s.1 += 1;
            }
        }
        for (p, (n, h)) in per {
            println!("  {p}: {n} ({h} no catch-all)");
        }
    }

    // 3: C family.
    let t = Instant::now();
    let mut parser = tree_sitter::Parser::new();
    parser.set_language(&tree_sitter_cpp::LANGUAGE.into()).expect("grammar");
    let (mut clean, mut cbytes, mut funcs, mut total_errs) = (0usize, 0usize, 0usize, 0usize);
    let mut dirty: Vec<(String, usize)> = Vec::new();
    let mut header_decls: BTreeSet<String> = BTreeSet::new();
    let mut by_ext: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for p in &cf {
        let src = std::fs::read(root.join(p)).expect("read");
        cbytes += src.len();
        let tree = parser.parse(&src, None).expect("tree");
        let (mut e, mut f) = (0usize, 0usize);
        let mut decls = BTreeSet::new();
        count_errors(tree.root_node(), &mut e, &mut f, &mut decls, &src);
        funcs += f;
        let ext = p.rsplit('.').next().unwrap();
        let s = by_ext.entry(ext).or_default();
        s.0 += 1;
        if e == 0 {
            clean += 1;
            s.1 += 1;
        } else {
            total_errs += e;
            dirty.push((p.to_string(), e));
        }
        if p.ends_with(".h") || p.ends_with(".hpp") {
            header_decls.extend(decls);
        }
    }
    println!("CFAMILY files {} clean {} with_errors {} error_nodes {} bytes {} function_definitions {} ms {}", cf.len(), clean, dirty.len(), total_errs, cbytes, funcs, t.elapsed().as_millis());
    for (ext, (n, c)) in &by_ext {
        println!("  .{ext}: {c} of {n} clean");
    }
    for (p, e) in &dirty {
        println!("  errors {e}: {p}");
    }

    // 4: the ABI seam.
    let found = extern_c.keys().filter(|n| header_decls.contains(*n)).count();
    println!("ABI extern \"C\" functions declared in Rust {} of which declared by name in a tracked header {}", extern_c.len(), found);
    for (n, p) in &extern_c {
        if !header_decls.contains(n) {
            println!("  not in a header: {n} ({p})");
        }
    }
}
