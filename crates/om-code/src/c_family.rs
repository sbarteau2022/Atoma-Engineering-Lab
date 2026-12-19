//! The C-family unit parser (R22 card section 22, packet CODE-3): one C,
//! C++ or header file's bytes in, its declarations out, as the same
//! [`UnitFacts`] the Rust parser writes. Behind the cargo feature
//! `c-family`.
//!
//! Provenance: written in this repository, packet CODE-3, 2026-12-19; no
//! source carried. The parser is `tree-sitter` 0.27.3 with the grammar
//! `tree-sitter-cpp` 0.23.4, both pinned exactly; the R22 probe
//! (`evidence/harness/r22-probe/code-parse`) measured them on this
//! repository and is not imported here.
//!
//! # The deciding rule
//!
//! The facts are a pure function of the file's bytes and the pinned
//! grammar. No compiler, no clang, no language server and no
//! `compile_commands` file is read. The preprocessor is **not** evaluated:
//! an `#include` is a line, a `#define` is a name, and both branches of an
//! `#if` are facts (so one file may declare a name twice). One grammar
//! (C++) reads every extension of the family; a C file that uses a C++
//! keyword as a name falls to the floor like any other file the grammar
//! does not read.
//!
//! # The floor (D7)
//!
//! A file is **not** parsed to symbols, and its unit is one
//! [`HoleKind::FileFloor`] hole with a typed [`FloorReason`], when:
//!
//! - its extension is `.mm` or `.metal` (`grammar_does_not_cover`; it is
//!   never handed to the parser);
//! - it holds a NUL byte (`nul_byte`) or is not UTF-8 (`not_utf8`);
//! - its brackets nest past [`bounds::MAX_C_BRACKET_DEPTH`], its syntax
//!   tree is deeper than [`bounds::MAX_C_TREE_DEPTH`], or its symbols nest
//!   past [`bounds::MAX_C_SYMBOL_DEPTH`] (`nesting_bound`);
//! - the syntax tree holds any `ERROR` or `MISSING` node (`syntax_error`,
//!   with both counts and the span of the first);
//! - a name is longer than the encoding holds (`name_bound`);
//! - a construct this build does not model stands where a fact would be: a
//!   function definition whose declarator names nothing, two symbols with
//!   one span, an `#include` with no readable operand (`not_modelled`).
//!
//! The floor keeps the identifiers the file writes ([`identifiers`]): every
//! maximal run of ASCII letters, digits and `_` that does not start with a
//! digit, at its first occurrence, wherever it stands (a comment and a
//! string count: the scan is wider than the code, never narrower). A file
//! longer than [`bounds::MAX_C_UNIT_BYTES`] (than [`MAX_UNIT_BYTES`] for
//! `.mm` and `.metal`, which are only scanned), an identifier longer than
//! 256 bytes and more distinct identifiers than a unit may hold are
//! refusals (status `refused`): then nothing is known about the file and
//! every query widens to it.
//!
//! No bound here is a clock: the outcome is a function of the bytes. The
//! parser's time is not linear in the worst case (nested `<` with no `>`
//! is the worst found: the hostile-input tests state the time measured at
//! the byte bound), which is why the byte bound of a parsed C-family unit
//! is smaller than a Rust unit's.
//!
//! # What is collected from a file that parses clean
//!
//! Walked: the translation unit, namespaces, `extern "…"` blocks, both
//! branches of every preprocessor conditional, template declarations and
//! class bodies. **Not** walked: function bodies, initializers and
//! expressions. So a call, a use of a type and a local declaration are not
//! facts of this build; a C-family unit's only references are its
//! `#include` lines.
//!
//! - A function definition is a [`SymbolKind::Function`]; a declaration
//!   whose declarator is a function declarator around the declared name
//!   (`int *f(void)`, not `void (*fp)(int)`) is a [`SymbolKind::ExternFn`].
//!   The name is the declarator's name as written (`f`, `A::f`, `~A`,
//!   `operator+`, `operator int`).
//! - `struct`, `union` and `class` with a body, or alone in a declaration
//!   (`struct A;`), are a [`SymbolKind::Struct`]; `enum` likewise a
//!   [`SymbolKind::Enum`] (enumerators are not symbols). An unnamed one is
//!   no symbol; its members are still walked.
//! - Each `typedef` declarator and each `using name = …;` is a
//!   [`SymbolKind::TypeAlias`].
//! - `#define NAME` and `#define NAME(..)` are a [`SymbolKind::MacroDef`].
//! - A namespace is a [`SymbolKind::Module`] (inline); an unnamed one is
//!   named [`ANONYMOUS_NAMESPACE`].
//! - An `#include` is a reference with [`Place::Include`]: the written path
//!   split at `/`, the form (quote, angle, or computed when the operand is
//!   a macro). It is a claim, never a proven link.
//! - ABI names ([`AbiItem`]): a function with a plain identifier name,
//!   outside every class and template and not `static`, is `c_linkage`
//!   under `extern "C"` and `c_unmarked` at file scope with no linkage
//!   written. Inside a namespace with no `extern "C"`, and under
//!   `extern "C++"`, it is neither.
//!
//! Variables (also `extern` ones), enumerators, fields, friend
//! declarations, `using` declarations and concepts are not symbols.
//!
//! # Spans and digests
//!
//! A symbol's span is its declaration's node (a template's includes the
//! `template<..>` head; one declarator of several has its own span).
//!
//! The digests hash the node's leaf tokens in order, comments left out:
//! each token is `0x01 len:u32 bytes`; a token that starts with `#` is
//! written without its spaces and tabs (`# define` is `#define`), and a
//! macro body is trimmed. The surface is `SHA-256(`[`C_SURFACE_DOMAIN`]` 0x00
//! kind_tag 0x06 tokens)` and the body `SHA-256(`[`C_BODY_DOMAIN`]` 0x00
//! tokens)`. The surface of a function definition leaves out its body and
//! its member initializer list; of a namespace it is the tokens before the
//! body; of one declarator among several it leaves out the others; of
//! everything else it is the whole node. The body of a namespace is its
//! surface tokens (what it holds has digests of its own).

use crate::bounds;
use crate::line_of;
use crate::render::{sha256, PIECE};
use om_ir::code_graph::{
    AbiItem, AbiRole, ClaimedRef, CodePath, FloorReason, Hole, HoleKind, IncludeForm, Language,
    ModDecl, ParseStatus, PathAttr, Place, Reference, Span, Symbol, SymbolKind, UnitFacts,
    Visibility, ANONYMOUS_NAMESPACE, MAX_ELEMENTS, MAX_SEGMENTS, MAX_SEGMENT_BYTES,
    MAX_SYMBOL_NAME_BYTES, MAX_UNIT_BYTES,
};
use om_ir::harness::Digest32;
use std::collections::BTreeSet;
use tree_sitter::Node;

/// Domain of a C-family surface digest.
pub const C_SURFACE_DOMAIN: &[u8] = b"om-code-c-surface-v1";
/// Domain of a C-family body digest.
pub const C_BODY_DOMAIN: &[u8] = b"om-code-c-body-v1";

/// The distinct identifiers `bytes` writes, each with the span of its
/// first occurrence, in file order. `Err` holds the offset of the first
/// identifier longer than [`MAX_SEGMENT_BYTES`].
pub fn identifiers(bytes: &[u8]) -> Result<Vec<(Vec<u8>, Span)>, usize> {
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut seen: BTreeSet<&[u8]> = BTreeSet::new();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if !word(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && word(bytes[i]) {
            i += 1;
        }
        if bytes[start].is_ascii_digit() {
            continue;
        }
        if i - start > MAX_SEGMENT_BYTES {
            return Err(start);
        }
        if seen.insert(&bytes[start..i]) {
            out.push((
                bytes[start..i].to_vec(),
                Span {
                    start: start as u32,
                    end: i as u32,
                },
            ));
        }
    }
    Ok(out)
}

/// The unit of a file kept at file level: one hole over the whole file
/// with the reason, where the fault is, and the identifiers written.
fn floor(
    file_key: Digest32,
    bytes: &[u8],
    reason: FloorReason,
    at: Span,
    errors: u32,
    missing: u32,
) -> UnitFacts {
    let byte_len = bytes.len() as u64;
    let refused = |line: u32, why: String| {
        UnitFacts::refused_in(
            Language::CFamily,
            file_key,
            byte_len,
            line,
            why.into_bytes(),
        )
    };
    let names = match identifiers(bytes) {
        Ok(n) => n,
        Err(at) => {
            return refused(
                line_of(bytes, at),
                format!(
                    "a file at the floor ({}) writes an identifier longer than {MAX_SEGMENT_BYTES} bytes",
                    reason.text()
                ),
            )
        }
    };
    if names.len() > MAX_ELEMENTS {
        return refused(
            1,
            format!(
                "a file at the floor ({}) writes {} distinct identifiers, more than a unit may hold ({MAX_ELEMENTS})",
                reason.text(),
                names.len()
            ),
        );
    }
    let claimed = names
        .into_iter()
        .map(|(name, span)| ClaimedRef {
            path: CodePath {
                global: false,
                qself: false,
                segments: vec![name],
            },
            span,
        })
        .collect();
    UnitFacts {
        file_key,
        language: Language::CFamily,
        byte_len,
        status: ParseStatus::Parsed,
        expr_macros: 0,
        symbols: Vec::new(),
        modules: Vec::new(),
        references: Vec::new(),
        matches: Vec::new(),
        holes: vec![Hole {
            enclosing: None,
            span: Span {
                start: 0,
                end: bytes.len() as u32,
            },
            kind: HoleKind::FileFloor {
                reason,
                at,
                errors,
                missing,
            },
            claimed,
        }],
        abi: Vec::new(),
    }
}

fn point(at: usize) -> Span {
    Span {
        start: at as u32,
        end: at as u32,
    }
}

fn span_of(n: Node<'_>) -> Span {
    Span {
        start: n.start_byte() as u32,
        end: n.end_byte() as u32,
    }
}

/// The unit of a file the grammar does not cover (`.mm`, `.metal`): the
/// floor, without parsing.
pub(crate) fn uncovered(file_key: Digest32, bytes: &[u8]) -> UnitFacts {
    if bytes.len() > MAX_UNIT_BYTES as usize {
        return too_long(file_key, bytes, MAX_UNIT_BYTES as usize);
    }
    floor(
        file_key,
        bytes,
        FloorReason::GrammarDoesNotCover,
        point(0),
        0,
        0,
    )
}

fn too_long(file_key: Digest32, bytes: &[u8], bound: usize) -> UnitFacts {
    UnitFacts::refused_in(
        Language::CFamily,
        file_key,
        bytes.len() as u64,
        1,
        format!(
            "the file is {} bytes, longer than a C-family unit may be ({bound})",
            bytes.len()
        )
        .into_bytes(),
    )
}

/// What the tree holds that keeps a file at the floor, from one walk.
struct TreeScan {
    errors: u32,
    missing: u32,
    first: Option<Span>,
    depth: usize,
    deep_at: usize,
}

/// Counts `ERROR` and `MISSING` nodes and measures the depth. Iterative.
fn scan_tree(root: Node<'_>) -> TreeScan {
    let mut scan = TreeScan {
        errors: 0,
        missing: 0,
        first: None,
        depth: 0,
        deep_at: 0,
    };
    let mut cur = root.walk();
    let mut depth = 1usize;
    loop {
        let n = cur.node();
        if n.is_error() || n.is_missing() {
            if n.is_error() {
                scan.errors = scan.errors.saturating_add(1);
            } else {
                scan.missing = scan.missing.saturating_add(1);
            }
            if scan.first.is_none() {
                scan.first = Some(span_of(n));
            }
        }
        if depth > scan.depth {
            scan.depth = depth;
            scan.deep_at = n.start_byte();
        }
        if cur.goto_first_child() {
            depth += 1;
            continue;
        }
        loop {
            if cur.goto_next_sibling() {
                break;
            }
            if !cur.goto_parent() {
                return scan;
            }
            depth -= 1;
        }
    }
}

/// The unit facts of one C-family file. `Err` is this crate breaking its
/// own rules (the parser handed back nothing, or the facts fail a rule).
pub(crate) fn unit(file_key: Digest32, bytes: &[u8]) -> Result<UnitFacts, String> {
    if bytes.len() > bounds::MAX_C_UNIT_BYTES {
        return Ok(too_long(file_key, bytes, bounds::MAX_C_UNIT_BYTES));
    }
    let fl = |reason, at| Ok(floor(file_key, bytes, reason, at, 0, 0));
    if let Some(at) = bytes.iter().position(|b| *b == 0) {
        return fl(FloorReason::NulByte, point(at));
    }
    if let Err(e) = std::str::from_utf8(bytes) {
        return fl(FloorReason::NotUtf8, point(e.valid_up_to()));
    }
    if let Err(at) = bounds::bracket_depth(bytes) {
        return fl(FloorReason::NestingBound, point(at));
    }
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_cpp::LANGUAGE.into())
        .map_err(|e| format!("the pinned grammar does not load: {e}"))?;
    let tree = parser
        .parse(bytes, None)
        .ok_or_else(|| "the parser returned no tree".to_string())?;
    let root = tree.root_node();
    let scan = scan_tree(root);
    if let Some(first) = scan.first {
        return Ok(floor(
            file_key,
            bytes,
            FloorReason::SyntaxError,
            first,
            scan.errors,
            scan.missing,
        ));
    }
    if scan.depth > bounds::MAX_C_TREE_DEPTH {
        return fl(FloorReason::NestingBound, point(scan.deep_at));
    }
    let mut c = Collector {
        src: bytes,
        syms: Vec::new(),
        refs: Vec::new(),
        abi: Vec::new(),
        fault: None,
    };
    c.walk(root);
    if let Some((reason, at)) = c.fault {
        return fl(reason, at);
    }
    match c.finish(file_key) {
        Ok(facts) => {
            facts.check().map_err(|e| e.to_string())?;
            Ok(facts)
        }
        Err((reason, at)) => fl(reason, at),
    }
}

// ------------------------------------------------------------------ rendering

/// The leaf tokens of `root` in order, comments and the subtrees in `skip`
/// (node ids) left out, each as `0x01 len:u32 bytes`. Iterative.
fn tokens(root: Node<'_>, src: &[u8], skip: &[usize], out: &mut Vec<u8>) {
    let mut cur = root.walk();
    loop {
        let n = cur.node();
        let skipped = n.kind() == "comment" || skip.contains(&n.id());
        if !skipped {
            if cur.goto_first_child() {
                continue;
            }
            put_token(&src[n.start_byte()..n.end_byte()], out);
        }
        loop {
            if cur.goto_next_sibling() {
                break;
            }
            if !cur.goto_parent() {
                return;
            }
        }
    }
}

fn put_token(text: &[u8], out: &mut Vec<u8>) {
    let text = text.trim_ascii();
    if text.is_empty() {
        return;
    }
    let squeezed: Vec<u8>;
    let text = if text[0] == b'#' {
        squeezed = text
            .iter()
            .copied()
            .filter(|b| *b != b' ' && *b != b'\t')
            .collect();
        &squeezed[..]
    } else {
        text
    };
    out.push(0x01);
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text);
}

fn surface_digest(kind: SymbolKind, rendering: &[u8]) -> Digest32 {
    let mut pre = Vec::with_capacity(C_SURFACE_DOMAIN.len() + 3 + rendering.len());
    pre.extend_from_slice(C_SURFACE_DOMAIN);
    pre.push(0);
    pre.push(kind.tag());
    pre.push(PIECE);
    pre.extend_from_slice(rendering);
    sha256(&pre)
}

fn body_digest(rendering: &[u8]) -> Digest32 {
    let mut pre = Vec::with_capacity(C_BODY_DOMAIN.len() + 1 + rendering.len());
    pre.extend_from_slice(C_BODY_DOMAIN);
    pre.push(0);
    pre.extend_from_slice(rendering);
    sha256(&pre)
}

/// A name as written: its tokens joined, with one space only where two
/// word characters would otherwise touch (`operator new`, `unsigned int`).
fn name_text(n: Node<'_>, src: &[u8]) -> Vec<u8> {
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut out: Vec<u8> = Vec::new();
    let mut cur = n.walk();
    loop {
        let node = cur.node();
        if node.kind() != "comment" {
            if cur.goto_first_child() {
                continue;
            }
            let t = src[node.start_byte()..node.end_byte()].trim_ascii();
            if let (Some(a), Some(b)) = (out.last(), t.first()) {
                if word(*a) && word(*b) {
                    out.push(b' ');
                }
            }
            out.extend_from_slice(t);
        }
        loop {
            if cur.goto_next_sibling() {
                break;
            }
            if !cur.goto_parent() {
                return out;
            }
        }
    }
}

// ------------------------------------------------------------------ the walk

#[derive(Clone, Copy, PartialEq, Eq)]
enum Linkage {
    /// None written.
    Unmarked,
    /// Under `extern "C"`.
    C,
    /// Under any other `extern "…"`.
    Other,
}

#[derive(Clone, Copy)]
struct Ctx {
    parent: Option<usize>,
    linkage: Linkage,
    in_namespace: bool,
    in_class: bool,
    in_template: bool,
    /// The span of the outermost `template<..>` head directly around the
    /// item: the item's symbol takes it.
    outer: Option<Span>,
    /// How many symbols enclose the item.
    depth: usize,
}

struct CSym {
    kind: SymbolKind,
    name: Vec<u8>,
    parent: Option<usize>,
    span: Span,
    surface: Digest32,
    body: Digest32,
}

struct CRef {
    path: CodePath,
    form: IncludeForm,
    enclosing: Option<usize>,
    span: Span,
}

/// What a declarator declares.
enum Declared<'t> {
    /// A function: the declared name is directly what a function
    /// declarator wraps.
    Function(Node<'t>),
    /// Anything else with a name (a variable, a pointer to a function).
    Other(Node<'t>),
    /// No name (an abstract declarator, a structured binding).
    Nothing,
}

fn is_name(kind: &str) -> bool {
    matches!(
        kind,
        "identifier"
            | "field_identifier"
            | "type_identifier"
            | "qualified_identifier"
            | "destructor_name"
            | "operator_name"
            | "operator_cast"
            | "template_function"
            | "template_method"
            | "primitive_type"
    )
}

/// The first named child that is a declarator or a name.
fn inner_declarator<'t>(d: Node<'t>) -> Option<Node<'t>> {
    if let Some(n) = d.child_by_field_name("declarator") {
        return Some(n);
    }
    let mut cur = d.walk();
    let found = d
        .named_children(&mut cur)
        .find(|c| c.kind().ends_with("declarator") || is_name(c.kind()));
    found
}

/// Follows a declarator to the name it declares. Each step moves to a
/// strict descendant, so the loop ends.
fn declared<'t>(mut d: Node<'t>) -> Declared<'t> {
    let mut function = false;
    loop {
        let kind = d.kind();
        if is_name(kind) {
            return if function || kind == "operator_cast" {
                Declared::Function(d)
            } else {
                Declared::Other(d)
            };
        }
        if kind == "structured_binding_declarator" {
            return Declared::Nothing;
        }
        let Some(mut inner) = inner_declarator(d) else {
            return Declared::Nothing;
        };
        if kind == "function_declarator" {
            // Parentheses around a bare name change nothing: `int (f)(void)`.
            while inner.kind() == "parenthesized_declarator" {
                match inner_declarator(inner) {
                    Some(c) if is_name(c.kind()) || c.kind() == "parenthesized_declarator" => {
                        inner = c
                    }
                    _ => break,
                }
            }
            function = is_name(inner.kind());
        } else {
            function = false;
        }
        d = inner;
    }
}

struct Collector<'s> {
    src: &'s [u8],
    syms: Vec<CSym>,
    refs: Vec<CRef>,
    abi: Vec<(usize, AbiRole, Vec<u8>)>,
    /// The first construct that keeps the file at the floor.
    fault: Option<(FloorReason, Span)>,
}

impl<'s> Collector<'s> {
    fn fail(&mut self, reason: FloorReason, at: Span) {
        if self.fault.is_none() {
            self.fault = Some((reason, at));
        }
    }

    fn text(&self, n: Node<'_>) -> &'s [u8] {
        &self.src[n.start_byte()..n.end_byte()]
    }

    /// Adds a symbol of `node` (its span is `span`). `skip` are the node
    /// ids its surface leaves out; with `whole_body` the body digest is
    /// over every token of the node, otherwise over the surface's.
    #[allow(clippy::too_many_arguments)]
    fn symbol(
        &mut self,
        kind: SymbolKind,
        name: Vec<u8>,
        node: Node<'_>,
        span: Span,
        skip: &[usize],
        whole_body: bool,
        ctx: &Ctx,
    ) -> Option<usize> {
        if name.is_empty() || name.len() > MAX_SYMBOL_NAME_BYTES {
            self.fail(FloorReason::NameBound, span);
            return None;
        }
        if ctx.depth > bounds::MAX_C_SYMBOL_DEPTH {
            self.fail(FloorReason::NestingBound, span);
            return None;
        }
        if self.syms.len() >= MAX_ELEMENTS {
            self.fail(FloorReason::NotModelled, span);
            return None;
        }
        let mut surface = Vec::new();
        tokens(node, self.src, skip, &mut surface);
        let body = if whole_body && !skip.is_empty() {
            let mut whole = Vec::new();
            tokens(node, self.src, &[], &mut whole);
            body_digest(&whole)
        } else {
            body_digest(&surface)
        };
        self.syms.push(CSym {
            kind,
            name,
            parent: ctx.parent,
            span,
            surface: surface_digest(kind, &surface),
            body,
        });
        Some(self.syms.len() - 1)
    }

    fn is_static(&self, node: Node<'_>) -> bool {
        let mut cur = node.walk();
        let found = node
            .children(&mut cur)
            .any(|c| c.kind() == "storage_class_specifier" && self.text(c) == b"static");
        found
    }

    /// Lists a function as an ABI name when a linker could join it by name.
    fn abi_of(&mut self, id: usize, name: Node<'_>, decl: Node<'_>, ctx: &Ctx) {
        if name.kind() != "identifier" || ctx.in_class || ctx.in_template || self.is_static(decl) {
            return;
        }
        let role = match ctx.linkage {
            Linkage::C => AbiRole::CLinkage,
            Linkage::Unmarked if !ctx.in_namespace => AbiRole::CUnmarked,
            _ => return,
        };
        self.abi.push((id, role, self.text(name).to_vec()));
    }

    fn fn_name(&self, name: Node<'_>) -> Vec<u8> {
        if name.kind() == "operator_cast" {
            let mut out = b"operator ".to_vec();
            match name.child_by_field_name("type") {
                Some(t) => out.extend_from_slice(&name_text(t, self.src)),
                None => out.extend_from_slice(&name_text(name, self.src)),
            }
            return out;
        }
        name_text(name, self.src)
    }

    /// Everything a list node holds, in any order: the facts are sorted at
    /// the end. Iterative: a work list, no recursion.
    fn walk(&mut self, root: Node<'_>) {
        let top = Ctx {
            parent: None,
            linkage: Linkage::Unmarked,
            in_namespace: false,
            in_class: false,
            in_template: false,
            outer: None,
            depth: 0,
        };
        let mut work: Vec<(Node<'_>, Ctx, bool)> = vec![(root, top, true)];
        while let Some((node, ctx, list)) = work.pop() {
            if self.fault.is_some() {
                return;
            }
            if list {
                let mut cur = node.walk();
                for child in node.named_children(&mut cur) {
                    work.push((child, ctx, false));
                }
                continue;
            }
            self.item(node, ctx, &mut work);
        }
    }

    fn item<'t>(&mut self, node: Node<'t>, ctx: Ctx, work: &mut Vec<(Node<'t>, Ctx, bool)>) {
        let span = ctx.outer.unwrap_or_else(|| span_of(node));
        let inner = Ctx { outer: None, ..ctx };
        match node.kind() {
            "translation_unit"
            | "declaration_list"
            | "field_declaration_list"
            | "preproc_if"
            | "preproc_ifdef"
            | "preproc_else"
            | "preproc_elif"
            | "preproc_elifdef" => work.push((node, inner, true)),
            "template_declaration" => {
                let ctx = Ctx {
                    in_template: true,
                    outer: Some(span),
                    ..ctx
                };
                work.push((node, ctx, true));
            }
            "linkage_specification" => {
                let linkage = match node.child_by_field_name("value") {
                    Some(v) if self.text(v) == b"\"C\"" => Linkage::C,
                    _ => Linkage::Other,
                };
                if let Some(body) = node.child_by_field_name("body") {
                    work.push((body, Ctx { linkage, ..inner }, false));
                }
            }
            "namespace_definition" => {
                let name = match node.child_by_field_name("name") {
                    Some(n) => name_text(n, self.src),
                    None => ANONYMOUS_NAMESPACE.to_vec(),
                };
                let body = node.child_by_field_name("body");
                let skip: Vec<usize> = body.iter().map(|b| b.id()).collect();
                let id = self.symbol(SymbolKind::Module, name, node, span, &skip, false, &ctx);
                if let (Some(id), Some(body)) = (id, body) {
                    let ctx = Ctx {
                        parent: Some(id),
                        in_namespace: true,
                        depth: ctx.depth + 1,
                        ..inner
                    };
                    work.push((body, ctx, true));
                }
            }
            "function_definition" => self.function_definition(node, span, &ctx),
            "declaration" | "field_declaration" => self.declaration(node, span, ctx, work),
            "type_definition" => {
                if let Some(t) = node.child_by_field_name("type") {
                    if t.child_by_field_name("body").is_some() {
                        self.type_specifier(t, span_of(t), inner, work);
                    }
                }
                self.each_declarator(node, span, &ctx, |c, d, span, skip, ctx| {
                    let name = match declared(d) {
                        Declared::Function(n) | Declared::Other(n) => n,
                        Declared::Nothing => return,
                    };
                    let text = c.fn_name(name);
                    c.symbol(SymbolKind::TypeAlias, text, node, span, skip, false, ctx);
                });
            }
            "alias_declaration" => {
                if let Some(n) = node.child_by_field_name("name") {
                    let name = name_text(n, self.src);
                    self.symbol(SymbolKind::TypeAlias, name, node, span, &[], false, &ctx);
                }
            }
            "struct_specifier" | "union_specifier" | "class_specifier" | "enum_specifier" => {
                self.type_specifier(node, span, ctx, work)
            }
            "preproc_def" | "preproc_function_def" => {
                if let Some(n) = node.child_by_field_name("name") {
                    let name = self.text(n).to_vec();
                    self.symbol(SymbolKind::MacroDef, name, node, span, &[], false, &ctx);
                }
            }
            "preproc_include" => self.include(node, &ctx),
            _ => {}
        }
    }

    /// Calls `f` for each `declarator` child of `node`, with the span the
    /// declared symbol takes and the node ids its surface leaves out (the
    /// other declarators).
    fn each_declarator<'t>(
        &mut self,
        node: Node<'t>,
        span: Span,
        ctx: &Ctx,
        mut f: impl FnMut(&mut Self, Node<'t>, Span, &[usize], &Ctx),
    ) {
        let mut cur = node.walk();
        let ds: Vec<Node<'t>> = node
            .children_by_field_name("declarator", &mut cur)
            .collect();
        for d in &ds {
            let (span, skip) = if ds.len() == 1 {
                (span, Vec::new())
            } else {
                let others = ds.iter().filter(|o| o.id() != d.id()).map(|o| o.id());
                (span_of(*d), others.collect())
            };
            f(self, *d, span, &skip, ctx);
        }
    }

    fn declaration<'t>(
        &mut self,
        node: Node<'t>,
        span: Span,
        ctx: Ctx,
        work: &mut Vec<(Node<'t>, Ctx, bool)>,
    ) {
        if let Some(t) = node.child_by_field_name("type") {
            let has_body = t.child_by_field_name("body").is_some();
            if has_body {
                let inner = Ctx { outer: None, ..ctx };
                self.type_specifier(t, span_of(t), inner, work);
            }
        }
        self.each_declarator(node, span, &ctx, |c, d, span, skip, ctx| {
            if let Declared::Function(name) = declared(d) {
                let text = c.fn_name(name);
                let id = c.symbol(SymbolKind::ExternFn, text, node, span, skip, false, ctx);
                if let Some(id) = id {
                    c.abi_of(id, name, node, ctx);
                }
            }
        });
    }

    fn function_definition(&mut self, node: Node<'_>, span: Span, ctx: &Ctx) {
        let name = node.child_by_field_name("declarator").map(declared);
        let Some(Declared::Function(name)) = name else {
            // A body nobody names: this build states no facts for it.
            return self.fail(FloorReason::NotModelled, span_of(node));
        };
        let mut skip: Vec<usize> = Vec::new();
        let mut cur = node.walk();
        for (i, child) in node.children(&mut cur).enumerate() {
            let is_body = node.field_name_for_child(i as u32) == Some("body");
            if is_body || child.kind() == "field_initializer_list" {
                skip.push(child.id());
            }
        }
        let text = self.fn_name(name);
        let id = self.symbol(SymbolKind::Function, text, node, span, &skip, true, ctx);
        if let Some(id) = id {
            self.abi_of(id, name, node, ctx);
        }
    }

    /// A `struct`, `union`, `class` or `enum` specifier that stands as an
    /// item or carries a body.
    fn type_specifier<'t>(
        &mut self,
        node: Node<'t>,
        span: Span,
        ctx: Ctx,
        work: &mut Vec<(Node<'t>, Ctx, bool)>,
    ) {
        let kind = match node.kind() {
            "struct_specifier" | "union_specifier" | "class_specifier" => SymbolKind::Struct,
            "enum_specifier" => SymbolKind::Enum,
            _ => return,
        };
        let id = match node.child_by_field_name("name") {
            Some(n) => {
                let name = name_text(n, self.src);
                match self.symbol(kind, name, node, span, &[], false, &ctx) {
                    Some(id) => Some(id),
                    None => return,
                }
            }
            None => None,
        };
        if kind == SymbolKind::Enum {
            return;
        }
        if let Some(body) = node.child_by_field_name("body") {
            let ctx = Ctx {
                parent: id.or(ctx.parent),
                in_class: true,
                outer: None,
                depth: ctx.depth + usize::from(id.is_some()),
                ..ctx
            };
            work.push((body, ctx, true));
        }
    }

    fn include(&mut self, node: Node<'_>, ctx: &Ctx) {
        let Some(p) = node.child_by_field_name("path") else {
            return self.fail(FloorReason::NotModelled, span_of(node));
        };
        let raw = self.text(p);
        let (form, written): (IncludeForm, &[u8]) = match p.kind() {
            "string_literal" if raw.len() >= 2 => (IncludeForm::Quote, &raw[1..raw.len() - 1]),
            "system_lib_string" if raw.len() >= 2 => (IncludeForm::Angle, &raw[1..raw.len() - 1]),
            "identifier" => (IncludeForm::Computed, raw),
            "call_expression" => match p.child_by_field_name("function") {
                Some(f) if f.kind() == "identifier" => (IncludeForm::Computed, self.text(f)),
                _ => return self.fail(FloorReason::NotModelled, span_of(node)),
            },
            _ => return self.fail(FloorReason::NotModelled, span_of(node)),
        };
        let global = written.first() == Some(&b'/');
        let segments: Vec<Vec<u8>> = if form == IncludeForm::Computed {
            vec![written.to_vec()]
        } else {
            written
                .split(|b| *b == b'/')
                .filter(|s| !s.is_empty())
                .map(<[u8]>::to_vec)
                .collect()
        };
        if segments.is_empty() {
            return self.fail(FloorReason::NotModelled, span_of(node));
        }
        if segments.len() > MAX_SEGMENTS || segments.iter().any(|s| s.len() > MAX_SEGMENT_BYTES) {
            return self.fail(FloorReason::NameBound, span_of(node));
        }
        self.refs.push(CRef {
            path: CodePath {
                global,
                qself: false,
                segments,
            },
            form,
            enclosing: ctx.parent,
            span: Span {
                start: node.start_byte() as u32,
                end: p.end_byte() as u32,
            },
        });
    }

    fn finish(self, file_key: Digest32) -> Result<UnitFacts, (FloorReason, Span)> {
        let Collector {
            src,
            syms,
            refs,
            abi,
            ..
        } = self;
        if refs.len() > MAX_ELEMENTS {
            return Err((FloorReason::NotModelled, point(0)));
        }
        let mut order: Vec<usize> = (0..syms.len()).collect();
        order.sort_by(|&a, &b| {
            syms[a]
                .span
                .start
                .cmp(&syms[b].span.start)
                .then(syms[b].span.end.cmp(&syms[a].span.end))
        });
        // Two symbols with one span have no order the encoding accepts.
        for pair in order.windows(2) {
            if syms[pair[0]].span == syms[pair[1]].span {
                return Err((FloorReason::NotModelled, syms[pair[1]].span));
            }
        }
        let mut sym_new = vec![0u32; syms.len()];
        for (new, &old) in order.iter().enumerate() {
            sym_new[old] = new as u32;
        }
        let remap = |o: Option<usize>| o.map(|i| sym_new[i]);
        let symbols: Vec<Symbol> = order
            .iter()
            .map(|&o| {
                let s = &syms[o];
                Symbol {
                    kind: s.kind,
                    name: s.name.clone(),
                    parent: remap(s.parent),
                    span: s.span,
                    visibility: Visibility::Public,
                    surface: s.surface,
                    body: s.body,
                }
            })
            .collect();
        let modules: Vec<ModDecl> = symbols
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind == SymbolKind::Module)
            .map(|(i, _)| ModDecl {
                symbol: i as u32,
                inline: true,
                path_attr: PathAttr::None,
            })
            .collect();
        let mut references: Vec<Reference> = refs
            .into_iter()
            .map(|r| Reference {
                path: r.path,
                place: Place::Include { form: r.form },
                enclosing: remap(r.enclosing),
                span: r.span,
            })
            .collect();
        references.sort_by(om_ir::code_graph::reference_cmp);
        let mut abi: Vec<AbiItem> = abi
            .into_iter()
            .map(|(sym, role, name)| AbiItem {
                symbol: sym_new[sym],
                role,
                name,
            })
            .collect();
        abi.sort();
        abi.dedup();
        Ok(UnitFacts {
            file_key,
            language: Language::CFamily,
            byte_len: src.len() as u64,
            status: ParseStatus::Parsed,
            expr_macros: 0,
            symbols,
            modules,
            references,
            matches: Vec::new(),
            holes: Vec::new(),
            abi,
        })
    }
}
