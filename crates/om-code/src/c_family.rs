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
//! - its brackets nest past [`bounds::MAX_C_BRACKET_DEPTH`], one statement
//!   opens more unclosed `<` than [`bounds::MAX_C_ANGLE_DEPTH`], its syntax
//!   tree is deeper than [`bounds::MAX_C_TREE_DEPTH`], or its symbols nest
//!   past [`bounds::MAX_C_SYMBOL_DEPTH`] (`nesting_bound`);
//! - the syntax tree holds any `ERROR` or `MISSING` node (`syntax_error`,
//!   with both counts and the span of the first);
//! - a name is longer than the encoding holds (`name_bound`);
//! - a construct this build does not model stands where a fact would be: a
//!   function definition whose declarator names nothing, two symbols with
//!   one span, an `#include` with no readable operand, or more symbols or
//!   references than a unit may hold, or symbols whose nodes add up past
//!   [`bounds::MAX_C_RENDERED_BYTES`] (`not_modelled`).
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
//! parser's time was measured linear in the length of the file, with a
//! constant about ten times larger on text that keeps two readings alive
//! than on plain declarations, so the byte bound is what bounds the work
//! (and is smaller than a Rust unit's for that reason). The slowest shape
//! found is `<` opened again and again with no `>` (the grammar keeps a
//! template argument list and a comparison both alive);
//! [`bounds::angle_depth`] counts it on the bytes before the parser runs,
//! so such a file is at the floor without being parsed. The hostile-input
//! tests print the times measured at the bounds.
//!
//! # The linkage guard
//!
//! A header written for both languages wraps its declarations in
//!
//! ```text
//! #ifdef __cplusplus
//! extern "C" {
//! #endif
//! ...
//! #ifdef __cplusplus
//! }
//! #endif
//! ```
//!
//! With the preprocessor not run, the grammar sees an `extern "C" {` whose
//! brace closes inside another conditional, and the file would stay at the
//! floor. [`linkage_guard`] recognises the pair by its lines, in this exact
//! form only: three consecutive lines each; spaces and tabs may lead, trail
//! and separate the words; the `}` line and the two `#endif` lines may end
//! in one comment closed on its line; nothing else may stand on them. The
//! file must hold exactly one opening triple and exactly one closing
//! triple, the opening first. Then the parser is handed the bytes with
//! those six lines turned to spaces (the same length, so every span is an
//! offset into the file as it is), and the guard is kept only if the tree
//! of those bytes holds no `ERROR` and no `MISSING` node and both triples
//! lie at file level in the same list (the translation unit or the same
//! branch of the same conditionals; not in a comment, a namespace, a class
//! or a body). Otherwise the file is parsed as it is and stands as it did
//! without this rule. `#if defined(__cplusplus)` is not recognised: no
//! tracked file of this repository writes it.
//!
//! A kept guard is two [`HoleKind::LinkageGuard`] holes (the lines nobody
//! parsed), and a function declared between them is `c_linkage`: compiled
//! as C it has C linkage, compiled as C++ it stands inside `extern "C"`.
//! The digests read the file's own bytes; the blanked lines hold no token
//! of any symbol.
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
//!   under `extern "C"` (a block, or the recognised linkage guard) and
//!   `c_unmarked` at file scope with no linkage written. Inside a namespace
//!   with no `extern "C"`, and under `extern "C++"`, it is neither. Each
//!   carries a signature digest, `SHA-256(`[`C_SIGNATURE_DOMAIN`]` 0x00
//!   tokens)` over the declaration's tokens without its body, its member
//!   initializer list, its closing `;`, the keyword `extern`, the other
//!   declarators of the same declaration, and the name each parameter
//!   declares (at any depth of the parameter list). So `extern int f(int
//!   a);` and `int f(int b) { .. }` share it: a linker joins by name and a
//!   parameter's name is no part of what is declared. Everything else is
//!   kept as written: `f()` and `f(void)`, `unsigned` and `unsigned int`,
//!   a macro before the type, a default argument are different tokens and
//!   different digests. It is not the surface digest, which keeps the
//!   symbol's kind and the parameter names and is what a change is
//!   measured by.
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
use crate::code_graph::{
    AbiItem, AbiRole, ClaimedRef, CodePath, FloorReason, Hole, HoleKind, IncludeForm, Language,
    ModDecl, ParseStatus, PathAttr, Place, Reference, Span, Symbol, SymbolKind, UnitFacts,
    Visibility, ANONYMOUS_NAMESPACE, MAX_ELEMENTS, MAX_SEGMENTS, MAX_SEGMENT_BYTES,
    MAX_SYMBOL_NAME_BYTES, MAX_UNIT_BYTES,
};
use crate::line_of;
use crate::render::{sha256, PIECE};
use om_ir::digest::Digest32;
use std::collections::{BTreeSet, HashSet};
use tree_sitter::Node;

/// Domain of a C-family surface digest.
pub const C_SURFACE_DOMAIN: &[u8] = b"om-code-c-surface-v1";
/// Domain of a C-family body digest.
pub const C_BODY_DOMAIN: &[u8] = b"om-code-c-body-v1";
/// Domain of the signature digest of a C-family ABI name.
pub const C_SIGNATURE_DOMAIN: &[u8] = b"om-code-c-abi-signature-v1";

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

// ------------------------------------------------------------- linkage guard

/// The recognised linkage guard of a file: the byte ranges of its opening
/// and closing triples of lines (each from the first byte of its first
/// line to the end of its third, the line break left out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guard {
    pub open: Span,
    pub close: Span,
}

fn skip_blank(t: &[u8]) -> &[u8] {
    let n = t.iter().take_while(|b| matches!(b, b' ' | b'\t')).count();
    &t[n..]
}

/// Whether `rest` is nothing, or one comment that ends on this line: `//`
/// to the end (not ending in a line continuation), or `/* .. */` with
/// nothing after its first `*/`.
fn only_a_comment(rest: &[u8]) -> bool {
    let rest = skip_blank(rest);
    if rest.is_empty() {
        return true;
    }
    if rest.starts_with(b"//") {
        return rest.last() != Some(&b'\\');
    }
    if rest.starts_with(b"/*") {
        let body = &rest[2..];
        return match body.windows(2).position(|w| w == b"*/") {
            Some(at) => skip_blank(&body[at + 2..]).is_empty(),
            None => false,
        };
    }
    false
}

/// What one line of a guard triple is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardLine {
    /// `#ifdef __cplusplus`
    IfdefCplusplus,
    /// `extern "C" {`
    ExternOpen,
    /// `}` and at most a comment.
    Close,
    /// `#endif` and at most a comment.
    Endif,
    Other,
}

fn guard_line(line: &[u8]) -> GuardLine {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let mut end = line.len();
    while end > 0 && matches!(line[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    let t = skip_blank(&line[..end]);
    if let Some(d) = t.strip_prefix(b"#") {
        let d = skip_blank(d);
        if let Some(rest) = d.strip_prefix(b"ifdef") {
            let name = skip_blank(rest);
            if name.len() < rest.len() && name == b"__cplusplus" {
                return GuardLine::IfdefCplusplus;
            }
        } else if let Some(rest) = d.strip_prefix(b"endif") {
            // Nothing, or one comment: a letter right after `endif` is
            // neither, so another directive name never passes.
            if only_a_comment(rest) {
                return GuardLine::Endif;
            }
        }
        return GuardLine::Other;
    }
    if let Some(rest) = t.strip_prefix(b"extern") {
        let lit = skip_blank(rest);
        if lit.len() < rest.len() {
            if let Some(brace) = lit.strip_prefix(b"\"C\"") {
                if skip_blank(brace) == b"{" {
                    return GuardLine::ExternOpen;
                }
            }
        }
        return GuardLine::Other;
    }
    if let Some(rest) = t.strip_prefix(b"}") {
        if only_a_comment(rest) {
            return GuardLine::Close;
        }
    }
    GuardLine::Other
}

/// The linkage guard of `bytes`, by its lines alone: exactly one opening
/// triple and exactly one closing triple in the exact form of the module
/// documentation, the opening first. `None` for every other file. This is
/// a candidate: [`unit`] keeps it only when the tree of the blanked bytes
/// confirms it.
pub fn linkage_guard(bytes: &[u8]) -> Option<Guard> {
    let mut lines: Vec<(usize, usize, GuardLine)> = Vec::new();
    let mut start = 0usize;
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'\n' {
            lines.push((start, i, guard_line(&bytes[start..i])));
            start = i + 1;
        }
    }
    if start < bytes.len() {
        lines.push((start, bytes.len(), guard_line(&bytes[start..])));
    }
    let mut open: Vec<Span> = Vec::new();
    let mut close: Vec<Span> = Vec::new();
    for w in lines.windows(3) {
        if w[0].2 != GuardLine::IfdefCplusplus || w[2].2 != GuardLine::Endif {
            continue;
        }
        // The carriage return of a CRLF line end is part of the line
        // break, not of the triple.
        let cr = usize::from(w[2].1 > w[2].0 && bytes[w[2].1 - 1] == b'\r');
        let span = Span {
            start: w[0].0 as u32,
            end: (w[2].1 - cr) as u32,
        };
        match w[1].2 {
            GuardLine::ExternOpen => open.push(span),
            GuardLine::Close => close.push(span),
            _ => {}
        }
    }
    match (&open[..], &close[..]) {
        ([o], [c]) if o.end < c.start => Some(Guard {
            open: *o,
            close: *c,
        }),
        _ => None,
    }
}

/// `bytes` with the guard's lines turned to spaces: the same length, the
/// line breaks kept.
fn blanked(bytes: &[u8], guard: &Guard) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for span in [guard.open, guard.close] {
        for b in &mut out[span.start as usize..span.end as usize] {
            if !matches!(*b, b'\n' | b'\r') {
                *b = b' ';
            }
        }
    }
    out
}

/// The innermost node that spans `span`, when it and everything above it
/// is a file-level list (the translation unit, or a branch of a
/// preprocessor conditional): its id.
fn file_level_list(root: Node<'_>, span: Span) -> Option<usize> {
    let inner = root.descendant_for_byte_range(span.start as usize, span.end as usize)?;
    let mut n = inner;
    loop {
        if !matches!(
            n.kind(),
            "translation_unit"
                | "preproc_if"
                | "preproc_ifdef"
                | "preproc_else"
                | "preproc_elif"
                | "preproc_elifdef"
        ) {
            return None;
        }
        match n.parent() {
            Some(p) => n = p,
            None => return Some(inner.id()),
        }
    }
}

/// Whether both triples of `guard` lie at file level in the same list of
/// the tree of the blanked bytes.
fn guard_confirmed(root: Node<'_>, guard: &Guard) -> bool {
    match (
        file_level_list(root, guard.open),
        file_level_list(root, guard.close),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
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
    if let Err(at) = bounds::angle_depth(bytes) {
        return fl(FloorReason::NestingBound, point(at));
    }
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_cpp::LANGUAGE.into())
        .map_err(|e| format!("the pinned grammar does not load: {e}"))?;
    if let Some(guard) = linkage_guard(bytes) {
        let handed = blanked(bytes, &guard);
        let tree = parser
            .parse(&handed, None)
            .ok_or_else(|| "the parser returned no tree".to_string())?;
        let scan = scan_tree(tree.root_node());
        if scan.first.is_none() && guard_confirmed(tree.root_node(), &guard) {
            return collect(file_key, bytes, tree.root_node(), scan, Some(guard));
        }
        // Not confirmed: the file is read as it is, as if no line had been
        // recognised.
    }
    let tree = parser
        .parse(bytes, None)
        .ok_or_else(|| "the parser returned no tree".to_string())?;
    let scan = scan_tree(tree.root_node());
    collect(file_key, bytes, tree.root_node(), scan, None)
}

/// The facts of a parsed tree, or the floor its scan or its walk asks for.
/// `bytes` are the file's own; with a guard the tree is of the blanked
/// bytes, whose every token has the same offsets and the same text.
fn collect(
    file_key: Digest32,
    bytes: &[u8],
    root: Node<'_>,
    scan: TreeScan,
    guard: Option<Guard>,
) -> Result<UnitFacts, String> {
    let fl = |reason, at| Ok(floor(file_key, bytes, reason, at, 0, 0));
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
        guard,
        fault: None,
        rendered: 0,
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
fn tokens(root: Node<'_>, src: &[u8], skip: &HashSet<usize>, out: &mut Vec<u8>) {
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

fn signature_digest(rendering: &[u8]) -> Digest32 {
    let mut pre = Vec::with_capacity(C_SIGNATURE_DOMAIN.len() + 1 + rendering.len());
    pre.extend_from_slice(C_SIGNATURE_DOMAIN);
    pre.push(0);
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

/// The function declarator that wraps the declared name of `d`, when `d`
/// declares a function (the same walk as [`declared`]).
fn function_declarator<'t>(mut d: Node<'t>) -> Option<Node<'t>> {
    let mut last = None;
    loop {
        let kind = d.kind();
        if is_name(kind) {
            return last;
        }
        if kind == "structured_binding_declarator" {
            return None;
        }
        if kind == "function_declarator" {
            last = Some(d);
        } else if kind != "parenthesized_declarator" {
            last = None;
        }
        d = inner_declarator(d)?;
    }
}

/// The ids of the name nodes the parameters under `list` declare, at any
/// depth (the parameters of a parameter that is a function, too).
/// Iterative.
fn parameter_names(list: Node<'_>, out: &mut HashSet<usize>) {
    let mut cur = list.walk();
    loop {
        let n = cur.node();
        if matches!(
            n.kind(),
            "parameter_declaration"
                | "optional_parameter_declaration"
                | "variadic_parameter_declaration"
        ) {
            if let Some(d) = n.child_by_field_name("declarator") {
                if let Declared::Function(name) | Declared::Other(name) = declared(d) {
                    if name.kind() == "identifier" {
                        out.insert(name.id());
                    }
                }
            }
        }
        if cur.goto_first_child() {
            continue;
        }
        loop {
            if cur.goto_next_sibling() {
                break;
            }
            if !cur.goto_parent() || cur.node().id() == list.id() {
                return;
            }
        }
    }
}

struct Collector<'s> {
    src: &'s [u8],
    syms: Vec<CSym>,
    refs: Vec<CRef>,
    abi: Vec<(usize, AbiRole, Vec<u8>, Digest32)>,
    /// The recognised linkage guard.
    guard: Option<Guard>,
    /// The first construct that keeps the file at the floor.
    fault: Option<(FloorReason, Span)>,
    /// Bytes of the nodes rendered into symbols so far.
    rendered: usize,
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
        skip: &HashSet<usize>,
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
        // What a surface costs is what its node holds, and symbols may
        // share a node's text: one count over the file, before rendering.
        self.rendered += node.end_byte() - node.start_byte();
        if self.syms.len() >= MAX_ELEMENTS || self.rendered > bounds::MAX_C_RENDERED_BYTES {
            self.fail(FloorReason::NotModelled, span);
            return None;
        }
        let mut surface = Vec::new();
        tokens(node, self.src, skip, &mut surface);
        let body = if whole_body && !skip.is_empty() {
            let mut whole = Vec::new();
            tokens(node, self.src, &HashSet::new(), &mut whole);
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

    /// Whether `node` stands between the two triples of the recognised
    /// linkage guard.
    fn in_guard(&self, node: Node<'_>) -> bool {
        self.guard.is_some_and(|g| {
            node.start_byte() >= g.open.end as usize && node.end_byte() <= g.close.start as usize
        })
    }

    /// The signature digest of the function `declarator` declares in
    /// `decl` (the module documentation says which tokens it leaves out).
    /// `skip` are the body and the other declarators.
    fn signature(&self, decl: Node<'_>, declarator: Node<'_>, skip: &HashSet<usize>) -> Digest32 {
        let mut skip = skip.clone();
        let mut cur = decl.walk();
        for child in decl.children(&mut cur) {
            let is_extern =
                child.kind() == "storage_class_specifier" && self.text(child) == b"extern";
            if is_extern || child.kind() == ";" {
                skip.insert(child.id());
            }
        }
        let params =
            function_declarator(declarator).and_then(|f| f.child_by_field_name("parameters"));
        if let Some(params) = params {
            parameter_names(params, &mut skip);
        }
        let mut rendering = Vec::new();
        tokens(decl, self.src, &skip, &mut rendering);
        signature_digest(&rendering)
    }

    /// Lists a function as an ABI name when a linker could join it by name.
    fn abi_of(
        &mut self,
        id: usize,
        name: Node<'_>,
        decl: Node<'_>,
        declarator: Node<'_>,
        skip: &HashSet<usize>,
        ctx: &Ctx,
    ) {
        if name.kind() != "identifier" || ctx.in_class || ctx.in_template || self.is_static(decl) {
            return;
        }
        let linkage = if ctx.linkage == Linkage::Unmarked && self.in_guard(decl) {
            Linkage::C
        } else {
            ctx.linkage
        };
        let role = match linkage {
            Linkage::C => AbiRole::CLinkage,
            Linkage::Unmarked if !ctx.in_namespace => AbiRole::CUnmarked,
            _ => return,
        };
        let signature = self.signature(decl, declarator, skip);
        self.abi
            .push((id, role, self.text(name).to_vec(), signature));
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
                let skip: HashSet<usize> = body.iter().map(|b| b.id()).collect();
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
                let named = |d| !matches!(declared(d), Declared::Nothing);
                self.each_declarator(node, span, &ctx, named, |c, d, span, skip, ctx| {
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
                    self.leaf(SymbolKind::TypeAlias, name, node, span, &ctx);
                }
            }
            "struct_specifier" | "union_specifier" | "class_specifier" | "enum_specifier" => {
                self.type_specifier(node, span, ctx, work)
            }
            "preproc_def" | "preproc_function_def" => {
                if let Some(n) = node.child_by_field_name("name") {
                    let name = self.text(n).to_vec();
                    self.leaf(SymbolKind::MacroDef, name, node, span, &ctx);
                }
            }
            "preproc_include" => self.include(node, &ctx),
            _ => {}
        }
    }

    /// A symbol whose surface and body are every token of `node`.
    fn leaf(
        &mut self,
        kind: SymbolKind,
        name: Vec<u8>,
        node: Node<'_>,
        span: Span,
        ctx: &Ctx,
    ) -> Option<usize> {
        self.symbol(kind, name, node, span, &HashSet::new(), false, ctx)
    }

    /// Calls `f` for each `declarator` child of `node` that `makes` a
    /// symbol, with the span the symbol takes and the node ids its surface
    /// leaves out (the other declarators). A surface keeps the commas
    /// between them all, so each symbol costs as much as the declaration is
    /// long ([`bounds::MAX_C_RENDERED_BYTES`]).
    fn each_declarator<'t>(
        &mut self,
        node: Node<'t>,
        span: Span,
        ctx: &Ctx,
        makes: impl Fn(Node<'t>) -> bool,
        mut f: impl FnMut(&mut Self, Node<'t>, Span, &HashSet<usize>, &Ctx),
    ) {
        let mut cur = node.walk();
        let ds: Vec<Node<'t>> = node
            .children_by_field_name("declarator", &mut cur)
            .collect();
        let chosen: Vec<Node<'t>> = ds.iter().copied().filter(|d| makes(*d)).collect();
        // Each of them will be charged the whole of `node`: a declaration
        // that cannot fit is not rendered at all.
        let cost = chosen
            .len()
            .saturating_mul(node.end_byte() - node.start_byte());
        if self.rendered.saturating_add(cost) > bounds::MAX_C_RENDERED_BYTES {
            return self.fail(FloorReason::NotModelled, span);
        }
        let mut others: HashSet<usize> = ds.iter().map(|d| d.id()).collect();
        for d in chosen {
            others.remove(&d.id());
            let span = if ds.len() == 1 { span } else { span_of(d) };
            f(self, d, span, &others, ctx);
            others.insert(d.id());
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
        let function = |d| matches!(declared(d), Declared::Function(_));
        self.each_declarator(node, span, &ctx, function, |c, d, span, skip, ctx| {
            if let Declared::Function(name) = declared(d) {
                let text = c.fn_name(name);
                let id = c.symbol(SymbolKind::ExternFn, text, node, span, skip, false, ctx);
                if let Some(id) = id {
                    c.abi_of(id, name, node, d, skip, ctx);
                }
            }
        });
    }

    fn function_definition(&mut self, node: Node<'_>, span: Span, ctx: &Ctx) {
        let declarator = node.child_by_field_name("declarator");
        let (Some(declarator), Some(Declared::Function(name))) =
            (declarator, declarator.map(declared))
        else {
            // A body nobody names: this build states no facts for it.
            return self.fail(FloorReason::NotModelled, span_of(node));
        };
        let mut skip: HashSet<usize> = HashSet::new();
        let mut cur = node.walk();
        // By the cursor: asking the node for a child's field by its index
        // walks the children before it, and a comment is a child.
        if cur.goto_first_child() {
            loop {
                let child = cur.node();
                if cur.field_name() == Some("body") || child.kind() == "field_initializer_list" {
                    skip.insert(child.id());
                }
                if !cur.goto_next_sibling() {
                    break;
                }
            }
        }
        let text = self.fn_name(name);
        let id = self.symbol(SymbolKind::Function, text, node, span, &skip, true, ctx);
        if let Some(id) = id {
            self.abi_of(id, name, node, declarator, &skip, ctx);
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
                match self.leaf(kind, name, node, span, &ctx) {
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
            guard,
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
        references.sort_by(crate::code_graph::reference_cmp);
        let mut abi: Vec<AbiItem> = abi
            .into_iter()
            .map(|(sym, role, name, signature)| AbiItem {
                symbol: sym_new[sym],
                role,
                name,
                signature: Some(signature),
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
            holes: guard
                .iter()
                .flat_map(|g| [g.open, g.close])
                .map(|span| Hole {
                    enclosing: None,
                    span,
                    kind: HoleKind::LinkageGuard,
                    claimed: Vec::new(),
                })
                .collect(),
            abi,
        })
    }
}
