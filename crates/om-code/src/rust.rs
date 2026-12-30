//! The Rust unit parser: `syn` over one file, and the walk that collects
//! its symbols, references, matches and holes (R22 card section 22, D2).
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.
//!
//! # What is collected, exactly
//!
//! Symbols (D2), each with its parent (the innermost symbol whose item
//! holds it: a module, an enum for its variants, a trait or an impl for
//! their items, a function for the items in its body):
//! module, function (free, method, associated, trait declaration), struct
//! (and union), enum, variant, trait (and trait alias), impl, const
//! (also associated), static (also in an `extern` block), type alias (also
//! associated, and an opaque `extern` type), `macro_rules!` definition,
//! `extern` function. A `#[macro_export]` macro is public; any other
//! `macro_rules!` is private.
//!
//! Surface digest pieces, in this order, for each kind (see
//! [`crate::render`] for the rendering; doc comments never count):
//! - function, extern function: attributes, visibility, signature (no body);
//! - const: attributes, visibility, name, generics, type (no value);
//! - static: attributes, visibility, mutability, name, type (no value);
//! - struct, union, enum, variant, type alias, trait alias, macro
//!   definition, extern type outside a trait or impl: the whole item (for an
//!   enum: each variant's name, fields, field types and discriminant, in
//!   order);
//! - trait: attributes, visibility, `unsafe`, `auto`, name, generics with
//!   the where clause, supertraits, then one piece per item: a function's
//!   attributes and signature, a const's attributes, name, generics and
//!   type, a type's attributes, name, generics, bounds and default, a
//!   macro call's tokens;
//! - impl: attributes, `default`, `unsafe`, generics with the where clause,
//!   `!` and trait, self type, then one piece per item: a function's
//!   attributes, visibility, `default` and signature, a const's attributes,
//!   visibility, name, generics and type, a type's attributes, visibility,
//!   name, generics and target, a macro call's tokens;
//! - an item of a trait or impl that has a symbol of its own (function,
//!   const, type): the same one piece as in its container's list;
//! - module: attributes, visibility, name (what it holds has symbols, and
//!   digests, of its own).
//!
//! The body digest is over the item's whole token stream (attributes
//! included, doc comments not).
//!
//! References, outside every hole: `use` and `extern crate` leaves
//! (import), type paths and trait bounds (type), value paths and struct
//! literals (expression), path, tuple-struct and struct patterns and
//! upper-case identifier patterns (pattern), an impl's trait and its self
//! type when that is a path, and method names. Generic arguments are
//! references of their own. Attributes are not read (`derive`, `cfg`,
//! `doc` and the rest name nothing here), nor is a `pub(in path)`
//! restriction, nor a format string's implicit captures (`"{x}"`).
//!
//! ABI names (packet CODE-3; [`crate::code_graph::UnitFacts::abi`]): a
//! function of an `extern` block whose ABI is `"C"`, `"C-unwind"` or not
//! written is an import, under its `link_name` when that is one string
//! literal and under its identifier otherwise; a function item (free or in
//! an impl) written `extern "C"` (or `"C-unwind"`, or bare `extern`) with
//! `no_mangle` or `export_name` is an export, under the `export_name`
//! literal or its identifier. `#[unsafe(..)]` forms are read. A `cfg_attr`
//! that names `no_mangle` lists the item (both sides of a configuration are
//! kept); one that names `link_name` or `export_name`, a second such
//! attribute, and a value that is not a non-empty string literal make the
//! item `rust_unreadable`: listed, never linked. Not listed, and stated as
//! holes of this packet: statics of an `extern` block, other ABIs
//! (`"system"`, `"stdcall"`), `no_mangle` functions with the Rust ABI, and
//! `#[link(..)]`, which names a library, not a symbol.
//!
//! Matches: every `match` expression, with the pattern references of its
//! arms and its catch-all flag ([`catches_all`]), and every `matches!` call
//! that parses (a match whose implicit `_ => false` arm catches all).
//!
//! Standard expression macros: a call whose path is one of [`EXPR_MACROS`]
//! alone, or after `std`, `core` or `alloc` (with or without a leading
//! `::`), is parsed as what it holds: comma-separated expressions (a
//! trailing comma allowed); `vec![x; n]` also as its repeat form;
//! `matches!(e, pattern)` and `matches!(e, pattern if guard)` with the
//! pattern as a pattern. A named format argument (`name = value`) gives
//! only its value. A user macro that shadows one of these names is read as
//! the standard one: nothing here resolves names. A call that does not
//! parse, and every other macro call, is a hole: its span, its path, and
//! the path-shaped token runs inside it as claimed references (an
//! identifier right after `'` or `$` starts none). Holes are not looked
//! into further: a macro call inside a hole is part of that hole.

use crate::bounds;
use crate::code_graph::{
    AbiItem, AbiRole, ClaimedRef, CodePath, Hole, HoleKind, Language, MatchFact, ModDecl,
    ParseStatus, PathAttr, Place, Reference, Span, Symbol, SymbolKind, UnitFacts, Visibility,
    MAX_ABI_NAME_BYTES, MAX_ELEMENTS, MAX_SEGMENTS, MAX_SEGMENT_BYTES, MAX_SYMBOL_NAME_BYTES,
    MAX_UNIT_BYTES,
};
use crate::line_of;
use crate::render::{self, Body, Surface};
use om_ir::digest::Digest32;
use proc_macro2::{LineColumn, TokenStream, TokenTree};
use quote::ToTokens;
use std::str::FromStr;
use syn::parse::{ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Expr, Item, Pat, Token, Type};

/// The standard macros whose bodies are parsed as expressions.
pub const EXPR_MACROS: [&str; 20] = [
    "assert",
    "assert_eq",
    "assert_ne",
    "debug_assert",
    "debug_assert_eq",
    "debug_assert_ne",
    "vec",
    "format",
    "print",
    "println",
    "eprint",
    "eprintln",
    "write",
    "writeln",
    "panic",
    "unreachable",
    "todo",
    "unimplemented",
    "dbg",
    "matches",
];

/// Strict and reserved keywords of Rust 2021 and 2024. A claimed run that
/// is one of these alone (other than a path head) is not a path.
const KEYWORDS: [&str; 51] = [
    "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for",
    "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use", "where",
    "while", "async", "await", "dyn", "abstract", "become", "box", "do", "final", "macro",
    "override", "priv", "typeof", "unsized", "virtual", "yield", "try",
];
const PATH_HEADS: [&str; 4] = ["crate", "self", "super", "Self"];

/// The unit facts of `bytes`; `Err` only when this crate breaks its own
/// rules (a span with no place in the file, or facts that fail their check).
pub(crate) fn unit(file_key: Digest32, bytes: &[u8]) -> Result<UnitFacts, String> {
    let byte_len = bytes.len() as u64;
    let refused = |line: u32, reason: String| {
        UnitFacts::refused(file_key, byte_len, line, reason.into_bytes())
    };
    if byte_len > u64::from(MAX_UNIT_BYTES) {
        return Ok(refused(
            line_of(bytes, MAX_UNIT_BYTES as usize),
            format!("the file is {byte_len} bytes, longer than a unit may be ({MAX_UNIT_BYTES})"),
        ));
    }
    let text = match std::str::from_utf8(bytes) {
        Ok(t) => t,
        Err(e) => {
            return Ok(refused(
                line_of(bytes, e.valid_up_to()),
                format!(
                    "the file is not UTF-8 (first bad byte at offset {})",
                    e.valid_up_to()
                ),
            ))
        }
    };
    let masked = mask(text);
    let tokens = match TokenStream::from_str(&masked) {
        Ok(t) => t,
        Err(e) => {
            let line = clamp_line(e.span().start().line, text);
            return Ok(refused(line, format!("the lexer refused the file: {e}")));
        }
    };
    if let Err(b) = bounds::check(tokens.clone()) {
        return Ok(refused(clamp_line(b.line, text), b.reason));
    }
    let file: syn::File = match syn::parse2(tokens) {
        Ok(f) => f,
        Err(e) => {
            let line = clamp_line(e.span().start().line, text);
            return Ok(refused(line, format!("syn refused the file: {e}")));
        }
    };
    let mut c = Collector::new(&masked);
    for item in &file.items {
        c.visit_item(item);
    }
    if let Some(b) = c.broken.take() {
        return Err(b);
    }
    if let Some((line, reason)) = c.refusal.take() {
        return Ok(refused(line, reason));
    }
    c.finish(file_key, byte_len)
}

/// A line the lexer or parser named, held inside the file (a span at the
/// end of input names line 0 or one past the end).
fn clamp_line(line: usize, text: &str) -> u32 {
    let last = text.bytes().filter(|b| *b == b'\n').count() + 1;
    u32::try_from(line.clamp(1, last)).unwrap_or(u32::MAX)
}

/// The text with a byte-order mark and a shebang line blanked by spaces of
/// the same byte length (what `syn::parse_file` strips; blanking keeps
/// every offset an offset into the file). A first line starting `#![` is an
/// inner attribute, not a shebang, and is kept.
pub fn mask(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    if let Some(r) = rest.strip_prefix('\u{feff}') {
        out.push_str("   ");
        rest = r;
    }
    if let Some(after) = rest.strip_prefix("#!") {
        if !after.trim_start().starts_with('[') {
            let end = rest.find('\n').unwrap_or(rest.len());
            out.extend(std::iter::repeat_n(' ', end));
            rest = &rest[end..];
        }
    }
    out.push_str(rest);
    out
}

/// Byte offsets from the lexer's line and column. Columns count
/// characters, so a line that is not ASCII carries the byte offset of each
/// of its characters: walking the line for every span is quadratic, and one
/// `§` in a file printed on one line cost minutes.
struct Lines<'a> {
    text: &'a str,
    starts: Vec<usize>,
    /// `None` for an ASCII line; else each character's byte offset within the
    /// line, and the line's length last.
    wide: Vec<Option<Vec<usize>>>,
}

impl<'a> Lines<'a> {
    fn new(text: &'a str) -> Lines<'a> {
        let mut starts = vec![0];
        for (i, b) in text.bytes().enumerate() {
            if b == b'\n' {
                starts.push(i + 1);
            }
        }
        let wide = (0..starts.len())
            .map(|i| {
                let end = starts.get(i + 1).copied().unwrap_or(text.len());
                let line = &text[starts[i]..end];
                (!line.is_ascii()).then(|| {
                    let mut at: Vec<usize> = line.char_indices().map(|(b, _)| b).collect();
                    at.push(line.len());
                    at
                })
            })
            .collect();
        Lines { text, starts, wide }
    }

    fn offset(&self, lc: LineColumn) -> Option<u32> {
        let idx = lc.line.checked_sub(1)?;
        let start = *self.starts.get(idx)?;
        let end = self.starts.get(idx + 1).copied().unwrap_or(self.text.len());
        let within = match self.wide.get(idx)? {
            None => (lc.column <= end - start).then_some(lc.column)?,
            Some(at) => *at.get(lc.column)?,
        };
        u32::try_from(start + within).ok()
    }
}

struct Sym {
    kind: SymbolKind,
    name: Vec<u8>,
    parent: Option<usize>,
    span: Span,
    visibility: Visibility,
    surface: Digest32,
    body: Digest32,
    /// For a module: inline or not, and its `#[path]` attribute.
    module: Option<(bool, PathAttr)>,
}

struct Ref {
    path: CodePath,
    place: Place,
    enclosing: Option<usize>,
    span: Span,
}

struct Mat {
    enclosing: Option<usize>,
    span: Span,
    arms: Vec<usize>,
    catch_all: bool,
}

struct Hol {
    enclosing: Option<usize>,
    span: Span,
    path: CodePath,
    claimed: Vec<ClaimedRef>,
}

struct Collector<'a> {
    lines: Lines<'a>,
    syms: Vec<Sym>,
    refs: Vec<Ref>,
    mats: Vec<Mat>,
    holes: Vec<Hol>,
    /// The symbols whose items hold the walk now, innermost last.
    stack: Vec<usize>,
    /// The body digests of the inline modules around the walk, which take
    /// every byte of what is in them.
    bodies: Vec<Body>,
    /// The next item walked is one of the innermost such module's own.
    in_module: bool,
    /// The visibility a variant or a trait item takes from its parent.
    inherited: Vec<Visibility>,
    /// The pattern references of the arm being walked, innermost match last.
    captures: Vec<Vec<usize>>,
    /// Above 0 while a pattern is walked (a value path is then a pattern).
    in_pat: usize,
    expr_macros: u32,
    /// The ABI names (packet CODE-3): symbol, role, the name a linker sees.
    abi: Vec<(usize, AbiRole, Vec<u8>)>,
    /// Whether the `extern` block being walked has the C ABI, innermost
    /// last.
    foreign_c: Vec<bool>,
    /// The first construct this build refuses to state facts for.
    refusal: Option<(u32, String)>,
    /// This crate broke its own rules.
    broken: Option<String>,
}

fn visibility(v: &syn::Visibility) -> Visibility {
    match v {
        syn::Visibility::Public(_) => Visibility::Public,
        syn::Visibility::Restricted(_) => Visibility::Restricted,
        syn::Visibility::Inherited => Visibility::Private,
    }
}

fn tokens<T: ToTokens + ?Sized>(t: &T) -> TokenStream {
    t.to_token_stream()
}

fn attr_tokens(attrs: &[syn::Attribute]) -> TokenStream {
    let mut ts = TokenStream::new();
    for a in attrs {
        a.to_tokens(&mut ts);
    }
    ts
}

/// Whether an ABI string is the C one: `extern` with no string, `"C"` and
/// `"C-unwind"` (the same symbol names; unwinding is not a name).
fn is_c_abi(abi: &syn::Abi) -> bool {
    match &abi.name {
        None => true,
        Some(lit) => matches!(lit.value().as_str(), "C" | "C-unwind"),
    }
}

/// Whether `ts`, at any depth of delimiters, writes the identifier `word`.
/// Iterative.
fn names_ident(ts: TokenStream, word: &str) -> bool {
    let mut stack = vec![ts];
    while let Some(ts) = stack.pop() {
        for t in ts {
            match t {
                TokenTree::Ident(i) if i == word => return true,
                TokenTree::Group(g) => stack.push(g.stream()),
                _ => {}
            }
        }
    }
    false
}

/// What a `key = "literal"` attribute (`link_name`, `export_name`) says.
#[derive(Debug, PartialEq, Eq)]
enum NameAttr {
    Absent,
    Literal(Vec<u8>),
    /// Two of them, a value that is not a string literal, an empty or
    /// over-long value, or a `cfg_attr` that names the key (the
    /// configuration is not evaluated).
    Unreadable,
}

/// The meta an attribute applies: its own, or the one inside `unsafe(..)`.
fn applied_meta(a: &syn::Attribute) -> Option<syn::Meta> {
    if a.path().is_ident("unsafe") {
        a.parse_args::<syn::Meta>().ok()
    } else {
        Some(a.meta.clone())
    }
}

fn name_attribute(attrs: &[syn::Attribute], key: &str) -> NameAttr {
    let mut found = NameAttr::Absent;
    for a in attrs {
        if a.path().is_ident("cfg_attr") {
            if names_ident(tokens(&a.meta), key) {
                found = NameAttr::Unreadable;
            }
            continue;
        }
        let Some(meta) = applied_meta(a) else {
            if names_ident(tokens(&a.meta), key) {
                found = NameAttr::Unreadable;
            }
            continue;
        };
        if !meta.path().is_ident(key) {
            continue;
        }
        let value = match &meta {
            syn::Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(s),
                    ..
                }) => Some(s.value().into_bytes()),
                _ => None,
            },
            _ => None,
        };
        found = match (found, value) {
            (NameAttr::Absent, Some(v)) if !v.is_empty() && v.len() <= MAX_ABI_NAME_BYTES => {
                NameAttr::Literal(v)
            }
            _ => NameAttr::Unreadable,
        };
    }
    found
}

/// Whether the attributes write `no_mangle`: plain, inside `unsafe(..)`, or
/// under a `cfg_attr` (both sides of a configuration are kept, so the item
/// may be exported and is listed).
fn has_no_mangle(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| {
        if a.path().is_ident("cfg_attr") {
            return names_ident(tokens(&a.meta), "no_mangle");
        }
        match applied_meta(a) {
            Some(meta) => meta.path().is_ident("no_mangle"),
            None => names_ident(tokens(&a.meta), "no_mangle"),
        }
    })
}

fn upper_ident(ident: &syn::Ident) -> bool {
    let s = ident.to_string();
    let s = s.strip_prefix("r#").unwrap_or(&s);
    s.chars().next().is_some_and(char::is_uppercase)
}

/// True when an arm with this pattern and no guard catches every value: a
/// wildcard; an identifier pattern that is `ref` or `mut`, or starts with a
/// lower-case letter or `_` (a binding; `x @ p` catches all when `p` does);
/// an or-pattern with such a case; such a pattern in parentheses or behind
/// `&`; a tuple whose every element is one or `..`.
pub fn catches_all(p: &Pat) -> bool {
    match p {
        Pat::Wild(_) => true,
        Pat::Ident(i) => match &i.subpat {
            Some((_, sub)) => catches_all(sub),
            None => i.by_ref.is_some() || i.mutability.is_some() || !upper_ident(&i.ident),
        },
        Pat::Or(o) => o.cases.iter().any(catches_all),
        Pat::Paren(x) => catches_all(&x.pat),
        Pat::Reference(x) => catches_all(&x.pat),
        Pat::Tuple(t) => t
            .elems
            .iter()
            .all(|e| matches!(e, Pat::Rest(_)) || catches_all(e)),
        _ => false,
    }
}

fn is_std_macro(path: &syn::Path) -> Option<String> {
    let segs: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
    let name = match segs.as_slice() {
        [name] => name,
        [root, name] if ["std", "core", "alloc"].contains(&root.as_str()) => name,
        _ => return None,
    };
    if path.segments.iter().any(|s| !s.arguments.is_none()) {
        return None;
    }
    EXPR_MACROS.contains(&name.as_str()).then(|| name.clone())
}

enum Parsed {
    Exprs(Vec<Expr>),
    Matches(Box<Expr>, Box<Pat>, Option<Box<Expr>>),
}

fn parse_matches(input: ParseStream) -> syn::Result<Parsed> {
    let e: Expr = input.parse()?;
    input.parse::<Token![,]>()?;
    let p = Pat::parse_multi_with_leading_vert(input)?;
    let guard = if input.peek(Token![if]) {
        input.parse::<Token![if]>()?;
        Some(Box::new(input.parse::<Expr>()?))
    } else {
        None
    };
    if input.peek(Token![,]) {
        input.parse::<Token![,]>()?;
    }
    Ok(Parsed::Matches(Box::new(e), Box::new(p), guard))
}

fn parse_repeat(input: ParseStream) -> syn::Result<Parsed> {
    let a: Expr = input.parse()?;
    input.parse::<Token![;]>()?;
    let b: Expr = input.parse()?;
    Ok(Parsed::Exprs(vec![a, b]))
}

fn parse_list(input: ParseStream) -> syn::Result<Parsed> {
    let list = Punctuated::<Expr, Token![,]>::parse_terminated(input)?;
    Ok(Parsed::Exprs(list.into_iter().collect()))
}

fn parse_std(name: &str, body: TokenStream) -> Option<Parsed> {
    if name == "matches" {
        return parse_matches.parse2(body).ok();
    }
    if name == "vec" {
        if let Ok(p) = parse_repeat.parse2(body.clone()) {
            return Some(p);
        }
    }
    parse_list.parse2(body).ok()
}

fn named_format_value(e: &Expr) -> Option<&Expr> {
    match e {
        // The parser puts an attribute written first on the left side, so
        // the assignment itself has none.
        Expr::Assign(a) => match &*a.left {
            Expr::Path(p) if p.qself.is_none() && p.path.get_ident().is_some() => Some(&a.right),
            _ => None,
        },
        _ => None,
    }
}

impl<'a> Collector<'a> {
    fn new(text: &'a str) -> Collector<'a> {
        Collector {
            lines: Lines::new(text),
            syms: Vec::new(),
            refs: Vec::new(),
            mats: Vec::new(),
            holes: Vec::new(),
            stack: Vec::new(),
            bodies: Vec::new(),
            in_module: false,
            inherited: Vec::new(),
            captures: Vec::new(),
            in_pat: 0,
            expr_macros: 0,
            abi: Vec::new(),
            foreign_c: Vec::new(),
            refusal: None,
            broken: None,
        }
    }

    fn top(&self) -> Option<usize> {
        self.stack.last().copied()
    }

    fn span(&mut self, s: proc_macro2::Span) -> Span {
        let (a, b) = (s.start(), s.end());
        match (self.lines.offset(a), self.lines.offset(b)) {
            (Some(start), Some(end)) if start <= end => Span { start, end },
            _ => {
                if self.broken.is_none() {
                    self.broken = Some(format!(
                        "a span has no place in the file (from line {} column {} to line {} column {})",
                        a.line, a.column, b.line, b.column
                    ));
                }
                Span { start: 0, end: 0 }
            }
        }
    }

    fn refuse(&mut self, at: proc_macro2::Span, reason: String) {
        if self.refusal.is_none() {
            let line = u32::try_from(at.start().line.max(1)).unwrap_or(u32::MAX);
            self.refusal = Some((line, reason));
        }
    }

    fn unread(&mut self, ts: &TokenStream, what: &str) {
        let at = ts
            .clone()
            .into_iter()
            .next()
            .map_or_else(proc_macro2::Span::call_site, |t| t.span());
        self.refuse(
            at,
            format!("syn returned {what} tokens it does not model (Verbatim); no facts are stated for them"),
        );
    }

    fn ident_bytes(&mut self, ident: &syn::Ident) -> Vec<u8> {
        let s = ident.to_string().into_bytes();
        if s.len() > MAX_SEGMENT_BYTES {
            self.refuse(
                ident.span(),
                format!(
                    "an identifier is {} bytes, longer than {MAX_SEGMENT_BYTES}",
                    s.len()
                ),
            );
        }
        s
    }

    fn path_of(&mut self, p: &syn::Path, qself: bool) -> CodePath {
        if p.segments.len() > MAX_SEGMENTS {
            self.refuse(
                p.span(),
                format!(
                    "a path has {} segments, more than {MAX_SEGMENTS}",
                    p.segments.len()
                ),
            );
        }
        let segments = p
            .segments
            .iter()
            .map(|s| self.ident_bytes(&s.ident))
            .collect();
        CodePath {
            global: p.leading_colon.is_some(),
            qself,
            segments,
        }
    }

    /// The span of a path's identifiers: from the leading `::` or the first
    /// segment to the last segment's identifier.
    fn path_span(&mut self, p: &syn::Path) -> Span {
        let first = match (&p.leading_colon, p.segments.first()) {
            (Some(c), _) => c.spans[0],
            (None, Some(s)) => s.ident.span(),
            (None, None) => p.span(),
        };
        let last = p.segments.last().map_or(first, |s| s.ident.span());
        let a = self.span(first);
        let b = self.span(last);
        Span {
            start: a.start,
            end: b.end.max(a.start),
        }
    }

    fn reference(&mut self, path: CodePath, place: Place, span: Span) -> usize {
        let at = self.refs.len();
        let is_pattern = place == Place::Pattern;
        self.refs.push(Ref {
            path,
            place,
            enclosing: self.top(),
            span,
        });
        if is_pattern {
            if let Some(c) = self.captures.last_mut() {
                c.push(at);
            }
        }
        at
    }

    fn path_ref(&mut self, p: &syn::Path, qself: bool, place: Place) {
        let path = self.path_of(p, qself);
        let span = self.path_span(p);
        self.reference(path, place, span);
    }

    fn symbol(
        &mut self,
        kind: SymbolKind,
        name: Vec<u8>,
        visibility: Visibility,
        at: proc_macro2::Span,
        surface: &Surface,
        body: TokenStream,
    ) -> usize {
        if name.len() > MAX_SYMBOL_NAME_BYTES {
            self.refuse(
                at,
                format!(
                    "a symbol name is {} bytes, longer than {MAX_SYMBOL_NAME_BYTES}",
                    name.len()
                ),
            );
        }
        let span = self.span(at);
        self.syms.push(Sym {
            kind,
            name,
            parent: self.top(),
            span,
            visibility,
            surface: surface.digest(kind.tag()),
            body: render::body_digest(body),
            module: None,
        });
        self.syms.len() - 1
    }

    /// The name a linker sees for an identifier: a raw identifier without
    /// its `r#`.
    fn linker_name(ident: &syn::Ident) -> Vec<u8> {
        let s = ident.to_string();
        s.strip_prefix("r#").unwrap_or(&s).as_bytes().to_vec()
    }

    /// Lists a function of a C `extern` block as an import (its
    /// `link_name`, else its identifier).
    fn abi_import(&mut self, id: usize, ident: &syn::Ident, attrs: &[syn::Attribute]) {
        let own = Self::linker_name(ident);
        match name_attribute(attrs, "link_name") {
            NameAttr::Absent => self.abi.push((id, AbiRole::RustImport, own)),
            NameAttr::Literal(n) => self.abi.push((id, AbiRole::RustImport, n)),
            NameAttr::Unreadable => self.abi.push((id, AbiRole::RustUnreadable, own)),
        }
    }

    /// Lists a function item with the C ABI as an export when it writes
    /// `no_mangle` or `export_name`; with neither its symbol name is
    /// mangled and no C declaration can name it.
    fn abi_export(&mut self, id: usize, sig: &syn::Signature, attrs: &[syn::Attribute]) {
        if !sig.abi.as_ref().is_some_and(is_c_abi) {
            return;
        }
        let own = Self::linker_name(&sig.ident);
        match name_attribute(attrs, "export_name") {
            NameAttr::Literal(n) => self.abi.push((id, AbiRole::RustExport, n)),
            NameAttr::Unreadable => self.abi.push((id, AbiRole::RustUnreadable, own)),
            NameAttr::Absent => {
                if has_no_mangle(attrs) {
                    self.abi.push((id, AbiRole::RustExport, own));
                }
            }
        }
    }

    fn within(&mut self, id: usize, f: impl FnOnce(&mut Self)) {
        self.stack.push(id);
        f(self);
        self.stack.pop();
    }

    fn whole(t: TokenStream) -> Surface {
        let mut s = Surface::new();
        s.piece(t);
        s
    }

    fn item(&mut self, item: &Item) {
        let in_module = std::mem::take(&mut self.in_module);
        // An inline module is composed from its parts: see `item_mod`.
        if let Item::Mod(m) = item {
            if m.content.is_some() {
                return self.item_mod_inline(m, in_module);
            }
        }
        let at = item.span();
        let body = tokens(item);
        if in_module {
            self.hash(&render::render(body.clone()));
        }
        match item {
            Item::Const(c) => self.item_const(c, at, body),
            Item::Enum(e) => self.item_enum(e, at, body),
            Item::ExternCrate(x) => self.item_extern_crate(x),
            Item::Fn(f) => self.item_fn(f, at, body),
            Item::ForeignMod(m) => self.item_foreign_mod(m),
            Item::Impl(i) => self.item_impl(i, at, body),
            Item::Macro(m) => self.item_macro(m, at, body),
            Item::Mod(m) => self.item_mod(m, at, body),
            Item::Static(st) => self.item_static(st, at, body),
            Item::Struct(st) => self.item_struct(st, at, body),
            Item::Trait(t) => self.item_trait(t, at, body),
            Item::TraitAlias(t) => self.item_trait_alias(t, at, body),
            Item::Type(t) => self.item_type(t, at, body),
            Item::Union(u) => self.item_union(u, at, body),
            Item::Use(u) => self.item_use(u),
            Item::Verbatim(ts) => self.unread(ts, "item"),
            _ => self.refuse(
                at,
                "an item kind this build of syn added is not modelled".to_string(),
            ),
        }
    }

    fn item_const(&mut self, c: &syn::ItemConst, at: proc_macro2::Span, body: TokenStream) {
        let mut s = Surface::new();
        s.piece(attr_tokens(&c.attrs));
        s.piece(tokens(&c.vis));
        s.piece(tokens(&c.ident));
        s.piece(generics_tokens(&c.generics));
        s.piece(tokens(&*c.ty));
        let name = self.ident_bytes(&c.ident);
        let id = self.symbol(SymbolKind::Const, name, visibility(&c.vis), at, &s, body);
        self.within(id, |v| visit::visit_item_const(v, c));
    }

    fn item_enum(&mut self, e: &syn::ItemEnum, at: proc_macro2::Span, body: TokenStream) {
        let name = self.ident_bytes(&e.ident);
        let vis = visibility(&e.vis);
        let id = self.symbol(
            SymbolKind::Enum,
            name,
            vis,
            at,
            &Self::whole(body.clone()),
            body,
        );
        self.inherited.push(vis);
        self.within(id, |v| visit::visit_item_enum(v, e));
        self.inherited.pop();
    }

    fn item_extern_crate(&mut self, x: &syn::ItemExternCrate) {
        let seg = self.ident_bytes(&x.ident);
        let alias = x.rename.as_ref().map(|(_, a)| a.to_string().into_bytes());
        let start = self.span(x.ident.span());
        let end = match &x.rename {
            Some((_, a)) => self.span(a.span()),
            None => start,
        };
        self.reference(
            CodePath {
                global: false,
                qself: false,
                segments: vec![seg],
            },
            Place::Import { alias, glob: false },
            Span {
                start: start.start,
                end: end.end,
            },
        );
    }

    fn item_fn(&mut self, f: &syn::ItemFn, at: proc_macro2::Span, body: TokenStream) {
        let mut s = Surface::new();
        s.piece(attr_tokens(&f.attrs));
        s.piece(tokens(&f.vis));
        s.piece(tokens(&f.sig));
        let name = self.ident_bytes(&f.sig.ident);
        let id = self.symbol(SymbolKind::Function, name, visibility(&f.vis), at, &s, body);
        self.abi_export(id, &f.sig, &f.attrs);
        self.within(id, |v| visit::visit_item_fn(v, f));
    }

    fn item_foreign_mod(&mut self, m: &syn::ItemForeignMod) {
        self.foreign_c.push(is_c_abi(&m.abi));
        visit::visit_item_foreign_mod(self, m);
        self.foreign_c.pop();
    }

    fn item_macro(&mut self, m: &syn::ItemMacro, at: proc_macro2::Span, body: TokenStream) {
        let is_rules = m.mac.path.is_ident("macro_rules");
        match (&m.ident, is_rules) {
            (Some(ident), true) => {
                let exported = m.attrs.iter().any(|a| a.path().is_ident("macro_export"));
                let vis = if exported {
                    Visibility::Public
                } else {
                    Visibility::Private
                };
                let name = self.ident_bytes(ident);
                let id = self.symbol(
                    SymbolKind::MacroDef,
                    name,
                    vis,
                    at,
                    &Self::whole(body.clone()),
                    body,
                );
                // The body is a hole (packet CODE-2): what it
                // expands to is code nobody parsed, and a match on
                // an enum written there is a seam the link step
                // can only see at file level.
                let span = self.span(m.mac.span());
                self.within(id, |v| v.hole(&m.mac, span));
            }
            _ => self.visit_macro(&m.mac),
        }
    }

    /// `mod m;`.
    fn item_mod(&mut self, m: &syn::ItemMod, at: proc_macro2::Span, body: TokenStream) {
        self.module(m, at, render::body_digest(body));
    }

    fn module(&mut self, m: &syn::ItemMod, at: proc_macro2::Span, body: Digest32) -> usize {
        let mut s = Surface::new();
        s.piece(attr_tokens(&m.attrs));
        s.piece(tokens(&m.vis));
        s.piece(tokens(&m.ident));
        let name = self.ident_bytes(&m.ident);
        let empty = TokenStream::new();
        let id = self.symbol(SymbolKind::Module, name, visibility(&m.vis), at, &s, empty);
        self.syms[id].body = body;
        self.syms[id].module = Some((m.content.is_some(), path_attribute(&m.attrs)));
        id
    }

    /// Adds rendered bytes to the body of every module around the walk.
    fn hash(&mut self, rendering: &[u8]) {
        for b in &mut self.bodies {
            b.add(rendering);
        }
    }

    /// `mod m { .. }`, as `syn` prints it: the outer attributes and the
    /// words before the brace, then in the brace the inner attributes and
    /// the items.
    fn item_mod_inline(&mut self, m: &syn::ItemMod, in_module: bool) {
        let Some((brace, items)) = &m.content else {
            return;
        };
        let mut head = TokenStream::new();
        let mut inner = TokenStream::new();
        for a in &m.attrs {
            match a.style {
                syn::AttrStyle::Outer => a.to_tokens(&mut head),
                syn::AttrStyle::Inner(_) => a.to_tokens(&mut inner),
            }
        }
        m.vis.to_tokens(&mut head);
        m.unsafety.to_tokens(&mut head);
        m.mod_token.to_tokens(&mut head);
        m.ident.to_tokens(&mut head);
        let first = head.clone().into_iter().next().map(|t| t.span());
        let first = first.unwrap_or(m.mod_token.span);
        let at = first.join(brace.span.join()).unwrap_or(first);
        // The symbol comes before its items; its body is known after them.
        let id = self.module(m, at, Digest32([0; 32]));
        // A module inside something else of a module (a function, a
        // constant) is in that item's rendering already.
        let outside = if in_module {
            Vec::new()
        } else {
            std::mem::take(&mut self.bodies)
        };
        self.bodies.push(Body::new());
        self.hash(&render::render(head));
        self.hash(&render::BRACE_OPEN);
        self.hash(&render::render(inner));
        self.within(id, |v| {
            for item in items {
                v.in_module = true;
                v.visit_item(item);
            }
        });
        self.hash(&render::BRACE_CLOSE);
        if let Some(body) = self.bodies.pop() {
            self.syms[id].body = body.digest();
        }
        if !in_module {
            self.bodies = outside;
        }
    }

    fn item_static(&mut self, st: &syn::ItemStatic, at: proc_macro2::Span, body: TokenStream) {
        let mut s = Surface::new();
        s.piece(attr_tokens(&st.attrs));
        s.piece(tokens(&st.vis));
        s.piece(tokens(&st.mutability));
        s.piece(tokens(&st.ident));
        s.piece(tokens(&*st.ty));
        let name = self.ident_bytes(&st.ident);
        let id = self.symbol(SymbolKind::Static, name, visibility(&st.vis), at, &s, body);
        self.within(id, |v| visit::visit_item_static(v, st));
    }

    fn item_struct(&mut self, st: &syn::ItemStruct, at: proc_macro2::Span, body: TokenStream) {
        let name = self.ident_bytes(&st.ident);
        let id = self.symbol(
            SymbolKind::Struct,
            name,
            visibility(&st.vis),
            at,
            &Self::whole(body.clone()),
            body,
        );
        self.within(id, |v| visit::visit_item_struct(v, st));
    }

    fn item_trait(&mut self, t: &syn::ItemTrait, at: proc_macro2::Span, body: TokenStream) {
        let mut s = Surface::new();
        s.piece(attr_tokens(&t.attrs));
        s.piece(tokens(&t.vis));
        s.piece(tokens(&t.unsafety));
        s.piece(tokens(&t.auto_token));
        s.piece(tokens(&t.ident));
        s.piece(generics_tokens(&t.generics));
        s.piece(tokens(&t.supertraits));
        for ti in &t.items {
            s.piece(trait_item_signature(ti));
        }
        let name = self.ident_bytes(&t.ident);
        let vis = visibility(&t.vis);
        let id = self.symbol(SymbolKind::Trait, name, vis, at, &s, body);
        self.inherited.push(vis);
        self.within(id, |v| visit::visit_item_trait(v, t));
        self.inherited.pop();
    }

    fn item_trait_alias(
        &mut self,
        t: &syn::ItemTraitAlias,
        at: proc_macro2::Span,
        body: TokenStream,
    ) {
        let name = self.ident_bytes(&t.ident);
        let id = self.symbol(
            SymbolKind::Trait,
            name,
            visibility(&t.vis),
            at,
            &Self::whole(body.clone()),
            body,
        );
        self.within(id, |v| visit::visit_item_trait_alias(v, t));
    }

    fn item_type(&mut self, t: &syn::ItemType, at: proc_macro2::Span, body: TokenStream) {
        let name = self.ident_bytes(&t.ident);
        let id = self.symbol(
            SymbolKind::TypeAlias,
            name,
            visibility(&t.vis),
            at,
            &Self::whole(body.clone()),
            body,
        );
        self.within(id, |v| visit::visit_item_type(v, t));
    }

    fn item_union(&mut self, u: &syn::ItemUnion, at: proc_macro2::Span, body: TokenStream) {
        let name = self.ident_bytes(&u.ident);
        let id = self.symbol(
            SymbolKind::Struct,
            name,
            visibility(&u.vis),
            at,
            &Self::whole(body.clone()),
            body,
        );
        self.within(id, |v| visit::visit_item_union(v, u));
    }

    fn item_use(&mut self, u: &syn::ItemUse) {
        let mut prefix = Vec::new();
        self.use_tree(&u.tree, &mut prefix, u.leading_colon.is_some());
    }

    fn item_impl(&mut self, i: &syn::ItemImpl, at: proc_macro2::Span, body: TokenStream) {
        let self_text = render::text(tokens(&*i.self_ty));
        let name = match &i.trait_ {
            Some((bang, path, _)) => format!(
                "<impl {}{} for {}>",
                if bang.is_some() { "!" } else { "" },
                render::text(tokens(path)),
                self_text
            ),
            None => format!("<impl {self_text}>"),
        };
        let mut s = Surface::new();
        s.piece(attr_tokens(&i.attrs));
        s.piece(tokens(&i.defaultness));
        s.piece(tokens(&i.unsafety));
        s.piece(generics_tokens(&i.generics));
        match &i.trait_ {
            Some((bang, path, _)) => {
                let mut t = tokens(bang);
                path.to_tokens(&mut t);
                s.piece(t);
            }
            None => s.piece(TokenStream::new()),
        }
        s.piece(tokens(&*i.self_ty));
        for ii in &i.items {
            s.piece(impl_item_signature(ii));
        }
        let id = self.symbol(
            SymbolKind::Impl,
            name.into_bytes(),
            Visibility::Private,
            at,
            &s,
            body,
        );
        self.within(id, |v| {
            v.visit_generics(&i.generics);
            if let Some((_, path, _)) = &i.trait_ {
                v.path_ref(path, false, Place::ImplTrait);
                v.visit_path(path);
            }
            match &*i.self_ty {
                Type::Path(tp) if tp.qself.is_none() => {
                    v.path_ref(&tp.path, false, Place::ImplSelf);
                    v.visit_path(&tp.path);
                }
                other => v.visit_type(other),
            }
            for ii in &i.items {
                v.visit_impl_item(ii);
            }
        });
    }

    fn use_tree(&mut self, t: &syn::UseTree, prefix: &mut Vec<Vec<u8>>, global: bool) {
        match t {
            syn::UseTree::Path(p) => {
                let seg = self.ident_bytes(&p.ident);
                prefix.push(seg);
                self.use_tree(&p.tree, prefix, global);
                prefix.pop();
            }
            syn::UseTree::Name(n) => {
                let mut segments = prefix.clone();
                segments.push(self.ident_bytes(&n.ident));
                let span = self.span(n.ident.span());
                self.import(segments, global, None, false, span);
            }
            syn::UseTree::Rename(r) => {
                let mut segments = prefix.clone();
                segments.push(self.ident_bytes(&r.ident));
                let alias = self.ident_bytes(&r.rename);
                let a = self.span(r.ident.span());
                let b = self.span(r.rename.span());
                self.import(
                    segments,
                    global,
                    Some(alias),
                    false,
                    Span {
                        start: a.start,
                        end: b.end.max(a.start),
                    },
                );
            }
            syn::UseTree::Glob(g) => {
                let span = self.span(g.star_token.span);
                self.import(prefix.clone(), global, None, true, span);
            }
            syn::UseTree::Group(g) => {
                for t in &g.items {
                    self.use_tree(t, prefix, global);
                }
            }
        }
    }

    fn import(
        &mut self,
        segments: Vec<Vec<u8>>,
        global: bool,
        alias: Option<Vec<u8>>,
        glob: bool,
        span: Span,
    ) {
        if segments.len() > MAX_SEGMENTS {
            self.refuse(
                proc_macro2::Span::call_site(),
                format!(
                    "an import path has {} segments, more than {MAX_SEGMENTS}",
                    segments.len()
                ),
            );
        }
        self.reference(
            CodePath {
                global,
                qself: false,
                segments,
            },
            Place::Import { alias, glob },
            span,
        );
    }

    fn hole(&mut self, m: &syn::Macro, span: Span) {
        let path = self.path_of(&m.path, false);
        let claimed = self.claimed(m.tokens.clone());
        self.holes.push(Hol {
            enclosing: self.top(),
            span,
            path,
            claimed,
        });
    }

    /// The path-shaped runs of `ts`, in source order. Iterative.
    fn claimed(&mut self, ts: TokenStream) -> Vec<ClaimedRef> {
        let mut out = Vec::new();
        let mut stack: Vec<(Vec<TokenTree>, usize)> = vec![(ts.into_iter().collect(), 0)];
        while let Some((level, at)) = stack.last_mut() {
            let i = *at;
            if i >= level.len() {
                stack.pop();
                continue;
            }
            let is_colons = |k: usize| {
                matches!((level.get(k), level.get(k + 1)),
                    (Some(TokenTree::Punct(a)), Some(TokenTree::Punct(b)))
                        if a.as_char() == ':' && b.as_char() == ':'
                            && a.spacing() == proc_macro2::Spacing::Joint)
            };
            let after_sigil = i > 0
                && matches!(&level[i - 1], TokenTree::Punct(p) if p.as_char() == '\'' || p.as_char() == '$');
            let (global, first) = if is_colons(i)
                && matches!(level.get(i + 2), Some(TokenTree::Ident(_)))
                && !(i > 0 && matches!(level[i - 1], TokenTree::Ident(_)))
            {
                (true, i + 2)
            } else {
                (false, i)
            };
            match level.get(first) {
                Some(TokenTree::Ident(_)) if global || !after_sigil => {
                    let mut idents = Vec::new();
                    let mut k = first;
                    while let Some(TokenTree::Ident(id)) = level.get(k) {
                        idents.push(id.clone());
                        if is_colons(k + 1) && matches!(level.get(k + 3), Some(TokenTree::Ident(_)))
                        {
                            k += 3;
                        } else {
                            break;
                        }
                    }
                    *at = k + 1;
                    let start_span = level[i].span();
                    let keyword_alone = idents.len() == 1 && {
                        let s = idents[0].to_string();
                        KEYWORDS.contains(&s.as_str()) && !PATH_HEADS.contains(&s.as_str())
                    };
                    if !global && keyword_alone {
                        continue;
                    }
                    let last = idents.last().map_or(start_span, |x| x.span());
                    let segments: Vec<Vec<u8>> =
                        idents.iter().map(|x| self.ident_bytes(x)).collect();
                    let a = self.span(start_span);
                    let b = self.span(last);
                    if segments.len() <= MAX_SEGMENTS {
                        out.push(ClaimedRef {
                            path: CodePath {
                                global,
                                qself: false,
                                segments,
                            },
                            span: Span {
                                start: a.start,
                                end: b.end.max(a.start),
                            },
                        });
                    }
                }
                _ => {
                    *at = i + 1;
                    if let TokenTree::Group(g) = &level[i] {
                        let inner = g.stream().into_iter().collect();
                        stack.push((inner, 0));
                    }
                }
            }
        }
        out
    }

    fn finish(self, file_key: Digest32, byte_len: u64) -> Result<UnitFacts, String> {
        let Collector {
            syms,
            refs,
            mats,
            holes,
            expr_macros,
            abi,
            ..
        } = self;
        for (what, n) in [
            ("symbols", syms.len()),
            ("references", refs.len()),
            ("matches", mats.len()),
            ("holes", holes.len()),
        ] {
            if n > MAX_ELEMENTS {
                return Ok(UnitFacts::refused(
                    file_key,
                    byte_len,
                    1,
                    format!("the file has {n} {what}, more than a unit may hold ({MAX_ELEMENTS})")
                        .into_bytes(),
                ));
            }
        }
        // Symbols: ascending by start, then by end descending.
        let mut order: Vec<usize> = (0..syms.len()).collect();
        order.sort_by(|&a, &b| {
            syms[a]
                .span
                .start
                .cmp(&syms[b].span.start)
                .then(syms[b].span.end.cmp(&syms[a].span.end))
        });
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
                    visibility: s.visibility,
                    surface: s.surface,
                    body: s.body,
                }
            })
            .collect();
        let modules: Vec<ModDecl> = order
            .iter()
            .enumerate()
            .filter_map(|(new, &o)| {
                syms[o].module.as_ref().map(|(inline, attr)| ModDecl {
                    symbol: new as u32,
                    inline: *inline,
                    path_attr: attr.clone(),
                })
            })
            .collect();
        let mut with_old: Vec<(usize, Reference)> = refs
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                (
                    i,
                    Reference {
                        path: r.path,
                        place: r.place,
                        enclosing: remap(r.enclosing),
                        span: r.span,
                    },
                )
            })
            .collect();
        with_old.sort_by(|a, b| crate::code_graph::reference_cmp(&a.1, &b.1));
        let mut ref_new = vec![0u32; with_old.len()];
        for (new, (old, _)) in with_old.iter().enumerate() {
            ref_new[*old] = new as u32;
        }
        let references: Vec<Reference> = with_old.into_iter().map(|(_, r)| r).collect();
        let mut matches: Vec<MatchFact> = mats
            .into_iter()
            .map(|m| {
                let mut arms: Vec<u32> = m.arms.iter().map(|&a| ref_new[a]).collect();
                arms.sort_unstable();
                MatchFact {
                    enclosing: remap(m.enclosing),
                    span: m.span,
                    arms,
                    catch_all: m.catch_all,
                }
            })
            .collect();
        matches.sort_by_key(|m| (m.span.start, m.span.end));
        let mut holes: Vec<Hole> = holes
            .into_iter()
            .map(|h| {
                let mut claimed = h.claimed;
                claimed.sort_by_key(|c| (c.span.start, c.span.end));
                Hole {
                    enclosing: remap(h.enclosing),
                    span: h.span,
                    kind: HoleKind::MacroCall { path: h.path },
                    claimed,
                }
            })
            .collect();
        holes.sort_by_key(|h| (h.span.start, h.span.end));
        let mut abi: Vec<AbiItem> = abi
            .into_iter()
            .map(|(sym, role, name)| AbiItem {
                symbol: sym_new[sym],
                role,
                name,
                signature: None,
            })
            .collect();
        abi.sort();
        abi.dedup();
        let facts = UnitFacts {
            file_key,
            language: Language::Rust,
            byte_len,
            status: ParseStatus::Parsed,
            expr_macros,
            symbols,
            modules,
            references,
            matches,
            holes,
            abi,
        };
        facts.check().map_err(|e| e.to_string())?;
        Ok(facts)
    }
}

/// A module's `#[path]` attribute: none, one `path = "literal"`, or a form
/// this build does not read (two of them, a value that is not a string
/// literal, a `cfg_attr` whose tokens name `path`).
fn path_attribute(attrs: &[syn::Attribute]) -> PathAttr {
    let mut found = PathAttr::None;
    for a in attrs {
        if a.path().is_ident("path") {
            let value = match &a.meta {
                syn::Meta::NameValue(nv) => match &nv.value {
                    Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(s),
                        ..
                    }) => Some(s.value().into_bytes()),
                    _ => None,
                },
                _ => None,
            };
            found = match (found, value) {
                (PathAttr::None, Some(v)) if !v.is_empty() && v.len() <= MAX_SYMBOL_NAME_BYTES => {
                    PathAttr::Path(v)
                }
                _ => PathAttr::Unreadable,
            };
        } else if a.path().is_ident("cfg_attr") {
            let names_path = a
                .meta
                .require_list()
                .map(|l| {
                    l.tokens
                        .clone()
                        .into_iter()
                        .any(|t| matches!(&t, TokenTree::Ident(i) if i == "path"))
                })
                .unwrap_or(true);
            if names_path {
                found = PathAttr::Unreadable;
            }
        }
    }
    found
}

fn generics_tokens(g: &syn::Generics) -> TokenStream {
    let mut t = tokens(g);
    g.where_clause.to_tokens(&mut t);
    t
}

fn trait_item_signature(ti: &syn::TraitItem) -> TokenStream {
    let mut t = TokenStream::new();
    match ti {
        syn::TraitItem::Fn(f) => {
            t.extend(attr_tokens(&f.attrs));
            f.sig.to_tokens(&mut t);
        }
        syn::TraitItem::Const(c) => {
            t.extend(attr_tokens(&c.attrs));
            c.ident.to_tokens(&mut t);
            t.extend(generics_tokens(&c.generics));
            c.ty.to_tokens(&mut t);
        }
        syn::TraitItem::Type(ty) => {
            t.extend(attr_tokens(&ty.attrs));
            ty.ident.to_tokens(&mut t);
            t.extend(generics_tokens(&ty.generics));
            ty.bounds.to_tokens(&mut t);
            if let Some((eq, d)) = &ty.default {
                eq.to_tokens(&mut t);
                d.to_tokens(&mut t);
            }
        }
        other => other.to_tokens(&mut t),
    }
    t
}

fn impl_item_signature(ii: &syn::ImplItem) -> TokenStream {
    let mut t = TokenStream::new();
    match ii {
        syn::ImplItem::Fn(f) => {
            t.extend(attr_tokens(&f.attrs));
            f.vis.to_tokens(&mut t);
            f.defaultness.to_tokens(&mut t);
            f.sig.to_tokens(&mut t);
        }
        syn::ImplItem::Const(c) => {
            t.extend(attr_tokens(&c.attrs));
            c.vis.to_tokens(&mut t);
            c.ident.to_tokens(&mut t);
            t.extend(generics_tokens(&c.generics));
            c.ty.to_tokens(&mut t);
        }
        syn::ImplItem::Type(ty) => {
            t.extend(attr_tokens(&ty.attrs));
            ty.vis.to_tokens(&mut t);
            ty.ident.to_tokens(&mut t);
            t.extend(generics_tokens(&ty.generics));
            ty.ty.to_tokens(&mut t);
        }
        other => other.to_tokens(&mut t),
    }
    t
}

impl<'ast> Visit<'ast> for Collector<'_> {
    fn visit_item(&mut self, i: &'ast Item) {
        self.item(i);
    }

    fn visit_attribute(&mut self, _: &'ast syn::Attribute) {}

    fn visit_visibility(&mut self, _: &'ast syn::Visibility) {}

    fn visit_variant(&mut self, v: &'ast syn::Variant) {
        let body = tokens(v);
        let vis = self
            .inherited
            .last()
            .copied()
            .unwrap_or(Visibility::Private);
        let name = self.ident_bytes(&v.ident);
        let id = self.symbol(
            SymbolKind::Variant,
            name,
            vis,
            v.span(),
            &Self::whole(body.clone()),
            body,
        );
        self.within(id, |s| visit::visit_variant(s, v));
    }

    fn visit_trait_item(&mut self, ti: &'ast syn::TraitItem) {
        let at = ti.span();
        let body = tokens(ti);
        let vis = self
            .inherited
            .last()
            .copied()
            .unwrap_or(Visibility::Private);
        let mut s = Surface::new();
        s.piece(trait_item_signature(ti));
        let (kind, ident) = match ti {
            syn::TraitItem::Fn(f) => (SymbolKind::Function, &f.sig.ident),
            syn::TraitItem::Const(c) => (SymbolKind::Const, &c.ident),
            syn::TraitItem::Type(t) => (SymbolKind::TypeAlias, &t.ident),
            syn::TraitItem::Macro(m) => return self.visit_macro(&m.mac),
            syn::TraitItem::Verbatim(ts) => return self.unread(ts, "trait item"),
            _ => {
                return self.refuse(
                    at,
                    "a trait item kind this build of syn added is not modelled".to_string(),
                )
            }
        };
        let name = self.ident_bytes(ident);
        let id = self.symbol(kind, name, vis, at, &s, body);
        self.within(id, |v| visit::visit_trait_item(v, ti));
    }

    fn visit_impl_item(&mut self, ii: &'ast syn::ImplItem) {
        let at = ii.span();
        let body = tokens(ii);
        let mut s = Surface::new();
        s.piece(impl_item_signature(ii));
        let (kind, ident, vis) = match ii {
            syn::ImplItem::Fn(f) => (SymbolKind::Function, &f.sig.ident, &f.vis),
            syn::ImplItem::Const(c) => (SymbolKind::Const, &c.ident, &c.vis),
            syn::ImplItem::Type(t) => (SymbolKind::TypeAlias, &t.ident, &t.vis),
            syn::ImplItem::Macro(m) => return self.visit_macro(&m.mac),
            syn::ImplItem::Verbatim(ts) => return self.unread(ts, "impl item"),
            _ => {
                return self.refuse(
                    at,
                    "an impl item kind this build of syn added is not modelled".to_string(),
                )
            }
        };
        let name = self.ident_bytes(ident);
        let id = self.symbol(kind, name, visibility(vis), at, &s, body);
        if let syn::ImplItem::Fn(f) = ii {
            self.abi_export(id, &f.sig, &f.attrs);
        }
        self.within(id, |v| visit::visit_impl_item(v, ii));
    }

    fn visit_foreign_item(&mut self, fi: &'ast syn::ForeignItem) {
        let at = fi.span();
        let body = tokens(fi);
        let (kind, ident, vis, s) = match fi {
            syn::ForeignItem::Fn(f) => {
                let mut s = Surface::new();
                s.piece(attr_tokens(&f.attrs));
                s.piece(tokens(&f.vis));
                s.piece(tokens(&f.sig));
                (SymbolKind::ExternFn, &f.sig.ident, &f.vis, s)
            }
            syn::ForeignItem::Static(st) => {
                let mut s = Surface::new();
                s.piece(attr_tokens(&st.attrs));
                s.piece(tokens(&st.vis));
                s.piece(tokens(&st.mutability));
                s.piece(tokens(&st.ident));
                s.piece(tokens(&*st.ty));
                (SymbolKind::Static, &st.ident, &st.vis, s)
            }
            syn::ForeignItem::Type(t) => (
                SymbolKind::TypeAlias,
                &t.ident,
                &t.vis,
                Self::whole(body.clone()),
            ),
            syn::ForeignItem::Macro(m) => return self.visit_macro(&m.mac),
            syn::ForeignItem::Verbatim(ts) => return self.unread(ts, "foreign item"),
            _ => {
                return self.refuse(
                    at,
                    "a foreign item kind this build of syn added is not modelled".to_string(),
                )
            }
        };
        let name = self.ident_bytes(ident);
        let id = self.symbol(kind, name, visibility(vis), at, &s, body);
        if let syn::ForeignItem::Fn(f) = fi {
            if self.foreign_c.last().copied().unwrap_or(false) {
                self.abi_import(id, &f.sig.ident, &f.attrs);
            }
        }
        self.within(id, |v| visit::visit_foreign_item(v, fi));
    }

    fn visit_type(&mut self, t: &'ast Type) {
        if let Type::Verbatim(ts) = t {
            return self.unread(ts, "type");
        }
        let saved = std::mem::take(&mut self.in_pat);
        visit::visit_type(self, t);
        self.in_pat = saved;
    }

    /// `self`, `&self`, `&mut self`: `syn` fills in the type `Self` with the
    /// span of the `self` token, and that `Self` is not in the source, so
    /// it is not a reference. `self: T` has a written type, which is.
    fn visit_receiver(&mut self, r: &'ast syn::Receiver) {
        if r.colon_token.is_some() {
            self.visit_type(&r.ty);
        }
    }

    fn visit_type_param_bound(&mut self, b: &'ast syn::TypeParamBound) {
        if let syn::TypeParamBound::Verbatim(ts) = b {
            return self.unread(ts, "bound");
        }
        visit::visit_type_param_bound(self, b);
    }

    fn visit_expr(&mut self, e: &'ast Expr) {
        if let Expr::Verbatim(ts) = e {
            return self.unread(ts, "expression");
        }
        visit::visit_expr(self, e);
    }

    fn visit_type_path(&mut self, tp: &'ast syn::TypePath) {
        self.path_ref(&tp.path, tp.qself.is_some(), Place::Type);
        visit::visit_type_path(self, tp);
    }

    fn visit_trait_bound(&mut self, tb: &'ast syn::TraitBound) {
        self.path_ref(&tb.path, false, Place::Type);
        visit::visit_trait_bound(self, tb);
    }

    fn visit_expr_path(&mut self, ep: &'ast syn::ExprPath) {
        let place = if self.in_pat > 0 {
            Place::Pattern
        } else {
            Place::Expr
        };
        self.path_ref(&ep.path, ep.qself.is_some(), place);
        visit::visit_expr_path(self, ep);
    }

    fn visit_expr_struct(&mut self, es: &'ast syn::ExprStruct) {
        self.path_ref(&es.path, es.qself.is_some(), Place::Expr);
        visit::visit_expr_struct(self, es);
    }

    fn visit_expr_method_call(&mut self, mc: &'ast syn::ExprMethodCall) {
        let seg = self.ident_bytes(&mc.method);
        let span = self.span(mc.method.span());
        self.reference(
            CodePath {
                global: false,
                qself: false,
                segments: vec![seg],
            },
            Place::MethodCallName,
            span,
        );
        visit::visit_expr_method_call(self, mc);
    }

    fn visit_pat(&mut self, p: &'ast Pat) {
        match p {
            Pat::Verbatim(ts) => self.unread(ts, "pattern"),
            Pat::Const(_) => {
                let saved = std::mem::take(&mut self.in_pat);
                visit::visit_pat(self, p);
                self.in_pat = saved;
            }
            Pat::Ident(pi) => match &pi.subpat {
                Some((_, sub)) => {
                    self.in_pat += 1;
                    self.visit_pat(sub);
                    self.in_pat -= 1;
                }
                None => {
                    if pi.by_ref.is_none() && pi.mutability.is_none() && upper_ident(&pi.ident) {
                        let seg = self.ident_bytes(&pi.ident);
                        let span = self.span(pi.ident.span());
                        self.reference(
                            CodePath {
                                global: false,
                                qself: false,
                                segments: vec![seg],
                            },
                            Place::Pattern,
                            span,
                        );
                    }
                }
            },
            _ => {
                self.in_pat += 1;
                visit::visit_pat(self, p);
                self.in_pat -= 1;
            }
        }
    }

    fn visit_pat_struct(&mut self, ps: &'ast syn::PatStruct) {
        self.path_ref(&ps.path, ps.qself.is_some(), Place::Pattern);
        visit::visit_pat_struct(self, ps);
    }

    fn visit_pat_tuple_struct(&mut self, ps: &'ast syn::PatTupleStruct) {
        self.path_ref(&ps.path, ps.qself.is_some(), Place::Pattern);
        visit::visit_pat_tuple_struct(self, ps);
    }

    fn visit_expr_match(&mut self, m: &'ast syn::ExprMatch) {
        let a = self.span(m.match_token.span);
        let b = self.span(m.brace_token.span.close());
        let span = Span {
            start: a.start,
            end: b.end.max(a.start),
        };
        self.visit_expr(&m.expr);
        let mut arms = Vec::new();
        let mut catch_all = false;
        for arm in &m.arms {
            self.captures.push(Vec::new());
            self.visit_pat(&arm.pat);
            arms.extend(self.captures.pop().unwrap_or_default());
            if arm.guard.is_none() && catches_all(&arm.pat) {
                catch_all = true;
            }
            if let Some((_, g)) = &arm.guard {
                self.visit_expr(g);
            }
            self.visit_expr(&arm.body);
        }
        self.mats.push(Mat {
            enclosing: self.top(),
            span,
            arms,
            catch_all,
        });
    }

    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        let span = self.span(m.span());
        let parsed = is_std_macro(&m.path)
            .and_then(|name| parse_std(&name, m.tokens.clone()).map(|p| (name, p)));
        match parsed {
            None => self.hole(m, span),
            Some((name, Parsed::Exprs(exprs))) => {
                self.expr_macros += 1;
                let named_args = !matches!(name.as_str(), "vec" | "dbg");
                for e in &exprs {
                    match named_format_value(e) {
                        Some(value) if named_args => self.visit_expr(value),
                        _ => self.visit_expr(e),
                    }
                }
            }
            Some((_, Parsed::Matches(e, p, guard))) => {
                self.expr_macros += 1;
                self.visit_expr(&e);
                self.captures.push(Vec::new());
                self.visit_pat(&p);
                let arms = self.captures.pop().unwrap_or_default();
                if let Some(g) = &guard {
                    self.visit_expr(g);
                }
                self.mats.push(Mat {
                    enclosing: self.top(),
                    span,
                    arms,
                    catch_all: true,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LineColumn, Lines};

    /// The definition: the column counts characters, and one past the last
    /// character is the line's end.
    fn walked(text: &str, line: usize, column: usize) -> Option<u32> {
        let mut start = 0;
        let mut lines = text.split_inclusive('\n').collect::<Vec<_>>();
        if text.is_empty() || text.ends_with('\n') {
            lines.push("");
        }
        for l in &lines[..line.checked_sub(1)?.min(lines.len())] {
            start += l.len();
        }
        let l = lines.get(line - 1)?;
        let mut at: Vec<usize> = l.char_indices().map(|(b, _)| b).collect();
        at.push(l.len());
        at.get(column).map(|b| (start + b) as u32)
    }

    #[test]
    fn offsets_are_the_walked_ones_on_ascii_and_wide_lines() {
        for text in ["", "ab\ncd", "a§b\n\nplain\n€𝔸 x\n", "§"] {
            let lines = Lines::new(text);
            for line in 0..8 {
                for column in 0..12 {
                    assert_eq!(
                        lines.offset(LineColumn { line, column }),
                        walked(text, line, column),
                        "{text:?} {line}:{column}"
                    );
                }
            }
        }
    }
}
