//! The normalized token rendering that the surface and body digests hash,
//! and the short text form of a type or path used in an impl's name.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.
//!
//! # The rendering (exactly)
//!
//! A token stream as the lexer reads it, so whitespace, line breaks and
//! ordinary comments (`//`, `/* */`) are already gone. Then:
//!
//! - every doc attribute is dropped: an outer or inner attribute
//!   (`#[..]`, `#![..]`) whose bracket holds the identifier `doc` followed
//!   by `=`. Doc comments (`///`, `//!`, `/** */`, `/*! */`) reach the
//!   lexer as exactly these attributes, so a doc comment moves no digest;
//!   a hand-written `#[doc = ".."]` is indistinguishable and is dropped
//!   too. `#[doc(hidden)]` is kept.
//! - each remaining token is written as one record:
//!   identifier `0x01 len:u32 bytes` (a raw identifier keeps its `r#`),
//!   punctuation `0x02 char:u32`, literal `0x03 len:u32 bytes` (the literal
//!   as written: `0x10` and `16` differ), group open `0x04 delimiter`
//!   (`(` `[` `{` or `0x00` for an invisible group) and group close `0x05`.
//!
//! Punctuation spacing is not written, so `Vec<Vec<u8>>` and
//! `Vec<Vec<u8> >` render alike. Two token sequences that differ only in
//! spacing between punctuation therefore share a rendering; in Rust such
//! pairs either mean the same thing or one of them does not parse.
//!
//! A surface rendering is several such renderings, each preceded by the
//! piece marker `0x06`, in the order `om-code`'s parser states for the kind.
//! The digests are SHA-256 of `domain 0x00 kind_tag rendering` for the
//! surface (domain [`SURFACE_DOMAIN`]) and `domain 0x00 rendering` for the
//! body (domain [`BODY_DOMAIN`]).

use om_ir::digest::Digest32;
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use sha2::{Digest, Sha256};

/// Domain of a surface digest.
pub const SURFACE_DOMAIN: &[u8] = b"om-code-surface-v1";
/// Domain of a body digest.
pub const BODY_DOMAIN: &[u8] = b"om-code-body-v1";

const IDENT: u8 = 0x01;
const PUNCT: u8 = 0x02;
const LITERAL: u8 = 0x03;
const OPEN: u8 = 0x04;
const CLOSE: u8 = 0x05;
/// Precedes each piece of a surface rendering.
pub const PIECE: u8 = 0x06;

/// SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// True when `tokens` (the contents of an attribute's bracket) start with
/// `doc =`.
fn is_doc_attribute(bracket: &TokenStream) -> bool {
    let mut it = bracket.clone().into_iter();
    matches!(
        (it.next(), it.next()),
        (Some(TokenTree::Ident(i)), Some(TokenTree::Punct(p))) if i == "doc" && p.as_char() == '='
    )
}

/// How many tokens of `level` starting at `at` form a doc attribute (2 for
/// `# [..]`, 3 for `# ! [..]`), or 0.
fn doc_attribute_len(level: &[TokenTree], at: usize) -> usize {
    let hash = matches!(level.get(at), Some(TokenTree::Punct(p)) if p.as_char() == '#');
    if !hash {
        return 0;
    }
    let (bang, group_at) = match level.get(at + 1) {
        Some(TokenTree::Punct(p)) if p.as_char() == '!' => (true, at + 2),
        _ => (false, at + 1),
    };
    match level.get(group_at) {
        Some(TokenTree::Group(g))
            if g.delimiter() == Delimiter::Bracket && is_doc_attribute(&g.stream()) =>
        {
            if bang {
                3
            } else {
                2
            }
        }
        _ => 0,
    }
}

fn put_len_bytes(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
    out.push(tag);
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn delimiter_byte(d: Delimiter) -> u8 {
    match d {
        Delimiter::Parenthesis => b'(',
        Delimiter::Bracket => b'[',
        Delimiter::Brace => b'{',
        Delimiter::None => 0x00,
    }
}

/// Appends the rendering of `tokens` to `out`. Iterative: the depth of the
/// input is bounded before parsing, and no recursion is needed here.
pub fn render_into(out: &mut Vec<u8>, tokens: TokenStream) {
    let mut stack: Vec<(Vec<TokenTree>, usize)> = vec![(tokens.into_iter().collect(), 0)];
    while let Some((level, at)) = stack.last_mut() {
        if *at >= level.len() {
            stack.pop();
            if !stack.is_empty() {
                out.push(CLOSE);
            }
            continue;
        }
        let skip = doc_attribute_len(level, *at);
        if skip > 0 {
            *at += skip;
            continue;
        }
        let token = level[*at].clone();
        *at += 1;
        match token {
            TokenTree::Ident(i) => put_len_bytes(out, IDENT, i.to_string().as_bytes()),
            TokenTree::Punct(p) => {
                out.push(PUNCT);
                out.extend_from_slice(&(p.as_char() as u32).to_le_bytes());
            }
            TokenTree::Literal(l) => put_len_bytes(out, LITERAL, l.to_string().as_bytes()),
            TokenTree::Group(g) => {
                out.push(OPEN);
                out.push(delimiter_byte(g.delimiter()));
                stack.push((g.stream().into_iter().collect(), 0));
            }
        }
    }
}

/// The rendering of `tokens` alone.
pub fn render(tokens: TokenStream) -> Vec<u8> {
    let mut out = Vec::new();
    render_into(&mut out, tokens);
    out
}

/// Builds a surface rendering piece by piece.
#[derive(Default)]
pub struct Surface {
    bytes: Vec<u8>,
}

impl Surface {
    pub fn new() -> Surface {
        Surface::default()
    }

    /// Adds one piece: the piece marker and the rendering of `tokens`.
    pub fn piece(&mut self, tokens: TokenStream) {
        self.bytes.push(PIECE);
        render_into(&mut self.bytes, tokens);
    }

    /// The surface digest of this rendering for a symbol of kind `kind_tag`.
    pub fn digest(&self, kind_tag: u8) -> Digest32 {
        let mut pre = Vec::with_capacity(SURFACE_DOMAIN.len() + 2 + self.bytes.len());
        pre.extend_from_slice(SURFACE_DOMAIN);
        pre.push(0);
        pre.push(kind_tag);
        pre.extend_from_slice(&self.bytes);
        sha256(&pre)
    }
}

/// The body digest of `tokens`.
pub fn body_digest(tokens: TokenStream) -> Digest32 {
    let mut body = Body::new();
    body.add(&render(tokens));
    body.digest()
}

/// A body digest taken piece by piece. The rendering of a token sequence is
/// the renderings of its parts in order, so a module's body is hashed as
/// its items are rendered, and no item is rendered again for each module
/// around it.
pub(crate) struct Body(Sha256);

impl Body {
    pub(crate) fn new() -> Body {
        let mut h = Sha256::new();
        h.update(BODY_DOMAIN);
        h.update([0]);
        Body(h)
    }

    /// Adds rendered bytes.
    pub(crate) fn add(&mut self, rendering: &[u8]) {
        self.0.update(rendering);
    }

    pub(crate) fn digest(self) -> Digest32 {
        Digest32(self.0.finalize().into())
    }
}

/// What opens and what closes the rendering of a `{ .. }` group around the
/// rendering of its contents.
pub(crate) const BRACE_OPEN: [u8; 2] = [OPEN, b'{'];
pub(crate) const BRACE_CLOSE: [u8; 1] = [CLOSE];

/// The short text form of `tokens` used in an impl's name: tokens in
/// order, groups with their delimiters, a single space only between two
/// tokens that are both words (identifiers or literals), doc attributes
/// dropped. It depends on the tokens only, never on the source's
/// whitespace.
pub fn text(tokens: TokenStream) -> String {
    let mut out = String::new();
    let mut last_word = false;
    let mut stack: Vec<(Vec<TokenTree>, usize, Delimiter)> =
        vec![(tokens.into_iter().collect(), 0, Delimiter::None)];
    while let Some((level, at, delim)) = stack.last_mut() {
        if *at >= level.len() {
            let d = *delim;
            stack.pop();
            if !stack.is_empty() {
                match d {
                    Delimiter::Parenthesis => out.push(')'),
                    Delimiter::Bracket => out.push(']'),
                    Delimiter::Brace => out.push('}'),
                    Delimiter::None => {}
                }
                last_word = false;
            }
            continue;
        }
        let skip = doc_attribute_len(level, *at);
        if skip > 0 {
            *at += skip;
            continue;
        }
        let token = level[*at].clone();
        *at += 1;
        match token {
            TokenTree::Ident(i) => {
                if last_word {
                    out.push(' ');
                }
                out.push_str(&i.to_string());
                last_word = true;
            }
            TokenTree::Literal(l) => {
                if last_word {
                    out.push(' ');
                }
                out.push_str(&l.to_string());
                last_word = true;
            }
            TokenTree::Punct(p) => {
                out.push(p.as_char());
                last_word = false;
            }
            TokenTree::Group(g) => {
                match g.delimiter() {
                    Delimiter::Parenthesis => out.push('('),
                    Delimiter::Bracket => out.push('['),
                    Delimiter::Brace => out.push('{'),
                    Delimiter::None => {}
                }
                last_word = false;
                stack.push((g.stream().into_iter().collect(), 0, g.delimiter()));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn ts(s: &str) -> TokenStream {
        TokenStream::from_str(s).expect("test tokens lex")
    }

    #[test]
    fn only_a_mark_of_an_inner_attribute_may_stand_before_its_bracket() {
        let inner = render(ts("#![doc = \"x\"] y"));
        assert_eq!(inner, render(ts("y")));
        assert_ne!(render(ts("#$[doc = \"x\"] y")), render(ts("y")));
    }

    #[test]
    fn whitespace_comments_and_doc_comments_move_nothing() {
        let a = "/// doc\n#[derive(Clone)]\npub enum E { A, B(u8) }";
        let b = "#[derive( Clone )] // x\n  pub   enum E {\n A ,\n /* y */ B ( u8 ) }";
        assert_eq!(render(ts(a)), render(ts(b)));
        assert_eq!(text(ts(a)), text(ts(b)));
        // A hand-written doc attribute is dropped too; doc(hidden) is kept.
        assert_eq!(
            render(ts("#[doc = \"x\"] fn f() {}")),
            render(ts("fn f() {}"))
        );
        assert_ne!(
            render(ts("#[doc(hidden)] fn f() {}")),
            render(ts("fn f() {}"))
        );
        assert_eq!(
            render(ts("#![doc = \"x\"] fn f() {}")),
            render(ts("fn f() {}"))
        );
    }

    #[test]
    fn tokens_that_differ_render_differently() {
        assert_ne!(render(ts("0x10")), render(ts("16")));
        assert_ne!(render(ts("(a)")), render(ts("[a]")));
        assert_ne!(render(ts("a b")), render(ts("ab")));
        assert_ne!(render(ts("f(a)")), render(ts("f(a,)")));
        assert_eq!(render(ts("Vec<Vec<u8>>")), render(ts("Vec<Vec<u8> >")));
    }

    #[test]
    fn text_spaces_only_between_words() {
        assert_eq!(
            text(ts("fmt :: Display for  Foo < 'a , T >")),
            "fmt::Display for Foo<'a,T>"
        );
        assert_eq!(text(ts("& 'a mut [u8 ; 4]")), "&'a mut[u8;4]");
    }
}
