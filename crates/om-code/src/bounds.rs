//! The bounds checked on a file's tokens before the recursive parser runs,
//! so that hostile input is refused instead of exhausting the parse
//! thread's stack.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.
//!
//! `syn` parses by recursive descent. Its recursion grows in two ways:
//! one level of delimiters (`(`, `[`, `{`) per group, and, inside one
//! group, constructs that nest without a delimiter: prefix operators
//! (`!!!x`, `&&&x`, `--x`), reference and pointer types (`&&T`,
//! `*const *const T`), closures (`|a| |b| x`), `else if` chains, `return`
//! and `break` chains, right-associative assignment (`a = b = c`) and
//! generic arguments (`A<B<C>>`, `A<x, A<x, ..>>`). Each of those levels
//! consumes at least one token of the group it is in, and every one of them
//! ends at a statement or list boundary of that group. So the depth of the
//! parse is bounded by the sum, over the groups that enclose a token, of
//! that token's (or that group's) position inside its run of tokens with no
//! boundary. That sum is the *chain* of a token.
//!
//! A run (a segment) ends after
//! - `;` and `=>`, always (and the count of open `<` is reset);
//! - `,`, when no `<` of the segment is still open and no closure's
//!   parameter list is (`|a, b|` goes on past its commas);
//! - a `{ .. }` group, when neither is open and the next token can only
//!   begin something new: not `else` or `as`, not `(` or `[` (a call or an
//!   index of the block), not a second block (`if {c} {t} else if ..`),
//!   and not an operator (`{} + x`, `a = {} = b`, `{}.f()`); `#` and a
//!   label do begin something new.
//!
//! A `|` opens a parameter list where an expression may start: first in
//! its group, after a punctuation mark, a block, an attribute or a keyword
//! such as `move` or `return`. After a name, a literal or a group it is an
//! operator. A `|` taken for an opening that is none makes a segment
//! longer, never shorter.
//!
//! An attribute (`#[..]`, `#![..]`, a doc comment) adds nothing to the
//! chain: the parser takes attributes one after another in a loop. What
//! stands around one is counted as if it were not there, so an operator
//! chain with attributes in it is as long as without them, and the inside
//! of the brackets is counted from the chain it stands in.
//!
//! `<` opens and `>` closes (never below zero; `->` and `=>` are not
//! counted), whether they are generics or comparisons: a comparison only
//! makes a segment longer, never shorter, so the bound stays an upper
//! bound.
//!
//! The bounds:
//! - delimiter depth at most [`MAX_DELIMITER_DEPTH`];
//! - chain at most [`MAX_CHAIN`].
//!
//! The deepest file of this repository is far inside both (the test
//! `bounds_hold_with_room_on_this_repository` prints the figures), and the
//! hostile-input tests parse a file at each bound, in every family above,
//! on the parse thread, in a debug build.

//!
//! # The C family (packet CODE-3)
//!
//! `tree-sitter` does not parse by recursive descent, and every walk of
//! its tree in [`crate::c_family`] is a loop, so no stack depth depends on
//! the input there. The bounds below keep the work bounded instead, and
//! give hostile nesting a typed outcome: a file past one of the nesting
//! bounds is kept at the file floor with the reason `nesting_bound`.
//!
//! - [`MAX_C_UNIT_BYTES`]: a file the parser is handed is at most this
//!   long (a longer one is refused). This is the work bound: the parser's
//!   time was measured linear in the length on every shape tried, with a
//!   constant about ten times that of plain declarations on text that
//!   keeps two readings alive (the evidence file of H-PARSE-7 has the
//!   table). The longest C-family file tracked here is about a fifth of
//!   the bound.
//! - [`MAX_C_BRACKET_DEPTH`], checked on the raw bytes before the parser
//!   runs ([`bracket_depth`]): `(`, `[` and `{` open, `)`, `]` and `}`
//!   close (never below zero), wherever they stand. A bracket in a comment
//!   or a string counts too, so the measure is an upper bound of the code's
//!   own nesting and can floor a file whose prose is unbalanced; it never
//!   lets a deeper one through.
//! - [`MAX_C_TREE_DEPTH`], checked on the syntax tree: nesting that needs
//!   no bracket (`!!!!x`, `a = b = c`, `*****p`).
//! - [`MAX_C_ANGLE_DEPTH`], checked on the bytes by [`angle_depth`]
//!   before the parser runs: `<` opened again and again inside one
//!   statement with no `>`, the slowest shape measured. It takes that one
//!   shape out early; it is not what bounds the work (the byte bound is).
//! - [`MAX_C_RENDERED_BYTES`]: the lengths of the nodes that symbols are
//!   made of, added over the file. Each symbol's digests read its node, and
//!   many may share one (the declarators of a declaration, the namespaces
//!   around a name).
//! - [`MAX_C_SYMBOL_DEPTH`]: namespaces and classes inside one another.

use proc_macro2::{Delimiter, TokenStream, TokenTree};

/// Longest C-family file handed to the parser.
pub const MAX_C_UNIT_BYTES: usize = 1 << 20;
/// Deepest bracket nesting a C-family file's bytes may have.
pub const MAX_C_BRACKET_DEPTH: usize = 256;
/// Deepest syntax tree a C-family file may have.
pub const MAX_C_TREE_DEPTH: usize = 2048;
/// Most bytes of nodes a C-family file's symbols may read between them:
/// eight times the longest file, so a file whose symbols do not share text
/// is inside it, and about two seconds of work past it.
pub const MAX_C_RENDERED_BYTES: usize = 8 * MAX_C_UNIT_BYTES;
/// Most symbols (namespaces, classes) that may enclose a C-family symbol.
pub const MAX_C_SYMBOL_DEPTH: usize = 32;

/// The deepest bracket nesting of `bytes`, or the offset of the first
/// bracket past [`MAX_C_BRACKET_DEPTH`].
pub fn bracket_depth(bytes: &[u8]) -> Result<usize, usize> {
    let mut depth = 0usize;
    let mut deepest = 0usize;
    for (i, b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => {
                depth += 1;
                if depth > MAX_C_BRACKET_DEPTH {
                    return Err(i);
                }
                deepest = deepest.max(depth);
            }
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok(deepest)
}

/// Most `<` one statement of a C-family file may open without closing.
pub const MAX_C_ANGLE_DEPTH: usize = 64;

/// The most unclosed `<` any statement of `bytes` holds, or the offset of
/// the first `<` past [`MAX_C_ANGLE_DEPTH`].
///
/// The `<` bytes are taken a run at a time. A run directly followed by
/// `=` opens nothing (`<=`, `<<=`); otherwise its pairs are shifts and an
/// odd run opens one. A `>` that does not follow `-` closes one (never
/// below zero); `;`, `{` and `}` end the statement and the count. A `<` in
/// a comment or a string counts too: like [`bracket_depth`] the measure is
/// taken on the bytes and can floor a file whose prose holds that many.
///
/// Why it exists: the grammar keeps "template argument list" and "less
/// than" both alive at every unclosed `<`, and a megabyte of them is the
/// slowest input measured. The count is taken before the parser runs and
/// is the same on every machine. It is a filter for that one shape and
/// states nothing about how the grammar's lexer splits a run.
pub fn angle_depth(bytes: &[u8]) -> Result<usize, usize> {
    let mut depth = 0usize;
    let mut deepest = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => {
                let run = bytes[i..].iter().take_while(|b| **b == b'<').count();
                let assigns = bytes.get(i + run) == Some(&b'=');
                if run % 2 == 1 && !assigns {
                    depth += 1;
                    if depth > MAX_C_ANGLE_DEPTH {
                        return Err(i + run - 1);
                    }
                    deepest = deepest.max(depth);
                }
                i += run;
                continue;
            }
            b'>' if i == 0 || bytes[i - 1] != b'-' => depth = depth.saturating_sub(1),
            b';' | b'{' | b'}' => depth = 0,
            _ => {}
        }
        i += 1;
    }
    Ok(deepest)
}

/// The one depth bound of the crate: the delimiter nesting of a file, the
/// nesting of a manifest value, and how deep the link step follows one
/// import or glob into the next. None of those recursions goes further, so
/// all of them fit a thread of 2 MiB.
pub const MAX_DEPTH: usize = 128;
/// Deepest delimiter nesting a file may have.
pub const MAX_DELIMITER_DEPTH: usize = MAX_DEPTH;
/// Largest chain a token may have.
pub const MAX_CHAIN: usize = 4096;

/// The deepest nesting and the longest chain found, each with the line
/// (1-based) of the first token that reached it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reach {
    /// Deepest delimiter nesting.
    pub depth: usize,
    pub depth_line: usize,
    /// Longest chain (the module documentation).
    pub chain: usize,
    pub chain_line: usize,
}

/// A bound a file breaks: the line of the first token past it and the
/// reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Beyond {
    pub line: usize,
    pub reason: String,
}

struct Level {
    tokens: Vec<TokenTree>,
    at: usize,
    /// Chain of the group token in its parent.
    base: usize,
    /// Position inside the current segment.
    pos: usize,
    /// Open `<` in the current segment.
    angle: usize,
    /// A closure's parameter list is open.
    params: bool,
    depth: usize,
}

impl Level {
    fn new(tokens: TokenStream, base: usize, depth: usize) -> Level {
        Level {
            tokens: tokens.into_iter().collect(),
            at: 0,
            base,
            pos: 0,
            angle: 0,
            params: false,
            depth,
        }
    }

    fn split(&mut self) {
        self.pos = 0;
        self.angle = 0;
        self.params = false;
    }

    /// Whether the token after the `{ .. }` group at `i` can only begin
    /// something new.
    fn ends_after_block(&self, i: usize) -> bool {
        match self.tokens.get(i + 1) {
            Some(TokenTree::Ident(id)) => id != "else" && id != "as",
            // `::foo::m! { .. }` begins the next item; no block is followed by `::`.
            Some(TokenTree::Punct(p)) => {
                matches!(p.as_char(), '#' | '\'')
                    || (self.joint_at(i + 1) && self.punct_at(i + 2) == Some(':'))
                        && p.as_char() == ':'
            }
            Some(TokenTree::Group(_)) => false,
            Some(TokenTree::Literal(_)) | None => true,
        }
    }

    /// Whether an expression may start at token `i`, so that a `|` there
    /// opens a closure's parameters.
    fn expression_starts_at(&self, i: usize) -> bool {
        let Some(before) = i.checked_sub(1) else {
            return true;
        };
        match &self.tokens[before] {
            TokenTree::Punct(_) => true,
            // A label after `break` is a name after a quote mark.
            TokenTree::Ident(id) => {
                const BEFORE: [&str; 12] = [
                    "return", "move", "static", "async", "const", "mut", "break", "in", "match",
                    "if", "while", "yield",
                ];
                BEFORE.iter().any(|w| id == w)
                    || before.checked_sub(1).and_then(|q| self.punct_at(q)) == Some('\'')
            }
            TokenTree::Group(g) => {
                g.delimiter() == Delimiter::Brace
                    || (1..=2)
                        .filter_map(|back| before.checked_sub(back))
                        .any(|q| self.attribute_at(q) == Some(before))
            }
            TokenTree::Literal(_) => false,
        }
    }

    /// Where the brackets of an attribute that begins at token `i` are.
    fn attribute_at(&self, i: usize) -> Option<usize> {
        if self.punct_at(i) != Some('#') {
            return None;
        }
        let at = i + 1 + usize::from(self.punct_at(i + 1) == Some('!'));
        match self.tokens.get(at) {
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Bracket => Some(at),
            _ => None,
        }
    }

    fn punct_at(&self, i: usize) -> Option<char> {
        match self.tokens.get(i) {
            Some(TokenTree::Punct(p)) => Some(p.as_char()),
            _ => None,
        }
    }

    fn joint_at(&self, i: usize) -> bool {
        matches!(self.tokens.get(i), Some(TokenTree::Punct(p)) if p.spacing() == proc_macro2::Spacing::Joint)
    }
}

fn line(t: &TokenTree) -> usize {
    t.span().start().line.max(1)
}

/// Measures `tokens` and stops at the first bound broken. Iterative.
pub fn check(tokens: TokenStream) -> Result<Reach, Beyond> {
    let mut reach = Reach::default();
    let mut stack = vec![Level::new(tokens, 0, 0)];
    while let Some(level) = stack.last_mut() {
        if level.at >= level.tokens.len() {
            stack.pop();
            continue;
        }
        let mut i = level.at;
        match level.attribute_at(i) {
            Some(brackets) => i = brackets,
            None => level.pos += 1,
        }
        level.at = i + 1;
        let chain = level.base + level.pos;
        let tok = level.tokens[i].clone();
        if chain > reach.chain {
            reach.chain = chain;
            reach.chain_line = line(&tok);
        }
        if chain > MAX_CHAIN {
            return Err(Beyond {
                line: line(&tok),
                reason: format!(
                    "the file nests without delimiters past the bound (chain {chain}, bound {MAX_CHAIN})"
                ),
            });
        }
        match &tok {
            TokenTree::Punct(p) => match p.as_char() {
                ';' => level.split(),
                ',' if level.angle == 0 && !level.params => level.split(),
                '|' if level.params => level.params = false,
                '|' if level.expression_starts_at(i) => level.params = true,
                // `||` after an operand is one operator: the second mark
                // opens nothing.
                '|' if level.joint_at(i) && level.punct_at(i + 1) == Some('|') => {
                    level.at += 1;
                    level.pos += 1;
                }
                '=' if level.joint_at(i) && level.punct_at(i + 1) == Some('>') => {
                    // `=>`: take the `>` with it, then split.
                    level.at += 1;
                    level.split();
                }
                '-' if level.joint_at(i) && level.punct_at(i + 1) == Some('>') => {
                    level.at += 1;
                    level.pos += 1;
                }
                '<' => level.angle += 1,
                '>' => level.angle = level.angle.saturating_sub(1),
                _ => {}
            },
            TokenTree::Group(g) => {
                let depth = level.depth + 1;
                if depth > reach.depth {
                    reach.depth = depth;
                    reach.depth_line = line(&tok);
                }
                if depth > MAX_DELIMITER_DEPTH {
                    return Err(Beyond {
                        line: line(&tok),
                        reason: format!(
                            "delimiters nest past the bound (depth {depth}, bound {MAX_DELIMITER_DEPTH})"
                        ),
                    });
                }
                let brace = g.delimiter() == Delimiter::Brace;
                if brace && level.angle == 0 && !level.params && level.ends_after_block(i) {
                    level.split();
                }
                let inner = Level::new(g.stream(), chain, depth);
                stack.push(inner);
            }
            _ => {}
        }
    }
    Ok(reach)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn reach(s: &str) -> Reach {
        check(TokenStream::from_str(s).expect("lexes")).expect("within bounds")
    }

    #[test]
    fn segments_end_where_stated() {
        // Two statements: the second restarts the count; the boundary
        // token is the last of its segment.
        assert_eq!(reach("a b c; d").chain, 4);
        // A group's tokens count from the group's own chain.
        assert_eq!(reach("f(a, b c)").chain, 2 + 2);
        // An else-if chain stays one segment.
        assert_eq!(reach("if a {} else if b {} else {}").chain, 9);
        // Items split after their body.
        assert_eq!(reach("fn a() {} fn b() {}").chain, 4);
        // Open generics keep commas from splitting.
        assert_eq!(reach("A<x, A<x, y>>").chain, 11);
        assert_eq!(reach("x => y z, w").chain, 3);
        assert_eq!(reach("a -> b").chain, 4);
        assert_eq!(reach("((()))").depth, 3);
    }

    #[test]
    fn each_mark_that_changes_the_count_changes_it_by_this_much() {
        let chains: Vec<(&str, usize)> = [
            "a || b, c, d, e",
            "a | |b, c| d, e",
            "A<fn() -> u8, b, c>",
            "A<x => y, z, w",
            "A<x>, y, z, w",
            "x {} ::a b c",
            "x {} #[a] y z w",
            "x {} 'l: y z",
            "x {} : y z w",
            "x {} += y z w",
            "#(a) b c",
            "a |< b, c, d",
            "a =< b, c, d",
            "a -< b, c, d",
            "x {} := y z w",
        ]
        .into_iter()
        .map(|s| (s, reach(s).chain))
        .collect();
        assert_eq!(chains, CHAINS);
        // Of two places equally long or deep, the first is named.
        let two = reach("a b c;\nd e f;");
        assert_eq!((two.chain, two.chain_line), (4, 1));
        let deep = reach("(());\n(());");
        assert_eq!((deep.depth, deep.depth_line), (2, 1));
    }

    const CHAINS: [(&str, usize); 15] = [
        ("a || b, c, d, e", 5),
        ("a | |b, c| d, e", 9),
        ("A<fn() -> u8, b, c>", 12),
        ("A<x => y, z, w", 4),
        ("A<x>, y, z, w", 5),
        ("x {} ::a b c", 5),
        ("x {} #[a] y z w", 3),
        ("x {} 'l: y z", 5),
        ("x {} : y z w", 6),
        ("x {} += y z w", 7),
        ("#(a) b c", 4),
        ("a |< b, c, d", 8),
        ("a =< b, c, d", 8),
        ("a -< b, c, d", 8),
        ("x {} := y z w", 7),
    ];

    #[test]
    fn bracket_depth_counts_and_stops_at_the_bound() {
        assert_eq!(bracket_depth(b""), Ok(0));
        assert_eq!(bracket_depth(b"f(a[1]) { g(); }"), Ok(2));
        // A closer with nothing open is not counted below zero.
        assert_eq!(bracket_depth(b")))(("), Ok(2));
        let at = "(".repeat(MAX_C_BRACKET_DEPTH);
        assert_eq!(bracket_depth(at.as_bytes()), Ok(MAX_C_BRACKET_DEPTH));
        let past = format!("x{}", "{".repeat(MAX_C_BRACKET_DEPTH + 1));
        assert_eq!(bracket_depth(past.as_bytes()), Err(MAX_C_BRACKET_DEPTH + 1));
    }

    #[test]
    fn bounds_refuse_with_the_line() {
        let deep = format!(
            "\n{}{}",
            "(".repeat(MAX_DELIMITER_DEPTH + 1),
            ")".repeat(MAX_DELIMITER_DEPTH + 1)
        );
        let e = check(TokenStream::from_str(&deep).expect("lexes")).expect_err("too deep");
        assert_eq!(e.line, 2);
        assert!(
            e.reason.contains("delimiters nest past the bound"),
            "{}",
            e.reason
        );
        let long = format!("x\n{}y", "!".repeat(MAX_CHAIN));
        let e = check(TokenStream::from_str(&long).expect("lexes")).expect_err("too long");
        assert_eq!(e.line, 2);
        assert!(e.reason.contains("chain"), "{}", e.reason);
        let at = format!("{}y", "!".repeat(MAX_CHAIN - 1));
        assert_eq!(reach(&at).chain, MAX_CHAIN);
    }
}
