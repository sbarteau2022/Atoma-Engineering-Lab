//! A prefix-only typed scope tracker over Rust source bytes (card part 7.2).
//!
//! It reads bytes in order and never looks ahead: the path it reports after a
//! byte depends only on that byte and the ones before it. Comments, strings,
//! raw strings, chars and lifetimes are skipped as structure; inside one, the
//! path's level 0 says so.
//!
//! Provenance: written in this repository for TORUS-REL, 2026-12-19
//! (evidence/review/toroidal-recall-r22.txt part 7). Caller on the served
//! path: the store's [`crate::recall_store::Rule::Scope`] read, through draft
//! lane R in `om-drive`.
//!
//! It is the token-level slice of the code graph's containment relation:
//! which scopes enclose a position, and what opened each. Cross-symbol edges
//! (calls, uses, definitions) are not here. Its grammar is Rust's; on other
//! text it still yields a path (brackets and statement leads), which part 7
//! did not measure.

#![forbid(unsafe_code)]

/// Scope and lead kinds. The numbers only name kinds; they are hashed.
pub mod kind {
    // Brace scopes typed by keyword (the keyword index + 1, see KEYWORDS).
    pub const STRUCT_LIT: u32 = 100;
    pub const BLOCK: u32 = 101;
    pub const ARM: u32 = 102;
    pub const CLOSURE: u32 = 103;
    // Paren scopes.
    pub const MACRO: u32 = 110;
    pub const PARAMS: u32 = 111;
    pub const CALL: u32 = 112;
    pub const GROUP: u32 = 113;
    // Bracket scopes.
    pub const ATTR: u32 = 120;
    pub const INDEX: u32 = 121;
    pub const ARRAY: u32 = 122;
    // Level-0 leads beyond keywords.
    pub const EXPR: u32 = 130;
    pub const NONE: u32 = 131;
    pub const COMMENT: u32 = 132;
    pub const STRING: u32 = 133;
    pub const CHAR: u32 = 134;
    /// Lead keywords get 200 + their index in LEADS.
    pub const LEAD_BASE: u32 = 200;
}

/// Keywords that type a `{`, highest priority first (part 7.2).
const KEYWORDS: [&[u8]; 15] = [
    b"fn", b"impl", b"trait", b"mod", b"struct", b"enum", b"union", b"match", b"if", b"for",
    b"while", b"loop", b"else", b"unsafe", b"async",
];

/// Statement lead keywords (part 7.2).
const LEADS: [&[u8]; 18] = [
    b"let", b"return", b"if", b"match", b"use", b"pub", b"fn", b"impl", b"struct", b"enum",
    b"const", b"static", b"type", b"mod", b"trait", b"for", b"while", b"loop",
];

const MAX_DEPTH: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prev {
    Start,
    Ident,
    Closer,
    Bang,
    Hash,
    FnName,
    FatArrow,
    ClosureEnd,
    Eq,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lex {
    Normal,
    /// Saw `/` in Normal; the next byte decides.
    Slash,
    LineComment,
    /// Nested depth; `star` = last byte was `*`, `slash` = last byte was `/`.
    Block {
        depth: u32,
        star: bool,
        slash: bool,
    },
    Str {
        esc: bool,
    },
    /// After `r`/`br` and some `#`s, before the opening quote.
    RawOpen(u32),
    /// Inside a raw string with `n` hashes; `closing` hashes seen after a quote.
    Raw {
        n: u32,
        closing: Option<u32>,
    },
    /// Saw `'`; the next byte decides char or lifetime.
    Quote,
    /// Saw `'` and one char `c` (not a backslash): a char if `'` follows.
    QuoteOne,
    CharEsc {
        esc: bool,
    },
}

/// The state after the bytes fed so far; `default` is the state before the
/// first byte. Open scopes are all kept; [`Tracker::path`] reports only the
/// innermost ones.
#[derive(Clone, Debug)]
pub struct Tracker {
    lex: Lex,
    /// Open scopes, outermost first.
    stack: Vec<u32>,
    /// Per brace level (outermost first): the statement lead, or NONE.
    leads: Vec<u32>,
    /// Highest-priority scope keyword seen since the last boundary (index into KEYWORDS).
    pending: Option<usize>,
    prev: Prev,
    word: Vec<u8>,
    in_closure_params: bool,
    after_fn: bool,
}

impl Default for Tracker {
    fn default() -> Self {
        Tracker {
            lex: Lex::Normal,
            stack: Vec::new(),
            leads: vec![kind::NONE],
            pending: None,
            prev: Prev::Start,
            word: Vec::new(),
            in_closure_params: false,
            after_fn: false,
        }
    }
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

impl Tracker {
    /// Feeds one byte.
    pub fn push(&mut self, b: u8) {
        match self.lex {
            Lex::Normal => self.normal(b),
            Lex::Slash => self.slash(b),
            Lex::LineComment => self.line_comment(b),
            Lex::Block { .. } => self.block(b),
            Lex::Str { .. } => self.string(b),
            Lex::RawOpen(_) => self.raw_open(b),
            Lex::Raw { .. } => self.raw(b),
            Lex::Quote => self.quote(b),
            Lex::QuoteOne => self.quote_one(b),
            Lex::CharEsc { .. } => self.char_esc(b),
        }
    }

    fn slash(&mut self, b: u8) {
        match b {
            b'/' => self.lex = Lex::LineComment,
            b'*' => {
                self.lex = Lex::Block {
                    depth: 1,
                    star: false,
                    slash: false,
                }
            }
            _ => {
                self.lex = Lex::Normal;
                self.sig(Prev::Other);
                self.normal(b);
            }
        }
    }

    fn line_comment(&mut self, b: u8) {
        if b == b'\n' {
            self.lex = Lex::Normal;
        }
    }

    fn block(&mut self, b: u8) {
        let (depth, star, slash) = match self.lex {
            Lex::Block { depth, star, slash } => (depth, star, slash),
            _ => return,
        };
        self.lex = if star && b == b'/' {
            if depth == 1 {
                Lex::Normal
            } else {
                Lex::Block {
                    depth: depth - 1,
                    star: false,
                    slash: false,
                }
            }
        } else if slash && b == b'*' {
            Lex::Block {
                depth: depth + 1,
                star: false,
                slash: false,
            }
        } else {
            Lex::Block {
                depth,
                star: b == b'*',
                slash: b == b'/',
            }
        };
    }

    fn string(&mut self, b: u8) {
        let esc = match self.lex {
            Lex::Str { esc } => esc,
            _ => false,
        };
        self.lex = if esc {
            Lex::Str { esc: false }
        } else if b == b'\\' {
            Lex::Str { esc: true }
        } else if b == b'"' {
            self.sig(Prev::Ident);
            Lex::Normal
        } else {
            Lex::Str { esc: false }
        };
    }

    fn raw_open(&mut self, b: u8) {
        let n = match self.lex {
            Lex::RawOpen(n) => n,
            _ => return,
        };
        self.lex = match b {
            b'#' => Lex::RawOpen(n + 1),
            b'"' => Lex::Raw { n, closing: None },
            _ => {
                // `r#ident` (a raw identifier) or stray: back to Normal.
                self.lex = Lex::Normal;
                self.normal(b);
                return;
            }
        };
    }

    fn raw(&mut self, b: u8) {
        let (n, closing) = match self.lex {
            Lex::Raw { n, closing } => (n, closing),
            _ => return,
        };
        self.lex = match (closing, b) {
            (_, b'"') if n == 0 => {
                self.sig(Prev::Ident);
                Lex::Normal
            }
            (_, b'"') => Lex::Raw {
                n,
                closing: Some(0),
            },
            (Some(k), b'#') if k + 1 == n => {
                self.sig(Prev::Ident);
                Lex::Normal
            }
            (Some(k), b'#') => Lex::Raw {
                n,
                closing: Some(k + 1),
            },
            _ => Lex::Raw { n, closing: None },
        };
    }

    fn quote(&mut self, b: u8) {
        self.lex = if b == b'\\' {
            Lex::CharEsc { esc: true }
        } else {
            self.word.clear();
            self.word.push(b);
            Lex::QuoteOne
        };
    }

    fn quote_one(&mut self, b: u8) {
        if b == b'\'' {
            self.word.clear();
            self.lex = Lex::Normal;
            self.sig(Prev::Ident);
        } else if (b & 0xC0) == 0x80 && !self.word[0].is_ascii() {
            // A multi-byte char: keep reading it.
            self.word.push(b);
        } else {
            // A lifetime: the word continues as an identifier.
            self.lex = Lex::Normal;
            self.normal(b);
        }
    }

    fn char_esc(&mut self, b: u8) {
        let esc = match self.lex {
            Lex::CharEsc { esc } => esc,
            _ => false,
        };
        self.lex = if esc {
            Lex::CharEsc { esc: false }
        } else if b == b'\'' {
            self.sig(Prev::Ident);
            Lex::Normal
        } else {
            Lex::CharEsc { esc: b == b'\\' }
        };
    }

    fn end_word(&mut self) {
        if self.word.is_empty() {
            return;
        }
        let w = std::mem::take(&mut self.word);
        let lead_slot = self.leads.last_mut().expect("level");
        if *lead_slot == kind::NONE {
            *lead_slot = LEADS
                .iter()
                .position(|k| *k == w.as_slice())
                .map(|i| kind::LEAD_BASE + i as u32)
                .unwrap_or(kind::EXPR);
        }
        if let Some(i) = KEYWORDS.iter().position(|k| *k == w.as_slice()) {
            self.pending = Some(self.pending.map_or(i, |p| p.min(i)));
            self.after_fn = i == 0;
            self.prev = Prev::Other;
        } else if self.after_fn {
            self.after_fn = false;
            self.prev = Prev::FnName;
        } else {
            self.prev = Prev::Ident;
        }
    }

    /// A significant non-word byte: ends the word, starts a lead if none.
    fn sig(&mut self, p: Prev) {
        self.end_word();
        let lead_slot = self.leads.last_mut().expect("level");
        if *lead_slot == kind::NONE {
            *lead_slot = kind::EXPR;
        }
        self.prev = p;
    }

    fn boundary(&mut self) {
        self.pending = None;
        *self.leads.last_mut().expect("level") = kind::NONE;
    }

    fn normal(&mut self, b: u8) {
        if is_word(b) {
            self.word.push(b);
            return;
        }
        if b == b'"' {
            let raw = self.word == b"r" || self.word == b"br";
            self.end_word();
            self.lex = if raw {
                Lex::Raw {
                    n: 0,
                    closing: None,
                }
            } else {
                Lex::Str { esc: false }
            };
            return;
        }
        if b == b'#' && (self.word == b"r" || self.word == b"br") {
            self.word.clear();
            self.lex = Lex::RawOpen(1);
            return;
        }
        if b.is_ascii_whitespace() {
            self.end_word();
            return;
        }
        if b == b'\'' {
            self.end_word();
            self.lex = Lex::Quote;
            return;
        }
        if b == b'/' {
            self.end_word();
            self.lex = Lex::Slash;
            return;
        }
        let prev_before = {
            self.end_word();
            self.prev
        };
        match b {
            b'{' => {
                let k = if prev_before == Prev::FatArrow {
                    kind::ARM
                } else if prev_before == Prev::ClosureEnd {
                    kind::CLOSURE
                } else if let Some(i) = self.pending {
                    i as u32 + 1
                } else if prev_before == Prev::Ident {
                    kind::STRUCT_LIT
                } else {
                    kind::BLOCK
                };
                self.sig(Prev::Other);
                self.stack.push(k);
                self.leads.push(kind::NONE);
                self.pending = None;
                self.in_closure_params = false;
            }
            b'}' => {
                if self.leads.len() > 1 {
                    self.leads.pop();
                }
                self.stack.pop();
                self.boundary();
                self.prev = Prev::Closer;
            }
            b'(' => {
                let k = match prev_before {
                    Prev::Bang => kind::MACRO,
                    Prev::FnName => kind::PARAMS,
                    Prev::Ident | Prev::Closer => kind::CALL,
                    _ => kind::GROUP,
                };
                self.sig(Prev::Other);
                self.stack.push(k);
            }
            b'[' => {
                let k = match prev_before {
                    Prev::Hash => kind::ATTR,
                    Prev::Ident | Prev::Closer => kind::INDEX,
                    _ => kind::ARRAY,
                };
                self.sig(Prev::Other);
                self.stack.push(k);
            }
            b')' | b']' => {
                self.stack.pop();
                self.sig(Prev::Closer);
            }
            b';' => {
                self.sig(Prev::Other);
                self.boundary();
                self.in_closure_params = false;
            }
            b'!' => self.sig(Prev::Bang),
            b'#' => self.sig(Prev::Hash),
            b'=' => self.sig(Prev::Eq),
            b'>' if prev_before == Prev::Eq => self.sig(Prev::FatArrow),
            b'|' => {
                if self.in_closure_params {
                    self.in_closure_params = false;
                    self.sig(Prev::ClosureEnd);
                } else if matches!(prev_before, Prev::Ident | Prev::Closer) {
                    self.sig(Prev::Other);
                } else {
                    self.in_closure_params = true;
                    self.sig(Prev::Other);
                }
            }
            _ => self.sig(Prev::Other),
        }
    }

    /// The path after the bytes fed so far: level 0, then scopes innermost
    /// first, at most 16 entries.
    pub fn path(&self, out: &mut Vec<u32>) {
        out.clear();
        let l0 = match self.lex {
            Lex::LineComment | Lex::Block { .. } => kind::COMMENT,
            Lex::Str { .. } | Lex::RawOpen(_) | Lex::Raw { .. } => kind::STRING,
            Lex::Quote | Lex::QuoteOne | Lex::CharEsc { .. } => kind::CHAR,
            Lex::Normal | Lex::Slash => *self.leads.last().expect("level"),
        };
        out.push(l0);
        out.extend(self.stack.iter().rev().take(MAX_DEPTH - 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path_after(src: &str) -> Vec<u32> {
        let mut t = Tracker::default();
        for &b in src.as_bytes() {
            t.push(b);
        }
        let mut p = Vec::new();
        t.path(&mut p);
        p
    }

    #[test]
    fn scopes_are_typed_by_what_opened_them() {
        let p = path_after("impl Foo for Bar { fn go(&self) { let x = foo(1, ");
        assert_eq!(p, vec![kind::LEAD_BASE, kind::CALL, 1, 2]);
        let p = path_after("fn f() { match x { A => { ");
        assert_eq!(p, vec![kind::NONE, kind::ARM, 8, 1]);
        let p = path_after("fn f() { println!(\"{}\", ");
        assert_eq!(p, vec![kind::EXPR, kind::MACRO, 1]);
        let p = path_after("#[derive(");
        assert_eq!(p, vec![kind::EXPR, kind::CALL, kind::ATTR]);
        let p = path_after("fn f(a: u32");
        assert_eq!(p, vec![kind::LEAD_BASE + 6, kind::PARAMS]);
    }

    #[test]
    fn strings_comments_chars_and_lifetimes_are_not_structure() {
        assert_eq!(path_after("fn f() { let s = \"{ ( [\"; ")[1..], [1]);
        assert_eq!(path_after("fn f() { // {\n")[1..], [1]);
        assert_eq!(path_after("fn f() { /* { /* { */ } */ ")[1..], [1]);
        assert_eq!(path_after("fn f() { let c = '{'; ")[1..], [1]);
        assert_eq!(path_after("fn f<'a>(x: &'a str) { ")[1..], [1]);
        assert_eq!(path_after("fn f() { let s = r#\"{ \" }\"#; ")[1..], [1]);
        assert_eq!(path_after("fn f() { \"abc")[0], kind::STRING);
        assert_eq!(path_after("fn f() { // abc")[0], kind::COMMENT);
    }

    #[test]
    fn closures_and_struct_literals() {
        assert_eq!(path_after("fn f() { let g = |x| { ")[1], kind::CLOSURE);
        assert_eq!(path_after("fn f() { let p = Point { ")[1], kind::STRUCT_LIT);
        assert_eq!(path_after("fn f() { if a || b { ")[1], 9);
    }
}
