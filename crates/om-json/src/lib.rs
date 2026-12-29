//! A strict JSON reader and writer, written for the harness's edge crates.
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13, ONE_MIND.md §3.6 and the §11 log). It answers the audit
//! `evidence/intake/harness/AUDIT-mcp-client.txt` of record IR-C-HAR-01
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`); no code of the source is carried.
//! Moved here from `om-harness-mcp` on 2026-12-24 (ONE_MIND.md §3.3.1),
//! unchanged, so that a crate that reads JSON does not depend on that one.
//!
//! Why hand-written: the harness binds the bytes it sent and the bytes it
//! received into receipts, so the reader has to say where in the input every
//! value starts and ends (a general-purpose deserializer throws that away),
//! and it has to refuse what a lenient reader would quietly accept. The
//! reader is differentially tested against `serde_json` (a dev-dependency
//! only) in this crate's `tests/`.
//!
//! # What the reader accepts
//!
//! RFC 8259 JSON, one value, optionally surrounded by the four JSON
//! whitespace bytes, and nothing else. In addition to what the RFC requires
//! it refuses:
//!
//! - input that is not UTF-8 (the error offset is the first bad byte);
//! - a duplicate member name in an object (the offset is the second key);
//! - a lone surrogate in a `\u` escape;
//! - nesting deeper than [`MAX_DEPTH`];
//! - anything after the value.
//!
//! `serde_json` accepts a duplicate member name (last one wins), which is how
//! two parties can read one message two ways; that is the one deliberate
//! difference from it besides the depth limit.
//!
//! # Memory
//!
//! Nothing here bounds the size of a text: the caller does, and should know
//! what the bound lets in. A value costs a [`Node`] (48 bytes on a 64-bit
//! machine, a [`Member`] 80) however short it is written. Measured on the
//! worst shapes found, beside the `n` bytes of the text itself: [`parse`]
//! takes up to 72 `n` bytes while it reads (a flat array `[0,0,...]`, when
//! its list has just doubled) and what it returns keeps up to 32 `n`
//! (arrays nested 62 deep; `[0,0,...]` keeps 24 `n`). So a bound of 1 MiB
//! lets a peer make the reader hold some 72 MiB.
//!
//! # Offsets
//!
//! Every [`Node`] carries `start` and `end`, byte offsets into the input of
//! the value's first byte and the byte after its last, so the exact bytes of
//! a sub-value (`&input[node.start..node.end]`) can be hashed, stored or
//! compared without re-serializing.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

use std::collections::HashSet;
use std::fmt;

/// The deepest nesting of arrays and objects the reader accepts.
pub const MAX_DEPTH: usize = 64;

/// How many bytes of `at` spell `text`, when it starts with it: as it is, or
/// with characters escaped as JSON or Rust's `{:?}` escape them, once or, as
/// where an error quotes a server's answer, twice. For what must not be shown,
/// however a server or an error message writes it. An empty `text` is spelled
/// nowhere. The count never ends inside a character.
pub fn spelled(at: &[u8], text: &str) -> Option<usize> {
    let first = *text.as_bytes().first()?;
    // Nearly every place is left at its first byte.
    at.first().filter(|b| **b == first || **b == b'\\')?;
    (0..=2).find_map(|times| {
        text.chars().try_fold(0, |i, c| {
            let (is, len) = character(&at[i..], times)?;
            (is == c).then_some(i + len)
        })
    })
}

/// `text` with `with` wherever it spells `secret` ([`spelled`]).
pub fn withhold(text: &str, secret: &str, with: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let found = spelled(rest.as_bytes(), secret);
        match found {
            Some(_) => out.push_str(with),
            None => out.push(c),
        }
        rest = &rest[found.unwrap_or(c.len_utf8())..];
    }
    out
}

/// The first character of `at` and how many bytes write it, when what is
/// there was escaped `times` times.
fn character(at: &[u8], times: u8) -> Option<(char, usize)> {
    let Some(inner) = times.checked_sub(1) else {
        let few = &at[..at.len().min(4)];
        let c = few.utf8_chunks().next()?.valid().chars().next()?;
        return Some((c, c.len_utf8()));
    };
    let (c, mut len) = character(at, inner)?;
    if c != '\\' {
        return Some((c, len));
    }
    let mut next = || {
        let (c, n) = character(&at[len..], inner)?;
        len += n;
        Some(c)
    };
    let is = match next()? {
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'b' => '\u{8}',
        'f' => '\u{c}',
        '0' => '\0',
        'u' => {
            let push = |n: u32, c: char| n.checked_mul(16)?.checked_add(c.to_digit(16)?);
            match next()? {
                '{' => {
                    let mut n = push(0, next()?)?;
                    loop {
                        match next()? {
                            '}' => break char::from_u32(n)?,
                            c => n = push(n, c)?,
                        }
                    }
                }
                c => {
                    let n = (0..3).try_fold(push(0, c)?, |n, _| push(n, next()?))?;
                    if !(0xD800..0xDC00).contains(&n) {
                        char::from_u32(n)?
                    } else {
                        (next()? == '\\' && next()? == 'u').then_some(())?;
                        let low = (0..4).try_fold(0, |n, _| push(n, next()?))?;
                        let low = low.checked_sub(0xDC00).filter(|l| *l < 0x400)?;
                        char::from_u32(0x10000 + ((n - 0xD800) << 10) + low)?
                    }
                }
            }
        }
        // The first byte of a longer character is not an escape of it.
        c if c.is_ascii() => c,
        _ => return None,
    };
    Some((is, len))
}

/// The most members whose names are searched one by one.
const FEW: usize = 32;

/// Why a document was refused, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    /// Where in the input it was refused: the first byte that could not be
    /// accepted (the input's length where it ends too soon). Where a whole
    /// thing is wrong it is where that begins: a misspelled literal, an
    /// unknown escape, a surrogate out of place, the second of two equal
    /// keys. Callers show the input from here.
    pub offset: usize,
    pub what: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (offset={})", self.what, self.offset)
    }
}

/// One member of an object.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    pub key: String,
    /// Offset of the opening quote of the key.
    pub key_start: usize,
    pub value: Node,
}

/// A parsed value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// A number. `int` is its value if it is written without fraction or
    /// exponent and fits an `i64`; the digits as written are the node's span.
    Number {
        int: Option<i64>,
    },
    Str(String),
    Array(Vec<Node>),
    Object(Vec<Member>),
}

/// A value and where it sits in the input.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub value: Value,
    pub start: usize,
    pub end: usize,
}

impl Node {
    /// The member called `key` if this is an object that has one.
    pub fn get(&self, key: &str) -> Option<&Member> {
        match &self.value {
            Value::Object(members) => members.iter().find(|m| m.key == key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match &self.value {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match &self.value {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// The integer value of a number written as an integer.
    pub fn as_i64(&self) -> Option<i64> {
        match &self.value {
            Value::Number { int } => *int,
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Node]> {
        match &self.value {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[Member]> {
        match &self.value {
            Value::Object(members) => Some(members),
            _ => None,
        }
    }

    pub fn is_object(&self) -> bool {
        matches!(self.value, Value::Object(_))
    }

    /// The bytes of this value in `input` exactly as written.
    pub fn bytes<'a>(&self, input: &'a [u8]) -> &'a [u8] {
        &input[self.start..self.end]
    }

    /// A short name for the kind of value, for refusal text.
    pub fn kind(&self) -> &'static str {
        match &self.value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number { int: Some(_) } => "integer",
            Value::Number { int: None } => "number",
            Value::Str(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    }
}

/// Parses `input` as exactly one JSON value.
pub fn parse(input: &[u8]) -> Result<Node, JsonError> {
    let text = std::str::from_utf8(input).map_err(|e| JsonError {
        offset: e.valid_up_to(),
        what: "the input is not UTF-8".to_string(),
    })?;
    let mut parser = Parser { text, i: 0 };
    parser.skip_ws();
    if parser.i >= input.len() {
        return Err(parser.err("no JSON value"));
    }
    let node = parser.value(0)?;
    parser.skip_ws();
    if parser.i != input.len() {
        return Err(parser.err("extra bytes after the value"));
    }
    Ok(node)
}

struct Parser<'a> {
    text: &'a str,
    i: usize,
}

impl Parser<'_> {
    fn err(&self, what: &str) -> JsonError {
        JsonError {
            offset: self.i,
            what: what.to_string(),
        }
    }

    fn err_at(&self, offset: usize, what: &str) -> JsonError {
        JsonError {
            offset,
            what: what.to_string(),
        }
    }

    /// The byte at the reading place.
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn value(&mut self, depth: usize) -> Result<Node, JsonError> {
        let start = self.i;
        let Some(first) = self.peek() else {
            return Err(self.err("the input ends where a value should start"));
        };
        let value = match first {
            b'n' => {
                self.literal(b"null")?;
                Value::Null
            }
            b't' => {
                self.literal(b"true")?;
                Value::Bool(true)
            }
            b'f' => {
                self.literal(b"false")?;
                Value::Bool(false)
            }
            b'"' => Value::Str(self.string()?),
            b'[' => self.array(depth)?,
            b'{' => self.object(depth)?,
            b'-' | b'0'..=b'9' => self.number()?,
            _ => return Err(self.err("a value cannot start with this byte")),
        };
        Ok(Node {
            value,
            start,
            end: self.i,
        })
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), JsonError> {
        if self.text.as_bytes()[self.i..].starts_with(word) {
            self.i += word.len();
            Ok(())
        } else {
            Err(self.err("a literal is misspelled"))
        }
    }

    /// Takes a run of digits, of which there must be one; `what` says so.
    fn digits(&mut self, what: &str) -> Result<(), JsonError> {
        let from = self.i;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.i += 1;
        }
        if self.i == from {
            return Err(self.err(what));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        // Nothing may follow a leading zero.
        if self.peek() == Some(b'0') {
            self.i += 1;
        } else {
            self.digits("a number needs a digit here")?;
        }
        let mut integer = true;
        if self.peek() == Some(b'.') {
            integer = false;
            self.i += 1;
            self.digits("a fraction needs a digit here")?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            integer = false;
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            self.digits("an exponent needs a digit here")?;
        }
        let int = if integer {
            self.text[start..self.i].parse::<i64>().ok()
        } else {
            None
        };
        Ok(Value::Number { int })
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let mut code = 0u32;
        for _ in 0..4 {
            let digit = match self.peek() {
                Some(c @ b'0'..=b'9') => u32::from(c - b'0'),
                Some(c @ b'a'..=b'f') => u32::from(c - b'a') + 10,
                Some(c @ b'A'..=b'F') => u32::from(c - b'A') + 10,
                _ => return Err(self.err("a \\u escape needs four hex digits")),
            };
            code = code * 16 + digit;
            self.i += 1;
        }
        Ok(code)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        // The caller saw the opening quote.
        self.i += 1;
        let mut out = String::new();
        loop {
            match self.peek() {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => out.push(self.escape()?),
                Some(0x00..=0x1f) => {
                    return Err(self.err("a control character inside a string must be escaped"));
                }
                // What stands as it is, up to a quote, a backslash or a
                // control character, is copied whole. Those are all ASCII, so
                // the run ends between characters.
                Some(_) => {
                    let run = plain_run(&self.text.as_bytes()[self.i..]);
                    out.push_str(&self.text[self.i..self.i + run]);
                    self.i += run;
                }
                None => return Err(self.err("the input ends inside a string")),
            }
        }
    }

    /// The character written by the escape that starts here.
    fn escape(&mut self) -> Result<char, JsonError> {
        let escape_at = self.i;
        self.i += 1;
        let Some(e) = self.peek() else {
            return Err(self.err("the input ends inside an escape"));
        };
        self.i += 1;
        Ok(match e {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                const UNPAIRED: &str = "a high surrogate is not followed by a low surrogate";
                let mut scalar = self.hex4()?;
                if (0xD800..0xDC00).contains(&scalar) {
                    if !self.text[self.i..].starts_with("\\u") {
                        return Err(self.err_at(escape_at, UNPAIRED));
                    }
                    self.i += 2;
                    let second = self.hex4()?;
                    if !(0xDC00..0xE000).contains(&second) {
                        return Err(self.err_at(escape_at, UNPAIRED));
                    }
                    scalar = 0x10000 + ((scalar - 0xD800) << 10) + (second - 0xDC00);
                }
                // Of what comes this far only a low surrogate is no `char`.
                char::from_u32(scalar)
                    .ok_or_else(|| self.err_at(escape_at, "a lone low surrogate"))?
            }
            _ => return Err(self.err_at(escape_at, "an unknown escape")),
        })
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("nesting is deeper than the limit"));
        }
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    items.shrink_to_fit();
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.err("an array needs a comma or a closing bracket here")),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("nesting is deeper than the limit"));
        }
        self.i += 1;
        let mut members: Vec<Member> = Vec::new();
        self.skip_ws();
        let mut names = HashSet::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Object(members));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("an object member needs a string key here"));
            }
            let key_start = self.i;
            let key = self.string()?;
            // A set only where an object is long: most have a few members,
            // and a search of all of them for each grows with the square.
            let twice = if members.len() < FEW {
                members.iter().any(|m| m.key == key)
            } else {
                if names.is_empty() {
                    names.extend(members.iter().map(|m: &Member| m.key.clone()));
                }
                !names.insert(key.clone())
            };
            if twice {
                return Err(self.err_at(key_start, "a member name appears twice"));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("an object member needs a colon here"));
            }
            self.i += 1;
            self.skip_ws();
            let value = self.value(depth + 1)?;
            members.push(Member {
                key,
                key_start,
                value,
            });
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    members.shrink_to_fit();
                    return Ok(Value::Object(members));
                }
                _ => return Err(self.err("an object needs a comma or a closing brace here")),
            }
        }
    }
}

/// How many bytes at the head of `bytes` stand in a string as they are: up to
/// the first quote, backslash or control character. Read and write both use
/// it, so the two cannot differ on what needs an escape.
fn plain_run(bytes: &[u8]) -> usize {
    const BLOCK: usize = 16;
    let stops = |b: u8| (b < 0x20) | (b == b'"') | (b == b'\\');
    // Most runs between escapes are short: their first bytes one by one.
    let head = bytes.len().min(BLOCK);
    if let Some(n) = bytes[..head].iter().position(|&b| stops(b)) {
        return n;
    }
    // Then whole blocks, with no branch inside one, which the compiler turns
    // into vector instructions.
    let blocks = bytes[head..]
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .take_while(|block| !block.iter().fold(false, |any, &b| any | stops(b)))
        .count();
    let clean = head + blocks * BLOCK;
    let rest = &bytes[clean..];
    clean + rest.iter().position(|&b| stops(b)).unwrap_or(rest.len())
}

/// Appends `text` as a JSON string literal: the quotes, `"` and `\` escaped,
/// the short escapes for backspace, form feed, newline, carriage return and
/// tab, `\u00xx` (lower-case hex) for every other control character, and all
/// other characters as UTF-8. Never emits a raw newline, so a string built
/// here can sit in a newline-delimited message.
pub fn write_string(out: &mut Vec<u8>, text: &str) {
    out.reserve(text.len() + 2);
    out.push(b'"');
    let mut rest = text.as_bytes();
    while let Some(&b) = rest.first() {
        let mut taken = 1;
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x00..=0x1f => out.extend_from_slice(format!("\\u{b:04x}").as_bytes()),
            _ => {
                taken = plain_run(rest);
                out.extend_from_slice(&rest[..taken]);
            }
        }
        rest = &rest[taken..];
    }
    out.push(b'"');
}

/// The canonical compact form of `node` (a node of `input`): no whitespace,
/// object members sorted by the UTF-8 bytes of their keys, numbers exactly as
/// written, strings re-escaped by [`write_string`]. Two documents that mean
/// the same thing up to whitespace, member order and string escaping have
/// the same canonical bytes; numbers are not normalised (`1.0` and `1` stay
/// different), because rewriting a number would be rewriting a value.
pub fn canonical(node: &Node, input: &[u8], out: &mut Vec<u8>) {
    match &node.value {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(true) => out.extend_from_slice(b"true"),
        Value::Bool(false) => out.extend_from_slice(b"false"),
        Value::Number { .. } => out.extend_from_slice(node.bytes(input)),
        Value::Str(s) => write_string(out, s),
        Value::Array(items) => {
            out.push(b'[');
            for (at, item) in items.iter().enumerate() {
                if at > 0 {
                    out.push(b',');
                }
                canonical(item, input, out);
            }
            out.push(b']');
        }
        Value::Object(members) => {
            let mut order: Vec<&Member> = members.iter().collect();
            order.sort_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));
            out.push(b'{');
            for (at, member) in order.iter().enumerate() {
                if at > 0 {
                    out.push(b',');
                }
                write_string(out, &member.key);
                out.push(b':');
                canonical(&member.value, input, out);
            }
            out.push(b'}');
        }
    }
}

/// A short, printable excerpt of `bytes` starting at `at`, for refusal text.
pub fn excerpt(bytes: &[u8], at: usize) -> String {
    let from = at.min(bytes.len());
    let to = (from + 32).min(bytes.len());
    format!("{:?}", String::from_utf8_lossy(&bytes[from..to]))
}
