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
//! only) in this module's tests.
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
//! # Offsets
//!
//! Every [`Node`] carries `start` and `end`, byte offsets into the input of
//! the value's first byte and the byte after its last, so the exact bytes of
//! a sub-value (`&input[node.start..node.end]`) can be hashed, stored or
//! compared without re-serializing.

use std::collections::HashSet;
use std::fmt;

/// The deepest nesting of arrays and objects the reader accepts.
pub const MAX_DEPTH: usize = 64;

/// How many bytes of `at` spell `text`, when it starts with it: as it is, or
/// with characters escaped as JSON or Rust's `{:?}` escape them. For what must
/// not be shown, however a server or an error message writes it.
pub fn spelled(at: &[u8], text: &str) -> Option<usize> {
    if at.starts_with(text.as_bytes()) {
        return Some(text.len());
    }
    let hex = |b: &[u8]| u32::from_str_radix(std::str::from_utf8(b).ok()?, 16).ok();
    let mut i = 0;
    for c in text.chars() {
        let mut buf = [0; 4];
        let plain = c.encode_utf8(&mut buf).as_bytes();
        let rest = at.get(i..)?;
        i += match rest {
            [b'\\', b'u', b'{', more @ ..] => {
                let n = more.iter().position(|b| *b == b'}')?;
                (hex(&more[..n])? == c as u32).then_some(n + 4)?
            }
            [b'\\', b'u', ..] => {
                let mut units = [0; 2];
                let units = c.encode_utf16(&mut units);
                for (n, unit) in units.iter().enumerate() {
                    let six = rest.get(6 * n..6 * n + 6)?;
                    if !six.starts_with(b"\\u") || hex(&six[2..])? != u32::from(*unit) {
                        return None;
                    }
                }
                6 * units.len()
            }
            [b'\\', e, ..] => {
                let is = match e {
                    b'n' => '\n',
                    b'r' => '\r',
                    b't' => '\t',
                    b'b' => '\u{8}',
                    b'f' => '\u{c}',
                    e => char::from(*e),
                };
                (is == c).then_some(2)?
            }
            _ if rest.starts_with(plain) => plain.len(),
            _ => return None,
        };
    }
    Some(i)
}

/// The most members whose names are searched one by one.
const FEW: usize = 32;

/// Why a document was refused, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    /// Byte offset into the input of the first byte that could not be
    /// accepted (for a duplicate key, the start of the second key).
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
    if let Err(e) = std::str::from_utf8(input) {
        return Err(JsonError {
            offset: e.valid_up_to(),
            what: "the input is not UTF-8".to_string(),
        });
    }
    let mut parser = Parser { b: input, i: 0 };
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
    b: &'a [u8],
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

    fn skip_ws(&mut self) {
        while matches!(self.b.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn value(&mut self, depth: usize) -> Result<Node, JsonError> {
        let start = self.i;
        let Some(&first) = self.b.get(self.i) else {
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
        if self.b[self.i..].starts_with(word) {
            self.i += word.len();
            Ok(())
        } else {
            Err(self.err("a literal is misspelled"))
        }
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        match self.b.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            _ => return Err(self.err("a number needs a digit here")),
        }
        let mut integer = true;
        if self.b.get(self.i) == Some(&b'.') {
            integer = false;
            self.i += 1;
            if !matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                return Err(self.err("a fraction needs a digit here"));
            }
            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            integer = false;
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                return Err(self.err("an exponent needs a digit here"));
            }
            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        let int = if integer {
            // The bytes are ASCII digits and an optional minus sign.
            std::str::from_utf8(&self.b[start..self.i])
                .ok()
                .and_then(|text| text.parse::<i64>().ok())
        } else {
            None
        };
        Ok(Value::Number { int })
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let mut code = 0u32;
        for _ in 0..4 {
            let digit = match self.b.get(self.i) {
                Some(&c @ b'0'..=b'9') => u32::from(c - b'0'),
                Some(&c @ b'a'..=b'f') => u32::from(c - b'a') + 10,
                Some(&c @ b'A'..=b'F') => u32::from(c - b'A') + 10,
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
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.b.get(self.i) else {
                return Err(self.err("the input ends inside a string"));
            };
            match c {
                b'"' => {
                    self.i += 1;
                    // The whole input was checked to be UTF-8 and every
                    // escape below writes a whole scalar value.
                    return String::from_utf8(out)
                        .map_err(|_| self.err("a string is not UTF-8 after unescaping"));
                }
                b'\\' => {
                    let escape_at = self.i;
                    self.i += 1;
                    let Some(&e) = self.b.get(self.i) else {
                        return Err(self.err("the input ends inside an escape"));
                    };
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let first = self.hex4()?;
                            let scalar = if (0xD800..0xDC00).contains(&first) {
                                if self.b.get(self.i) == Some(&b'\\')
                                    && self.b.get(self.i + 1) == Some(&b'u')
                                {
                                    self.i += 2;
                                    let second = self.hex4()?;
                                    if !(0xDC00..0xE000).contains(&second) {
                                        return Err(self.err_at(
                                            escape_at,
                                            "a high surrogate is not followed by a low surrogate",
                                        ));
                                    }
                                    0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
                                } else {
                                    return Err(self.err_at(
                                        escape_at,
                                        "a high surrogate is not followed by a low surrogate",
                                    ));
                                }
                            } else if (0xDC00..0xE000).contains(&first) {
                                return Err(self.err_at(escape_at, "a lone low surrogate"));
                            } else {
                                first
                            };
                            let Some(ch) = char::from_u32(scalar) else {
                                return Err(self.err_at(escape_at, "not a Unicode scalar value"));
                            };
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => {
                            return Err(self.err_at(escape_at, "an unknown escape"));
                        }
                    }
                }
                0x00..=0x1f => {
                    return Err(self.err("a control character inside a string must be escaped"));
                }
                _ => {
                    out.push(c);
                    self.i += 1;
                }
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("nesting is deeper than the limit"));
        }
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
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
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(Value::Object(members));
        }
        loop {
            self.skip_ws();
            if self.b.get(self.i) != Some(&b'"') {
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
            if self.b.get(self.i) != Some(&b':') {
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
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Object(members));
                }
                _ => return Err(self.err("an object needs a comma or a closing brace here")),
            }
        }
    }
}

/// Appends `text` as a JSON string literal: the quotes, `"` and `\` escaped,
/// the short escapes for backspace, form feed, newline, carriage return and
/// tab, `\u00xx` (lower-case hex) for every other control character, and all
/// other characters as UTF-8. Never emits a raw newline, so a string built
/// here can sit in a newline-delimited message.
pub fn write_string(out: &mut Vec<u8>, text: &str) {
    out.push(b'"');
    for ch in text.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\u{8}' => out.extend_from_slice(b"\\b"),
            '\u{c}' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(input: &[u8]) -> JsonError {
        parse(input).expect_err("should be refused")
    }

    #[test]
    fn spans_are_exact() {
        let input = br#" {"a": [1, "x", {"b": null}], "c": true} "#;
        let root = parse(input).unwrap();
        assert_eq!(
            root.bytes(input),
            br#"{"a": [1, "x", {"b": null}], "c": true}"#
        );
        let a = root.get("a").unwrap();
        assert_eq!(a.key_start, 2);
        assert_eq!(a.value.bytes(input), br#"[1, "x", {"b": null}]"#);
        let items = a.value.as_array().unwrap();
        assert_eq!(items[0].bytes(input), b"1");
        assert_eq!(items[1].bytes(input), br#""x""#);
        assert_eq!(items[2].bytes(input), br#"{"b": null}"#);
        assert_eq!(root.get("c").unwrap().value.bytes(input), b"true");
    }

    #[test]
    fn refuses_what_a_lenient_reader_accepts() {
        for (input, offset) in [
            (&b""[..], 0),
            (b"   ", 3),
            (b"{\"a\":1,}", 7),
            (b"[1,]", 3),
            (b"{'a':1}", 1),
            (b"01", 1),
            (b"+1", 0),
            (b"1.", 2),
            (b".5", 0),
            (b"1e", 2),
            (b"-", 1),
            (b"NaN", 0),
            (b"tru", 0),
            (b"\"a\nb\"", 2),
            (b"\"\\x41\"", 1),
            (b"\"\\ud800\"", 1),
            (b"\"\\udc00\"", 1),
            (b"\"\\ud800\\u0041\"", 1),
            (b"1 2", 2),
            (b"{} {}", 3),
            (b"[1] x", 4),
            (b"\xff", 0),
            (b"\"a\xc3\"", 2),
            (b"{\"a\":1,\"a\":2}", 7),
            (b"{\"a\" 1}", 5),
            (b"[1 2]", 3),
            (b"{\"a\":}", 5),
            (b"\"abc", 4),
        ] {
            let error = refused(input);
            assert_eq!(
                error.offset,
                offset,
                "{:?}: {}",
                String::from_utf8_lossy(input),
                error
            );
        }
    }

    #[test]
    fn depth_is_limited() {
        let mut ok = vec![b'['; MAX_DEPTH];
        ok.extend(vec![b']'; MAX_DEPTH]);
        assert!(parse(&ok).is_ok());
        let mut deep = vec![b'['; MAX_DEPTH + 1];
        deep.extend(vec![b']'; MAX_DEPTH + 1]);
        let error = refused(&deep);
        assert_eq!(error.offset, MAX_DEPTH);
        assert!(error.what.contains("deeper"), "{error}");
    }

    #[test]
    fn integers_and_other_numbers() {
        let input = b"[7, -0, 1.5, 1e3, 9223372036854775807, 9223372036854775808]";
        let root = parse(input).unwrap();
        let items = root.as_array().unwrap();
        assert_eq!(items[0].as_i64(), Some(7));
        assert_eq!(items[1].as_i64(), Some(0));
        assert_eq!(items[2].as_i64(), None);
        assert_eq!(items[3].as_i64(), None);
        assert_eq!(items[4].as_i64(), Some(i64::MAX));
        assert_eq!(items[5].as_i64(), None);
        assert_eq!(items[2].kind(), "number");
        assert_eq!(items[0].kind(), "integer");
    }

    #[test]
    fn strings_unescape_and_surrogate_pairs_join() {
        let root = parse(br#""a\"\\\/\b\f\n\r\t\u0041\ud83d\ude00z""#).unwrap();
        assert_eq!(root.as_str().unwrap(), "a\"\\/\u{8}\u{c}\n\r\tA\u{1f600}z");
    }

    #[test]
    fn writer_never_emits_a_raw_newline_or_control() {
        let mut out = Vec::new();
        write_string(&mut out, "a\"b\\c\n\r\t\u{8}\u{c}\u{1}\u{1f}é\u{2028}");
        assert_eq!(
            String::from_utf8(out.clone()).unwrap(),
            "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\\u001fé\u{2028}\""
        );
        assert!(!out.contains(&b'\n'));
        let back = parse(&out).unwrap();
        assert_eq!(
            back.as_str().unwrap(),
            "a\"b\\c\n\r\t\u{8}\u{c}\u{1}\u{1f}é\u{2028}"
        );
    }

    #[test]
    fn canonical_sorts_keys_strips_space_and_keeps_numbers() {
        let input = br#" { "b" : [ 1.0 , "\u0041" ] , "a" : { "z":null , "y":false } } "#;
        let root = parse(input).unwrap();
        let mut out = Vec::new();
        canonical(&root, input, &mut out);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            r#"{"a":{"y":false,"z":null},"b":[1.0,"A"]}"#
        );
    }

    #[test]
    fn a_text_is_found_however_it_is_escaped() {
        let text = "p\u{e4}\"s\\w/\u{1f600}\n";
        let mut json = Vec::new();
        write_string(&mut json, text);
        let all = [
            text.as_bytes().to_vec(),
            json[1..json.len() - 1].to_vec(),
            text.escape_debug().to_string().into_bytes(),
            text.escape_unicode().to_string().into_bytes(),
            br#"\u0070\u00E4\"\u0073\\w\/\ud83d\uDE00\u000a"#.to_vec(),
        ];
        for mut one in all {
            let shown = String::from_utf8_lossy(&one).into_owned();
            let len = one.len();
            assert_eq!(spelled(&one[..len - 1], text), None, "{shown}");
            one.extend(b"and more");
            assert_eq!(spelled(&one, text), Some(len), "{shown}");
            one[0] ^= 1;
            assert_eq!(spelled(&one, text), None, "{shown}");
        }
        assert_eq!(spelled(b"\\b\\f\\r\\t", "\u{8}\u{c}\r\t"), Some(8));
        for not in [
            &br"\ud83dxxde00"[..],
            br"\ud83d\ude01",
            br"\u{1f601}",
            br"\",
        ] {
            assert_eq!(spelled(not, "\u{1f600}"), None);
        }
    }

    /// A name that comes twice is refused at its second place in an object of
    /// any length, and the time does not grow with the square of the length.
    #[test]
    fn a_long_object_is_read_in_time_and_a_name_twice_is_found() {
        let members = |n: usize| (0..n).map(|i| format!("\"{i}\":0")).collect::<Vec<_>>();
        for n in [1, FEW - 1, FEW, FEW + 1, 200] {
            let all = members(n).join(",");
            assert!(parse(format!("{{{all}}}").as_bytes()).is_ok(), "{n}");
            for again in [0, n - 1] {
                let e = refused(format!("{{{all},\"{again}\":0}}").as_bytes());
                assert_eq!((e.offset, e.what.contains("twice")), (all.len() + 2, true));
            }
        }
        let long = format!("{{{}}}", members(200_000).join(","));
        let started = std::time::Instant::now();
        parse(long.as_bytes()).unwrap();
        let took = started.elapsed();
        assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    }

    #[test]
    fn canonical_is_a_fixed_point() {
        let input = br#"{"b":[1,{"d":2,"c":"\n"}],"a":"x"}"#;
        let root = parse(input).unwrap();
        let mut once = Vec::new();
        canonical(&root, input, &mut once);
        let again = parse(&once).unwrap();
        let mut twice = Vec::new();
        canonical(&again, &once, &mut twice);
        assert_eq!(once, twice);
    }

    fn to_serde(node: &Node, input: &[u8]) -> serde_json::Value {
        match &node.value {
            Value::Null => serde_json::Value::Null,
            Value::Bool(b) => serde_json::Value::Bool(*b),
            Value::Number { .. } => {
                serde_json::from_slice(node.bytes(input)).expect("a number serde accepts")
            }
            Value::Str(s) => serde_json::Value::String(s.clone()),
            Value::Array(items) => {
                serde_json::Value::Array(items.iter().map(|i| to_serde(i, input)).collect())
            }
            Value::Object(members) => serde_json::Value::Object(
                members
                    .iter()
                    .map(|m| (m.key.clone(), to_serde(&m.value, input)))
                    .collect(),
            ),
        }
    }

    #[test]
    fn agrees_with_serde_json_on_a_corpus() {
        let docs: [&[u8]; 14] = [
            br#"{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"hi"}]}}"#,
            br#"[1,2,3,{"a":[true,false,null]}]"#,
            br#""\u00e9\ud83d\ude00""#,
            b"-12.5e-3",
            b"0",
            b"{}",
            b"[]",
            br#"{"a":{"b":{"c":{}}}}"#,
            b"  [ 1 , 2 ]  ",
            br#""tab\there""#,
            b"1E400",
            b"123456789012345678901234567890",
            b"{\"k\":\"v\"}\r\n",
            b"true",
        ];
        for doc in docs {
            let ours =
                parse(doc).unwrap_or_else(|e| panic!("{:?}: {e}", String::from_utf8_lossy(doc)));
            let theirs: Result<serde_json::Value, _> = serde_json::from_slice(doc);
            match theirs {
                Ok(value) => assert_eq!(
                    to_serde(&ours, doc),
                    value,
                    "{:?}",
                    String::from_utf8_lossy(doc)
                ),
                // serde_json without arbitrary_precision refuses 1E400.
                Err(_) => assert_eq!(doc, b"1E400"),
            }
        }
    }

    #[test]
    fn agrees_with_serde_json_on_mutations() {
        // A deterministic xorshift generator mutates valid documents. Where
        // the two readers disagree the only allowed reasons are the two
        // documented differences: a repeated member name and deep nesting.
        let seeds: [&[u8]; 4] = [
            br#"{"jsonrpc":"2.0","id":12,"result":{"content":[{"type":"text","text":"a\nb"}],"isError":false}}"#,
            br#"{"tools":[{"name":"x","inputSchema":{"type":"object","properties":{"n":{"type":"integer"}}}}],"nextCursor":"c"}"#,
            br#"[0,-1,2.5,1e2,"\u00e9",null,true,{"k":[]}]"#,
            b"\"plain \\\\ \\\" string\"",
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut agreed_accept = 0usize;
        let mut agreed_refuse = 0usize;
        for round in 0..20_000usize {
            let mut doc = seeds[round % seeds.len()].to_vec();
            for _ in 0..(1 + next() % 3) {
                let at = (next() as usize) % doc.len();
                match next() % 4 {
                    0 => doc[at] = (next() & 0xff) as u8,
                    1 => doc[at] = b"{}[]:,\" \\0-e.tfn"[(next() % 15) as usize],
                    2 => {
                        doc.remove(at);
                        if doc.is_empty() {
                            doc.push(b'0');
                        }
                    }
                    _ => doc.insert(at, b"{}[]:,\"\\ 1ae"[(next() % 12) as usize]),
                }
            }
            let ours = parse(&doc);
            let theirs: Result<serde_json::Value, _> = serde_json::from_slice(&doc);
            match (&ours, &theirs) {
                (Ok(node), Ok(value)) => {
                    assert_eq!(
                        &to_serde(node, &doc),
                        value,
                        "{:?}",
                        String::from_utf8_lossy(&doc)
                    );
                    agreed_accept += 1;
                }
                (Err(_), Err(_)) => agreed_refuse += 1,
                (Err(e), Ok(_)) => {
                    assert!(
                        e.what.contains("twice"),
                        "only a repeated name may be refused by us and accepted by serde: {:?} {e}",
                        String::from_utf8_lossy(&doc)
                    );
                }
                (Ok(_), Err(e)) => {
                    panic!(
                        "serde_json refused what we accepted: {:?}: {e}",
                        String::from_utf8_lossy(&doc)
                    );
                }
            }
        }
        assert!(
            agreed_accept > 100 && agreed_refuse > 100,
            "{agreed_accept} {agreed_refuse}"
        );
    }
}
