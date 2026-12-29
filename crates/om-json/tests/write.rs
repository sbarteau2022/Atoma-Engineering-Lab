//! What the writer and the canonical form put down, and that the reader
//! takes it back.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND.md
//! §3.3.2); the tests of the source file, moved here, and the ones it lacked.

use om_json::{canonical, excerpt, parse, write_string, Node, Value};

fn written(text: &str) -> String {
    let mut out = Vec::new();
    write_string(&mut out, text);
    String::from_utf8(out).unwrap()
}

fn canon(input: &[u8]) -> String {
    let root = parse(input).unwrap();
    let mut out = Vec::new();
    canonical(&root, input, &mut out);
    String::from_utf8(out).unwrap()
}

#[test]
fn each_character_is_written_its_one_way() {
    for code in 0..0x100u32 {
        let c = char::from_u32(code).unwrap();
        let want = match c {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            '\u{8}' => "\\b".to_string(),
            '\t' => "\\t".to_string(),
            '\n' => "\\n".to_string(),
            '\u{c}' => "\\f".to_string(),
            '\r' => "\\r".to_string(),
            _ if code < 0x20 => format!("\\u{code:04x}"),
            _ => c.to_string(),
        };
        assert_eq!(written(&c.to_string()), format!("\"{want}\""), "{code}");
        // Between runs, after one and before one.
        let around = format!("é{c}😀{c}{c}z");
        let want = format!("\"é{want}😀{want}{want}z\"");
        assert_eq!(written(&around), want, "{code}");
        assert_eq!(parse(want.as_bytes()).unwrap().as_str(), Some(&around[..]));
    }
    assert_eq!(written(""), "\"\"");
    assert_eq!(written("a\u{2028}/b"), "\"a\u{2028}/b\"");
    let mut out = b"x".to_vec();
    write_string(&mut out, "y");
    assert_eq!(out, b"x\"y\"");
}

#[test]
fn canonical_sorts_keys_strips_space_and_keeps_numbers() {
    let input = br#" { "b" : [ 1.0 , "\u0041\/" , -0, 1E+2 ] , "a" : { "z":null , "y":false, "x":true }, "e":[], "f":{} } "#;
    assert_eq!(
        canon(input),
        r#"{"a":{"x":true,"y":false,"z":null},"b":[1.0,"A/",-0,1E+2],"e":[],"f":{}}"#
    );
}

/// By the bytes of UTF-8, which is not the order of UTF-16 code units.
#[test]
fn canonical_orders_keys_by_their_bytes() {
    let input = "{\"\u{10000}\":1,\"\u{ffff}\":2,\"é\":3,\"z\":4,\"aa\":5,\"a\":6,\"\":7,\"Z\":8}";
    assert_eq!(
        canon(input.as_bytes()),
        "{\"\":7,\"Z\":8,\"a\":6,\"aa\":5,\"z\":4,\"é\":3,\"\u{ffff}\":2,\"\u{10000}\":1}"
    );
}

#[test]
fn canonical_is_a_fixed_point() {
    let once = canon(br#"{"b":[1,{"d":2,"c":"\n"}],"a":"x"}"#);
    assert_eq!(canon(once.as_bytes()), once);
}

#[test]
fn an_excerpt_is_at_most_32_bytes_and_printable() {
    let long = b"0123456789012345678901234567890123456789";
    assert_eq!(excerpt(long, 0), "\"01234567890123456789012345678901\"");
    assert_eq!(excerpt(long, 8), "\"89012345678901234567890123456789\"");
    assert_eq!(excerpt(long, 38), "\"89\"");
    assert_eq!(excerpt(long, 40), "\"\"");
    assert_eq!(excerpt(long, usize::MAX), "\"\"");
    assert_eq!(excerpt(b"a\n\"\xff", 0), "\"a\\n\\\"\u{fffd}\"");
}

/// A value as it was meant, to hold against what is read back.
#[derive(Debug, PartialEq)]
enum Meant {
    Null,
    Bool(bool),
    Number(String),
    Str(String),
    Array(Vec<Meant>),
    Object(std::collections::BTreeMap<String, Meant>),
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn text(&mut self) -> String {
        const OF: [char; 12] = [
            'a', 'b', ' ', '"', '\\', '/', '\n', '\u{1}', '\u{7f}', 'é', '\u{ffff}', '😀',
        ];
        (0..self.below(8))
            .map(|_| OF[self.below(OF.len() as u64) as usize])
            .collect()
    }

    fn value(&mut self, depth: usize) -> Meant {
        match self.below(if depth < 4 { 6 } else { 4 }) {
            0 => Meant::Null,
            1 => Meant::Bool(self.below(2) == 0),
            2 => {
                const OF: [&str; 8] = ["0", "-0", "17", "-3.50", "1e9", "2E-7", "1E400", "9"];
                Meant::Number(OF[self.below(8) as usize].to_string())
            }
            3 => Meant::Str(self.text()),
            4 => Meant::Array((0..self.below(4)).map(|_| self.value(depth + 1)).collect()),
            _ => Meant::Object(
                (0..self.below(4))
                    .map(|_| (self.text(), self.value(depth + 1)))
                    .collect(),
            ),
        }
    }
}

fn read_back(node: &Node, input: &[u8]) -> Meant {
    match &node.value {
        Value::Null => Meant::Null,
        Value::Bool(b) => Meant::Bool(*b),
        Value::Number { .. } => {
            Meant::Number(String::from_utf8(node.bytes(input).to_vec()).unwrap())
        }
        Value::Str(s) => Meant::Str(s.clone()),
        Value::Array(items) => Meant::Array(items.iter().map(|n| read_back(n, input)).collect()),
        Value::Object(members) => Meant::Object(
            members
                .iter()
                .map(|m| (m.key.clone(), read_back(&m.value, input)))
                .collect(),
        ),
    }
}

fn put(meant: &Meant, random: &mut Random, out: &mut Vec<u8>) {
    let space = |random: &mut Random, out: &mut Vec<u8>| {
        out.extend_from_slice([&b""[..], b" ", b"\n\t", b"\r"][random.below(4) as usize]);
    };
    space(random, out);
    match meant {
        Meant::Null => out.extend_from_slice(b"null"),
        Meant::Bool(b) => out.extend_from_slice(b.to_string().as_bytes()),
        Meant::Number(n) => out.extend_from_slice(n.as_bytes()),
        Meant::Str(s) => write_string(out, s),
        Meant::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                put(item, random, out);
            }
            space(random, out);
            out.push(b']');
        }
        Meant::Object(members) => {
            out.push(b'{');
            for (i, (key, value)) in members.iter().rev().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                space(random, out);
                write_string(out, key);
                space(random, out);
                out.push(b':');
                put(value, random, out);
            }
            space(random, out);
            out.push(b'}');
        }
    }
    space(random, out);
}

#[test]
fn what_is_read_written_and_read_again_is_the_same() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for _ in 0..3_000 {
        let meant = random.value(0);
        let mut text = Vec::new();
        put(&meant, &mut random, &mut text);
        let root = parse(&text).unwrap();
        assert_eq!(read_back(&root, &text), meant);
        let mut again = Vec::new();
        canonical(&root, &text, &mut again);
        assert_eq!(read_back(&parse(&again).unwrap(), &again), meant);
    }
}

/// Long runs are passed over in blocks: what stops a run is found at every
/// place in and after them, and nothing else stops one.
#[test]
fn a_run_of_any_length_stops_where_an_escape_is_needed() {
    for len in 0..70 {
        let run = "a".repeat(len);
        for (c, escaped) in [
            ("\"", "\\\""),
            ("\\", "\\\\"),
            ("\n", "\\n"),
            ("\u{1f}", "\\u001f"),
        ] {
            for after in ["", "b", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"] {
                let text = format!("{run}{c}{after}");
                let want = format!("\"{run}{escaped}{after}\"");
                assert_eq!(written(&text), want);
                assert_eq!(parse(want.as_bytes()).unwrap().as_str(), Some(&text[..]));
            }
        }
        for c in [" ", "!", "#", "[", "]", "\u{7f}", "é", "\u{a2}", "\u{105c}"] {
            let text = format!("{run}{c}{run}");
            let want = format!("\"{text}\"");
            assert_eq!(written(&text), want);
            assert_eq!(parse(want.as_bytes()).unwrap().as_str(), Some(&text[..]));
        }
        let error = parse(format!("\"{run}\u{0}\"").as_bytes()).unwrap_err();
        assert_eq!(error.offset, len + 1);
    }
}
