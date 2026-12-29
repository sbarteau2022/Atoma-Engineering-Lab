//! What the reader takes and refuses, where it says so, and what it hands
//! back.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND.md
//! §3.3.2); the tests of the source file, moved here, and the ones it lacked.

use om_json::{parse, JsonError, Value, MAX_DEPTH};

#[test]
fn every_refusal_says_what_and_where() {
    const START: &str = "a value cannot start with this byte";
    const ENDS: &str = "the input ends where a value should start";
    const DIGIT: &str = "a number needs a digit here";
    const FRACTION: &str = "a fraction needs a digit here";
    const EXPONENT: &str = "an exponent needs a digit here";
    const EXTRA: &str = "extra bytes after the value";
    const LITERAL: &str = "a literal is misspelled";
    const HEX: &str = "a \\u escape needs four hex digits";
    const IN_STRING: &str = "the input ends inside a string";
    const IN_ESCAPE: &str = "the input ends inside an escape";
    const CONTROL: &str = "a control character inside a string must be escaped";
    const UNKNOWN: &str = "an unknown escape";
    const HIGH: &str = "a high surrogate is not followed by a low surrogate";
    const LOW: &str = "a lone low surrogate";
    const UTF8: &str = "the input is not UTF-8";
    const ARRAY: &str = "an array needs a comma or a closing bracket here";
    const KEY: &str = "an object member needs a string key here";
    const COLON: &str = "an object member needs a colon here";
    const OBJECT: &str = "an object needs a comma or a closing brace here";
    const TWICE: &str = "a member name appears twice";
    let table: &[(&[u8], usize, &str)] = &[
        (b"", 0, "no JSON value"),
        (b"   ", 3, "no JSON value"),
        (b"+1", 0, START),
        (b".5", 0, START),
        (b"NaN", 0, START),
        (b"\x0b1", 0, START),
        (b"\x0c1", 0, START),
        (b"[1,]", 3, START),
        (b"{\"a\":}", 5, START),
        (b"[", 1, ENDS),
        (b"[1,", 3, ENDS),
        (b"{\"a\":", 5, ENDS),
        (b"-", 1, DIGIT),
        (b"-x", 1, DIGIT),
        (b"-.5", 1, DIGIT),
        (b"1.", 2, FRACTION),
        (b"1.e1", 2, FRACTION),
        (b"1e", 2, EXPONENT),
        (b"1E+", 3, EXPONENT),
        (b"1e-x", 3, EXPONENT),
        (b"01", 1, EXTRA),
        (b"-01", 2, EXTRA),
        (b"1 2", 2, EXTRA),
        (b"{} {}", 3, EXTRA),
        (b"[1] x", 4, EXTRA),
        (b"truex", 4, EXTRA),
        // A wrong word and a wrong escape are named where they begin.
        (b"tru", 0, LITERAL),
        (b"trux", 0, LITERAL),
        (b"nil", 0, LITERAL),
        (b"nulL", 0, LITERAL),
        (b"falsy", 0, LITERAL),
        (b"[fals]", 1, LITERAL),
        (b"\"\\x41\"", 1, UNKNOWN),
        (b"\"ab\\U0041\"", 3, UNKNOWN),
        (b"\"\\'\"", 1, UNKNOWN),
        ("\"\\é\"".as_bytes(), 1, UNKNOWN),
        (b"\"\\u12\"", 5, HEX),
        (b"\"\\u123", 6, HEX),
        (b"\"\\u+041\"", 3, HEX),
        (b"\"\\u/000\"", 3, HEX),
        (b"\"\\u:000\"", 3, HEX),
        (b"\"\\u@000\"", 3, HEX),
        (b"\"\\uG000\"", 3, HEX),
        (b"\"\\u`000\"", 3, HEX),
        (b"\"\\ug000\"", 3, HEX),
        (b"\"\\ud800\\uzz\"", 9, HEX),
        (b"\"abc", 4, IN_STRING),
        (b"\"", 1, IN_STRING),
        (b"\"\\", 2, IN_ESCAPE),
        (b"\"a\nb\"", 2, CONTROL),
        (b"\"\x00\"", 1, CONTROL),
        (b"\"ab\x1f\"", 3, CONTROL),
        // A surrogate out of place is refused at the start of its escape.
        (b"\"\\ud800\"", 1, HIGH),
        (b"\"a\\udbff\"", 2, HIGH),
        (b"\"\\ud800x\"", 1, HIGH),
        (b"\"\\ud800\\n\"", 1, HIGH),
        (b"\"\\ud800\\u0041\"", 1, HIGH),
        (b"\"\\ud800\\udbff\"", 1, HIGH),
        (b"\"\\ud800\\ue000\"", 1, HIGH),
        (b"\"\\udc00\"", 1, LOW),
        (b"\"ab\\udfff\"", 3, LOW),
        (b"\xff", 0, UTF8),
        (b"\"a\xc3\"", 2, UTF8),
        (b"[\"\xed\xa0\x80\"]", 2, UTF8),
        (b"[1 2]", 3, ARRAY),
        (b"[1", 2, ARRAY),
        (b"[1}", 2, ARRAY),
        (b"{'a':1}", 1, KEY),
        (b"{\"a\":1,}", 7, KEY),
        (b"{1:1}", 1, KEY),
        (b"{", 1, KEY),
        (b"{\"a\" 1}", 5, COLON),
        (b"{\"a\"", 4, COLON),
        (b"{\"a\":1 \"b\":2}", 7, OBJECT),
        (b"{\"a\":1]", 6, OBJECT),
        (b"{\"a\":1,\"a\":2}", 7, TWICE),
        (b"{\"a\":1,\"\\u0061\":2}", 7, TWICE),
    ];
    for &(input, offset, what) in table {
        assert_eq!(
            parse(input),
            Err(JsonError {
                offset,
                what: what.to_string()
            }),
            "{:?}",
            String::from_utf8_lossy(input)
        );
    }
    let shown = parse(b"[1 2]").unwrap_err().to_string();
    assert_eq!(shown, format!("{ARRAY} (offset=3)"));
}

#[test]
fn the_edges_of_what_is_taken() {
    for input in [
        &b" \t\n\r1 \t\n\r"[..],
        b"[ \t\n\r]",
        b"{ \t\n\r}",
        b"{ \"a\" \t: \n1 \r}",
        b"-0",
        b"0.0e0",
        b"1E+1",
        b"10",
        b"\"\x20\x7f\"",
        b"{\"a\":{\"a\":1},\"b\":{\"a\":2}}",
    ] {
        assert!(parse(input).is_ok(), "{:?}", String::from_utf8_lossy(input));
    }
}

#[test]
fn depth_is_limited_for_arrays_and_objects() {
    assert_eq!(MAX_DEPTH, 64);
    for (open, inner, close) in [("[", "", "]"), ("{\"a\":", "0", "}")] {
        let at = |depth: usize, inner: &str| {
            format!("{}{inner}{}", open.repeat(depth), close.repeat(depth))
        };
        assert!(parse(at(MAX_DEPTH, inner).as_bytes()).is_ok(), "{open}");
        let deep = at(MAX_DEPTH + 1, inner);
        let error = parse(deep.as_bytes()).unwrap_err();
        assert_eq!(error.offset, open.len() * MAX_DEPTH, "{open}");
        assert_eq!(error.what, "nesting is deeper than the limit");
        // A value that is no container is not a level.
        for leaf in ["1", "\"x\"", "null"] {
            assert!(
                parse(at(MAX_DEPTH, leaf).as_bytes()).is_ok(),
                "{open}{leaf}"
            );
        }
    }
    let mixed = format!("{}[{{}}]{}", "[".repeat(63), "]".repeat(63));
    assert_eq!(parse(mixed.as_bytes()).unwrap_err().offset, 64);
    // Depth is not a count of containers.
    let wide = format!("[{}[]]", "[{}],".repeat(200));
    assert!(parse(wide.as_bytes()).is_ok());
}

#[test]
fn spans_are_exact() {
    let input = br#" {"a": [1, "x", {"b": null}], "c": true} "#;
    let root = parse(input).unwrap();
    assert_eq!((root.start, root.end), (1, input.len() - 1));
    assert_eq!(
        root.bytes(input),
        br#"{"a": [1, "x", {"b": null}], "c": true}"#
    );
    let a = root.get("a").unwrap();
    assert_eq!((a.key.as_str(), a.key_start), ("a", 2));
    assert_eq!(a.value.bytes(input), br#"[1, "x", {"b": null}]"#);
    let items = a.value.as_array().unwrap();
    assert_eq!(items[0].bytes(input), b"1");
    assert_eq!(items[1].bytes(input), br#""x""#);
    assert_eq!(items[2].bytes(input), br#"{"b": null}"#);
    assert_eq!(root.get("c").unwrap().key_start, 30);
    assert_eq!(root.get("c").unwrap().value.bytes(input), b"true");
}

#[test]
fn every_accessor_answers_for_its_kind_only() {
    let input = br#"[null,true,false,7,1.5,"s",[0],{"k":0}]"#;
    let root = parse(input).unwrap();
    let kinds = [
        "null", "boolean", "boolean", "integer", "number", "string", "array", "object",
    ];
    for (i, node) in root.as_array().unwrap().iter().enumerate() {
        assert_eq!(node.kind(), kinds[i]);
        assert_eq!(
            node.as_bool(),
            [None, Some(true), Some(false)].get(i).copied().flatten()
        );
        assert_eq!(node.as_i64(), (i == 3).then_some(7));
        assert_eq!(node.as_str(), (i == 5).then_some("s"));
        assert_eq!(node.as_array().map(<[_]>::len), (i == 6).then_some(1));
        assert_eq!(node.as_object().map(<[_]>::len), (i == 7).then_some(1));
        assert_eq!(node.is_object(), i == 7);
        assert_eq!(
            node.get("k").map(|m| m.key_start),
            (i == 7).then_some(input.len() - 7)
        );
        assert!(node.get("x").is_none());
    }
    assert_eq!(root.as_array().unwrap()[0].value, Value::Null);
}

#[test]
fn integers_are_those_written_whole_that_fit() {
    let int = |text: &str| parse(text.as_bytes()).unwrap().as_i64();
    assert_eq!(int("0"), Some(0));
    assert_eq!(int("-0"), Some(0));
    assert_eq!(int("-7"), Some(-7));
    assert_eq!(int("1234567890"), Some(1_234_567_890));
    assert_eq!(int("9223372036854775807"), Some(i64::MAX));
    assert_eq!(int("9223372036854775808"), None);
    assert_eq!(int("-9223372036854775808"), Some(i64::MIN));
    assert_eq!(int("-9223372036854775809"), None);
    for other in ["1.0", "1e3", "1E3", "1.5e-3"] {
        assert_eq!(int(other), None, "{other}");
        assert_eq!(parse(other.as_bytes()).unwrap().kind(), "number");
    }
}

#[test]
fn strings_unescape_and_surrogate_pairs_join() {
    for (input, text) in [
        (
            r#""a\"\\\/\b\f\n\r\t\u0041\ud83d\ude00z""#,
            "a\"\\/\u{8}\u{c}\n\r\tA\u{1f600}z",
        ),
        (r#""""#, ""),
        (r#""\n""#, "\n"),
        (r#""é\né😀\téz""#, "é\né😀\téz"),
        (r#""\u0000\u001F\u00e9\u00E9""#, "\0\u{1f}éé"),
        (r#""\ud7ff\ue000\uffff""#, "\u{d7ff}\u{e000}\u{ffff}"),
        (r#""\ud800\udc00\uDBFF\uDFFF""#, "\u{10000}\u{10ffff}"),
        (r#""\uabcd\uABCD\uef09""#, "\u{abcd}\u{abcd}\u{ef09}"),
    ] {
        assert_eq!(
            parse(input.as_bytes()).unwrap().as_str(),
            Some(text),
            "{input}"
        );
    }
}

/// A name that comes twice is refused at its second place in an object of
/// any length, and the time does not grow with the square of the length.
/// (32 is the length from which the names are kept in a set.)
#[test]
fn a_long_object_is_read_in_time_and_a_name_twice_is_found() {
    let members = |n: usize| (0..n).map(|i| format!("\"{i}\":0")).collect::<Vec<_>>();
    for n in [1, 31, 32, 33, 34, 200] {
        let all = members(n).join(",");
        assert!(parse(format!("{{{all}}}").as_bytes()).is_ok(), "{n}");
        for again in [0, n / 2, n - 1] {
            let e = parse(format!("{{{all},\"{again}\":0}}").as_bytes()).unwrap_err();
            assert_eq!(
                (e.offset, e.what.as_str()),
                (all.len() + 2, "a member name appears twice"),
                "{n} {again}"
            );
        }
    }
    let long = format!("{{{}}}", members(200_000).join(","));
    let started = std::time::Instant::now();
    assert_eq!(
        parse(long.as_bytes()).unwrap().as_object().unwrap().len(),
        200_000
    );
    let took = started.elapsed();
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
}

/// A returned list keeps no room it does not use: what a text can make a
/// caller hold is bounded by its values, not by how the lists grew.
#[test]
fn a_returned_list_holds_no_spare_room() {
    for n in [1, 2, 3, 5, 9, 33] {
        let items = vec!["0"; n].join(",");
        let members: Vec<String> = (0..n).map(|i| format!("\"{i}\":0")).collect();
        match parse(format!("[{items}]").as_bytes()).unwrap().value {
            Value::Array(items) => assert_eq!((items.len(), items.capacity()), (n, n)),
            other => panic!("{other:?}"),
        }
        match parse(format!("{{{}}}", members.join(",")).as_bytes())
            .unwrap()
            .value
        {
            Value::Object(members) => assert_eq!((members.len(), members.capacity()), (n, n)),
            other => panic!("{other:?}"),
        }
    }
}
