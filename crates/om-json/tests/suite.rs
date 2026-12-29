//! The rules of JSONTestSuite by kind, on cases written here: `y_` must be
//! taken, `n_` must be refused, and for `i_`, which RFC 8259 leaves to the
//! reader, what this reader does.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND.md
//! §3.3.2); the kinds are those of nst/JSONTestSuite, none of its files.

use om_json::parse;

fn taken(input: &[u8]) -> bool {
    parse(input).is_ok()
}

#[test]
fn y_must_be_taken() {
    let cases: &[&str] = &[
        // array
        "[]",
        "[[]   ]",
        "[\"\"]",
        "[null, 1, \"1\", {}]",
        "[false]",
        " [1]",
        "[2] ",
        "[1\n]",
        // number
        "[0e+1]",
        "[0e1]",
        "[ 4]",
        "[-0.000000000000000000000000000000000000000001]",
        "[20e1]",
        "[-0]",
        "[1E22]",
        "[1E-2]",
        "[123e45]",
        "[-123]",
        "[123.456e78]",
        // object
        "{}",
        "{\"\":0}",
        "{\"foo\\u0000bar\": 42}",
        "{\"a\":[]}",
        "{\n\"a\": \"b\"\n}",
        "{ \"min\": -1.0e+28, \"max\": 1.0e+28 }",
        "{\"x\":[{\"id\": \"x\"}], \"id\": \"x\"}",
        // string
        "[\"\\uD801\\udc37\"]",
        "[\"\\\"\\\\\\/\\b\\f\\n\\r\\t\"]",
        "[\"\\\\u0000\"]",
        "[\"\\u0000\"]",
        "[\"a/*b*/c/*d//e\"]",
        "[\"\\u0022\"]",
        "[\"\\uDBFF\\uDFFF\"]",
        "[\"\u{10ffff}\"]",
        "[\"\u{ffff}\"]",
        "[\"\u{2028}\u{2029}\"]",
        "[\"\u{7f}\"]",
        "[\"\\uA66D\"]",
        "[\"\\uFDD0\"]",
        // a lone value and the space around one
        "false",
        "42",
        "null",
        "true",
        "\"asd\"",
        "-0.1",
        "\"\"",
        " [] ",
    ];
    for case in cases {
        assert!(taken(case.as_bytes()), "{case:?}");
    }
}

#[test]
fn n_must_be_refused() {
    let cases: &[&[u8]] = &[
        // array
        b"[1 true]",
        b"[\"\": 1]",
        b"[\"\"],",
        b"[,1]",
        b"[1,,2]",
        b"[\"x\"]]",
        b"[\"\",]",
        b"[1",
        b"[1,",
        b"[",
        b"]",
        b"[*]",
        b"[,]",
        b"[-]",
        b"[1:2]",
        b"[3[4]]",
        b"[\"a\",\n4\n,1,",
        // number
        b"[++1234]",
        b"[+1]",
        b"[+Inf]",
        b"[-01]",
        b"[-1.0.]",
        b"[-2.]",
        b"[.-1]",
        b"[.2e-3]",
        b"[0.1.2]",
        b"[0.3e+]",
        b"[0.e1]",
        b"[0e+]",
        b"[1 000.0]",
        b"[1.0e-]",
        b"[2.e3]",
        b"[9.e+]",
        b"[1eE2]",
        b"[Inf]",
        b"[NaN]",
        b"[- 1]",
        b"[-012]",
        b"[0x1]",
        b"[012]",
        b"[1.]",
        b"[.123]",
        b"[\xef\xbc\x91]",
        // object
        b"{\"x\", null}",
        b"{\"x\"::\"b\"}",
        b"{null:null,null:null}",
        b"{1:1}",
        b"{a: \"b\"}",
        b"{'a':0}",
        b"{\"id\":0,}",
        b"{\"a\":\"b\"}/**/",
        b"{\"a\":\"b\"}#",
        b"{\"a\":",
        b"{\"a\"",
        b"{\"a\":\"a\" 123}",
        b"{key: 'value'}",
        b"{,}",
        // string
        b"[\"\\uD800\\\"]",
        b"[\"\\x00\"]",
        b"[\"\\\\\\\"]",
        b"[\"\\\t\"]",
        b"[\"\\a\"]",
        b"[\"\\u00A\"]",
        b"[\"\\uDd\"]",
        b"[\"\\uqqqq\"]",
        b"[\\u0020\"asd\"]",
        b"[\\n]",
        b"\"",
        b"['single quote']",
        b"\"new\nline\"",
        b"\"tab\tin\"",
        b"\"\x00\"",
        b"abc",
        // structure
        b"",
        b" ",
        b"<.>",
        b"[1]x",
        b"{}}",
        b"\"a\"x",
        b"tru",
        b"nulll",
        b"2@",
        b"\xef\xbb\xbf{}",
        b"\x0c[]",
        b"[\x00]",
        b"[] []",
        b"{\"a\": true} \"x\"",
        b"/**/[]",
        b"[True]",
    ];
    for case in cases {
        assert!(!taken(case), "{:?}", String::from_utf8_lossy(case));
    }
    assert!(!taken(&b"[".repeat(100_000)));
    assert!(!taken(&b"[{\"\":".repeat(50_000)));
}

/// Left open by RFC 8259. A number of any size is kept as it is written; a
/// half of a surrogate pair, bytes that are not UTF-8, a byte order mark,
/// depth past 64 and a name twice are refused.
#[test]
fn i_is_decided() {
    let kept: &[&str] = &[
        "[123.456e-789]",
        "[0.4e00669999999999999999999999999999999999999999999999999999999999999999969999999006]",
        "[-1e+9999]",
        "[1.5e+9999]",
        "[123123e100000]",
        "[-123123123123123123123123123123]",
        "[100000000000000000000]",
    ];
    for case in kept {
        assert!(taken(case.as_bytes()), "{case}");
    }
    let refused: &[&[u8]] = &[
        b"{\"\\uDFAA\":0}",
        b"[\"\\uDADA\"]",
        b"[\"\\ud800abc\"]",
        b"[\"\\uDd1e\\uD834\"]",
        b"[\"\xc0\xaf\"]",
        b"[\"\xf4\x90\x80\x80\"]",
        b"[\"\xed\xa0\x80\"]",
        b"[\"\xff\"]",
        b"\xff\xfe[\x00\"\x00]\x00",
        b"\xef\xbb\xbf[]",
        b"{\"a\":1,\"a\":1}",
    ];
    for case in refused {
        assert!(!taken(case), "{:?}", String::from_utf8_lossy(case));
    }
    let nested = |n: usize| [b"[".repeat(n), b"]".repeat(n)].concat();
    assert!(taken(&nested(64)));
    assert!(!taken(&nested(500)));
}
