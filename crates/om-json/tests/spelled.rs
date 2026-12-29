//! A secret is found however it is written: as it is, in any escape JSON
//! has, or as Rust's `{:?}` writes it.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND.md
//! §3.3.2); the test of the source file, moved here, and the ones it lacked.

use om_json::{spelled, withhold, write_string};

/// `one` spells `text`, all of it, and nothing shorter or changed does.
fn found(one: &[u8], text: &str) {
    let shown = String::from_utf8_lossy(one).into_owned();
    for len in 0..one.len() {
        assert_eq!(spelled(&one[..len], text), None, "{shown} cut at {len}");
    }
    let mut more = one.to_vec();
    assert_eq!(spelled(&more, text), Some(one.len()), "{shown}");
    more.extend(b"and more");
    assert_eq!(spelled(&more, text), Some(one.len()), "{shown}");
    more[0] ^= 1;
    assert_eq!(spelled(&more, text), None, "{shown}");
}

#[test]
fn a_text_is_found_however_it_is_escaped() {
    let text = "p\u{e4}\"s\\w/\u{1f600}\n";
    let mut json = Vec::new();
    write_string(&mut json, text);
    for one in [
        text.as_bytes().to_vec(),
        json[1..json.len() - 1].to_vec(),
        text.escape_debug().to_string().into_bytes(),
        text.escape_unicode().to_string().into_bytes(),
        br#"\u0070\u00E4\"\u0073\\w\/\ud83d\uDE00\u000a"#.to_vec(),
    ] {
        found(&one, text);
    }
}

/// `\0` is the zero character, as Rust writes it.
#[test]
fn an_escaped_nought_is_the_zero_character() {
    found(b"\\0", "\0");
    assert_eq!(spelled(b"\\0", "0"), None);
    assert_eq!(spelled(b"\\0", "o"), None);
}

/// A server escapes the text, and who quotes its answer escapes that again.
#[test]
fn a_text_escaped_twice_is_found() {
    let text = "a/\u{e9}<b\\\"\u{1f600}\n";
    let mut json = Vec::new();
    write_string(&mut json, text);
    let json = String::from_utf8(json[1..json.len() - 1].to_vec()).unwrap();
    for once in [
        json,
        text.escape_unicode().to_string(),
        r#"a\/\u00e9\u003Cb\\\"\ud83d\ude00\n"#.to_string(),
    ] {
        found(once.as_bytes(), text);
        let twice = format!("{once:?}");
        found(&twice.as_bytes()[1..twice.len() - 1], text);
        let mut twice = Vec::new();
        write_string(&mut twice, &once);
        found(&twice[1..twice.len() - 1], text);
        found(once.escape_unicode().to_string().as_bytes(), text);
    }
}

#[test]
fn every_json_spelling_of_a_character_is_found() {
    let chars = (0..0x80)
        .filter_map(char::from_u32)
        .chain("é\u{80}\u{d7ff}\u{e000}\u{2028}\u{ffff}\u{10000}\u{1f600}\u{10ffff}".chars());
    for c in chars {
        let text = format!("k{c}k");
        let mut units = [0; 2];
        let units = c.encode_utf16(&mut units);
        let lower: String = units.iter().map(|u| format!("\\u{u:04x}")).collect();
        let upper: String = units.iter().map(|u| format!("\\u{u:04X}")).collect();
        let mut forms = vec![lower, upper];
        let short = match c {
            '"' => Some("\\\""),
            '\\' => Some("\\\\"),
            '/' => Some("\\/"),
            '\u{8}' => Some("\\b"),
            '\u{c}' => Some("\\f"),
            '\n' => Some("\\n"),
            '\r' => Some("\\r"),
            '\t' => Some("\\t"),
            _ => None,
        };
        forms.extend(short.map(str::to_string));
        // A backslash and a quote are not written as they are in JSON, but
        // the whole text may be shown with them.
        if c != '\\' {
            forms.push(c.to_string());
        }
        for form in forms {
            found(format!("k{form}k").as_bytes(), &text);
        }
        let debug = format!("{text:?}");
        found(&debug.as_bytes()[1..debug.len() - 1], &text);
    }
}

#[test]
fn what_only_looks_like_an_escape_is_not_taken() {
    for (not, text) in [
        (&br"\u+041"[..], "A"),
        (br"\u{+41}", "A"),
        (br"\u{}", "\0"),
        (br"\u{41", "A"),
        (br"\u{42}", "A"),
        (br"\u0042", "A"),
        (br"\ud83d\u+e00", "\u{1f600}"),
        (br"\ud83dxxde00", "\u{1f600}"),
        (br"\ud83d\ude01", "\u{1f600}"),
        (br"\ud83d\u0041", "\u{1f600}"),
        (br"\ud83d\ue000", "\u{1f600}"),
        (br"\ud83d\ue000", "\u{1f800}"),
        (br"\ude00\ud83d", "\u{1f600}"),
        (br"\u{100000041}", "A"),
        (br"\u{1f601}", "\u{1f600}"),
        (br"\", "\u{1f600}"),
        (br"\n", "r"),
        (br"\q", "\n"),
        (b"ab", "ac"),
    ] {
        assert_eq!(spelled(not, text), None, "{}", String::from_utf8_lossy(not));
    }
}

#[test]
fn an_empty_text_is_spelled_nowhere() {
    assert_eq!(spelled(b"", ""), None);
    assert_eq!(spelled(b"abc", ""), None);
}

/// What it returns is where a caller cuts a `str`: a backslash before a
/// character of more than one byte is not an escape of its first byte.
#[test]
fn a_match_ends_between_characters() {
    assert_eq!(spelled("\\é".as_bytes(), "\u{c3}"), None);
    assert_eq!(spelled("\\é".as_bytes(), "\\é"), Some(3));
    assert_eq!(spelled("\\é".as_bytes(), "é"), Some(3));
}

#[test]
fn every_spelling_of_a_secret_is_withheld() {
    let text = r"é a/b, a\/b; a\\/ba\u002fb é a/";
    assert_eq!(withhold(text, "a/b", "[x]"), "é [x], [x]; [x][x] é a/");
    assert_eq!(withhold(text, "", "[x]"), text);
}
