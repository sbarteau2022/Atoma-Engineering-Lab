//! The engine makes its GPU streams at one place (finding F1 of
//! `evidence/review/om-dag-2b-R15.txt`; fix and evidence in
//! `evidence/m1/stream-race/`).
//!
//! MLX keeps the encoders of every stream any thread may use in one unlocked
//! map, so a stream made while another engine steps can end that engine's
//! reply early. `rt_mlx_model_executor.cpp` makes all of its streams in one
//! pool before the first engine has one. This test reads the engine sources
//! and refuses any other place that makes a stream. It needs no weights and
//! no MLX, so it runs everywhere, CI included; the run on real weights is
//! `tests/engines.rs` (`mlx` feature).
//!
//! Comments and string literals are dropped and whitespace is ignored, so a
//! call split over lines is still found.
//!
//! Provenance: written in this repository (2026-12-17), moved out of
//! `tests/engines.rs` by the certifier so that CI runs it.

use std::path::Path;

const CALLS: [&str; 2] = ["new_stream(", "new_thread_unsafe_stream("];

/// The places in `src` that make a stream, with comments dropped and
/// whitespace removed.
fn streams_made(src: &str) -> Vec<String> {
    // One pass over the source: drop line comments, block comments,
    // string and character literals, keep the rest.
    let mut code = String::new();
    let mut chars = src.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('/', Some('/')) => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        code.push('\n');
                        break;
                    }
                }
            }
            ('/', Some('*')) => {
                chars.next();
                let mut last = ' ';
                for c in chars.by_ref() {
                    if last == '*' && c == '/' {
                        break;
                    }
                    last = c;
                }
                code.push(' ');
            }
            (q @ ('"' | '\''), _) => {
                let mut escaped = false;
                for c in chars.by_ref() {
                    if !escaped && c == q {
                        break;
                    }
                    escaped = !escaped && c == '\\';
                }
                code.push(q);
                code.push(q);
            }
            _ => code.push(c),
        }
    }
    let flat: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    let mut made = Vec::new();
    for call in CALLS {
        let mut from = 0;
        while let Some(at) = flat[from..].find(call) {
            let start = from + at;
            // The statement around the call, for the message.
            let a = flat[..start].rfind([';', '{', '}']).map_or(0, |i| i + 1);
            let b = flat[start..]
                .find(';')
                .map_or(flat.len(), |i| start + i + 1);
            made.push(flat[a..b].to_owned());
            from = start + call.len();
        }
    }
    made
}

#[test]
fn the_engine_makes_its_streams_at_one_place() {
    let rt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    let mut made = Vec::new();
    let mut files = 0;
    for entry in std::fs::read_dir(&rt).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        if ![".cpp", ".h", ".mm"].iter().any(|e| name.ends_with(e)) {
            continue;
        }
        files += 1;
        for m in streams_made(&std::fs::read_to_string(&path).unwrap()) {
            made.push(format!("{name}: {m}"));
        }
    }
    assert!(files > 20, "{files} files read in {}", rt.display());
    assert!(
        made.len() == 1
            && made[0].starts_with("rt_mlx_model_executor.cpp: ")
            && made[0].ends_with(
                "free.push_back(mx::new_thread_unsafe_stream(mx::Device(mx::Device::gpu)));"
            ),
        "streams are made only in the pool of rt_mlx_model_executor.cpp: {made:#?}"
    );
}

#[test]
fn a_stream_made_anywhere_else_is_found() {
    let pool = "free.push_back(mx::new_thread_unsafe_stream(mx::Device(mx::Device::gpu)));\n";
    assert_eq!(streams_made(pool).len(), 1);
    for (case, src) in [
        ("plain", "auto s = mx::new_stream(mx::Device::gpu);"),
        (
            "split over lines",
            "auto s = mx::new_stream\n    (mx::Device::gpu);",
        ),
        (
            "thread-unsafe",
            "s_.emplace(mx::new_thread_unsafe_stream(d));",
        ),
        ("after a comment", "/* note */ auto s = mx::new_stream(d);"),
    ] {
        assert_eq!(streams_made(src).len(), 1, "{case}");
    }
    for (case, src) in [
        ("line comment", "// mx::new_stream(d) is not made here"),
        (
            "block comment",
            "/* mx::new_stream(d);\n mx::new_stream(e); */",
        ),
        ("string", "log(\"no mx::new_stream(d) here\");"),
    ] {
        assert!(streams_made(src).is_empty(), "{case}");
    }
    // A comment that holds the other comment's mark hides nothing after it.
    for (case, src) in [
        (
            "// inside /* */",
            "/* see http://x */ auto s = mx::new_stream(d);",
        ),
        ("/* inside //", "// glob /*.h\nauto s = mx::new_stream(d);"),
        (
            "quote inside string",
            "log(\"a \\\" b\"); auto s = mx::new_stream(d);",
        ),
        (
            "quote as a char",
            "if (c == '\"') n++; auto s = mx::new_stream(d);",
        ),
    ] {
        assert_eq!(streams_made(src).len(), 1, "{case}");
    }
}
