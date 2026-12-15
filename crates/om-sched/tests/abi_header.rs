//! Layout-independent equivalence of this crate's step plan and step result
//! with ABI v3, proved against the header text.
//!
//! The test reads `native/rt/rt_abi.h` and `native/rt/rt_internal.h` as text
//! at test time and compares, struct by struct: the C struct's name, its field
//! names, and their C types, in order; the `/* N bytes */` size the header
//! states against the size the C layout rules give the parsed fields (and
//! that no padding is hidden); the `#define` constants against this crate's;
//! the plan limits of `rt_internal.h` against this crate's. If a header is
//! absent the test fails with its path; it never skips. The comparison is
//! itself tested on altered copies of the header, so a test that cannot fail
//! cannot pass for it.
//!
//! "Layout-independent" means the Rust types are ordinary Rust structs and
//! vectors, not `repr(C)` mirrors: what is proved is that each C field has a
//! counterpart of the same name and meaning, in the same order, and that the
//! header's constants are this crate's constants. It is not a proof about
//! memory layout, and nothing here calls the C engine.
//!
//! Provenance: written in this repository (first added in commit 659a259,
//! 2026-12-13, "om-sched: the request scheduler's planning core as a typed,
//! replayable state machine").

use om_sched::abi::{self, CField};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn native_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt")
}

fn read(path: &Path) -> String {
    match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => panic!(
            "cannot read {}: {e}; the ABI equivalence test needs the C header and does not skip",
            path.display()
        ),
    }
}

#[derive(Debug, Clone, PartialEq)]
struct CStruct {
    name: String,
    fields: Vec<(String, String)>,
    stated_size: usize,
}

/// Removes `/* ... */` comments (they may span lines) and `// ...` comments.
fn strip_comments(text: &str) -> String {
    let mut out = String::new();
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"/*") {
            match text[i + 2..].find("*/") {
                Some(j) => i += 2 + j + 2,
                None => panic!("unterminated comment in the header"),
            }
        } else if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

/// Every `typedef struct NAME { ... } NAME; /* N bytes */` of the header.
fn parse_structs(text: &str) -> Vec<CStruct> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("typedef struct ") {
        let after = &rest[at..];
        let Some(open) = after.find('{') else { break };
        let head = &after["typedef struct ".len()..open];
        // `typedef struct rt_engine rt_engine;` has no body: skip it.
        if after[..open].contains(';') {
            rest = &after["typedef struct ".len()..];
            continue;
        }
        let name = head.trim().to_string();
        let Some(close) = after.find("} ") else { break };
        let body_raw = &after[open + 1..close];
        let tail = &after[close..];
        let end = tail.find(';').expect("a struct without its closing ';'");
        let closing = tail[2..end].trim();
        assert_eq!(closing, name, "typedef name differs from the struct tag");
        let after_semi = &tail[end + 1..];
        let line_end = after_semi.find('\n').unwrap_or(after_semi.len());
        let stated_size = after_semi[..line_end]
            .split("/*")
            .nth(1)
            .and_then(|c| c.trim().strip_suffix("*/"))
            .and_then(|c| c.trim().strip_suffix("bytes"))
            .and_then(|n| n.trim().parse::<usize>().ok())
            .unwrap_or_else(|| panic!("struct {name} has no `/* N bytes */` comment"));
        let body = strip_comments(body_raw);
        let mut fields = Vec::new();
        for decl in body.split(';') {
            let decl = decl.trim();
            if decl.is_empty() {
                continue;
            }
            fields.push(parse_field(decl));
        }
        out.push(CStruct {
            name,
            fields,
            stated_size,
        });
        rest = &after[close + 1..];
    }
    out
}

/// `const rt_seq_plan* seqs` -> (`seqs`, `const rt_seq_plan*`);
/// `uint8_t receipt_sha256[32]` -> (`receipt_sha256`, `uint8_t[32]`).
fn parse_field(decl: &str) -> (String, String) {
    let decl = decl.split_whitespace().collect::<Vec<_>>().join(" ");
    let (head, array) = match decl.find('[') {
        Some(i) => (decl[..i].trim().to_string(), Some(decl[i..].to_string())),
        None => (decl.clone(), None),
    };
    let split = head
        .rfind([' ', '*'])
        .unwrap_or_else(|| panic!("cannot read the field `{decl}`"));
    let (ty, name) = head.split_at(split + 1);
    let mut ty = ty.trim().to_string();
    if let Some(a) = array {
        ty.push_str(&a);
    }
    // `rt_seq_result * seqs` is written `rt_seq_result* seqs` in the header.
    (name.trim().to_string(), ty.replace(" *", "*"))
}

/// (size, alignment) of a C type under the usual rules for the LP64 targets
/// of this repository.
fn size_align(ty: &str, structs: &BTreeMap<String, (usize, usize)>) -> (usize, usize) {
    if ty.ends_with('*') {
        return (8, 8);
    }
    if let Some(i) = ty.find('[') {
        let n: usize = ty[i + 1..ty.len() - 1].parse().expect("array length");
        let (s, a) = size_align(&ty[..i], structs);
        return (s * n, a);
    }
    match ty {
        "uint8_t" | "int8_t" | "char" => (1, 1),
        "uint16_t" | "int16_t" => (2, 2),
        "uint32_t" | "int32_t" | "float" => (4, 4),
        "uint64_t" | "int64_t" | "double" => (8, 8),
        other => *structs
            .get(other)
            .unwrap_or_else(|| panic!("unknown C type `{other}`")),
    }
}

/// Lays a struct out; returns (size, alignment, bytes of padding).
fn layout(s: &CStruct, structs: &BTreeMap<String, (usize, usize)>) -> (usize, usize, usize) {
    let (mut off, mut align, mut pad) = (0usize, 1usize, 0usize);
    for (_, ty) in &s.fields {
        let (sz, al) = size_align(ty, structs);
        let aligned = off.div_ceil(al) * al;
        pad += aligned - off;
        off = aligned + sz;
        align = align.max(al);
    }
    let size = off.div_ceil(align) * align;
    pad += size - off;
    (size, align, pad)
}

fn defines(text: &str) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for line in strip_comments(text).lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some("#define") {
            if let (Some(name), Some(val)) = (it.next(), it.next()) {
                let v = val.trim_end_matches(['u', 'U']);
                if let Ok(n) = v.parse::<u64>() {
                    m.insert(name.to_string(), n);
                }
            }
        }
    }
    m
}

/// `inline constexpr uint32_t kMaxX = 256;` or `= 1u << 20;`.
fn limits(text: &str) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    for line in strip_comments(text).lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("inline constexpr uint32_t ") {
            if let Some((name, expr)) = rest.split_once('=') {
                let expr = expr.trim().trim_end_matches(';').trim();
                let v = match expr.split_once("<<") {
                    Some((a, b)) => {
                        let a: u64 = a.trim().trim_end_matches('u').parse().unwrap();
                        let b: u32 = b.trim().parse().unwrap();
                        a << b
                    }
                    None => match expr.trim_end_matches('u').parse::<u64>() {
                        Ok(v) => v,
                        Err(_) => continue,
                    },
                };
                m.insert(name.trim().to_string(), v);
            }
        }
    }
    m
}

fn fields_of(fs: &[CField]) -> Vec<(String, String)> {
    fs.iter()
        .map(|(n, t)| (n.to_string(), t.to_string()))
        .collect()
}

/// Compares this crate with the two header texts. `Err` names the first
/// difference.
fn compare(abi_h: &str, internal_h: &str) -> Result<(), String> {
    let parsed = parse_structs(abi_h);
    let by_name: BTreeMap<String, CStruct> =
        parsed.iter().map(|s| (s.name.clone(), s.clone())).collect();
    let get = |n: &str| {
        by_name
            .get(n)
            .ok_or_else(|| format!("the header has no struct {n}"))
    };

    // Sizes: the commented size is the C layout's, and no padding is hidden.
    let mut sizes: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for s in &parsed {
        let (size, align, pad) = layout(s, &sizes);
        if size != s.stated_size {
            return Err(format!(
                "{}: the header says {} bytes, the C layout of its fields is {size}",
                s.name, s.stated_size
            ));
        }
        if pad != 0 {
            return Err(format!("{}: {pad} bytes of implicit padding", s.name));
        }
        sizes.insert(s.name.clone(), (size, align));
    }

    // The structs this crate carries field for field.
    let carried: [(&str, &str, &[CField]); 7] = [
        (abi::PageRef::C_TYPE, "PageRef", abi::PageRef::FIELDS),
        (abi::SnapRef::C_TYPE, "SnapRef", abi::SnapRef::FIELDS),
        (abi::EmbedRef::C_TYPE, "EmbedRef", abi::EmbedRef::FIELDS),
        (abi::Sample::C_TYPE, "Sample", abi::Sample::FIELDS),
        (abi::EmbedSpan::C_TYPE, "EmbedSpan", abi::EmbedSpan::FIELDS),
        (abi::SeqPlan::C_TYPE, "SeqPlan", abi::SeqPlan::FIELDS),
        (abi::SeqResult::C_TYPE, "SeqResult", abi::SeqResult::FIELDS),
    ];
    for (c_name, rust, fields) in carried {
        let c = get(c_name)?;
        if fields_of(fields) != c.fields {
            return Err(format!(
                "{rust} differs from {c_name}:\n  rust {:?}\n  c    {:?}",
                fields_of(fields),
                c.fields
            ));
        }
    }
    let plan = get("rt_step_plan")?;
    if fields_of(abi::STEP_PLAN_FIELDS) != plan.fields {
        return Err(format!(
            "STEP_PLAN_FIELDS differs from rt_step_plan:\n  rust {:?}\n  c    {:?}",
            fields_of(abi::STEP_PLAN_FIELDS),
            plan.fields
        ));
    }
    let result = get("rt_step_result")?;
    let table: Vec<(String, String)> = abi::STEP_RESULT_FIELDS
        .iter()
        .map(|(n, t, _)| (n.to_string(), t.to_string()))
        .collect();
    if table != result.fields {
        return Err(format!(
            "STEP_RESULT_FIELDS differs from rt_step_result:\n  rust {table:?}\n  c    {:?}",
            result.fields
        ));
    }
    for (name, _, why) in abi::STEP_RESULT_FIELDS {
        if let Some(why) = why {
            if why.trim().is_empty() {
                return Err(format!("rt_step_result.{name} is omitted with no reason"));
            }
        }
    }

    // Constants.
    let d = defines(abi_h);
    let expect: [(&str, u64); 15] = [
        ("RT_ABI_VERSION", u64::from(abi::RT_ABI_VERSION)),
        ("RT_OK", abi::RT_OK as u64),
        ("RT_INVALID_ARGUMENT", abi::RT_INVALID_ARGUMENT as u64),
        ("RT_STALE_REF", abi::RT_STALE_REF as u64),
        ("RT_OUT_OF_PAGES", abi::RT_OUT_OF_PAGES as u64),
        ("RT_BUSY", abi::RT_BUSY as u64),
        ("RT_NOT_READY", abi::RT_NOT_READY as u64),
        ("RT_UNSUPPORTED", abi::RT_UNSUPPORTED as u64),
        ("RT_INTERNAL", abi::RT_INTERNAL as u64),
        ("RT_SHUTDOWN", abi::RT_SHUTDOWN as u64),
        ("RT_UNKNOWN_TICKET", abi::RT_UNKNOWN_TICKET as u64),
        (
            "RT_MODE_DETERMINISTIC",
            u64::from(abi::RT_MODE_DETERMINISTIC),
        ),
        ("RT_MODE_FAST", u64::from(abi::RT_MODE_FAST)),
        ("RT_SAMPLE_GREEDY", u64::from(abi::RT_SAMPLE_GREEDY)),
        ("RT_SAMPLE_SEEDED", u64::from(abi::RT_SAMPLE_SEEDED)),
    ];
    for (name, want) in expect {
        match d.get(name) {
            Some(&v) if v == want => {}
            Some(&v) => return Err(format!("{name}: the header says {v}, this crate {want}")),
            None => return Err(format!("{name} is not defined in the header")),
        }
    }
    // Every status code of the header is one this crate names: the header's
    // `RT_OK`..`RT_UNKNOWN_TICKET` run is exactly the ten above.
    let status_run: Vec<&str> = abi_h
        .lines()
        .skip_while(|l| !l.starts_with("#define RT_OK "))
        .take_while(|l| l.starts_with("#define RT_"))
        .filter_map(|l| l.split_whitespace().nth(1))
        .collect();
    if status_run.len() != 10 || status_run.last() != Some(&"RT_UNKNOWN_TICKET") {
        return Err(format!(
            "the header's status codes are not the ten this crate has: {status_run:?}"
        ));
    }

    // Limits of rt_internal.h.
    let l = limits(internal_h);
    let lim: [(&str, u64); 4] = [
        ("kMaxSeqsPerPlan", abi::MAX_SEQS_PER_PLAN as u64),
        ("kMaxTokensPerPlan", abi::MAX_TOKENS_PER_PLAN),
        ("kMaxBlockTableLen", abi::MAX_BLOCK_TABLE_LEN),
        ("kMaxDrafts", abi::MAX_DRAFTS as u64),
    ];
    for (name, want) in lim {
        match l.get(name) {
            Some(&v) if v == want => {}
            Some(&v) => return Err(format!("{name}: rt_internal.h says {v}, this crate {want}")),
            None => return Err(format!("{name} is not in rt_internal.h")),
        }
    }
    Ok(())
}

fn headers() -> (String, String) {
    (
        read(&native_dir().join("rt_abi.h")),
        read(&native_dir().join("rt_internal.h")),
    )
}

#[test]
fn the_step_plan_and_result_are_abi_v3_field_for_field() {
    let (abi_h, internal_h) = headers();
    if let Err(e) = compare(&abi_h, &internal_h) {
        panic!("this crate and native/rt/rt_abi.h differ: {e}");
    }
}

#[test]
fn the_parser_sees_the_structs_it_is_meant_to() {
    let (abi_h, _) = headers();
    let s = parse_structs(&abi_h);
    let names: Vec<&str> = s.iter().map(|s| s.name.as_str()).collect();
    for want in [
        "rt_page_ref",
        "rt_snapshot_ref",
        "rt_embed_ref",
        "rt_embed_span",
        "rt_sample_spec",
        "rt_seq_plan",
        "rt_step_plan",
        "rt_seq_result",
        "rt_step_result",
    ] {
        assert!(names.contains(&want), "{want} not parsed from {names:?}");
    }
    let plan = s.iter().find(|s| s.name == "rt_step_plan").unwrap();
    assert_eq!(plan.stated_size, 88);
    assert_eq!(plan.fields.len(), 15);
    assert_eq!(
        plan.fields[3],
        ("seqs".to_string(), "const rt_seq_plan*".to_string())
    );
    let r = s.iter().find(|s| s.name == "rt_step_result").unwrap();
    assert!(r
        .fields
        .contains(&("receipt_sha256".to_string(), "uint8_t[32]".to_string())));
}

#[test]
#[should_panic(expected = "rt_abi.h")]
fn an_absent_header_fails_loudly() {
    let _ = read(&native_dir().join("no-such-dir").join("rt_abi.h"));
}

// The comparison can fail: each alteration of the header text below is a
// difference it must name.
#[test]
fn the_comparison_catches_each_kind_of_difference() {
    let (abi_h, internal_h) = headers();
    let alter = |from: &str, to: &str, text: &str| {
        assert!(
            text.contains(from),
            "the header no longer contains `{from}`"
        );
        text.replacen(from, to, 1)
    };
    // A field renamed.
    let e = compare(
        &alter("uint32_t query_len;", "uint32_t query_length;", &abi_h),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("SeqPlan"), "{e}");
    // A field's type changed (its size comment then disagrees too).
    let e = compare(
        &alter("uint32_t block_offset; ", "uint64_t block_offset; ", &abi_h),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("rt_seq_plan"), "{e}");
    // Fields swapped.
    let swapped = alter(
        "    uint32_t query_len;\n    uint32_t context_len;\n",
        "    uint32_t context_len;\n    uint32_t query_len;\n",
        &abi_h,
    );
    assert!(compare(&swapped, &internal_h)
        .unwrap_err()
        .contains("SeqPlan"));
    // A field added to the plan, with the size comment kept in step.
    let added = alter(
        "    uint32_t reserved_v3;             /* must be 0 */\n} rt_step_plan; /* 88 bytes */",
        "    uint32_t reserved_v3;             /* must be 0 */\n    uint32_t extra;\n    uint32_t extra2;\n} rt_step_plan; /* 96 bytes */",
        &abi_h,
    );
    assert!(compare(&added, &internal_h)
        .unwrap_err()
        .contains("STEP_PLAN_FIELDS"));
    // A size comment that is wrong.
    let e = compare(
        &alter(
            "} rt_seq_result; /* 32 bytes */",
            "} rt_seq_result; /* 36 bytes */",
            &abi_h,
        ),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("rt_seq_result") && e.contains("36"), "{e}");
    // A result field renamed.
    let e = compare(
        &alter("uint64_t encode_ns;", "uint64_t encode_time;", &abi_h),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("STEP_RESULT_FIELDS"), "{e}");
    // A constant changed.
    let e = compare(
        &alter(
            "#define RT_OUT_OF_PAGES 3",
            "#define RT_OUT_OF_PAGES 33",
            &abi_h,
        ),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("RT_OUT_OF_PAGES"), "{e}");
    let e = compare(
        &alter(
            "#define RT_ABI_VERSION 3u",
            "#define RT_ABI_VERSION 4u",
            &abi_h,
        ),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("RT_ABI_VERSION"), "{e}");
    // A new status code.
    let e = compare(
        &alter(
            "#define RT_UNKNOWN_TICKET 9",
            "#define RT_UNKNOWN_TICKET 9\n#define RT_EXTRA 10",
            &abi_h,
        ),
        &internal_h,
    )
    .unwrap_err();
    assert!(e.contains("status codes"), "{e}");
    // A limit changed.
    let e = compare(
        &abi_h,
        &alter("kMaxDrafts = 16", "kMaxDrafts = 32", &internal_h),
    )
    .unwrap_err();
    assert!(e.contains("kMaxDrafts"), "{e}");
    let e = compare(
        &abi_h,
        &alter(
            "kMaxTokensPerPlan = 1u << 20",
            "kMaxTokensPerPlan = 1u << 21",
            &internal_h,
        ),
    )
    .unwrap_err();
    assert!(e.contains("kMaxTokensPerPlan"), "{e}");
}

// A StepResult has a counterpart for every header field the table says it
// carries, and the destructuring below stops compiling if a field is added or
// removed on the Rust side without this test being read.
#[test]
fn step_result_carries_exactly_the_fields_the_table_says() {
    let r = abi::StepResult::from_answers(1, &[]);
    let abi::StepResult {
        plan_id: _,
        status: _,
        seqs: _,
        tokens: _,
        encode_ns: _,
        gpu_ns: _,
        receipt_sha256: _,
    } = r;
    let carried: Vec<&str> = abi::STEP_RESULT_FIELDS
        .iter()
        .filter(|(_, _, why)| why.is_none())
        .map(|(n, _, _)| *n)
        .collect();
    assert_eq!(
        carried,
        vec![
            "plan_id",
            "status",
            "seq_count",
            "seqs",
            "tokens",
            "token_count",
            "encode_ns",
            "gpu_ns",
            "receipt_sha256"
        ],
        "seq_count and token_count are the lengths of `seqs` and `tokens`"
    );
}
