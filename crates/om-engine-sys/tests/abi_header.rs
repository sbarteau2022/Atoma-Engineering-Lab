//! The hand-written Rust mirror against the text of `native/rt/rt_abi.h`:
//! every constant's value, every mirrored struct's fields in order with their
//! types, and every bound call's name, arguments and answer. Offsets are
//! `om_engine_sys::abi::verify_layout`'s. Both files are read as text because
//! the compilers check neither a constant nor a signature across the two.
//!
//! Provenance: written in this repository (2026-12-24, audit fix ESY-6).

use std::collections::BTreeMap;

const HEADER: &str = include_str!("../../../native/rt/rt_abi.h");
const ABI: &str = include_str!("../src/abi.rs");
const CALLS: [&str; 2] = [
    include_str!("../src/engine.rs"),
    include_str!("../src/lib.rs"),
];

/// Header constants with no Rust name: this crate does not read the first two
/// groups, and `om-engine-ir` checks its own names for the others.
const NOT_HERE: [&str; 5] = [
    "RT_EXT_",
    "RT_COMPLETION_",
    "RT_BACKEND_",
    "RT_GPU_FAMILY_",
    "RT_ACCEL_FEATURE_",
];

/// Header structs no Rust code reads.
const NOT_MIRRORED: [&str; 5] = [
    "rt_completion_stats",
    "rt_engine_stats",
    "rt_engine_timing",
    "rt_host_ref",
    "rt_kv_slot_desc",
];

type Named<T> = BTreeMap<String, T>;

/// The text without its comments.
fn code(text: &str) -> String {
    let mut out = String::new();
    for (i, part) in text.split("/*").enumerate() {
        let part = if i == 0 {
            part
        } else {
            part.split_once("*/").unwrap().1
        };
        out.push_str(part);
    }
    let lines = out.lines().map(|l| l.split("//").next().unwrap());
    lines.collect::<Vec<_>>().join("\n")
}

/// A C declaration `<type> <name>` as its name and the Rust type.
fn c_field(decl: &str) -> (String, String) {
    let decl = decl.trim();
    let at = decl.rfind([' ', '*']).unwrap() + 1;
    let (mut ty, name) = (decl[..at].replace("const ", "const_"), &decl[at..]);
    let mut stars = String::new();
    while let Some((inner, outer)) = ty.trim().rsplit_once('*') {
        // `const T*` points at constant T, `T* const*` at a constant pointer.
        let constant = match inner.contains('*') {
            true => inner.ends_with("const"),
            false => inner.trim_start().starts_with("const_"),
        };
        stars.push_str(if constant { "*const " } else { "*mut " });
        assert!(["", "const", "const_"].contains(&outer.trim()), "{decl}");
        ty = inner.to_string();
    }
    let base = match ty.trim().trim_start_matches("const_") {
        "uint8_t" => "u8",
        "uint32_t" => "u32",
        "int32_t" => "i32",
        "uint64_t" => "u64",
        "float" => "f32",
        "double" => "f64",
        "char" => "c_char",
        "void" => "c_void",
        "rt_complete_fn" => "Option<CompleteFn>",
        "rt_engine" => "RtEngine",
        "rt_state_lease" => "RtStateLease",
        own => own,
    };
    match name.split_once('[') {
        Some((name, n)) => (name.into(), format!("[{base}; {}", n)),
        None => (name.into(), format!("{stars}{base}")),
    }
}

fn rust_field(decl: &str) -> (String, String) {
    let (name, ty) = decl.trim().split_once(':').unwrap();
    let ty = ty
        .trim()
        .replace("abi::", "")
        .replace("RT_NORM_ROLE_COUNT", "6");
    let name = name.trim_start_matches("pub ").trim_start_matches("r#");
    (name.into(), ty)
}

/// The pieces of a comma or semicolon list, the last separator optional.
fn list(text: &str, at: char) -> impl Iterator<Item = &str> {
    text.split(at)
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "void")
}

/// Every struct: `open` is what stands before its name.
fn structs(
    text: &str,
    open: &str,
    at: char,
    field: fn(&str) -> (String, String),
) -> Named<Vec<(String, String)>> {
    let with_body = text.split(open).skip(1).filter_map(|s| {
        let (name, rest) = s.split_once('{')?;
        let body = rest.split_once('}')?.0;
        let one = !name.trim().contains([' ', ';']);
        one.then(|| (name.trim().to_string(), list(body, at).map(field).collect()))
    });
    with_body.collect()
}

#[test]
fn every_constant_has_the_header_s_value() {
    let mut header: Named<(String, bool)> = BTreeMap::new();
    for line in code(HEADER).lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words[..] {
            ["#define", name, value] => {
                let number = value.trim_end_matches('u');
                let unsigned = number != value;
                header.insert(name.into(), (number.into(), unsigned));
            }
            ["#define", "RT_ABI_H"] | ["#define", "RT_STATIC_ASSERT(c,", ..] => {}
            ["#define", ..] => panic!("a constant this test cannot read: {line}"),
            [first, ..] => assert!(
                !first.starts_with('#') || first.starts_with("#i") || first.starts_with("#e"),
                "a directive this test cannot read: {line}"
            ),
            [] => {}
        }
        assert!(!words.contains(&"enum"), "this test cannot read: {line}");
    }
    header.retain(|name, _| !NOT_HERE.iter().any(|p| name.starts_with(p)));
    // The name, the value, and whether the header writes it as an unsigned number.
    let mut rust: Named<(String, bool)> = BTreeMap::new();
    for line in code(ABI).lines() {
        if let Some(rest) = line.strip_prefix("pub const RT_") {
            let (name, value) = rest.split_once(':').unwrap();
            let (ty, value) = value.trim_end_matches(';').split_once("= ").unwrap();
            let unsigned = match ty.trim() {
                "u32" | "usize" => true,
                "i32" => false,
                other => panic!("the header has no constant of type {other}: {line}"),
            };
            rust.insert(format!("RT_{name}"), (value.into(), unsigned));
        }
    }
    assert!(rust.len() > 80, "{}", rust.len());
    assert_eq!(rust, header);
}

#[test]
fn every_mirrored_struct_has_the_header_s_fields_in_order() {
    let header = structs(&code(HEADER), "typedef struct ", ';', c_field);
    let rust = structs(&code(ABI), "pub struct ", ',', rust_field);
    assert_eq!(rust.len(), 26);
    let missing = header.keys().filter(|name| !rust.contains_key(*name));
    assert_eq!(missing.collect::<Vec<_>>(), NOT_MIRRORED);
    for (name, fields) in rust {
        assert_eq!(Some(&fields), header.get(&name), "{name}");
    }
}

#[test]
fn every_bound_call_has_the_header_s_arguments_and_answer() {
    let text: Vec<String> = code(HEADER)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(String::from)
        .collect();
    let mut header = BTreeMap::new();
    for call in text.join(" ").split(';') {
        let Some((head, args)) = call.split_once('(') else {
            continue;
        };
        if head.contains("typedef") || !head.contains(" rt_") && !head.contains("*rt_") {
            continue;
        }
        // The answer is all before the name, after the last closed brace.
        let (name, answer) = c_field(head.rsplit(['}', '{']).next().unwrap());
        let args = args.trim_end().trim_end_matches(')');
        // An array argument is a pointer to its element.
        let args: Vec<(String, String)> = list(args, ',')
            .map(c_field)
            .map(|(name, t)| match t.strip_prefix('[') {
                Some(e) => (name, format!("*mut {}", e.split(';').next().unwrap())),
                None => (name, t),
            })
            .collect();
        header.insert(name, (args, answer));
    }
    let mut bound = 0;
    for source in CALLS {
        for call in code(source).split("fn rt_").skip(1) {
            let (name, rest) = call.split_once('(').unwrap();
            let (args, rest) = rest.split_once(')').unwrap();
            let answer = rest.split(';').next().unwrap().trim();
            let answer = answer.strip_prefix("-> ").unwrap_or("c_void").to_string();
            let args = list(args, ',').map(rust_field).collect();
            let name = format!("rt_{name}");
            assert_eq!(Some(&(args, answer)), header.get(&name), "{name}");
            bound += 1;
        }
    }
    assert_eq!(bound, 41);
    let callback = "typedef void (*rt_complete_fn)(void* ctx, uint64_t ticket);";
    assert!(HEADER.contains(callback));
    let bound = "type CompleteFn = unsafe extern \"C\" fn(*mut c_void, u64);";
    assert!(CALLS[0].contains(bound));
}

/// A refusal names its status as the header does.
#[test]
fn every_status_is_named_as_the_header_names_it() {
    use om_engine_sys::engine::{EngineRefusal, RunFailure};
    let codes = HEADER.split_once("/* Status codes").unwrap().1;
    let codes = codes.split_once("\n\n").unwrap().0;
    let mut seen = 0;
    for line in codes.lines().skip(1) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let name = words[1].strip_prefix("RT_").unwrap();
        let refusal = RunFailure::Engine(EngineRefusal {
            site: "submit",
            status: words[2].parse().unwrap(),
            message: String::new(),
        });
        let text = refusal.to_string();
        assert!(text.contains(&format!("({name})")), "{line}: {text}");
        seen += 1;
    }
    assert_eq!(seen, 10);
}
