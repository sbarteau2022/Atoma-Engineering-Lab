//! Where `om-torus` and `om-fixed` call the platform's math library.
//!
//! `cos`, `sin`, `asin`, `exp`, `ln` and `powi` on `f64` are not the same
//! bits on every machine. `+`, `−`, `×`, `÷`, `sqrt`, `round` and `floor`
//! are. The fixed-point paths are claimed bit-exact across machines
//! (`om-server d2 verify` pins a digest of them), so they may hold none of
//! the first kind. This test reads the sources and fails when a call appears
//! outside the f64 reference functions listed here.
//!
//! Provenance: written for the cross-machine parity rule, ONE_MIND.md §8.4.2.

const CALLS: [&str; 26] = [
    ".sin(",
    ".cos(",
    ".tan(",
    ".asin(",
    ".acos(",
    ".atan(",
    ".atan2(",
    ".sin_cos(",
    ".sinh(",
    ".cosh(",
    ".tanh(",
    ".asinh(",
    ".acosh(",
    ".atanh(",
    ".exp(",
    ".exp2(",
    ".exp_m1(",
    ".ln(",
    ".ln_1p(",
    ".log(",
    ".log2(",
    ".log10(",
    ".powf(",
    ".powi(",
    ".hypot(",
    ".cbrt(",
];

/// Every production source file across `om-torus` and `om-fixed`, so a macro
/// defined in one file and invoked in another is visible to the scanner.
const SOURCES: [(&str, &str); 7] = [
    ("kernel.rs", include_str!("../src/kernel.rs")),
    ("clock.rs", include_str!("../src/clock.rs")),
    ("ledger.rs", include_str!("../src/ledger.rs")),
    ("hold.rs", include_str!("../src/hold.rs")),
    ("torus_lib.rs", include_str!("../src/lib.rs")),
    ("cordic.rs", include_str!("../../om-fixed/src/cordic.rs")),
    ("lib.rs", include_str!("../../om-fixed/src/lib.rs")),
];

/// `(file, function, calls)`: the f64 reference functions and how many
/// platform calls each holds. Anything else is a failure.
const REFERENCE: [(&str, &str, usize); 8] = [
    ("kernel.rs", "kernel_value", 2),
    ("kernel.rs", "phi", 2),
    ("clock.rs", "Clock::fixed_offset", 1),
    ("clock.rs", "two_oscillator_weight", 2),
    ("clock.rs", "State::advance", 1),
    ("ledger.rs", "Ledger::new", 1),
    ("ledger.rs", "Ledger::step", 6),
    ("ledger.rs", "Ledger::amplitude", 1),
];

fn production(source: &str) -> &str {
    match source.find("#[cfg(test)]") {
        Some(at) => &source[..at],
        None => source,
    }
}

/// Platform calls by enclosing function, comments left out. A function is
/// named `Type::name` inside an `impl Type` block.
fn platform_names() -> Vec<&'static str> {
    CALLS
        .iter()
        .map(|call| call.trim_start_matches('.').trim_end_matches('('))
        .collect()
}

fn is_ident(code: &str, name: &str) -> usize {
    let bytes = code.as_bytes();
    let mut count = 0;
    let mut offset = 0;
    while let Some(rel) = code[offset..].find(name) {
        let start = offset + rel;
        let end = start + name.len();
        let left_ok = start == 0 || {
            let prev = bytes[start - 1];
            !prev.is_ascii_alphanumeric() && prev != b'_'
        };
        let right_ok = end == bytes.len() || {
            let next = bytes[end];
            !next.is_ascii_alphanumeric() && next != b'_'
        };
        if left_ok && right_ok {
            count += 1;
        }
        offset = end;
    }
    count
}

fn is_macro_call(code: &str, name: &str) -> usize {
    let bytes = code.as_bytes();
    let mut count = 0;
    let mut offset = 0;
    while let Some(rel) = code[offset..].find(name) {
        let start = offset + rel;
        let end = start + name.len();
        let left_ok = start == 0 || {
            let prev = bytes[start - 1];
            !prev.is_ascii_alphanumeric() && prev != b'_'
        };
        let after = code[end..].trim_start();
        if left_ok && after.starts_with('!') {
            count += 1;
        }
        offset = end;
    }
    count
}

fn strip_line_comments(source: &str) -> String {
    source
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_f64_path(path: &str) -> bool {
    matches!(
        path.trim(),
        "f64" | "std::primitive::f64" | "core::primitive::f64"
    )
}

/// `use f64 as alias`, `use std::primitive::f64 as alias`, and `type alias = f64`.
/// A path that is not `f64` (e.g. CORDIC `sin`) is not a platform import.
fn aliases(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in production(source).lines() {
        let code = line.split("//").next().unwrap_or("");
        let mut trimmed = code.trim();
        for vis in ["pub(crate) ", "pub(super) ", "pub "] {
            if let Some(rest) = trimmed.strip_prefix(vis) {
                trimmed = rest.trim_start();
                break;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("use ") {
            let item = rest.trim_end_matches(';').trim();
            if let Some(open) = item.find('{') {
                let prefix = item[..open].trim();
                let close = item.find('}').unwrap_or(item.len());
                if matches!(prefix, "std::primitive::" | "core::primitive::") {
                    for part in item[open + 1..close].split(',') {
                        if let Some((target, alias)) = part.split_once(" as ") {
                            if target.trim() == "f64" {
                                let alias = alias.trim();
                                if !alias.is_empty() && !out.iter().any(|a| a == alias) {
                                    out.push(alias.to_string());
                                }
                            }
                        }
                    }
                }
            } else if let Some((target, alias)) = item.split_once(" as ") {
                if is_f64_path(target) {
                    let alias = alias.trim();
                    if !alias.is_empty() && !out.iter().any(|a| a == alias) {
                        out.push(alias.to_string());
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("type ") {
            let item = rest.trim_end_matches(';').trim();
            if let Some((lhs, rhs)) = item.split_once('=') {
                if is_f64_path(rhs) {
                    let alias = lhs.trim();
                    if !alias.is_empty() && !out.iter().any(|a| a == alias) {
                        out.push(alias.to_string());
                    }
                }
            }
        }
    }
    out
}

fn has_direct_platform_ref(body: &str, type_aliases: &[String]) -> bool {
    if CALLS.iter().any(|call| body.contains(call)) {
        return true;
    }
    let names = platform_names();
    for ty in std::iter::once("f64").chain(type_aliases.iter().map(String::as_str)) {
        if names
            .iter()
            .any(|name| is_ident(body, &format!("{ty}::{name}")) > 0)
        {
            return true;
        }
    }
    false
}

/// `macro_rules!` across a set of source files whose body calls platform math
/// directly or via another tainted macro. An invocation of it in any file is
/// a call, including when the body hides the call from a method-pattern scan.
fn tainted_macros_in_sources(sources: &[&str]) -> Vec<String> {
    struct MacroDef {
        name: String,
        body: String,
        source_idx: usize,
    }

    let aliases_per_source: Vec<Vec<String>> = sources.iter().map(|s| aliases(s)).collect();
    let mut defs = Vec::new();

    for (source_idx, source) in sources.iter().enumerate() {
        let text = strip_line_comments(production(source));
        let mut offset = 0;
        while let Some(rel) = text[offset..].find("macro_rules!") {
            let at = offset + rel;
            let left_ok = at == 0 || {
                let prev = text.as_bytes()[at - 1];
                !prev.is_ascii_alphanumeric() && prev != b'_'
            };
            let after_kw = at + "macro_rules!".len();
            if !left_ok {
                offset = after_kw;
                continue;
            }
            let after = text[after_kw..].trim_start();
            let name: String = after
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let after_name = after[name.len()..].trim_start();
            let Some(open_ch) = after_name.chars().next() else {
                break;
            };
            let close_ch = match open_ch {
                '{' => '}',
                '(' => ')',
                '[' => ']',
                _ => {
                    offset = after_kw;
                    continue;
                }
            };
            let mut depth = 0usize;
            let mut end = 0usize;
            for (i, c) in after_name.char_indices() {
                if c == open_ch {
                    depth += 1;
                } else if c == close_ch {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
            }
            if end == 0 {
                break;
            }
            let body = after_name[..=end].to_string();
            if !name.is_empty() {
                defs.push(MacroDef {
                    name,
                    body,
                    source_idx,
                });
            }
            let consumed = text.len() - after_name.len() + end + 1;
            offset = consumed;
        }
    }

    let mut tainted: Vec<String> = Vec::new();
    for def in &defs {
        if has_direct_platform_ref(&def.body, &aliases_per_source[def.source_idx])
            && !tainted.contains(&def.name)
        {
            tainted.push(def.name.clone());
        }
    }

    loop {
        let mut added = false;
        for def in &defs {
            if !tainted.contains(&def.name)
                && tainted.iter().any(|t| is_macro_call(&def.body, t) > 0)
            {
                tainted.push(def.name.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    tainted
}

fn calls(source: &str) -> Vec<(String, usize)> {
    let macros = tainted_macros_in_sources(&[source]);
    calls_with_macros(source, &macros)
}

fn calls_with_macros(source: &str, macros: &[String]) -> Vec<(String, usize)> {
    let alias = aliases(source);
    let names = platform_names();
    let mut out: Vec<(String, usize)> = Vec::new();
    let mut owner = String::new();
    let mut function = String::new();
    for line in production(source).lines() {
        let code = line.split("//").next().unwrap_or("");
        let trimmed = code.trim_start();
        if !code.starts_with(' ') {
            if let Some(rest) = trimmed.strip_prefix("impl ") {
                owner = rest
                    .split(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("")
                    .to_string();
            } else if trimmed.starts_with("fn ")
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("pub(crate) fn ")
            {
                owner.clear();
            }
        }
        if let Some(at) = trimmed.find("fn ") {
            let head = &trimmed[..at];
            if head.is_empty() || head == "pub " || head == "pub(crate) " {
                let name: String = trimmed[at + 3..]
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                function = if owner.is_empty() {
                    name
                } else {
                    format!("{owner}::{name}")
                };
            }
        }
        let mut count: usize = CALLS.iter().map(|call| code.matches(call).count()).sum();
        for ty in std::iter::once("f64").chain(alias.iter().map(String::as_str)) {
            for name in &names {
                count += is_ident(code, &format!("{ty}::{name}"));
            }
        }
        for name in macros {
            count += is_macro_call(code, name);
        }
        if count > 0 {
            match out.iter_mut().find(|(name, _)| *name == function) {
                Some((_, total)) => *total += count,
                None => out.push((function.clone(), count)),
            }
        }
    }
    out
}

fn expected(file: &str) -> Vec<(String, usize)> {
    let mut want: Vec<(String, usize)> = REFERENCE
        .iter()
        .filter(|(f, _, _)| *f == file)
        .map(|(_, name, count)| (name.to_string(), *count))
        .collect();
    want.sort();
    want
}

fn check(file: &str, source: &str) {
    let crate_sources: Vec<&str> = SOURCES.iter().map(|(_, s)| *s).collect();
    let macros = tainted_macros_in_sources(&crate_sources);
    let mut got = calls_with_macros(source, &macros);
    got.sort();
    assert_eq!(
        got,
        expected(file),
        "{file}: platform math calls are not the listed reference functions. \
         A fixed-point path must not call the platform's math library; a new \
         f64 reference function is added to REFERENCE with its bound stated"
    );
}

#[test]
fn the_kernel_calls_platform_math_only_in_its_reference_functions() {
    check("kernel.rs", include_str!("../src/kernel.rs"));
}

#[test]
fn the_clock_calls_platform_math_only_in_its_reference_functions() {
    check("clock.rs", include_str!("../src/clock.rs"));
}

#[test]
fn the_ledger_calls_platform_math_only_in_its_reference_type() {
    check("ledger.rs", include_str!("../src/ledger.rs"));
}

#[test]
fn the_hold_calls_no_platform_math() {
    check("hold.rs", include_str!("../src/hold.rs"));
}

#[test]
fn the_fixed_point_crate_calls_no_platform_math() {
    check("torus_lib.rs", include_str!("../src/lib.rs"));
    check("cordic.rs", include_str!("../../om-fixed/src/cordic.rs"));
    check("lib.rs", include_str!("../../om-fixed/src/lib.rs"));
}

#[test]
fn the_scanner_sees_a_planted_call() {
    let planted =
        "impl StateQ {\n    pub fn advance(&mut self) {\n        let x = y.sin();\n    }\n}\n";
    assert_eq!(calls(planted), vec![("StateQ::advance".to_string(), 1)]);
    let commented = "fn f() {\n    // x.sin()\n}\n";
    assert!(calls(commented).is_empty());
    let test_only = "fn f() {}\n#[cfg(test)]\nmod tests { fn g() { 1.0f64.exp(); } }\n";
    assert!(calls(test_only).is_empty());
}

/// `f64::sin(x)`, compiling `use` / `type` aliases, and a macro. The method
/// pattern `.sin(` sees none of these. Fixture text only: the crate sources
/// stay clean.
#[test]
fn the_scanner_rejects_a_qualified_call_a_use_alias_and_a_macro() {
    let qualified = "fn f(x: f64) -> f64 {\n    f64::sin(x)\n}\n";
    let alias_primitive =
        "use std::primitive::f64 as platform_f64;\nfn f(x: f64) -> f64 {\n    platform_f64::sin(x)\n}\n";
    let alias_bare =
        "use f64 as platform_f64;\nfn f(x: f64) -> f64 {\n    platform_f64::sin(x)\n}\n";
    let alias_braced =
        "use std::primitive::{f64 as platform_f64};\nfn f(x: f64) -> f64 {\n    platform_f64::sin(x)\n}\n";
    let type_alias = "type PlatformF64 = f64;\nfn f(x: f64) -> f64 {\n    PlatformF64::sin(x)\n}\n";
    let mac = "macro_rules! hide {\n    ($x:expr) => {\n        f64::sin($x)\n    };\n}\nfn f(x: f64) -> f64 {\n    hide!(x)\n}\n";
    for src in [
        qualified,
        alias_primitive,
        alias_bare,
        alias_braced,
        type_alias,
        mac,
    ] {
        let got = calls(src);
        assert!(
            got.iter().any(|(name, count)| name == "f" && *count >= 1),
            "scanner missed a platform call in:\n{src}\nseen {got:?}"
        );
        assert_ne!(got, expected("fixture.rs"));
    }
}

#[test]
fn the_scanner_catches_sin_cos_hypot_cbrt_ln_and_log() {
    let cases = [
        (
            "method sin_cos",
            "fn f(x: f64) -> (f64, f64) { x.sin_cos() }",
        ),
        ("method hypot", "fn f(x: f64, y: f64) -> f64 { x.hypot(y) }"),
        ("method cbrt", "fn f(x: f64) -> f64 { x.cbrt() }"),
        ("method ln", "fn f(x: f64) -> f64 { x.ln() }"),
        ("method log", "fn f(x: f64) -> f64 { x.log(2.0) }"),
        (
            "fn sin_cos",
            "fn f(x: f64) -> (f64, f64) { f64::sin_cos(x) }",
        ),
        (
            "fn hypot",
            "fn f(x: f64, y: f64) -> f64 { f64::hypot(x, y) }",
        ),
        ("fn cbrt", "fn f(x: f64) -> f64 { f64::cbrt(x) }"),
        ("fn ln", "fn f(x: f64) -> f64 { f64::ln(x) }"),
        ("fn log", "fn f(x: f64) -> f64 { f64::log(x, 2.0) }"),
    ];
    for (label, src) in cases {
        let got = calls(src);
        assert_eq!(
            got,
            vec![("f".to_string(), 1)],
            "{label}: scanner saw {got:?}"
        );
    }
}

#[test]
fn the_scanner_catches_functions_used_as_values() {
    let cases = [
        (
            "map f64::sin",
            "fn f(xs: [f64; 2]) -> [f64; 2] { xs.map(f64::sin) }",
        ),
        (
            "map f64::sin_cos",
            "fn f(xs: [f64; 2]) -> [(f64, f64); 2] { xs.map(f64::sin_cos) }",
        ),
        (
            "map f64::cbrt",
            "fn f(xs: [f64; 2]) -> [f64; 2] { xs.map(f64::cbrt) }",
        ),
        (
            "map f64::ln",
            "fn f(xs: [f64; 2]) -> [f64; 2] { xs.map(f64::ln) }",
        ),
        (
            "value f64::hypot",
            "fn f() -> fn(f64, f64) -> f64 { f64::hypot }",
        ),
        (
            "value f64::log",
            "fn f() -> fn(f64, f64) -> f64 { f64::log }",
        ),
        (
            "map std::primitive::f64 alias",
            "use std::primitive::f64 as pf;\nfn f(xs: [f64; 2]) -> [f64; 2] { xs.map(pf::sin) }",
        ),
    ];
    for (label, src) in cases {
        let got = calls(src);
        assert_eq!(
            got,
            vec![("f".to_string(), 1)],
            "{label}: scanner saw {got:?}"
        );
    }
}

#[test]
fn the_scanner_catches_a_macro_defined_in_another_file() {
    let def_file = "\
        #[macro_export]\n\
        macro_rules! hide_sin {\n\
            ($x:expr) => {\n\
                f64::sin($x)\n\
            };\n\
        }\n\
        macro_rules! hide_value (\n\
            ($xs:expr) => {\n\
                $xs.map(f64::ln)\n\
            };\n\
        );\n";
    let relay_file = "\
        macro_rules! hide_relay {\n\
            ($x:expr) => {\n\
                hide_sin!($x)\n\
            };\n\
        }\n";
    let caller_file = "\
        fn f(x: f64, xs: [f64; 1]) -> f64 {\n\
            let _ = hide_value!(xs);\n\
            hide_sin!(x) + hide_relay!(x)\n\
        }\n";
    let macros = tainted_macros_in_sources(&[def_file, relay_file, caller_file]);
    assert!(macros.contains(&"hide_sin".to_string()), "{macros:?}");
    assert!(macros.contains(&"hide_value".to_string()), "{macros:?}");
    assert!(macros.contains(&"hide_relay".to_string()), "{macros:?}");
    let got = calls_with_macros(caller_file, &macros);
    assert_eq!(got, vec![("f".to_string(), 3)]);
}

/// A platform-computed `f64` is what `from_f64` quantizes. Two values one
/// Q32.31 bin apart — the distance at which a libm disagreement changes a
/// fixed-point result — do not survive the entry points unchanged.
#[test]
fn a_platform_f64_enters_the_fixed_point_path_through_from_f64() {
    use om_fixed::cordic::from_f64;
    use om_torus::clock::Clock;
    use om_torus::kernel::Kernel;
    use om_torus::ledger::LedgerQ;

    let clock = Clock::new(0.2, 0.16, 0.05, 0.0).unwrap();
    let platform = clock.fixed_offset().unwrap();
    let stored = clock.start_at_q(platform).unwrap().offset().unwrap();
    assert_eq!(
        stored.to_bits(),
        from_f64(platform).to_f64().to_bits(),
        "start_at_q did not store from_f64 of the platform asin"
    );

    let s = 2.0_f64.ln();
    let mut from_platform = LedgerQ::new(0.0, 0.0, 100.0, 1.0, 1.0).unwrap();
    let mut from_quantized = LedgerQ::new(0.0, 0.0, 100.0, 1.0, 1.0).unwrap();
    from_platform.step(s).unwrap();
    from_quantized.step(from_f64(s).to_f64()).unwrap();
    assert_eq!(
        from_platform.raw(),
        from_quantized.raw(),
        "LedgerQ::step did not take from_f64 of the platform ln"
    );

    let n = 1_000_000_i64;
    let lo = (n as f64) / 2_147_483_648.0;
    let hi = ((n + 1) as f64) / 2_147_483_648.0;
    assert_ne!(from_f64(lo).0, from_f64(hi).0);
    let lo_q = clock.start_at_q(lo).unwrap().offset().unwrap().to_bits();
    let hi_q = clock.start_at_q(hi).unwrap().offset().unwrap().to_bits();
    assert_ne!(lo_q, hi_q, "start_at_q collapsed a Q32.31 bin");

    let gain_lo = 1_500_000_000_f64 / 2_147_483_648.0;
    let gain_hi = 1_500_000_001_f64 / 2_147_483_648.0;
    let mut led_lo = LedgerQ::new(0.0, 0.0, 10.0, 1.0, 1.0).unwrap();
    let mut led_hi = LedgerQ::new(0.0, 0.0, 10.0, 1.0, 1.0).unwrap();
    led_lo.step(gain_lo).unwrap();
    led_hi.step(gain_hi).unwrap();
    assert_ne!(
        led_lo.raw().0,
        led_hi.raw().0,
        "LedgerQ::step collapsed a bin"
    );

    // A single key reads back its own value at every phase, so the phase
    // has to be the distance between two keys. Both phases are platform
    // `sin` results; a few parts in 1e5 is enough for the CORDIC to move.
    let phase_lo = 1.0_f64.sin();
    let phase_hi = (1.0_f64 + 1.0e-5).sin();
    assert_ne!(from_f64(phase_lo).0, from_f64(phase_hi).0);
    let kernel = Kernel::new(1, 1.0 / 1_048_576.0, 0.0).unwrap();
    let mut low = kernel.start_q();
    let mut high = kernel.start_q();
    low.push(kernel, 1.0, 0.0, 0.0).unwrap();
    high.push(kernel, 1.0, 0.0, 0.0).unwrap();
    low.push(kernel, 1.0, phase_lo, 1.0).unwrap();
    high.push(kernel, 1.0, phase_hi, 1.0).unwrap();
    assert_ne!(
        low.readout(kernel, 0.0).unwrap().to_bits(),
        high.readout(kernel, 0.0).unwrap().to_bits(),
        "RunningQ::push dropped a platform phase"
    );
}
