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

const CALLS: [&str; 22] = [
    ".sin(", ".cos(", ".tan(", ".asin(", ".acos(", ".atan(", ".atan2(", ".sinh(", ".cosh(",
    ".tanh(", ".asinh(", ".acosh(", ".atanh(", ".exp(", ".exp2(", ".exp_m1(", ".ln(", ".ln_1p(",
    ".log2(", ".log10(", ".powf(", ".powi(",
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

fn is_ident_call(code: &str, name: &str) -> usize {
    let pat = format!("{name}(");
    let mut count = 0;
    let mut rest = code;
    while let Some(at) = rest.find(&pat) {
        let boundary = if at == 0 {
            true
        } else {
            let prev = rest.as_bytes()[at - 1];
            !prev.is_ascii_alphanumeric() && prev != b'_'
        };
        if boundary {
            count += 1;
        }
        rest = &rest[at + pat.len()..];
    }
    count
}

/// `use f64::sin as alias` and `use std::f64::{sin as alias}`. A path that
/// is not `f64` (the CORDIC `sin`) is not a platform import.
fn aliases(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let names = platform_names();
    for line in production(source).lines() {
        let code = line.split("//").next().unwrap_or("");
        let trimmed = code.trim();
        if !trimmed.starts_with("use ") || !trimmed.contains("f64::") {
            continue;
        }
        let item = trimmed
            .trim_start_matches("use ")
            .trim_end_matches(';')
            .trim();
        let parts: Vec<&str> = if let Some(open) = item.find('{') {
            let close = item.find('}').unwrap_or(item.len());
            item[open + 1..close].split(',').map(str::trim).collect()
        } else {
            vec![item.rsplit("::").next().unwrap_or("")]
        };
        for part in parts {
            let (name, alias) = part
                .split_once(" as ")
                .map(|(name, alias)| (name.trim(), alias.trim()))
                .unwrap_or((part, part.rsplit("::").next().unwrap_or(part)));
            let name = name.rsplit("::").next().unwrap_or(name);
            if names.contains(&name) {
                out.push(alias.to_string());
            }
        }
    }
    out
}

/// `macro_rules!` whose body calls platform math. An invocation of it is a
/// call, including when the body hides the call from a method-pattern scan.
fn tainted_macros(source: &str, aliases: &[String]) -> Vec<String> {
    let text = production(source);
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("macro_rules!") {
        let after = rest[at + "macro_rules!".len()..].trim_start();
        let name: String = after
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let Some(open) = after.find('{') else { break };
        let mut depth = 0;
        let mut end = open;
        for (i, c) in after[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let body = &after[open..=end];
        let qualified = platform_names()
            .iter()
            .any(|name| body.contains(&format!("f64::{name}(")));
        let method = CALLS.iter().any(|call| body.contains(call));
        let alias = aliases.iter().any(|alias| is_ident_call(body, alias) > 0);
        if qualified || method || alias {
            out.push(name);
        }
        rest = &after[end + 1..];
    }
    out
}

fn calls(source: &str) -> Vec<(String, usize)> {
    let alias = aliases(source);
    let macros = tainted_macros(source, &alias);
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
            } else if trimmed.starts_with("fn ") || trimmed.starts_with("pub fn ") {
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
        for name in platform_names() {
            count += is_ident_call(code, &format!("f64::{name}"));
        }
        for name in &alias {
            count += is_ident_call(code, name);
        }
        for name in &macros {
            count += is_ident_call(code, &format!("{name}!"));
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
    let mut got = calls(source);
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

/// `f64::sin(x)`, a `use` alias, and a macro. The method pattern `.sin(`
/// sees none of these. Fixture text only: the crate sources stay clean.
#[test]
fn the_scanner_rejects_a_qualified_call_a_use_alias_and_a_macro() {
    let qualified = "fn f(x: f64) -> f64 {\n    f64::sin(x)\n}\n";
    let alias =
        "use std::f64::sin as platform_sin;\nfn f(x: f64) -> f64 {\n    platform_sin(x)\n}\n";
    let mac = "macro_rules! hide {\n    ($x:expr) => {\n        f64::sin($x)\n    };\n}\nfn f(x: f64) -> f64 {\n    hide!(x)\n}\n";
    for src in [qualified, alias, mac] {
        let got = calls(src);
        assert!(
            got.iter().any(|(name, count)| name == "f" && *count >= 1),
            "scanner missed a platform call in:\n{src}\nseen {got:?}"
        );
        assert_ne!(got, expected("fixture.rs"));
    }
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
