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
fn calls(source: &str) -> Vec<(String, usize)> {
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
        let count: usize = CALLS.iter().map(|call| code.matches(call).count()).sum();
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
