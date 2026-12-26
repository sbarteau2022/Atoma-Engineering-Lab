//! `engineering_verify` (packet PH-2, ONE_MIND.md §8.4.8): the source tool's
//! definition and its JSON edge, and the finish checker of that name, which
//! `om-loop --verifier engineering_verify` uses. No server in this crate offers
//! it as an MCP tool.
//!
//! Provenance: the tool is `engineering_verify.py` of `sbarteau2022/PLE-Harness`
//! at `8dc2ff0` (`ple-harness repository, engineering_verify.py`,
//! lines 10-16 for the tool, 44-162 for `verify`). This module parses the
//! JSON and calls [`om_harness::engineering::verify`]. The tool's answer is
//! the findings report, not a harness approval; [`EngineeringVerifier`] takes
//! a passing report as the pass receipt.
//!
//! The canonical bytes hashed into `input_sha256` are [`json::canonical`] of
//! the manifest. For a document Python's `json.dumps(..., sort_keys=True,
//! separators=(",", ":"))` already emitted and whose strings are ASCII
//! without DEL, those bytes are the same bytes, so the digest matches. Other
//! characters are written here as UTF-8, where that call escapes them, so
//! such a manifest hashes differently. A number written in a form Python would re-emit
//! differently (`1e2` versus `100.0`) is hashed as written.

use crate::json::{self, Node};
use om_harness::engineering::{self, Report, Value};
use om_harness::{VerifierPort, VerifyAnswer};
use om_ir::OmError;

/// `engineering_verify.py` line 11.
pub const TOOL_NAME: &str = "engineering_verify";

/// `engineering_verify.py` line 12.
pub const TOOL_DESCRIPTION: &str = "Check declared 3D boxes, connection routes, clearances and time-series flow balance. Returns findings, not CAD or physics certification.";

/// The `inputSchema` of the tool (`engineering_verify.py` lines 13-15), but
/// for the manifest's description: the source cites
/// `docs/ENGINEERING-VERIFIER-DESIGN.md`, which this repository does not hold,
/// so a model is pointed at the module that checks the manifest instead.
pub const INPUT_SCHEMA: &str = concat!(
    r#"{"type":"object","properties":{"manifest":{"type":"object","description":"#,
    r#""Inline engineering manifest v1, as crates/om-harness/src/engineering.rs checks it."}},"required":["manifest"]}"#
);

/// Runs the tool on a `tools/call` arguments object `{"manifest": ...}`.
/// Always returns one JSON object: the report, or `{"error":...,"passed":false}`
/// when the manifest is refused. The bytes have no trailing newline.
pub fn engineering_verify(arguments: &[u8]) -> Vec<u8> {
    match call_arguments(arguments) {
        Ok(bytes) => bytes,
        Err(message) => error_json(&message),
    }
}

/// Checks a manifest document (the object itself, not wrapped in
/// `{"manifest": ...}`). `Ok` is the report JSON. `Err` is the source's
/// `ValueError` text, or this edge's own for bytes that are not JSON.
pub fn verify_manifest_json(manifest_json: &[u8]) -> Result<Vec<u8>, String> {
    Ok(evaluate(manifest_json)?.1)
}

fn call_arguments(arguments: &[u8]) -> Result<Vec<u8>, String> {
    let node = json::parse(arguments).map_err(|e| format!("arguments are not JSON ({e})"))?;
    if !node.is_object() {
        return Err("manifest must be an object".to_string());
    }
    let Some(member) = node.get("manifest") else {
        return Err("manifest must be an object".to_string());
    };
    verify_manifest_json(member.value.bytes(arguments))
}

fn evaluate(manifest_json: &[u8]) -> Result<(bool, Vec<u8>), String> {
    let node = json::parse(manifest_json).map_err(|e| format!("manifest is not JSON ({e})"))?;
    if !node.is_object() {
        return Err("manifest must be an object".to_string());
    }
    let mut canonical = Vec::with_capacity(manifest_json.len());
    json::canonical(&node, manifest_json, &mut canonical);
    let value = value_of(&node, manifest_json)?;
    let report = engineering::verify(&value, &canonical)?;
    let passed = report.passed;
    Ok((passed, write_report(&report)))
}

fn error_json(message: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"{\"error\":");
    json::write_string(&mut out, message);
    out.extend_from_slice(b",\"passed\":false}");
    out
}

fn write_report(report: &Report) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"{\"checks\":{\"components\":");
    push_usize(&mut out, report.checks.components);
    out.extend_from_slice(b",\"connections\":");
    push_usize(&mut out, report.checks.connections);
    out.extend_from_slice(b",\"junctions\":");
    push_usize(&mut out, report.checks.junctions);
    out.extend_from_slice(b",\"states\":");
    push_usize(&mut out, report.checks.states);
    out.extend_from_slice(b"},\"findings\":[");
    for (i, finding) in report.findings.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"code\":");
        json::write_string(&mut out, &finding.code);
        out.extend_from_slice(b",\"detail\":");
        json::write_string(&mut out, &finding.detail);
        out.extend_from_slice(b",\"id\":");
        json::write_string(&mut out, &finding.id);
        out.push(b'}');
    }
    out.extend_from_slice(b"],\"input_sha256\":");
    json::write_string(&mut out, &report.input_sha256);
    out.extend_from_slice(b",\"passed\":");
    out.extend_from_slice(if report.passed { b"true" } else { b"false" });
    out.extend_from_slice(b",\"scope\":");
    json::write_string(&mut out, report.scope);
    out.push(b'}');
    out
}

fn push_usize(out: &mut Vec<u8>, n: usize) {
    out.extend_from_slice(n.to_string().as_bytes());
}

fn value_of(node: &Node, input: &[u8]) -> Result<Value, String> {
    Ok(match &node.value {
        json::Value::Null => Value::Null,
        json::Value::Bool(b) => Value::Bool(*b),
        json::Value::Number { int: Some(i) } => Value::Int(*i),
        json::Value::Number { int: None } => {
            let text = std::str::from_utf8(node.bytes(input))
                .map_err(|_| "a number is not text".to_string())?;
            let parsed = text
                .parse::<f64>()
                .map_err(|_| format!("{text} must be a finite bounded number"))?;
            Value::Float(parsed)
        }
        json::Value::Str(s) => Value::Str(s.clone()),
        json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(value_of(item, input)?);
            }
            Value::List(out)
        }
        json::Value::Object(members) => {
            let mut out = Vec::with_capacity(members.len());
            for member in members {
                out.push((member.key.clone(), value_of(&member.value, input)?));
            }
            Value::Map(out)
        }
    })
}

/// The finish verifier named `engineering_verify`. The finish summary is the
/// manifest JSON. A passing report is the pass receipt; a report with
/// findings, or a manifest the checker refuses, is what the model is shown.
pub struct EngineeringVerifier;

impl VerifierPort for EngineeringVerifier {
    fn verify(&mut self, name: &[u8], summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        if name != b"engineering_verify" {
            return Ok(VerifyAnswer::Fail(
                format!("unknown verifier {}", String::from_utf8_lossy(name)).into_bytes(),
            ));
        }
        match evaluate(summary) {
            Ok((true, bytes)) => Ok(VerifyAnswer::Pass(bytes)),
            Ok((false, bytes)) => Ok(VerifyAnswer::Fail(bytes)),
            Err(message) => Ok(VerifyAnswer::Fail(error_json(&message))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;
    use om_harness::{VerifierPort, VerifyAnswer};

    fn case(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence/harness/ph2/cases")
            .join(format!("{name}.json"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    fn expect_ok(name: &str, want: &str) {
        let bytes = case(name);
        let node = json::parse(&bytes).unwrap();
        let mut canonical = Vec::new();
        json::canonical(&node, &bytes, &mut canonical);
        assert_eq!(canonical, bytes, "{name} is not canonical");
        let got = verify_manifest_json(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(String::from_utf8(got).unwrap(), want, "{name}");
    }

    fn expect_err(name: &str, want: &str) {
        let err = verify_manifest_json(&case(name)).unwrap_err();
        assert_eq!(err, want, "{name}");
    }

    #[test]
    fn the_ple_cases_match_the_python_checker() {
        // Python `verify` on the manifests of tests/test_engineering_verify.py,
        // captured once beside engineering_verify.py at 8dc2ff0. Rust was not
        // executed when these strings were recorded; this test is the
        // comparison.
        expect_ok(
            "clean",
            r#"{"checks":{"components":3,"connections":2,"junctions":1,"states":2},"findings":[],"input_sha256":"f19da18d03c966d648307a9c5d5b5c745a262c7505c1cd03fd419f0ca99f303e","passed":true,"scope":"declared manifest invariants only; not CAD, IFC, CFD, or field certification"}"#,
        );
        expect_ok(
            "geometry",
            r#"{"checks":{"components":3,"connections":2,"junctions":1,"states":2},"findings":[{"code":"missing_source","detail":"drawing or specification reference required","id":"pump"},{"code":"box_overlap","detail":"axis-aligned boxes overlap; inspect whether this is intentional","id":"pump|header"},{"code":"insufficient_clearance","detail":"x gap 0 < 2 m","id":"pump|header"}],"input_sha256":"fadffbaa35a38104cbb7a4b5648dfc3f3c48ae73fa5a62ae05955035ee922744","passed":false,"scope":"declared manifest invariants only; not CAD, IFC, CFD, or field certification"}"#,
        );
        expect_ok(
            "geometry_nonpositive",
            r#"{"checks":{"components":3,"connections":2,"junctions":1,"states":2},"findings":[{"code":"nonpositive_dimension","detail":"box dimensions must be positive","id":"pump"},{"code":"missing_source","detail":"drawing or specification reference required","id":"pump"},{"code":"insufficient_clearance","detail":"x gap 1.5 < 2 m","id":"pump|header"}],"input_sha256":"cc608116028d87a05ca9957a667abc3dd814a4da2f67bfc0f5a9682fb57f73ef","passed":false,"scope":"declared manifest invariants only; not CAD, IFC, CFD, or field certification"}"#,
        );
        expect_ok(
            "graph",
            r#"{"checks":{"components":3,"connections":2,"junctions":1,"states":2},"findings":[{"code":"unknown_endpoint","detail":"header -> missing","id":"b"},{"code":"disconnected_route","detail":"no directed path","id":"pump|coil"},{"code":"nonmonotonic_time","detail":"timestamps must strictly increase","id":"1"},{"code":"flow_ids_mismatch","detail":"flows must contain exactly the declared connection IDs","id":"1"}],"input_sha256":"d7e359d812c451f5d8ef5a673800ef7fc6beae6a453d188bb564e4ba8a306873","passed":false,"scope":"declared manifest invariants only; not CAD, IFC, CFD, or field certification"}"#,
        );
        expect_ok(
            "imbalance",
            r#"{"checks":{"components":3,"connections":2,"junctions":1,"states":2},"findings":[{"code":"flow_imbalance","detail":"net 1 L/s","id":"0|header"}],"input_sha256":"30613270a266117284aceb00e5b7d7817f3ea16ce4dfb3dea61c4266df7e832a","passed":false,"scope":"declared manifest invariants only; not CAD, IFC, CFD, or field certification"}"#,
        );
        expect_ok(
            "imbalance_zero",
            r#"{"checks":{"components":3,"connections":2,"junctions":1,"states":2},"findings":[{"code":"flow_imbalance","detail":"net 2 L/s","id":"0|header"}],"input_sha256":"f3bca29661032678d82473796480de886a809a84fe248556499c1e389fde5920","passed":false,"scope":"declared manifest invariants only; not CAD, IFC, CFD, or field certification"}"#,
        );
        expect_err("units_parsec", "units must be mm, m, in, or ft");
        expect_err("duplicate_id", "duplicate component: header");
        expect_err("empty", "manifest requires at least one component");
        expect_err("too_many", "components must be a list of at most 200");
    }

    #[test]
    fn the_tool_takes_a_manifest_and_returns_the_report() {
        let manifest = case("clean");
        let mut args = b"{\"manifest\":".to_vec();
        args.extend_from_slice(&manifest);
        args.push(b'}');
        let wrapped = engineering_verify(&args);
        let direct = verify_manifest_json(&manifest).unwrap();
        assert_eq!(wrapped, direct);
        let refused = engineering_verify(br#"{"manifest":{"units":"m"}}"#);
        assert_eq!(
            std::str::from_utf8(&refused).unwrap(),
            r#"{"error":"manifest requires at least one component","passed":false}"#
        );
    }

    #[test]
    fn the_verifier_port_passes_a_clean_manifest_and_fails_a_bad_one() {
        let mut port = EngineeringVerifier;
        let clean = port.verify(b"engineering_verify", &case("clean")).unwrap();
        assert!(matches!(clean, VerifyAnswer::Pass(_)));
        let bad = port
            .verify(b"engineering_verify", &case("geometry"))
            .unwrap();
        let VerifyAnswer::Fail(bytes) = bad else {
            panic!("a manifest with findings is not a pass");
        };
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("box_overlap"), "{text}");
        assert!(text.contains("\"passed\":false"), "{text}");
    }
}
