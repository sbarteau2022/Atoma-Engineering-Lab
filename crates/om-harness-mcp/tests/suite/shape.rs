//! What the crate builds. The test server is a real program, and it is an
//! example target: a build of the crate or the workspace produces no binary
//! from it, and nothing can install it.
//!
//! Provenance: written in this repository (first added in commit 875e9a9,
//! 2026-12-13, "om-harness-mcp: the test server is an example, not a shipped
//! binary").

use serde_json::Value;
use std::process::Command;

#[test]
fn the_crate_has_no_binary_target_and_the_test_server_is_only_an_example() {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let out = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--offline",
            "--no-deps",
            "--format-version",
            "1",
        ])
        .args(["--manifest-path", manifest])
        .output()
        .expect("cargo metadata did not run");
    assert!(
        out.status.success(),
        "cargo metadata failed (stderr=\"{}\")",
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: Value = serde_json::from_slice(&out.stdout).expect("cargo metadata is JSON");
    let package = meta["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "om-harness-mcp")
        .expect("the package is in its own metadata");
    let mut examples = Vec::new();
    for target in package["targets"].as_array().unwrap() {
        let name = target["name"].as_str().unwrap();
        let kinds: Vec<&str> = target["kind"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap())
            .collect();
        assert!(
            !kinds.contains(&"bin"),
            "the crate ships a binary (target={name}, kinds={kinds:?})"
        );
        if kinds.contains(&"example") {
            examples.push(name.to_string());
        }
    }
    examples.sort();
    assert_eq!(
        examples,
        vec![
            "om-mcp-http-test-server".to_string(),
            "om-mcp-test-server".to_string()
        ]
    );
    // The program the other tests spawn is that example's build.
    let built = super::common::server_path();
    assert!(
        built.ends_with("examples/om-mcp-test-server"),
        "{}",
        built.display()
    );
}
