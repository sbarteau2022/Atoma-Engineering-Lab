//! The forward-environment seam (`ForwardEnv`, `run_with_env`,
//! `verify_run_with`, `EnvRun`) is compiled only under the `test-seam`
//! feature, which is off by default and which no crate but this one's own
//! tests turns on. These tests read the manifests, because a build cannot
//! check from the inside that a feature is absent from the build that
//! matters. For every crate's seam, `scripts/checks/crate_map.py` refuses a
//! normal or build dependency, or a feature, that turns one on (2026-12-24).
//!
//! Provenance: written in this repository (first added in commit 5496fa1,
//! 2026-12-15, "om-drive: put the forward-environment seam behind the
//! off-by-default test-seam feature").

use std::fs;
use std::path::PathBuf;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn section<'a>(text: &'a str, name: &str) -> &'a str {
    let header = format!("[{name}]");
    let Some(start) = text.find(&header) else {
        return "";
    };
    let body = &text[start + header.len()..];
    let end = body.find("\n[").unwrap_or(body.len());
    &body[..end]
}

#[test]
fn the_feature_exists_and_is_not_a_default() {
    let text = fs::read_to_string(manifest_dir().join("Cargo.toml")).unwrap();
    let features = section(&text, "features");
    assert!(
        features
            .lines()
            .any(|l| l.trim().replace(' ', "") == "test-seam=[]"),
        "no `test-seam = []` under [features]:\n{features}"
    );
    assert!(
        !features
            .lines()
            .any(|l| l.trim_start().starts_with("default")),
        "a `default` feature could turn the seam on:\n{features}"
    );
    // Only the dev-dependency section enables it.
    for name in ["dependencies", "build-dependencies"] {
        assert!(
            !section(&text, name).contains("test-seam"),
            "[{name}] enables test-seam"
        );
    }
    assert!(section(&text, "dev-dependencies").contains("test-seam"));
}

#[test]
fn no_other_manifest_in_the_workspace_enables_the_seam() {
    let crates = manifest_dir().join("..");
    let mut checked = 0;
    for entry in fs::read_dir(&crates).unwrap() {
        let path = entry.unwrap().path();
        if path.file_name().is_some_and(|n| n == "om-drive") {
            continue;
        }
        let manifest = path.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let text = fs::read_to_string(&manifest).unwrap();
        // A crate may declare its OWN `test-seam` feature and enable it on
        // itself through a `path = "."` self-dependency (om-regulator does,
        // J-9). Its tests may also turn on the seam of another crate that
        // is not om-drive: one line under `[dev-dependencies]` that names
        // that crate's folder (om-coord does with om-harness's store gate,
        // 2026-12-24). Any other line naming `test-seam` could enable
        // om-drive's.
        let own = path.file_name().unwrap().to_string_lossy().to_string();
        let self_dep = format!("{own} = {{ path = \".\", features = [\"test-seam\"] }}");
        let dev = section(&text, "dev-dependencies");
        let shipped = [
            section(&text, "dependencies"),
            section(&text, "build-dependencies"),
        ];
        let others_seam = |l: &str| {
            let Some((name, rest)) = l.split_once(" = ") else {
                return false;
            };
            name != "om-drive"
                && rest == format!("{{ path = \"../{name}\", features = [\"test-seam\"] }}")
                && dev.lines().any(|d| d.trim() == l)
                && !shipped.iter().any(|s| s.lines().any(|d| d.trim() == l))
        };
        for line in text.lines() {
            let l = line.trim();
            if l.starts_with('#') || !l.contains("test-seam") {
                continue;
            }
            assert!(
                l == "test-seam = []" || l == self_dep || others_seam(l),
                "{} mentions test-seam outside its own feature: {l}",
                manifest.display()
            );
        }
        checked += 1;
    }
    assert!(checked > 5, "only {checked} manifests read");
    let root = fs::read_to_string(manifest_dir().join("../../Cargo.toml")).unwrap();
    assert!(
        !root.contains("test-seam"),
        "the workspace manifest mentions test-seam"
    );
}

#[test]
fn every_public_item_of_the_seam_is_behind_the_feature_in_the_source() {
    let text = fs::read_to_string(manifest_dir().join("src/run.rs")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut seen = 0;
    for (i, line) in lines.iter().enumerate() {
        let l = line.trim_start();
        let is_seam = l.starts_with("pub fn run_with_env")
            || l.starts_with("pub fn verify_run_with")
            || l.starts_with("pub struct EnvRun")
            || l.starts_with("pub use crate::pipeline::ForwardEnv");
        if !is_seam {
            continue;
        }
        seen += 1;
        // The attributes and doc comments directly above it.
        let gated = lines[..i]
            .iter()
            .rev()
            .take_while(|p| {
                let p = p.trim_start();
                p.starts_with("#[") || p.starts_with("///") || p.starts_with("//")
            })
            .any(|p| p.trim() == "#[cfg(feature = \"test-seam\")]");
        assert!(gated, "`{l}` is not behind #[cfg(feature = \"test-seam\")]");
    }
    assert_eq!(seen, 4, "expected the four seam items, found {seen}");
}
