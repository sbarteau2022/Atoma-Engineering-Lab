//! Integration tests for `check intake parity` (packet H-4, gates G-INTAKE and G-PARITY).

use om_freeze::intake::{
    check_intake_parity, check_intake_parity_with_doc, Finding as IntakeFinding,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "om-freeze-h4-{prefix}-{}-{nanos}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create scratch");
        Self { path: dir }
    }
    fn root(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Write a file with `bytes` and return `(relative path, sha256-hex)`.
fn write_blob(root: &Path, rel: &str, bytes: &[u8]) -> String {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    hex_lower(&Sha256::digest(bytes))
}

/// Minimal §4 for the tests.
fn make_doc(refs: &[&str]) -> String {
    let mut doc = String::from("## 4. Intake\n\n");
    for r in refs {
        doc.push_str(&format!("here is `{r}`.\n"));
    }
    doc.push_str("\n## 5. Next\n");
    doc
}

/// Plant a `sandbox/<name>/MANIFEST.sha256` with the given `(file, hash)` lines.
fn plant_manifest(root: &Path, record: &str, entries: &[(&str, &str)]) -> PathBuf {
    let dir = root.join(format!("sandbox/{record}"));
    fs::create_dir_all(&dir).unwrap();
    let mut body = String::from("# intake\n");
    for (path, hash) in entries {
        body.push_str(&format!("{hash}  {path}\n"));
    }
    let manifest = dir.join("MANIFEST.sha256");
    fs::write(&manifest, body).unwrap();
    manifest
}

#[test]
fn a_clean_tree_passes() {
    let scratch = Scratch::new("clean");
    let h1 = write_blob(
        scratch.root(),
        "sandbox/mock_record/a.rs",
        b"pub fn a() {}\n",
    );
    let h2 = write_blob(
        scratch.root(),
        "sandbox/mock_record/b.rs",
        b"pub fn b() {}\n",
    );
    plant_manifest(
        scratch.root(),
        "mock_record",
        &[("a.rs", &h1), ("b.rs", &h2)],
    );
    let doc = make_doc(&["sandbox/mock_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_planted_changed_byte_under_a_manifest_fails_by_name() {
    let scratch = Scratch::new("changed-byte");
    let h1 = write_blob(
        scratch.root(),
        "sandbox/mock_record/a.rs",
        b"pub fn a() {}\n",
    );
    plant_manifest(scratch.root(), "mock_record", &[("a.rs", &h1)]);
    // Change the file after the manifest was planted.
    fs::write(
        scratch.root().join("sandbox/mock_record/a.rs"),
        b"pub fn a() { let _ = 1; }\n",
    )
    .unwrap();
    let doc = make_doc(&["sandbox/mock_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::ManifestDigestMismatch { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_missing_manifested_file_fails_by_name() {
    let scratch = Scratch::new("missing-file");
    plant_manifest(scratch.root(), "mock_record", &[("a.rs", &"0".repeat(64))]);
    // a.rs is never written.
    let doc = make_doc(&["sandbox/mock_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MissingManifestedFile { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_manifest_named_but_absent_fails_by_name() {
    let scratch = Scratch::new("manifest-absent");
    let doc = make_doc(&["sandbox/mock_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MissingManifest { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_manifest_on_disk_not_named_in_section_4_is_an_orphan() {
    let scratch = Scratch::new("orphan");
    plant_manifest(scratch.root(), "orphan_record", &[]);
    let doc = make_doc(&[]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::OrphanManifest { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_missing_parity_artifact_fails_by_name() {
    let scratch = Scratch::new("missing-parity");
    let doc = make_doc(&["evidence/intake/mock_record/parity/RECEIPT.txt"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MissingParityArtifact { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_present_parity_artifact_passes() {
    let scratch = Scratch::new("present-parity");
    let receipt = scratch
        .root()
        .join("evidence/intake/mock_record/parity/RECEIPT.txt");
    fs::create_dir_all(receipt.parent().unwrap()).unwrap();
    fs::write(&receipt, b"receipt\n").unwrap();
    let doc = make_doc(&["evidence/intake/mock_record/parity/RECEIPT.txt"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_malformed_manifest_line_fails_by_name() {
    let scratch = Scratch::new("malformed");
    let dir = scratch.root().join("sandbox/bad_record");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("MANIFEST.sha256"), b"this line has no tab\n").unwrap();
    let doc = make_doc(&["sandbox/bad_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MalformedManifestLine { .. })),
        "{findings:?}"
    );
}

#[test]
fn check_intake_parity_on_the_real_workspace_passes_today() {
    let root = workspace_root();
    let findings = check_intake_parity(&root).expect("scan");
    assert!(
        findings.is_empty(),
        "main must pass check intake parity today; got:\n{}",
        findings
            .iter()
            .map(|f| format!("  {f}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn workspace_root() -> PathBuf {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        if dir.join("Cargo.toml").exists() {
            let body = fs::read_to_string(dir.join("Cargo.toml")).unwrap();
            if body.contains("crates/om-freeze") {
                return dir;
            }
        }
        if !dir.pop() {
            panic!("could not find workspace root");
        }
    }
}
