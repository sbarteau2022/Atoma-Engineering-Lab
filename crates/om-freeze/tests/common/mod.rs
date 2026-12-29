//! Shared helpers for the om-freeze integration tests.
//!
//! Provenance: written in this repository, 2026-12-22, by a recorded refactor
//! session of work corpus c3 (evidence/mem/corpus-c3), from helpers that the
//! test files of this crate each carried; merged and checked by hand.

#[allow(dead_code)]
/// Walk up from the crate directory to the workspace root whose `Cargo.toml`
/// mentions `crates/om-freeze`.
pub fn workspace_root() -> std::path::PathBuf {
    let mut dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        if dir.join("Cargo.toml").exists() {
            let body = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
            if body.contains("crates/om-freeze") {
                return dir;
            }
        }
        if !dir.pop() {
            panic!("could not find workspace root");
        }
    }
}

/// Make `root` a repository whose git ignores `target/`, as this one does:
/// the gates skip only build output that git ignores.
#[allow(dead_code)]
pub fn ignore_target(root: &std::path::Path) {
    let made = std::process::Command::new("git")
        .args(["init", "--quiet"])
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .status();
    assert!(made.unwrap().success());
    std::fs::write(root.join(".git/info/exclude"), "target/\n").unwrap();
}
