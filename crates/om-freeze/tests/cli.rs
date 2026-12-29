//! The program itself: each check of a tree with one fault says so and exits
//! with 1, and `freeze` then `verify` count their entries.
//!
//! Provenance: written in this repository for the crate audit of 2026-12-29.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Tree(PathBuf);

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Tree {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("om-freeze-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Tree(dir)
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    fn git(&self, args: &[&str]) {
        let done = run(
            Command::new("git")
                .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
                .args(["-c", "commit.gpgsign=false"])
                .args(args),
            &self.0,
        );
        assert_eq!(done.0, 0, "git {args:?}: {}", done.2);
    }

    fn om(&self, args: &[&str]) -> (i32, String, String) {
        run(
            Command::new(env!("CARGO_BIN_EXE_om-freeze")).args(args),
            &self.0,
        )
    }
}

fn run(command: &mut Command, dir: &Path) -> (i32, String, String) {
    let out = command
        .current_dir(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

const DOC: &str = "\
### 0.2 x
| **MEASURED** |
### 0.4 x

### 3.2 x
Allowed at the edge:
`om-e`

### 3.3 x
```
  crates/
    om-e  d
```
## 4. x
### 4.6 x
| Record | Copy |
|---|---|
| A | `sandbox/a/` |

| G-SYN | tagged `zz` in a shipped path |

## 9. x
| Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce |
|---|---|---|---|---|---|---|---|
| R-001 | d | c | MEASURED | T | x | x | x |
### 9.1 x
| Claim | Row | Tier |
|---|---|---|
| c | R-009 | T |
";

#[test]
fn every_check_tells_its_finding_and_fails() {
    let t = Tree::new("cli-checks");
    t.write("ONE_MIND.md", DOC);
    t.write("Cargo.toml", "[workspace]\nmembers = []\n");
    t.write("crates/om-e/x.rs", "fn f() {}\n");
    t.write("stray.txt", "");
    t.git(&["init", "--quiet"]);
    t.git(&["add", "-A"]);
    t.git(&["commit", "--quiet", "-m", "c"]);
    for (args, says) in [
        (&["check", "boundary"][..], "check boundary: findings\n"),
        (&["check", "claims"], "R-009"),
        (&["check", "prov", "syn"], "x.rs"),
        (&["check", "intake", "parity"], "sandbox/a"),
        (&["check", "doc"], "stray.txt"),
    ] {
        t.write("crates/om-unlisted/y", "");
        let (code, out, err) = t.om(args);
        assert_eq!((code, out.as_str()), (1, ""), "{args:?}: {err}");
        assert!(err.contains(says), "{args:?}: {err}");
    }
    let (code, out, _) = t.om(&["--help"]);
    assert_eq!(code, 0);
    assert!(out.contains("verify"), "{out}");
    let (code, _, err) = t.om(&["nothing"]);
    assert_eq!(code, 2, "{err}");
}

#[test]
fn freeze_writes_a_dated_entry_and_verify_counts_them() {
    let t = Tree::new("cli-freeze");
    let block =
        |id: &str| format!("<!-- PREREG:{id}:BEGIN -->\nFrozen x\n<!-- PREREG:{id}:END -->\n");
    t.write(
        "ONE_MIND.md",
        &format!("{}{}", block("PR-A-1"), block("PR-B-1")),
    );
    t.write("Cargo.toml", "[workspace]\n");
    t.git(&["init", "--quiet"]);
    t.git(&["add", "-A"]);
    t.git(&["commit", "--quiet", "-m", "c"]);
    for (id, says) in [
        ("PR-A-1", "verify: 1 entry ok\n"),
        ("PR-B-1", "verify: 2 entries ok\n"),
    ] {
        let (code, line, err) = t.om(&["freeze", id]);
        assert_eq!(code, 0, "{err}");
        let dated = line.split_whitespace().any(|w| {
            let b = w.as_bytes();
            b.len() == 10 && b.starts_with(b"20") && b[4] == b'-' && b[7] == b'-'
        });
        assert!(dated, "{line}");
        let (code, out, err) = t.om(&["verify"]);
        assert_eq!((code, out.as_str()), (0, says), "{err}");
    }
}
