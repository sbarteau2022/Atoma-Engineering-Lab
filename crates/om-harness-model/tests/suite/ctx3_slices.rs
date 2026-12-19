//! The manifest and slice commands and the `--slice` run of packet CTX-3,
//! driven through `om-loop` as the program it is, on real directories the
//! tests write themselves: the real case of two packets that both edit a
//! shared ledger and a shared test list (refused when both claim them; a
//! moved seam when one owns them), the merge against the manifest of the
//! submissions really applied on disk (H-SL-4), a run scoped to a slice
//! (H-SL-5), the default exclusions in a manifest (H-SL-6) and symbolic
//! links in a listing (H-SL-7). The protocol peer is a conformance fixture,
//! not a model: each test chooses the replies.
//!
//! Provenance: written in this repository (packet CTX-3, 2026-12-19). No
//! code from other repositories; every file below is written by the test.

use super::common::*;
use om_harness::agent::slice::Manifest;
use om_harness::{replay_loop, DirStore, LoopLog, WorkspaceFault, WorkspacePort};
use om_harness_model::DirWorkspace;
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, Exclusion, LoopPlan, PathFault, SliceRef,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TASK: &str = "Add the packet to the ledger.";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn om_loop(args: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(args)
        .output()
        .expect("om-loop did not start")
}

fn ok(result: &Output) -> String {
    assert!(
        result.status.success(),
        "status={} stdout={} stderr={}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout.clone()).unwrap()
}

fn refused(result: &Output, code: i32) -> String {
    assert_eq!(
        result.status.code(),
        Some(code),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stderr.clone()).unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn write(root: &Path, path: &str, text: &str) {
    let full = root.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, text).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// Two packets' worth of a repository: a shared ledger, a shared test
/// list, one source file and one test file per packet, and files the
/// default exclusions leave out.
fn repo(dir: &TempDir, name: &str) -> PathBuf {
    let root = dir.path().join(name);
    write(&root, "ledger.md", "# ledger\n- packet zero\n");
    write(&root, "tests/suite/main.rs", "mod a;\nmod b;\n");
    write(&root, "tests/suite/a.rs", "#[test]\nfn a() {}\n");
    write(&root, "tests/suite/b.rs", "#[test]\nfn b() {}\n");
    write(&root, "src/a.rs", "pub fn a() -> u32 {\n    1\n}\n");
    write(&root, "src/b.rs", "pub fn b() -> u32 {\n    2\n}\n");
    write(&root, ".git/HEAD", "ref: refs/heads/main\n");
    write(&root, ".env", "TOKEN=1\n");
    write(&root, "keys/deploy.pem", "-----\n");
    root
}

/// The manifest of `root` through the command: its text and the digest
/// it printed.
fn manifest(root: &Path, out: &Path, extra: &[&str]) -> (String, String) {
    let mut args = vec![
        "manifest",
        "--workspace",
        s(root),
        "--workspace-commit",
        COMMIT,
    ];
    args.extend_from_slice(extra);
    args.push(s(out));
    let printed = ok(&om_loop(&args));
    (std::fs::read_to_string(out).unwrap(), printed)
}

fn decomposition(dir: &TempDir, name: &str, base: &str, body: &str) -> PathBuf {
    let digest = om_harness::sha256(base.as_bytes());
    let path = dir.path().join(name);
    std::fs::write(&path, format!("om-decomposition v1\nbase {digest}\n{body}")).unwrap();
    path
}

const BOTH_CLAIM: &str = "\
slice packet-a
interior ledger.md
interior src/a.rs
interior tests/suite/a.rs
interior tests/suite/main.rs
slice packet-b
interior ledger.md
interior src/b.rs
interior tests/suite/b.rs
interior tests/suite/main.rs
";

const A_OWNS: &str = "\
# packet-a owns the shared ledger and test list; packet-b reads them.
slice packet-a
interior ledger.md
interior src/a.rs
interior tests/suite/a.rs
interior tests/suite/main.rs
new src/a/
slice packet-b
interior src/b.rs
interior tests/suite/b.rs
boundary ledger.md
boundary tests/suite/main.rs
";

// ------------------------------------------------------------ the real case

/// The real case: two packets that both edit the shared ledger and the
/// shared test list. Both claiming them is refused naming both slices and
/// the path; with packet-a owning them and packet-b reading them, the
/// check lists the two seams, a packet-b edit of the ledger is refused, and
/// a packet-a edit of the ledger shows up as a moved seam in the merge.
#[test]
fn the_shared_ledger_and_test_list_are_refused_then_seams() {
    let dir = TempDir::new("ctx3-real");
    let root = repo(&dir, "repo");
    let (base, printed) = manifest(&root, &dir.path().join("base.manifest"), &[]);
    assert_eq!(
        printed,
        format!(
            "manifest sha256={} files=6 exclusions=11\n",
            om_harness::sha256(base.as_bytes())
        )
    );
    let base_path = dir.path().join("base.manifest");

    let both = decomposition(&dir, "both.decomp", &base, BOTH_CLAIM);
    let e = refused(&om_loop(&["slice", "check", s(&both), s(&base_path)]), 1);
    assert_eq!(
        e,
        "om-loop: harness.slice: two slices own a common path (slices=\"packet-a\",\"packet-b\", path=\"ledger.md\", packet-a.interior=\"ledger.md\", packet-b.interior=\"ledger.md\")\n"
    );

    let owns = decomposition(&dir, "owns.decomp", &base, A_OWNS);
    let check = ok(&om_loop(&["slice", "check", s(&owns), s(&base_path)]));
    let m = Manifest::parse(base.as_bytes()).unwrap();
    let key = |p: &str| m.get(p.as_bytes()).unwrap().key;
    assert!(
        check.ends_with(&format!(
            "uncovered 0\nshared 0\nseams 2\n  seam owner=packet-a reader=packet-b path=ledger.md key={}\n  seam owner=packet-a reader=packet-b path=tests/suite/main.rs key={}\n",
            key("ledger.md"),
            key("tests/suite/main.rs")
        )),
        "{check}"
    );

    // packet-b edits the ledger it only reads: refused, naming it.
    let sub_b = dir.path().join("sub-b");
    copy_dir(&root, &sub_b);
    write(&sub_b, "ledger.md", "# ledger\n- packet zero\n- packet b\n");
    write(&sub_b, "src/b.rs", "pub fn b() -> u32 {\n    3\n}\n");
    let (_, _) = manifest(&sub_b, &dir.path().join("b.manifest"), &[]);
    let e = refused(
        &om_loop(&[
            "slice",
            "submit",
            s(&owns),
            s(&base_path),
            "packet-b",
            s(&dir.path().join("b.manifest")),
        ]),
        1,
    );
    assert_eq!(
        e,
        "om-loop: harness.slice: a submission changes paths outside its slice's interior (slice=\"packet-b\", outside=[changed ledger.md])\n"
    );

    // packet-a edits the ledger it owns: the seam moves.
    let sub_a = dir.path().join("sub-a");
    copy_dir(&root, &sub_a);
    write(&sub_a, "ledger.md", "# ledger\n- packet zero\n- packet a\n");
    let (a_text, _) = manifest(&sub_a, &dir.path().join("a.manifest"), &[]);
    let a = Manifest::parse(a_text.as_bytes()).unwrap();
    let merged = ok(&om_loop(&[
        "slice",
        "merge",
        s(&owns),
        s(&base_path),
        &format!("packet-a={}", s(&dir.path().join("a.manifest"))),
    ]));
    assert!(
        merged.contains(&format!(
            "moved seams 1\n  moved owner=packet-a reader=packet-b path=ledger.md {} -> {}\n== merged manifest\n",
            key("ledger.md"),
            a.get(b"ledger.md").unwrap().key
        )),
        "{merged}"
    );
}

// ------------------------------------------------------------------ H-SL-4

/// H-SL-4 on disk: the merged manifest equals the manifest of a copy of
/// the base directory with each submission really applied to it, and
/// lists exactly the seams whose path moved.
#[test]
fn h_sl_4_the_merge_equals_the_submissions_applied_on_disk() {
    let dir = TempDir::new("ctx3-merge");
    let root = repo(&dir, "repo");
    let base_path = dir.path().join("base.manifest");
    let (base, _) = manifest(&root, &base_path, &[]);
    let owns = decomposition(&dir, "owns.decomp", &base, A_OWNS);

    let edits_a: &[(&str, Option<&str>)] = &[
        ("ledger.md", Some("# ledger\n- packet zero\n- packet a\n")),
        ("tests/suite/main.rs", Some("mod a;\nmod b;\nmod c;\n")),
        ("src/a/extra.rs", Some("pub fn extra() {}\n")),
    ];
    let edits_b: &[(&str, Option<&str>)] = &[
        ("src/b.rs", Some("pub fn b() -> u32 {\n    3\n}\n")),
        ("tests/suite/b.rs", None),
    ];
    let apply = |to: &Path, edits: &[(&str, Option<&str>)]| {
        for (path, text) in edits {
            match text {
                Some(t) => write(to, path, t),
                None => std::fs::remove_file(to.join(path)).unwrap(),
            }
        }
    };
    let mut subs = Vec::new();
    for (name, edits) in [("packet-a", edits_a), ("packet-b", edits_b)] {
        let sub = dir.path().join(format!("sub-{name}"));
        copy_dir(&root, &sub);
        apply(&sub, edits);
        let out = dir.path().join(format!("{name}.manifest"));
        manifest(&sub, &out, &[]);
        let submit = ok(&om_loop(&[
            "slice",
            "submit",
            s(&owns),
            s(&base_path),
            name,
            s(&out),
        ]));
        assert!(
            submit.contains(&format!("slice {name} changes={}\n", edits.len())),
            "{submit}"
        );
        subs.push(format!("{name}={}", s(&out)));
    }
    let mut args = vec!["slice", "merge", s(&owns), s(&base_path)];
    args.extend(subs.iter().map(String::as_str));
    let merged = ok(&om_loop(&args));
    let (summary, merged_text) = merged.split_once("== merged manifest\n").unwrap();

    let applied = dir.path().join("applied");
    copy_dir(&root, &applied);
    apply(&applied, edits_a);
    apply(&applied, edits_b);
    let (applied_text, _) = manifest(&applied, &dir.path().join("applied.manifest"), &[]);
    assert_eq!(merged_text, applied_text);
    assert!(summary.contains(&format!(
        "merged sha256={} files=6\n",
        om_harness::sha256(applied_text.as_bytes())
    )));
    let moved = summary
        .lines()
        .filter(|l| l.starts_with("  moved "))
        .count();
    assert_eq!(moved, 2, "{summary}");
    assert!(summary.contains("  moved owner=packet-a reader=packet-b path=ledger.md "));
    assert!(summary.contains("  moved owner=packet-a reader=packet-b path=tests/suite/main.rs "));

    // The base anywhere: the same manifest and the same check.
    let elsewhere = dir.path().join("deep/elsewhere/repo");
    copy_dir(&root, &elsewhere);
    let (again, _) = manifest(&elsewhere, &dir.path().join("again.manifest"), &[]);
    assert_eq!(again, base);
    assert_eq!(
        ok(&om_loop(&[
            "slice",
            "check",
            s(&owns),
            s(&dir.path().join("again.manifest"))
        ])),
        ok(&om_loop(&["slice", "check", s(&owns), s(&base_path)]))
    );
}

// ------------------------------------------------------------------ H-SL-5

fn json_call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

/// H-SL-5 through the command: a run under `--slice` carries the slice the
/// check resolved, reads its boundary, is refused a file outside its slice
/// without the folder being asked, and replays; a workspace that is no
/// longer the base, and the flags without their partners, are refused
/// before anything is written.
#[test]
fn h_sl_5_a_run_under_slice_reads_only_its_slice() {
    let dir = TempDir::new("ctx3-run");
    let root = repo(&dir, "repo");
    let base_path = dir.path().join("base.manifest");
    let (base, _) = manifest(&root, &base_path, &[]);
    let owns = decomposition(&dir, "owns.decomp", &base, A_OWNS);
    let check = ok(&om_loop(&["slice", "check", s(&owns), s(&base_path)]));
    let b_digest = check
        .lines()
        .find_map(|l| l.strip_prefix("slice packet-b sha256="))
        .map(|rest| hex(&rest[..64]))
        .unwrap();
    let peer = Peer::start(&[
        &json_call("c1", "file_read", serde_json::json!({"path": "ledger.md"})),
        &json_call("c2", "file_read", serde_json::json!({"path": "src/a.rs"})),
        "finish-call",
    ]);
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK).unwrap();
    let out = dir.path().join("run");
    let run = |extra: &[&str], out: &Path| {
        let mut args = vec![
            "--endpoint".to_string(),
            peer.base(),
            "--model".into(),
            "peer-model".into(),
            "--out".into(),
            s(out).into(),
            "--context-window".into(),
            "8192".into(),
            "--tokens-unlimited".into(),
        ];
        args.extend(extra.iter().map(|a| a.to_string()));
        args.push(s(&task).into());
        Command::new(recorder_path()).args(&args).output().unwrap()
    };
    let slice_flags = [
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--slice",
        s(&owns),
        "--slice-name",
        "packet-b",
    ];
    ok(&run(&slice_flags, &out));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    // Version 7's scope, in a version 11 plan: every plan `om-loop` builds
    // is prefix-stable since packets HAR-ARGS and HAR-NOTICE, and has the
    // live policy since packet HAR-LIVE.
    assert_eq!(&plan.encode()[12..14], &[11, 0]);
    assert!(plan.parts().policy.prefix_stable);
    let slice: &SliceRef = plan.parts().policy.slice.as_ref().unwrap();
    assert_eq!(slice.name, b"packet-b");
    assert_eq!(slice.slice, b_digest);
    assert_eq!(
        slice.boundary,
        [b"ledger.md".to_vec(), b"tests/suite/main.rs".to_vec()]
    );
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head);
    let dispositions: Vec<Disposition> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.clone()),
            _ => None,
        })
        .flatten()
        .map(|c| c.disposition)
        .collect();
    assert!(matches!(dispositions[0], Disposition::FileRead { .. }));
    assert_eq!(
        dispositions[1],
        Disposition::Refused(CallRefusal::PathRefused(PathFault::OutOfSlice))
    );

    // The workspace moved past the base: refused before anything is written.
    write(&root, "src/b.rs", "pub fn b() -> u32 {\n    9\n}\n");
    let stale = dir.path().join("stale");
    let e = refused(&run(&slice_flags, &stale), 1);
    assert!(
        e.starts_with(
            "om-loop: harness.slice: the base manifest is not the one the decomposition names"
        ),
        "{e}"
    );
    assert!(!stale.join("plan.bin").exists());
    for (flags, words) in [
        (
            &["--slice", s(&owns), "--slice-name", "packet-b"][..],
            "--slice needs --workspace",
        ),
        (
            &[
                "--workspace",
                s(&root),
                "--workspace-commit",
                COMMIT,
                "--slice",
                s(&owns),
            ][..],
            "--slice and --slice-name each need the other",
        ),
    ] {
        let e = refused(&run(flags, &dir.path().join("usage")), 2);
        assert!(e.starts_with(&format!("om-loop: {words}")), "{e}");
    }
}

// ----------------------------------------------------------- H-SL-6, H-SL-7

/// H-SL-6: the manifest leaves out the default set and the declared
/// exclusions, and lists them when the defaults are dropped. H-SL-7: a
/// symbolic link anywhere in the tree stops the listing, naming it; an
/// excluded one is never looked at.
#[test]
fn h_sl_6_the_manifest_leaves_out_exclusions_and_refuses_links() {
    let dir = TempDir::new("ctx3-manifest");
    let root = repo(&dir, "repo");
    let (text, _) = manifest(&root, &dir.path().join("m1"), &[]);
    let paths = |t: &str| -> Vec<String> {
        Manifest::parse(t.as_bytes())
            .unwrap()
            .entries
            .iter()
            .map(|e| String::from_utf8(e.path.clone()).unwrap())
            .collect()
    };
    assert_eq!(
        paths(&text),
        [
            "ledger.md",
            "src/a.rs",
            "src/b.rs",
            "tests/suite/a.rs",
            "tests/suite/b.rs",
            "tests/suite/main.rs"
        ]
    );
    let (text, printed) = manifest(
        &root,
        &dir.path().join("m2"),
        &[
            "--workspace-exclude",
            "tests/suite",
            "--workspace-exclude-name",
            "b.rs",
        ],
    );
    assert_eq!(paths(&text), ["ledger.md", "src/a.rs"]);
    assert!(printed.ends_with(" files=2 exclusions=13\n"), "{printed}");
    let (text, _) = manifest(
        &root,
        &dir.path().join("m3"),
        &["--workspace-no-default-excludes"],
    );
    assert_eq!(paths(&text).len(), 9);
    assert!(paths(&text).contains(&".env".to_string()));

    // A link to a file inside the root stops the listing, naming it.
    std::os::unix::fs::symlink(root.join("src/a.rs"), root.join("src/alias.rs")).unwrap();
    let e = refused(
        &om_loop(&[
            "manifest",
            "--workspace",
            s(&root),
            "--workspace-commit",
            COMMIT,
            s(&dir.path().join("m4")),
        ]),
        1,
    );
    assert_eq!(
        e,
        "om-loop: harness.slice: the workspace cannot be listed (path=\"src/alias.rs\", fault=SymlinkComponent)\n"
    );
    // An excluded link is never looked at.
    std::fs::remove_file(root.join("src/alias.rs")).unwrap();
    std::os::unix::fs::symlink(root.join("src/a.rs"), root.join(".git/link")).unwrap();
    let mut ws = DirWorkspace::open(&root).unwrap();
    assert!(ws.list(&Exclusion::defaults()).is_ok());
    let listed = ws.list(&[]).unwrap_err();
    assert_eq!(listed.path, b".git/link");
    assert_eq!(listed.fault, WorkspaceFault::SymlinkComponent);

    for (args, words) in [
        (vec!["manifest", "--workspace", s(&root)], "--workspace, --workspace-commit and OUT are required"),
        (
            vec!["manifest", "--workspace", s(&root), "--workspace-commit", COMMIT, "--workspace-exclude", "../x", "o"],
            "--workspace-exclude: an excluded path is not a canonical workspace path, got \"path:../x\"",
        ),
        (vec!["slice", "check", "only-one"], "wrong number of arguments"),
        (vec!["slice", "split", "a", "b"], "unknown slice command \"split\""),
        (vec!["slice", "merge", "d", "b", "nameless"], "a submission is NAME=MANIFEST, got \"nameless\""),
    ] {
        let e = refused(&om_loop(&args), 2);
        assert!(e.contains(words), "{words}: {e}");
    }
}
