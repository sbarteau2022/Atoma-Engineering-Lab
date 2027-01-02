//! `om-loop dispatch` (packet DISPATCH) driven as the program it is, on a
//! real directory the tests write, against the protocol peer with one
//! routed script per slice (the peer is a conformance fixture, not a
//! model: each test chooses every reply, and each slice's replies are
//! found by a marker word of its task, so the order its connections
//! arrive in does not matter). Every child is a real `om-loop` run whose
//! `shell` tool edits its slice's copy.
//!
//! Provenance: written in this repository (packet DISPATCH, 2026-12-21).
//! No code from other repositories; every file below is written by the
//! test.

use super::common::om_loop_args as om_loop;
use super::common::*;
use om_harness::ir::harness_loop::{EntryKind, LoopPlan};
use om_harness::{replay_loop, DirStore, LoopLog};
use om_harness_model::dispatch::{
    digest_from_hex, parse_record, record_text, record_text_of, run_content, verify,
};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

pub(super) const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
pub(super) const ALPHA: &str = "MARKER-ALPHA";
pub(super) const BRAVO: &str = "MARKER-BRAVO";

/// The protocol peer with one routed script per marker.
pub(super) struct RoutedPeer {
    child: Child,
    addr: String,
    _dir: TempDir,
}

impl RoutedPeer {
    pub(super) fn start(routes: &[(&str, Vec<String>)]) -> RoutedPeer {
        let dir = TempDir::new("dispatch-peer");
        let script = dir.path().join("unrouted.txt");
        std::fs::write(&script, "# every request of a dispatch is routed\n").unwrap();
        let mut cmd = Command::new(peer_path());
        cmd.arg("--script").arg(&script);
        for (i, (marker, lines)) in routes.iter().enumerate() {
            let file = dir.path().join(format!("route-{i}.txt"));
            std::fs::write(&file, lines.join("\n") + "\n").unwrap();
            cmd.arg("--route")
                .arg(format!("{marker}={}", file.display()));
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("the protocol peer did not start");
        let mut line = String::new();
        BufReader::new(child.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .unwrap();
        let addr = line
            .trim()
            .strip_prefix("listening ")
            .unwrap_or_else(|| panic!("the peer said {line:?}"))
            .to_string();
        RoutedPeer {
            child,
            addr,
            _dir: dir,
        }
    }

    pub(super) fn base(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for RoutedPeer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(super) fn shell(id: &str, script: &str) -> String {
    format!(
        "call\t{id}\tshell\t{}",
        serde_json::json!({ "script": script })
    )
}

/// A slice's replies: one shell call, then finish.
pub(super) fn edits(script: &str) -> Vec<String> {
    vec![shell("c1", script), "finish-call".to_string()]
}

pub(super) fn write(root: &Path, path: &str, text: &str) {
    let full = root.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, text).unwrap();
}

pub(super) fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

pub(super) fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// A small repository: a ledger, two packets' sources, a test list no
/// slice owns, and a file the default exclusions leave out.
pub(super) fn repo(dir: &Path) -> PathBuf {
    let root = dir.join("repo");
    write(&root, "ledger.md", "# ledger\n- packet zero\n");
    write(&root, "src/a.rs", "pub fn a() -> u32 {\n    1\n}\n");
    write(&root, "src/b.rs", "pub fn b() -> u32 {\n    2\n}\n");
    write(&root, "tests/main.rs", "mod a;\nmod b;\n");
    write(&root, ".git/HEAD", "ref: refs/heads/main\n");
    root
}

fn manifest_digest(root: &Path, dir: &Path) -> String {
    let out = dir.join("base.manifest");
    let o = om_loop(&[
        "manifest",
        "--workspace",
        s(root),
        "--workspace-commit",
        COMMIT,
        s(&out),
    ]);
    assert!(o.status.success(), "{o:?}");
    om_harness::sha256(&std::fs::read(&out).unwrap()).to_string()
}

pub(super) const SLICES: &str = "\
slice packet-a
interior ledger.md
interior src/a.rs
new src/a/
slice packet-b
interior src/b.rs
boundary ledger.md
";

pub(super) fn decomposition(dir: &Path, root: &Path, body: &str) -> PathBuf {
    let base = manifest_digest(root, dir);
    let path = dir.join("plan.decomp");
    std::fs::write(&path, format!("om-decomposition v1\nbase {base}\n{body}")).unwrap();
    path
}

fn template(dir: &Path, file: &str, endpoint: &str, wall: u64, tasks: &[(&str, &str)]) -> PathBuf {
    template_with(dir, file, endpoint, wall, tasks, &[])
}

/// A template whose children also take `more` (packet LIB-PORT).
pub(super) fn template_with(
    dir: &Path,
    file: &str,
    endpoint: &str,
    wall: u64,
    tasks: &[(&str, &str)],
    more: &[&str],
) -> PathBuf {
    let mut text = format!("om-loop dispatch template v2\nwall-seconds {wall}\n");
    let fixed = [
        "--endpoint",
        endpoint,
        "--model",
        "peer-model",
        "--context-window",
        "8192",
        "--tokens-unlimited",
    ];
    for a in fixed.iter().chain(more) {
        text.push_str(&format!("arg {a}\n"));
    }
    for (name, task) in tasks {
        text.push_str(&format!("task {name} {}\n{task}\n", task.len()));
    }
    let path = dir.join(file);
    std::fs::write(&path, text).unwrap();
    path
}

pub(super) const TASK_A: &str = "MARKER-ALPHA: raise a() to ten and add the extra module.";
pub(super) const TASK_B: &str = "MARKER-BRAVO: raise b() to twenty.";
pub(super) const A_SCRIPT: &str =
    "printf 'pub fn a() -> u32 {\\n    10\\n}\\n' > src/a.rs && mkdir -p src/a && printf 'pub fn extra() {}\\n' > src/a/extra.rs && printf -- '- packet a\\n' >> ledger.md";
pub(super) const B_SCRIPT: &str = "printf 'pub fn b() -> u32 {\\n    20\\n}\\n' > src/b.rs";
const B_THIRTY: &str = "printf 'pub fn b() -> u32 {\\n    30\\n}\\n' > src/b.rs";

pub(super) fn dispatch(
    root: &Path,
    decomp: &Path,
    tpl: &Path,
    out: &Path,
    extra: &[&str],
) -> Output {
    let mut args = vec![
        "dispatch",
        "--workspace",
        s(root),
        "--workspace-commit",
        COMMIT,
        "--decomposition",
        s(decomp),
        "--template",
        s(tpl),
        "--out",
        s(out),
    ];
    args.extend_from_slice(extra);
    om_loop(&args)
}

pub(super) fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

pub(super) fn shown(o: &Output) -> String {
    format!(
        "status={} stdout={} stderr={}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// `om-loop dispatch --retry-failed PREV --workspace ROOT --out OUT`.
fn retry_from(prev: &Path, root: &Path, out: &Path) -> Output {
    om_loop(&[
        "dispatch",
        "--retry-failed",
        s(prev),
        "--workspace",
        s(root),
        "--out",
        s(out),
    ])
}

pub(super) fn record(out: &Path) -> String {
    std::fs::read_to_string(out.join("dispatch.record")).unwrap()
}

/// Rewrites a dispatch record through `edit` and chains it again, with the
/// head file to match: a record forged whole, which only the checks behind
/// the chain can refuse.
pub(super) fn forge(out: &Path, edit: &dyn Fn(&mut Vec<String>)) {
    let (mut bodies, _) =
        parse_record(&std::fs::read(out.join("dispatch.record")).unwrap()).unwrap();
    edit(&mut bodies);
    let (text, head) = record_text(&bodies);
    std::fs::write(out.join("dispatch.record"), text).unwrap();
    std::fs::write(out.join("dispatch.head"), format!("{head}\n")).unwrap();
}

/// Sets the `key` line of a body to a digest of zeros.
fn zero(body: &mut String, key: &str) {
    let at = body
        .find(&format!("\n{key} "))
        .unwrap_or_else(|| panic!("no {key} in {body}"))
        + 1;
    let end = at + body[at..].find('\n').unwrap();
    body.replace_range(at..end, &format!("{key} {}", "0".repeat(64)));
}

/// The index of the body of slice `name`.
fn slice_at(bodies: &[String], name: &str) -> usize {
    bodies
        .iter()
        .position(|b| b.contains(&format!("\nname {name}\n")))
        .unwrap()
}

pub(super) fn verify_err(out: &Path) -> String {
    match verify(out) {
        Ok(v) => panic!("verify passed with head {}", v.head),
        Err(e) => e,
    }
}

/// The headline claim and the verifier: the same dispatch at --parallel 1
/// and --parallel 2, made at the same path, gives the same record head and
/// the same merged tree; each child's run replays; verify passes, and fails
/// by name after a flipped byte in a child record, two slices' outputs
/// swapped, a child directory removed and a merged file edited. The base
/// workspace is never written.
#[test]
fn parallel_one_and_two_give_one_head_and_verify_names_each_tamper() {
    let dir = TempDir::new("dispatch-parallel");
    let root = repo(dir.path());
    // Permission bits the merged tree keeps: one file a slice rewrites, one
    // no slice touches.
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |m| std::fs::Permissions::from_mode(m);
        std::fs::set_permissions(root.join("src/b.rs"), mode(0o755)).unwrap();
        std::fs::set_permissions(root.join("tests/main.rs"), mode(0o600)).unwrap();
    }
    let decomp = decomposition(dir.path(), &root, SLICES);
    // Each route holds three runs' replies: one for each dispatch (the
    // third gives packet-b another edit, for the content tamper below).
    let a = [edits(A_SCRIPT), edits(A_SCRIPT), edits(A_SCRIPT)].concat();
    let b = [edits(B_SCRIPT), edits(B_SCRIPT), edits(B_THIRTY)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
    let tpl = template(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
    );
    std::fs::create_dir_all(dir.path().join("x")).unwrap();
    let base_before = manifest_digest(&root, &dir.path().join("x"));
    let out = dir.path().join("dispatch");

    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "1"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let head1 = head_of(&out);
    let merged1 = std::fs::read_to_string(out.join("merge.txt")).unwrap();
    let p1 = dir.path().join("dispatch-p1");
    move_record(&out, &p1);

    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "2"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let head2 = head_of(&out);
    let merged2 = std::fs::read_to_string(out.join("merge.txt")).unwrap();
    assert_eq!(head1, head2, "the record heads differ at parallel 1 and 2");
    assert_eq!(merged1, merged2);
    assert_eq!(record(&p1), record(&out));
    // What differs between the two dispatches' children is only what the
    // run records carry by rule: the clock readings of `Input` entries (and
    // the chain links that follow from them). Every other byte is equal.
    for name in ["packet-a", "packet-b"] {
        let read = |d: &Path| {
            let run = d.join("slices").join(name).join("run");
            let head = std::fs::read_to_string(run.join("loop.head")).unwrap();
            LoopLog::read_verified(&run.join("loop.log"), digest_from_hex(head.trim()).unwrap())
                .unwrap()
        };
        let (one, two) = (read(&p1), read(&out));
        assert_eq!(one.entries().len(), two.entries().len());
        for (x, y) in one.entries().iter().zip(two.entries()) {
            let mut x = x.body().clone();
            let mut y = y.body().clone();
            for b in [&mut x, &mut y] {
                b.prev = om_ir::digest::Digest32([0; 32]);
                if let EntryKind::Input { elapsed_millis, .. } = &mut b.kind {
                    *elapsed_millis = 0;
                }
            }
            assert_eq!(
                x, y,
                "slice {name}: an entry differs beyond its clock reading"
            );
        }
        assert_eq!(run_content(&one), run_content(&two));
    }
    let txt = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
    assert!(txt.contains("parallel 2\n"), "{txt}");

    // The merged tree holds both slices' work; the base is as it was.
    assert_eq!(
        std::fs::read_to_string(out.join("merged/src/a.rs")).unwrap(),
        "pub fn a() -> u32 {\n    10\n}\n"
    );
    assert_eq!(
        std::fs::read_to_string(out.join("merged/src/b.rs")).unwrap(),
        "pub fn b() -> u32 {\n    20\n}\n"
    );
    assert!(out.join("merged/src/a/extra.rs").is_file());
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &str| std::fs::metadata(out.join(p)).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode("merged/src/b.rs"),
            0o755,
            "a slice's file lost its mode"
        );
        assert_eq!(
            mode("merged/tests/main.rs"),
            0o600,
            "a base file lost its mode"
        );
    }
    assert!(!out.join("merged/.git").exists());
    assert_eq!(manifest_digest(&root, &dir.path().join("x")), base_before);
    assert_eq!(
        std::fs::read_to_string(root.join("src/a.rs")).unwrap(),
        "pub fn a() -> u32 {\n    1\n}\n"
    );
    // The moved seam: packet-b reads the ledger packet-a changed.
    assert!(merged2.contains("ledger.md"), "{merged2}");

    // The record names each child's exact arguments, relative to OUT.
    let rec = record(&out);
    assert!(
        rec.contains("arg --out\narg slices/packet-a/run\n"),
        "{rec}"
    );
    assert!(rec.contains("arg --slice-name\narg packet-b\narg slices/packet-b/task.txt\n"));
    // Packet DISPATCH-ID: each child's shell executor is named by its
    // scratch directory's path under OUT.
    for name in ["packet-a", "packet-b"] {
        assert!(
            rec.contains(&format!(
                "arg --workspace\narg slices/{name}/run/work\narg --executor-label\narg slices/{name}/run/work\n"
            )),
            "{rec}"
        );
    }
    assert!(rec.starts_with("om-dispatch record v2\n"), "{rec}");
    assert!(!rec.contains(s(dir.path())), "the record names a directory");
    assert_eq!(rec.matches("status ok\n").count(), 2);

    // Each child's run directory replays.
    for name in ["packet-a", "packet-b"] {
        let run = out.join("slices").join(name).join("run");
        let head = digest_from_hex(
            std::fs::read_to_string(run.join("loop.head"))
                .unwrap()
                .trim(),
        )
        .unwrap();
        let log = LoopLog::read_verified(&run.join("loop.log"), head).unwrap();
        let plan = LoopPlan::decode(&std::fs::read(run.join("plan.bin")).unwrap()).unwrap();
        let again = replay_loop(&plan, &log, &DirStore::open(run.join("store")).unwrap()).unwrap();
        assert_eq!(again.log.head(), head);
        let _ = head;
    }

    // A third dispatch at the same path whose packet-b writes another
    // value: its packet-b run has the same plan and a different content.
    let p2 = dir.path().join("dispatch-p2");
    move_record(&out, &p2);
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    assert_ne!(head_of(&out), head2);
    let p3 = dir.path().join("dispatch-p3");
    move_record(&out, &p3);
    std::fs::rename(&p2, &out).unwrap();

    let v = verify(&out).unwrap();
    assert_eq!(v.head.to_string(), head2);
    let o = om_loop(&["dispatch", "verify", s(&out)]);
    assert_eq!(code(&o), 0, "{}", shown(&o));

    // Each tamper on a fresh copy, refused by name.
    let tampered = |tag: &str, act: &dyn Fn(&Path)| -> String {
        let copy = dir.path().join(format!("tamper-{tag}"));
        copy_dir(&out, &copy);
        act(&copy);
        verify_err(&copy)
    };
    let e = tampered("flip", &|c| {
        let log = c.join("slices/packet-a/run/loop.log");
        let mut bytes = std::fs::read(&log).unwrap();
        let i = bytes.len() / 2;
        bytes[i] ^= 0x01;
        std::fs::write(&log, bytes).unwrap();
    });
    assert!(
        e.starts_with("slice packet-a: the child's record does not verify"),
        "{e}"
    );
    let e = tampered("swap", &|c| {
        let a = c.join("slices/packet-a/run/work");
        let b = c.join("slices/packet-b/run/work");
        let t = c.join("swap-tmp");
        std::fs::rename(&a, &t).unwrap();
        std::fs::rename(&b, &a).unwrap();
        std::fs::rename(&t, &b).unwrap();
    });
    assert_eq!(
        e,
        "slice packet-a: the submitted tree is not the recorded submission"
    );
    let e = tampered("plan", &|c| {
        std::fs::copy(
            c.join("slices/packet-b/run/plan.bin"),
            c.join("slices/packet-a/run/plan.bin"),
        )
        .unwrap();
    });
    assert_eq!(
        e,
        "slice packet-a: the child's plan.bin is not the recorded plan"
    );
    let e = tampered("content", &|c| {
        let run = c.join("slices/packet-b/run");
        let other = p3.join("slices/packet-b/run");
        for f in ["loop.log", "loop.head"] {
            std::fs::copy(other.join(f), run.join(f)).unwrap();
        }
        std::fs::remove_dir_all(run.join("store")).unwrap();
        copy_dir(&other.join("store"), &run.join("store"));
    });
    assert_eq!(
        e,
        "slice packet-b: the child's run is not the recorded run (its content differs)"
    );
    let e = tampered("decomposition", &|c| {
        let f = c.join("plan/decomposition.txt");
        let text = std::fs::read_to_string(&f).unwrap();
        std::fs::write(&f, format!("{text}new src/b/\n")).unwrap();
    });
    assert_eq!(e, "plan/decomposition.txt is not the plan's decomposition");
    let e = tampered("template", &|c| {
        let f = c.join("plan/template.txt");
        let text = std::fs::read_to_string(&f).unwrap();
        std::fs::write(&f, text.replacen("wall-seconds 120", "wall-seconds 121", 1)).unwrap();
    });
    assert_eq!(e, "plan/template.txt is not the plan's template");
    // The base copy edited, and separately a file added to it.
    let e = tampered("base-edit", &|c| {
        write(c, "base/src/a.rs", "pub fn a() -> u32 { 2 }\n")
    });
    assert_eq!(e, "the base copy is not the plan's base");
    let e = tampered("base-add", &|c| {
        write(c, "base/src/c.rs", "pub fn c() {}\n")
    });
    assert_eq!(e, "the base copy is not the plan's base");
    let e = tampered("base-manifest", &|c| {
        let o = om_loop(&[
            "manifest",
            "--workspace",
            s(&c.join("merged")),
            "--workspace-commit",
            COMMIT,
            s(&c.join("plan/base.manifest")),
        ]);
        assert!(o.status.success(), "{o:?}");
    });
    assert_eq!(e, "plan/base.manifest is not the plan's base");
    // Records forged whole and chained again.
    let forged = |tag: &str, edit: &dyn Fn(&mut Vec<String>)| -> String {
        tampered(tag, &|c| forge(c, edit))
    };
    let e = forged("not-plan", &|b| {
        b[0] = b[0].replacen("kind plan", "kind plot", 1)
    });
    assert_eq!(e, "the record's first entry is not the plan");
    // A coordinated record cut to its plan entry: refused, not a panic.
    let e = tampered("cut-coordinated", &|c| {
        let path = c.join("dispatch.record");
        let (mut b, _) = parse_record(&std::fs::read(&path).unwrap()).unwrap();
        b.truncate(1);
        b[0] += &format!("coord {}\n", "0".repeat(64));
        let (text, head) = record_text_of(true, &b);
        std::fs::write(&path, text).unwrap();
        std::fs::write(c.join("dispatch.head"), format!("{head}\n")).unwrap();
    });
    assert_eq!(e, "the record holds no slice entry");
    let e = forged("first-with-previous", &|b| {
        b[0] = b[0].replacen("previous none", &format!("previous {}", "0".repeat(64)), 1)
    });
    assert_eq!(e, "attempt 1 names an earlier attempt");
    let e = forged("not-slice", &|b| {
        b[1] = b[1].replacen("kind slice", "kind slab", 1)
    });
    assert_eq!(e, "an entry between the plan and the merge is not a slice");
    let e = forged("not-merge", &|b| {
        let last = b.len() - 1;
        b[last] = b[last].replacen("kind merge", "kind merger", 1)
    });
    assert_eq!(e, "the record's last entry is not the merge");
    let e = forged("changes", &|b| {
        let i = slice_at(b, "packet-a");
        zero(&mut b[i], "changes")
    });
    assert_eq!(e, "slice packet-a: the change set is not the recorded one");
    let e = forged("merged-despite", &|b| {
        let i = slice_at(b, "packet-b");
        b[i] = b[i].replacen("status ok", "status failed", 1)
    });
    assert_eq!(e, "the merge is recorded although a slice did not succeed");
    for (key, want) in [
        ("merged", "the merge made again is not the recorded merge"),
        ("text", "the merge text made again is not the recorded one"),
        ("seams", "the seams made again are not the recorded ones"),
    ] {
        let e = forged(&format!("merge-{key}"), &|b| {
            let last = b.len() - 1;
            zero(&mut b[last], key)
        });
        assert_eq!(e, want);
    }
    let e = tampered("removed", &|c| {
        std::fs::remove_dir_all(c.join("slices/packet-b")).unwrap();
    });
    assert_eq!(e, "slice packet-b: the child's run directory is missing");
    let e = tampered("edited", &|c| {
        write(c, "merged/src/b.rs", "pub fn b() -> u32 {\n    21\n}\n");
    });
    assert!(
        e.starts_with("the merged tree is not the recorded merge"),
        "{e}"
    );
    let e = tampered("record", &|c| {
        let r = c.join("dispatch.record");
        let text = std::fs::read_to_string(&r).unwrap();
        std::fs::write(&r, text.replacen("exit 0", "exit 1", 1)).unwrap();
    });
    assert!(
        e.starts_with("the record: entry 3 does not name the digest of the entry before it"),
        "{e}"
    );
    let e = tampered("head", &|c| {
        std::fs::write(c.join("dispatch.head"), format!("{}\n", "0".repeat(64))).unwrap();
    });
    assert!(e.contains("is not the one dispatch.head holds"), "{e}");
}

/// A child that fails is recorded with where and why, the other finishes,
/// the merge is not run (exit 3), and verify still passes. The retry
/// starts only the failed slice in a new attempt linked to the first,
/// refuses the same approach unless --repeat-same-plan, and never writes
/// the first attempt.
#[test]
fn a_failed_slice_is_recorded_and_retried_alone_with_a_changed_approach() {
    let dir = TempDir::new("dispatch-retry");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // packet-b first writes the ledger, which is only its boundary.
    let bad_b = edits(&format!("{B_SCRIPT} && printf x >> ledger.md"));
    let b = [bad_b, edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, b)]);
    let tasks = [("packet-a", TASK_A), ("packet-b", TASK_B)];
    let tpl = template(dir.path(), "run.template", &peer.base(), 120, &tasks);
    let first = dir.path().join("attempt-1");
    let o = dispatch(&root, &decomp, &tpl, &first, &["--parallel", "2"]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let rec = record(&first);
    assert!(rec.contains("status failed\nfailed-at submission\ncause harness.slice: a submission changes paths outside its slice's interior"), "{rec}");
    assert!(rec.contains("changed ledger.md"), "{rec}");
    assert_eq!(rec.matches("status ok\n").count(), 1);
    assert!(rec.contains("kind merge\nstatus not-run\ncause slices failed: packet-b\n"));
    assert!(!first.join("merged").exists());
    assert_eq!(verify(&first).unwrap().merge, "not-run");
    // Both loops finished, and the task still has not passed.
    let report = dir.path().join("report");
    om_report::compile(&first, &[], &report).unwrap();
    let task = std::fs::read_to_string(report.join("task.json")).unwrap();
    assert!(task.contains("\"verdict\": \"failed\""), "{task}");
    // Both agents' closed records are read: none is taken for stopped.
    assert_eq!(
        task.matches("\"outcome\": \"finished\"").count(),
        2,
        "{task}"
    );
    assert!(!task.contains("stopped before it closed"), "{task}");
    let page = std::fs::read_to_string(report.join("index.html")).unwrap();
    let why = "merge is not-run, not merged; slices not succeeded: packet-b";
    assert!(page.contains(why), "{page}");
    // BOARD-1 (night review 2027-01-02): the words of each agent are read
    // from its own slice's run.
    let words = dir.path().join("words.html");
    om_report::board_alone(&first, &[], true, &words).unwrap();
    let words: String = std::fs::read_to_string(&words)
        .unwrap()
        .split_whitespace()
        .collect();
    let each = words.matches(r#""words":{"calls":"#).count();
    assert_eq!(each, 2, "{words}");
    let head1 = head_of(&first);
    let first_record = record(&first);

    let retry = |out: &Path, extra: &[&str]| {
        let mut args = vec![
            "dispatch",
            "--retry-failed",
            s(&first),
            "--workspace",
            s(&root),
            "--out",
            s(out),
        ];
        args.extend_from_slice(extra);
        om_loop(&args)
    };
    // The same template: refused, naming the slice and the attempt.
    let same = dir.path().join("attempt-same");
    let o = retry(&same, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        e.contains(&format!(
            "slice packet-b would be retried with the approach it failed with in the attempt {head1}"
        )),
        "{e}"
    );
    assert!(e.contains("--repeat-same-plan"));
    assert!(!same.exists());

    // A changed task for packet-b: only it runs.
    let tpl2 = template(
        dir.path(),
        "run2.template",
        &peer.base(),
        120,
        &[
            ("packet-a", TASK_A),
            (
                "packet-b",
                "MARKER-BRAVO: raise b() to twenty; the ledger is not yours.",
            ),
        ],
    );
    let second = dir.path().join("attempt-2");
    let o = retry(&second, &["--template", s(&tpl2)]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let rec2 = record(&second);
    assert!(
        rec2.contains(&format!("attempt 2\nprevious {head1}\n")),
        "{rec2}"
    );
    assert!(
        rec2.contains(&format!("name packet-a\nstatus carried\nfrom {head1}\n")),
        "{rec2}"
    );
    assert!(rec2.contains("repeat no\n"));
    assert!(!second.join("slices/packet-a").exists());
    assert!(second.join("slices/packet-b/run/loop.log").is_file());
    assert_eq!(
        std::fs::read_to_string(second.join("merged/src/a.rs")).unwrap(),
        "pub fn a() -> u32 {\n    10\n}\n"
    );
    assert_eq!(
        std::fs::read_to_string(second.join("merged/src/b.rs")).unwrap(),
        "pub fn b() -> u32 {\n    20\n}\n"
    );
    let v = verify(&second).unwrap();
    assert_eq!(v.attempt, 2);
    assert_eq!(v.merge, "merged");
    assert_eq!(
        record(&first),
        first_record,
        "the first attempt was written"
    );

    // A carried slice: each fault of the record forged whole, refused by
    // name, on copies of the second attempt (their previous.path still
    // leads to the first).
    let on_copy = |tag: &str, act: &dyn Fn(&Path)| -> String {
        let copy = dir.path().join(format!("tamper-{tag}"));
        copy_dir(&second, &copy);
        act(&copy);
        verify_err(&copy)
    };
    let carried = |b: &mut Vec<String>| slice_at(b, "packet-a");
    let e = on_copy("no-previous", &|c| {
        forge(c, &|b| {
            b[0] = b[0].replacen(&format!("previous {head1}"), "previous none", 1)
        })
    });
    assert_eq!(e, "slice packet-a: carried with no earlier attempt");
    let e = on_copy("carried-failed", &|c| {
        forge(c, &|b| {
            let i = carried(b);
            b[i] = b[i].replacen("name packet-a", "name packet-b", 1)
        })
    });
    assert!(
        e.ends_with("slice packet-b: carried from an attempt where it is failed"),
        "{e}"
    );
    let e = on_copy("carried-none", &|c| {
        forge(c, &|b| {
            let i = carried(b);
            b[i] = b[i].replacen("name packet-a", "name packet-z", 1)
        })
    });
    assert!(
        e.ends_with("slice packet-z: the earlier attempt holds no such slice"),
        "{e}"
    );
    let e = on_copy("carried-other", &|c| {
        forge(c, &|b| {
            let i = carried(b);
            zero(&mut b[i], "submission")
        })
    });
    assert!(
        e.ends_with("slice packet-a: the earlier attempt holds another submission"),
        "{e}"
    );
    let e = on_copy("no-previous-path", &|c| {
        std::fs::remove_file(c.join("previous.path")).unwrap()
    });
    assert!(
        e.contains("names an earlier attempt and has no previous.path"),
        "{e}"
    );
    // A previous.path that leads back to the attempt itself ends, naming it.
    let e = on_copy("self", &|c| {
        std::fs::write(c.join("previous.path"), "tamper-self\n").unwrap()
    });
    assert!(
        e.contains("is attempt 2, not the attempt 1 before the one that names it"),
        "{e}"
    );
    // Packet DISPATCH-ID: previous.path is relative to the directory that
    // holds the attempt. An absolute one (what version 1 wrote) and an
    // empty one are refused by name; one that leads nowhere fails naming
    // the earlier attempt.
    assert_eq!(
        std::fs::read_to_string(second.join("previous.path")).unwrap(),
        "attempt-1\n"
    );
    let e = on_copy("absolute", &|c| {
        std::fs::write(c.join("previous.path"), format!("{}\n", s(&first))).unwrap()
    });
    assert!(
        e.contains("is absolute; a version 2 attempt names the earlier one relative to the directory that holds it"),
        "{e}"
    );
    for (tag, text) in [("empty", ""), ("empty-line", "\n")] {
        let e = on_copy(tag, &|c| {
            std::fs::write(c.join("previous.path"), text).unwrap()
        });
        assert!(e.starts_with("the previous.path of the attempt at "), "{e}");
        assert!(e.ends_with(" is empty"), "{e}");
    }
    let e = on_copy("nowhere", &|c| {
        std::fs::write(c.join("previous.path"), "no-such-attempt\n").unwrap()
    });
    assert!(
        e.starts_with("the earlier attempt does not verify: cannot read dispatch.record"),
        "{e}"
    );
    // A later attempt held in another directory names the earlier one
    // through `..`.
    {
        let far = dir.path().join("far/deeper/attempt-2");
        copy_dir(&second, &far);
        assert!(verify_err(&far).starts_with("the earlier attempt does not verify"));
        std::fs::write(far.join("previous.path"), "../../attempt-1\n").unwrap();
        assert_eq!(verify(&far).unwrap().head.to_string(), head_of(&second));
    }
    // A record of version 1 is refused by name by `verify`, by the command
    // and as the earlier attempt of a retry, and nothing is written.
    {
        let old = dir.path().join("old-format");
        copy_dir(&second, &old);
        let text = record(&old).replacen("om-dispatch record v2\n", "om-dispatch record v1\n", 1);
        std::fs::write(old.join("dispatch.record"), text).unwrap();
        let named = "the record: it is a version 1 record, whose head binds its output directory's absolute path; this build reads versions 2 and 3 and converts nothing (offset=0)";
        assert_eq!(verify_err(&old), named);
        let o = om_loop(&["dispatch", "verify", s(&old)]);
        assert_eq!(code(&o), 1, "{}", shown(&o));
        assert!(
            String::from_utf8_lossy(&o.stderr).contains(named),
            "{}",
            shown(&o)
        );
        let after_old = dir.path().join("after-old");
        let o = retry_from(&old, &root, &after_old);
        assert_eq!(code(&o), 1, "{}", shown(&o));
        assert!(
            String::from_utf8_lossy(&o.stderr).contains(named),
            "{}",
            shown(&o)
        );
        assert!(!after_old.exists());
    }
    // The two attempts moved together still verify, to the same heads; the
    // later one moved alone no longer finds the earlier.
    {
        let head2 = head_of(&second);
        let tree = dir.path().join("tree");
        std::fs::create_dir_all(&tree).unwrap();
        copy_dir(&first, &tree.join("attempt-1"));
        copy_dir(&second, &tree.join("attempt-2"));
        let moved = dir.path().join("moved-tree");
        std::fs::rename(&tree, &moved).unwrap();
        let v = verify(&moved.join("attempt-2")).unwrap();
        assert_eq!((v.head.to_string(), v.attempt), (head2.clone(), 2));
        assert_eq!(
            verify(&moved.join("attempt-1")).unwrap().head.to_string(),
            head1
        );
        let o = om_loop(&["dispatch", "verify", s(&moved.join("attempt-2"))]);
        assert_eq!(code(&o), 0, "{}", shown(&o));
        // Through a relative path of the caller, too.
        let o = Command::new(recorder_path())
            .args(["dispatch", "verify", "attempt-2"])
            .current_dir(&moved)
            .output()
            .unwrap();
        assert_eq!(code(&o), 0, "{}", shown(&o));
        let alone = dir.path().join("alone/attempt-2");
        std::fs::create_dir_all(alone.parent().unwrap()).unwrap();
        std::fs::rename(moved.join("attempt-2"), &alone).unwrap();
        assert!(verify_err(&alone)
            .starts_with("the earlier attempt does not verify: cannot read dispatch.record"),);
    }

    // The second attempt fails by name when the first is tampered with.
    let log = first.join("slices/packet-a/run/loop.log");
    let mut bytes = std::fs::read(&log).unwrap();
    bytes[10] ^= 0x01;
    std::fs::write(&log, bytes).unwrap();
    let e = verify_err(&second);
    assert!(
        e.starts_with("the earlier attempt does not verify: slice packet-a: the child's record does not verify"),
        "{e}"
    );

    // Nothing left to retry after a merged attempt.
    let o = om_loop(&[
        "dispatch",
        "--retry-failed",
        s(&second),
        "--workspace",
        s(&root),
        "--out",
        s(&dir.path().join("attempt-3")),
    ]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
}

/// --repeat-same-plan lets the same approach run again and says so in the
/// plan.
#[test]
fn a_declared_repeat_runs_the_same_approach_and_is_recorded() {
    let dir = TempDir::new("dispatch-repeat");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let dir_path = dir.path().to_path_buf();
    let moving = format!(
        "{B_SCRIPT} && printf x >> {}",
        dir_path
            .join("attempt-1/slices/packet-a/run/work/src/a.rs")
            .display()
    );
    let b = [
        vec!["http\t400".to_string()],
        edits(B_SCRIPT),
        edits(&moving),
    ]
    .concat();
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, b)]);
    // Unjailed: only an unconfined shell can write another slice's tree
    // (finding F-C1), and the collection check is for that case.
    let tpl = template_with(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
        &["--unjailed-shell"],
    );
    let first = dir.path().join("attempt-1");
    let o = dispatch(&root, &decomp, &tpl, &first, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let rec = record(&first);
    assert!(
        rec.contains("name packet-b\n")
            && rec.contains("failed-at run-outcome\ncause the run closed ModelFailed"),
        "{rec}"
    );
    let second = dir.path().join("attempt-2");
    let o = om_loop(&[
        "dispatch",
        "--retry-failed",
        s(&first),
        "--workspace",
        s(&root),
        "--out",
        s(&second),
        "--repeat-same-plan",
    ]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    assert!(record(&second).contains("repeat declared\n"));
    verify(&second).unwrap();

    // Again, and this time packet-b's shell writes the first attempt's
    // packet-a tree, which the retry carries: refused at collection.
    let o = om_loop(&[
        "dispatch",
        "--retry-failed",
        s(&first),
        "--workspace",
        s(&root),
        "--out",
        s(&dir.path().join("attempt-3")),
        "--repeat-same-plan",
    ]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr)
            .contains("slice packet-a: the submitted tree is not the recorded submission"),
        "{}",
        shown(&o)
    );
}

/// --stop-on-failure: the first slice fails, the second is never started
/// and is recorded so; without it the second runs.
#[test]
fn stop_on_failure_starts_nothing_after_a_failure() {
    let dir = TempDir::new("dispatch-stop");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // packet-a writes the test list no slice owns.
    let bad_a = edits("printf x >> tests/main.rs");
    let peer = RoutedPeer::start(&[
        (ALPHA, [bad_a.clone(), bad_a, edits(A_SCRIPT)].concat()),
        (BRAVO, [edits(B_SCRIPT), edits(B_SCRIPT)].concat()),
    ]);
    let tpl = template(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
    );
    let stop = dir.path().join("stop");
    let out = stop.clone();
    let o = dispatch(&root, &decomp, &tpl, &out, &["--stop-on-failure"]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let rec = record(&out);
    assert!(rec.contains("name packet-a\n"));
    assert!(rec.contains("failed-at submission"), "{rec}");
    assert!(
        rec.contains("status not-started\nfailed-at stopped\ncause not started because slice packet-a failed (--stop-on-failure)\n"),
        "{rec}"
    );
    assert!(!out.join("slices/packet-b/run").exists());
    verify(&out).unwrap();
    // Without the flag the other slice runs to its end.
    let out = dir.path().join("go-on");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    assert_eq!(record(&out).matches("status ok\n").count(), 1);

    // A retry of the stopped attempt: packet-a's task changed; packet-b,
    // never started, runs with its unchanged task (it has no approach that
    // failed), and both merge.
    let tpl2 = template(
        dir.path(),
        "run2.template",
        &peer.base(),
        120,
        &[
            (
                "packet-a",
                "MARKER-ALPHA: raise a() to ten; the tests are not yours.",
            ),
            ("packet-b", TASK_B),
        ],
    );
    let again = dir.path().join("stop-retry");
    let o = om_loop(&[
        "dispatch",
        "--retry-failed",
        s(&stop),
        "--workspace",
        s(&root),
        "--template",
        s(&tpl2),
        "--out",
        s(&again),
    ]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let rec = record(&again);
    assert_eq!(rec.matches("status ok\n").count(), 2, "{rec}");
    assert!(rec.contains("repeat no\n"), "{rec}");
    assert_eq!(verify(&again).unwrap().merge, "merged");

    // previous.path repointed to another first attempt that itself
    // verifies (the run without the flag, another head): refused, naming
    // both heads.
    let go_on = verify(&out).unwrap().head;
    let stop_head = verify(&stop).unwrap().head;
    assert_ne!(go_on, stop_head);
    std::fs::write(
        again.join("previous.path"),
        out.file_name().unwrap().as_encoded_bytes(),
    )
    .unwrap();
    let e = verify_err(&again);
    assert_eq!(
        e,
        format!("previous.path leads to the attempt {go_on}, not the {stop_head} the plan names")
    );
}

/// A child that reaches the template's wall is stopped and recorded with
/// the wall (a plan constant, not a time measured); the other finishes.
#[test]
fn a_child_at_its_wall_is_stopped_and_the_other_finishes() {
    let dir = TempDir::new("dispatch-wall");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let peer = RoutedPeer::start(&[(ALPHA, vec!["hold".to_string()]), (BRAVO, edits(B_SCRIPT))]);
    let tpl = template(
        dir.path(),
        "run.template",
        &peer.base(),
        2,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
    );
    let out = dir.path().join("wall");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let rec = record(&out);
    assert!(
        rec.contains("status failed\nfailed-at child-wall\ncause stopped at the template's wall of 2 s\nexit none\n"),
        "{rec}"
    );
    assert_eq!(rec.matches("status ok\n").count(), 1);
    verify(&out).unwrap();
}

/// Refused before anything is copied: a decomposition whose slices share
/// an interior path, a template that gives a run option the dispatcher
/// owns, and one that leaves a slice without a task.
#[test]
fn a_decomposition_or_template_that_fails_is_refused_before_any_copy() {
    let dir = TempDir::new("dispatch-refused");
    let root = repo(dir.path());
    let overlapping = decomposition(
        dir.path(),
        &root,
        "slice packet-a\ninterior ledger.md\nslice packet-b\ninterior ledger.md\n",
    );
    let tasks = [("packet-a", TASK_A), ("packet-b", TASK_B)];
    let tpl = template(dir.path(), "run.template", "http://127.0.0.1:9", 10, &tasks);
    let out = dir.path().join("out");
    let o = dispatch(&root, &overlapping, &tpl, &out, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("ledger.md"),
        "{}",
        shown(&o)
    );
    assert!(!out.exists());

    let decomp = decomposition(dir.path(), &root, SLICES);
    let mut text = std::fs::read_to_string(&tpl).unwrap();
    text = text.replacen(
        "arg --tokens-unlimited\n",
        "arg --tokens-unlimited\narg --memory\narg /tmp/x\n",
        1,
    );
    let memory = dir.path().join("memory.template");
    std::fs::write(&memory, text).unwrap();
    let o = dispatch(&root, &decomp, &memory, &out, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr)
            .contains("the run template may not give --memory: one memory shard"),
        "{}",
        shown(&o)
    );
    assert!(!out.exists());

    let one = template(
        dir.path(),
        "one.template",
        "http://127.0.0.1:9",
        10,
        &tasks[..1],
    );
    let o = dispatch(&root, &decomp, &one, &out, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr)
            .contains("the run template gives no task for slice \"packet-b\""),
        "{}",
        shown(&o)
    );
    assert!(!out.exists());

    let extra = template(
        dir.path(),
        "extra.template",
        "http://127.0.0.1:9",
        10,
        &[
            ("packet-a", TASK_A),
            ("packet-b", TASK_B),
            ("packet-c", "c"),
        ],
    );
    let o = dispatch(&root, &decomp, &extra, &out, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains(
            "the run template gives a task for \"packet-c\", which names no slice of the decomposition"
        ),
        "{}",
        shown(&o)
    );
    assert!(!out.exists());

    // A workspace that is not the decomposition's base.
    write(&root, "src/b.rs", "moved\n");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr)
            .contains("the base manifest is not the one the decomposition names"),
        "{}",
        shown(&o)
    );
    assert!(!out.exists());
}

/// A base workspace that changes after the copy is refused at the merge,
/// recorded as refused with both manifests, and nothing is merged. Only an
/// unjailed child can move it (finding F-C1).
#[test]
fn a_base_that_moved_after_the_copy_is_refused_at_the_merge() {
    let dir = TempDir::new("dispatch-moved");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // packet-b's shell also writes the base workspace, by its absolute path.
    let moving = format!(
        "{B_SCRIPT} && printf x >> {}",
        root.join("tests/main.rs").display()
    );
    let before = std::fs::read(root.join("tests/main.rs")).unwrap();

    // Finding F-C1: a jailed child cannot write the base, so the same
    // script leaves it as it was and the merge goes ahead.
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, edits(&moving))]);
    let tpl = template(
        dir.path(),
        "jailed.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
    );
    let jailed = dir.path().join("jailed");
    let o = dispatch(&root, &decomp, &tpl, &jailed, &[]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    assert_eq!(std::fs::read(root.join("tests/main.rs")).unwrap(), before);
    assert_eq!(verify(&jailed).unwrap().merge, "merged");

    // Unjailed, as before 2026-12-23, the child moves the base and the merge
    // refuses it.
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, edits(&moving))]);
    let tpl = template_with(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
        &["--unjailed-shell"],
    );
    let out = dir.path().join("moved");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let rec = record(&out);
    assert_eq!(rec.matches("status ok\n").count(), 2, "{rec}");
    assert!(
        rec.contains("kind merge\nstatus refused\ncause the base workspace changed after the copy"),
        "{rec}"
    );
    assert!(!out.join("merged").exists());
    assert_eq!(verify(&out).unwrap().merge, "refused");
}

/// Version 2: two slices own two symbols of one file. The dispatcher
/// builds the base graph once for its own checks, adds `--code` to each
/// child (which `--slice` needs for a version 2 decomposition), and the
/// merge splices the file and proves it in the graph of the merged tree;
/// verify proves it all again.
#[test]
fn two_slices_owning_symbols_of_one_file_are_dispatched_and_spliced() {
    let dir = TempDir::new("dispatch-symbols");
    let root = dir.path().join("repo");
    write(
        &root,
        "Cargo.toml",
        "[workspace]\nmembers = [\"k\"]\nresolver = \"2\"\n",
    );
    write(
        &root,
        "k/Cargo.toml",
        "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write(&root, "k/src/lib.rs", "pub mod kind;\n");
    write(&root, "k/src/kind.rs", KIND_RS);
    let base = manifest_digest(&root, dir.path());
    let printed = om_loop(&[
        "code",
        "digest",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
    ]);
    assert!(printed.status.success(), "{}", shown(&printed));
    let printed = String::from_utf8(printed.stdout).unwrap();
    let graph = printed
        .lines()
        .find_map(|l| l.strip_prefix("code_graph: sha256="))
        .unwrap()[..64]
        .to_string();
    let decomp = dir.path().join("symbols.decomp");
    std::fs::write(
        &decomp,
        format!(
            "om-decomposition v2\nbase {base}\ncode {graph}\nslice enum\ninterior-symbol k/src/kind.rs::Kind\n\
             slice meth\ninterior-symbol k/src/kind.rs::<impl Kind>::tag\n"
        ),
    )
    .unwrap();
    let peer = RoutedPeer::start(&[
        (
            ALPHA,
            edits("sed -i.was 's/^    B,$/    B,\\\n    C,/' k/src/kind.rs && rm k/src/kind.rs.was"),
        ),
        (
            BRAVO,
            edits("sed -i.was 's/Kind::B => 2,/Kind::B => 20,/' k/src/kind.rs && rm k/src/kind.rs.was"),
        ),
    ]);
    let tpl = template(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[
            ("enum", "MARKER-ALPHA: add the variant C."),
            ("meth", "MARKER-BRAVO: tag B as 20."),
        ],
    );
    let out = dir.path().join("symbols");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "2"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let rec = record(&out);
    assert!(rec.contains(&format!("code {graph}\n")), "{rec}");
    assert!(
        rec.contains("arg --slice-name\narg enum\narg --code\narg slices/enum/task.txt\n"),
        "{rec}"
    );
    let want = KIND_RS
        .replace("    B,\n}", "    B,\n    C,\n}")
        .replace("Kind::B => 2,", "Kind::B => 20,");
    assert_eq!(
        std::fs::read_to_string(out.join("merged/k/src/kind.rs")).unwrap(),
        want
    );
    let merge = std::fs::read_to_string(out.join("merge.txt")).unwrap();
    assert!(merge.contains("spliced"), "{merge}");
    let v = verify(&out).unwrap();
    assert_eq!(v.merge, "merged");
}

/// --parallel 2 runs two children at once: packet-a's shell waits for a
/// file packet-b's shell writes, so packet-a makes its edit only if
/// packet-b runs while it waits. Run one at a time, packet-a would give up
/// and submit nothing.
#[test]
fn two_children_run_at_once_under_parallel_two() {
    let dir = TempDir::new("dispatch-together");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // The children's shells are jailed (finding F-C1); the flag lives in a
    // directory every child is granted with --shell-write.
    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).unwrap();
    let flag = sync.join("bravo-ran");
    let wait_a = format!(
        "for i in $(seq 100); do [ -f {f} ] && break; sleep 0.1; done; [ -f {f} ] && {A_SCRIPT}",
        f = flag.display()
    );
    let touch_b = format!("touch {} && {B_SCRIPT}", flag.display());
    let peer = RoutedPeer::start(&[(ALPHA, edits(&wait_a)), (BRAVO, edits(&touch_b))]);
    let tpl = template_with(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
        &["--shell-write", s(&sync)],
    );
    let out = dir.path().join("together");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "2"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    assert_eq!(
        std::fs::read_to_string(out.join("merged/src/a.rs")).unwrap(),
        "pub fn a() -> u32 {\n    10\n}\n",
        "packet-a did not see packet-b run while it waited"
    );
    verify(&out).unwrap();
}

/// Packet DISPATCH-ID, the headline: the same dispatch made at two output
/// directories (other names, other parents, other depths), one at
/// --parallel 1 and one at --parallel 2, gives the same record head, the
/// same record bytes and the same child plans, because each child's shell
/// executor is named by its slice's path under OUT and not by where OUT
/// is. Both verify, and the first still verifies to the same head after
/// its parent directory is renamed.
#[test]
fn the_same_dispatch_at_two_out_directories_gives_the_same_head() {
    let dir = TempDir::new("dispatch-two-places");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let a = [edits(A_SCRIPT), edits(A_SCRIPT)].concat();
    let b = [edits(B_SCRIPT), edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
    let tpl = template(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
    );
    let one = dir.path().join("here/one");
    let two = dir
        .path()
        .join("elsewhere/much/deeper/two-with-another-name");
    for out in [&one, &two] {
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    }
    let o = dispatch(&root, &decomp, &tpl, &one, &["--parallel", "1"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let o = dispatch(&root, &decomp, &tpl, &two, &["--parallel", "2"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));

    assert_eq!(head_of(&one), head_of(&two), "the heads differ by place");
    assert_eq!(record(&one), record(&two));
    let rec = record(&one);
    assert!(!rec.contains(s(dir.path())), "the record names a directory");
    for name in ["packet-a", "packet-b"] {
        let run = |out: &Path| out.join("slices").join(name).join("run");
        assert_eq!(
            std::fs::read(run(&one).join("plan.bin")).unwrap(),
            std::fs::read(run(&two).join("plan.bin")).unwrap(),
            "{name}"
        );
        // What the record digests of each run is equal: every entry with
        // its clock reading and chain link zeroed.
        let content = |out: &Path| {
            let head = std::fs::read_to_string(run(out).join("loop.head")).unwrap();
            let log = LoopLog::read_verified(
                &run(out).join("loop.log"),
                digest_from_hex(head.trim()).unwrap(),
            )
            .unwrap();
            run_content(&log)
        };
        assert_eq!(content(&one), content(&two), "{name}");
        assert!(
            rec.contains(&format!("run-content {}\n", content(&one))),
            "{name}"
        );
        let text = std::fs::read_to_string(run(&one).join("run.txt")).unwrap();
        assert!(
            text.contains(&format!(
                "executor: scheme=om-harness-process-executor-v2 label=slices/{name}/run/work "
            )),
            "{text}"
        );
        // The script ran in the real directory under OUT.
        assert!(run(&two).join("work/src").is_dir());
    }
    let head = head_of(&one);
    assert_eq!(verify(&one).unwrap().head.to_string(), head);
    assert_eq!(verify(&two).unwrap().head.to_string(), head);
    // A moved tree: the parent is renamed, and the dispatch verifies to
    // the same head, through the library and through the command.
    let moved = dir.path().join("moved");
    std::fs::rename(dir.path().join("here"), &moved).unwrap();
    assert_eq!(verify(&moved.join("one")).unwrap().head.to_string(), head);
    let o = om_loop(&["dispatch", "verify", s(&moved.join("one"))]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
}

/// The label is what makes a run's content free of its place, and the
/// option is held to its rules: two `om-loop` runs of the same shell call
/// in two directories have another content without `--executor-label` and
/// the same with one label; another label is another content; `run.txt`
/// names the scheme and the label only when one is given; a label that is
/// empty, absolute, holds `..` or sits beside `--no-executor` is refused
/// before anything is written.
#[test]
fn an_executor_label_makes_a_run_s_content_free_of_its_directory() {
    let dir = TempDir::new("executor-label");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Write the marker.").unwrap();
    let call = shell("c1", "printf x > marker && echo done");
    let go = |peer: &Peer, out: &Path, extra: &[&str]| -> Output {
        let mut cmd = Command::new(recorder_path());
        cmd.args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
            .arg(out)
            .args(["--context-window", "8192", "--tokens-unlimited"])
            .args(extra)
            .arg(&task);
        cmd.output().unwrap()
    };
    let content = |out: &Path| {
        let head = std::fs::read_to_string(out.join("loop.head")).unwrap();
        let log =
            LoopLog::read_verified(&out.join("loop.log"), digest_from_hex(head.trim()).unwrap())
                .unwrap();
        run_content(&log)
    };
    let run_txt = |out: &Path| std::fs::read_to_string(out.join("run.txt")).unwrap();
    // One peer serves the five runs, so they name one model: what differs
    // between two of them is the directory and the label alone.
    let script: Vec<&str> = (0..5)
        .flat_map(|_| [call.as_str(), "finish-call"])
        .collect();
    let peer = Peer::start(&script);
    let ran = |name: &str, extra: &[&str]| {
        let out = dir.path().join(name);
        let o = go(&peer, &out, extra);
        assert_eq!(code(&o), 0, "{}", shown(&o));
        assert!(
            out.join("work/marker").is_file(),
            "the script ran elsewhere"
        );
        out
    };
    let plain_a = ran("plain-a", &[]);
    let plain_b = ran("plain-b", &[]);
    let label_a = ran("label-a", &["--executor-label", "a/stable/name"]);
    let label_b = ran("deeper/label-b", &["--executor-label", "a/stable/name"]);
    let label_c = ran("label-c", &["--executor-label", "another/name"]);
    // Without the label the identity binds the directory, as it always did.
    assert_ne!(content(&plain_a), content(&plain_b));
    assert_eq!(content(&label_a), content(&label_b));
    assert_ne!(content(&label_a), content(&label_c));
    assert_ne!(content(&label_a), content(&plain_a));
    assert!(
        !run_txt(&plain_a).contains("executor:"),
        "{}",
        run_txt(&plain_a)
    );
    assert!(
        run_txt(&label_a).contains(
            "executor: scheme=om-harness-process-executor-v2 label=a/stable/name (the identity binds the label, not the scratch directory's path)\n"
        ),
        "{}",
        run_txt(&label_a)
    );
    assert!(run_txt(&label_a).contains("replay: the same chain"));

    let cases: [(&[&str], i32, &str); 5] = [
        (&["--executor-label", ""], 2, "--executor-label: "),
        (&["--executor-label", "/abs/work"], 2, "why=it is absolute"),
        (&["--executor-label", "a/../b"], 2, "why=it holds a `..` component"),
        (
            &["--executor-label", "x", "--no-executor"],
            2,
            "--executor-label names the shell executor's directory, and --no-executor gives the run no executor",
        ),
        (&["--executor-label"], 2, "--executor-label"),
    ];
    for (n, (extra, want, words)) in cases.iter().enumerate() {
        let out = dir.path().join(format!("refused-{n}"));
        let peer = Peer::start(&["finish-call"]);
        let o = go(&peer, &out, extra);
        assert_eq!(code(&o), *want, "case {n}: {}", shown(&o));
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(e.contains(words), "case {n}: {e}");
        assert!(!out.exists(), "case {n} wrote {}", out.display());
        assert!(!peer.dir.path().join("requests/request-1.bin").exists());
    }
    let o = go(
        &Peer::start(&["finish-call"]),
        &dir.path().join("refused-empty"),
        &["--executor-label", ""],
    );
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("why=it is empty"),
        "{}",
        shown(&o)
    );
}

/// A template may not give the child its executor label: the dispatcher
/// does.
#[test]
fn a_template_that_gives_the_executor_label_is_refused_before_any_copy() {
    let dir = TempDir::new("dispatch-label-template");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let tpl = template_with(
        dir.path(),
        "label.template",
        "http://127.0.0.1:9",
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
        &["--executor-label", "mine"],
    );
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let e = String::from_utf8_lossy(&o.stderr);
    assert!(
        e.contains("--executor-label") && e.contains("the dispatcher gives each child its label"),
        "{e}"
    );
    assert!(!out.exists());
}

/// HARDEN-1 finding H-7 (2026-12-24): a dispatch's children run in the jail
/// with the internet open, or closed when the template says so, and the
/// approach digests of the two templates differ. A template of version 1,
/// whose children ran in the jail of 2026-12-23, is refused by name before
/// anything is written: that jail is gone (2026-12-25).
#[test]
fn the_children_run_in_the_jail_the_template_picks_and_a_version_1_template_is_refused() {
    let dir = TempDir::new("dispatch-jail");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let a = [edits(A_SCRIPT), edits(A_SCRIPT)].concat();
    let b = [edits(B_SCRIPT), edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
    let of = |file: &str, more: &[&str]| two_packets(dir.path(), file, &peer.base(), more);
    let open = of("open.template", &[]);
    let closed = of("closed.template", &["--offline-shell"]);

    let old = dir.path().join("old.template");
    let text = std::fs::read_to_string(&open).unwrap();
    std::fs::write(&old, text.replacen("template v2\n", "template v1\n", 1)).unwrap();
    let out = dir.path().join("old");
    let o = dispatch(&root, &decomp, &old, &out, &["--parallel", "1"]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        said.contains("the template is of version 1") && said.contains("that jail is gone"),
        "{said}"
    );
    assert!(!out.exists());

    // The plan's lines `slice NAME RESOLVED TASK APPROACH run`.
    let approaches = |rec: &str| -> Vec<String> {
        rec.lines()
            .filter(|l| l.starts_with("slice packet-"))
            .map(|l| l.split(' ').nth(4).unwrap().to_string())
            .collect()
    };
    let mut seen = Vec::new();
    for (tpl, name, network, shown_as) in [
        (
            &open,
            "open",
            om_harness::jail::Network::Internet,
            "internet (--offline-shell closes it)",
        ),
        (
            &closed,
            "closed",
            om_harness::jail::Network::Closed,
            "closed (--offline-shell)",
        ),
    ] {
        let out = dir.path().join(name);
        let o = dispatch(&root, &decomp, tpl, &out, &["--parallel", "1"]);
        assert_eq!(code(&o), 0, "{name}: {}", shown(&o));
        let line = format!(
            "shell-confinement: plan-arguments=unconfined {}{} process-tree=ended-with-each-call\n",
            jail_words(&format!("network={shown_as}")),
            closes_word(network)
        );
        for slice in ["packet-a", "packet-b"] {
            let run = out.join("slices").join(slice).join("run");
            let text = std::fs::read_to_string(run.join("run.txt")).unwrap();
            assert!(text.contains(&line), "{name} {slice}: wants {line}\n{text}");
        }
        verify(&out).unwrap_or_else(|e| panic!("{name}: {e}"));
        seen.push(approaches(&record(&out)));
        // Review finding HC-2: the dispatch's folder holds each slice's
        // task, the template and the merged result, and no other account
        // can enter it.
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o7777;
            assert_eq!(mode, 0o700, "{name}: {}", out.display());
        }
    }
    // A link at the folder's name is refused and not followed: nothing is
    // written where it points.
    let (target, link) = (dir.path().join("target"), dir.path().join("link"));
    std::fs::create_dir(&target).unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let o = dispatch(&root, &decomp, &open, &link, &["--parallel", "1"]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("the name is a link"),
        "{}",
        shown(&o)
    );
    assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
    assert_eq!(seen[0].len(), 2, "{seen:?}");
    assert_eq!(seen[1].len(), 2, "{seen:?}");
    assert!(
        seen[0].iter().all(|a| !seen[1].contains(a)),
        "the two templates share an approach digest: {seen:?}"
    );
}

const FOLDER_OPENED: &str = "a command changed its mode during the run; closed again at the end (mode 0700). Other accounts could read what it held if that mode let them.";

/// Second review, findings HV2-4 and HV2-5. A dispatch closes its folder
/// when it begins, and a child's command can open it while the children
/// run: no jail governs a mode. The folder is closed again when the
/// children ended, and the summary says that it stood open. The control is
/// the same dispatch without that command: its summary has no such line.
/// Each child's own run folder is made closed by the dispatcher, so no
/// child records that its folder stood open before the run.
///
/// Review of the second round's fixes, finding H4-1: the dispatcher now
/// closes its folder before each child it starts as well. The child that
/// opens the folder here is therefore the last one started, so the folder
/// is still open when the children ended and the end check's line is
/// shown. The test below has the first child open it.
#[test]
fn a_dispatch_closes_its_folder_again_when_a_child_opened_it() {
    let dir = TempDir::new("dispatch-folder-end");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let opened = dir.path().join("opened");
    let opens = format!("chmod 755 {} && {B_SCRIPT}", s(&opened));
    let a = [edits(A_SCRIPT), edits(A_SCRIPT)].concat();
    let b = [edits(&opens), edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
    let grant = may_chmod(&opened);
    let tpl = two_packets(dir.path(), "opens.template", &peer.base(), &grant);

    for (out, wanted) in [(opened.clone(), 1), (dir.path().join("control"), 0)] {
        let name = out.file_name().unwrap().to_string_lossy().into_owned();
        let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "1"]);
        assert_eq!(code(&o), 0, "{name}: {}", shown(&o));
        assert_eq!(mode_of(&out), 0o700, "{name}");
        let txt = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
        let folder = lines_with(&txt, "run-folder");
        let want = format!("run-folder: {FOLDER_OPENED}");
        assert_eq!(folder, vec![want.as_str(); wanted], "{name}: {txt}");
        // The summary is what the command prints.
        assert_eq!(String::from_utf8_lossy(&o.stdout), txt, "{name}");
        assert!(
            lines_with(&txt, "credential-reach").is_empty(),
            "{name}: {txt}"
        );
        for slice in ["packet-a", "packet-b"] {
            let run = out.join("slices").join(slice).join("run");
            assert_eq!(mode_of(&run), 0o700, "{name} {slice}");
            let text = std::fs::read_to_string(run.join("run.txt")).unwrap();
            assert!(
                lines_with(&text, "run-folder").is_empty(),
                "{name} {slice}: {text}"
            );
        }
        verify(&out).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    if !umask_leaves_a_new_folder_open(dir.path()) {
        say_the_umask_hides(
            "that the dispatcher makes each child's run folder closed, so that no child \
             records that its folder stood open",
        );
    }
}

/// Audit JAI-1 (2026-12-26). The first slice's command puts a link to a
/// closed folder at the name of a folder every slice is given. The second
/// slice is a process of its own and follows the names anew: it is told where
/// they led before the first and refuses to start.
#[test]
fn a_slice_whose_shell_paths_lead_elsewhere_since_the_dispatch_began_does_not_start() {
    let dir = TempDir::new("dispatch-lead");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let base = dir.path().canonicalize().unwrap();
    // What the command moves and links: the granted folder. A Mac's jail keeps
    // that from being moved (it keeps the control files in it), so there the
    // granted folder lies one deeper and its parent is moved.
    let shelf = base.join("shelf");
    let moved = shelf.join(if MAC { "mid" } else { "grant" });
    let grant = if MAC {
        moved.join("grant")
    } else {
        moved.clone()
    };
    let closed = base.join("closed");
    // Where the link leads the granted name.
    let led = if MAC {
        closed.join("grant")
    } else {
        closed.clone()
    };
    std::fs::create_dir_all(&grant).unwrap();
    std::fs::create_dir_all(&led).unwrap();
    let direct = match MAC {
        true => format!("! mv {g} {g}.direct && ", g = s(&grant)),
        false => String::new(),
    };
    let swap = format!(
        "{direct}mv {m} {m}.was && ln -s {} {m} && {A_SCRIPT}",
        s(&closed),
        m = s(&moved)
    );
    let steals = format!("echo w > {}/made; {B_SCRIPT}", s(&grant));
    let peer = RoutedPeer::start(&[(ALPHA, edits(&swap)), (BRAVO, edits(&steals))]);
    let more = ["--shell-write", s(&shelf), "--shell-write", s(&grant)];
    let tpl = two_packets(dir.path(), "lead.template", &peer.base(), &more);
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "1"]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    assert!(moved.is_symlink(), "{}", shown(&o));
    assert!(!led.join("made").exists(), "{}", shown(&o));
    let said = shown(&o);
    assert!(said.contains("\nslice packet-a: ok "), "{said}");
    assert!(said.contains("\nslice packet-b: failed at="), "{said}");
    let mut whole = String::new();
    texts(&out.join("slices/packet-b"), &mut whole);
    assert!(
        whole.contains("does not lead where it led before"),
        "{whole}"
    );
}

/// Every small text file under `dir`, one after another.
fn texts(dir: &Path, into: &mut String) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        match p.is_dir() {
            true => texts(&p, into),
            false => into.push_str(&String::from_utf8_lossy(&std::fs::read(&p).unwrap())),
        }
    }
}

const FOLDER_CLOSED_BEFORE_A_CHILD: &str = "run-folder: a command changed its mode during the run; closed again before the next run was started (mode 0700). Other accounts could read what it held if that mode let them.";

/// A template for the two packets, whose children also take `more`.
pub(super) fn two_packets(dir: &Path, file: &str, endpoint: &str, more: &[&str]) -> PathBuf {
    let tasks = [("packet-a", TASK_A), ("packet-b", TASK_B)];
    template_with(dir, file, endpoint, 120, &tasks, more)
}

/// Review of the second round's fixes, finding H4-1, on a real dispatch
/// whose children start one after the other (`--parallel 1`, in the order
/// of their names). The first child's command opens the dispatch's folder
/// to every account (`chmod 777` on its path; no jail governs a mode). The
/// second child's run folder is made under it by a rule that refuses a
/// directory every account can write, and the second slice failed at its
/// spawn. Now the dispatcher closes its folder before it starts the second
/// child: that slice runs and succeeds, no slice fails at its spawn, the
/// folder ends closed and the summary says it was open meanwhile. The
/// control is the same dispatch without that command: both slices succeed
/// and its summary has no run-folder line.
///
/// The first child itself ends with exit 1 and says why in its own record:
/// when it ended, its folder stood under a directory every account could
/// write. So its slice fails at its exit, and the dispatcher's look at its
/// run folder says the same. Both are the second round's rule and true of
/// that moment.
#[test]
fn a_child_that_opens_the_dispatch_s_folder_to_every_account_does_not_fail_the_next_at_its_spawn() {
    let dir = TempDir::new("dispatch-folder-777");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let opened = dir.path().join("opened");
    let opens = format!("chmod 777 {} && {A_SCRIPT}", s(&opened));
    let a = [edits(&opens), edits(A_SCRIPT)].concat();
    let b = [edits(B_SCRIPT), edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
    let grant = may_chmod(&opened);
    let tpl = two_packets(dir.path(), "two.template", &peer.base(), &grant);

    let o = dispatch(&root, &decomp, &tpl, &opened, &["--parallel", "1"]);
    let txt = std::fs::read_to_string(opened.join("dispatch.txt")).unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout), txt);
    assert!(!txt.contains(" at=spawn "), "{txt}");
    assert!(
        txt.contains("\nslice packet-a: failed at=") && txt.contains("\nslice packet-b: ok "),
        "{txt}"
    );
    let folder = lines_with(&txt, "run-folder");
    assert_eq!(folder.len(), 2, "{txt}");
    assert!(
        folder[0].starts_with("run-folder of slices/packet-a/run: closed to other accounts (mode 0700), but its name is not safe to use: ")
            && folder[0].contains("can be written by every account (mode 777, no sticky bit)"),
        "{txt}"
    );
    assert_eq!(folder[1], FOLDER_CLOSED_BEFORE_A_CHILD, "{txt}");
    // The summary stands with the lines in it: none is said a second time
    // on standard error.
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!err.contains("om-loop dispatch: run-folder"), "{err}");
    assert_eq!(mode_of(&opened), 0o700);
    for slice in ["packet-a", "packet-b"] {
        assert_eq!(
            mode_of(&opened.join("slices").join(slice).join("run")),
            0o700,
            "{slice}"
        );
    }
    let first = std::fs::read_to_string(opened.join("slices/packet-a/run/run.txt"))
        .unwrap_or_else(|e| panic!("{e}: {}", shown(&o)));
    assert!(
        lines_with(&first, "run-folder").len() == 1
            && lines_with(&first, "run-folder")[0]
                .starts_with("run-folder: closed to other accounts (mode 0700), but its name is not safe to use: "),
        "{first}"
    );
    // A slice failed, so the dispatch reports a failure and merges nothing.
    assert_eq!(code(&o), 3, "{}", shown(&o));

    let control = dir.path().join("control");
    let o = dispatch(&root, &decomp, &tpl, &control, &["--parallel", "1"]);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let txt = std::fs::read_to_string(control.join("dispatch.txt")).unwrap();
    assert!(lines_with(&txt, "run-folder").is_empty(), "{txt}");
    assert!(
        txt.contains("\nslice packet-a: ok ") && txt.contains("\nslice packet-b: ok "),
        "{txt}"
    );
}

/// The last child's command opens the directory above the dispatch's folder
/// to every account, so the folder's name is not safe to use when the
/// children have ended. The dispatch goes on by the way it holds: its record
/// and its summary stand and verify, and its error says that the folder is
/// closed (it said that it was not). `coord_runs` holds the same case with a
/// coordinator, whose files take the same way.
#[test]
fn a_dispatch_whose_folder_s_name_is_lost_keeps_its_record_and_says_what_was_lost() {
    let dir = TempDir::new("dispatch-name-lost");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let above = dir.path().join("above");
    std::fs::create_dir(&above).unwrap();
    let out = above.join("out");
    let last = format!("chmod 777 {} && {B_SCRIPT}", s(&above));
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, edits(&last))]);
    let grant = may_chmod(&above);
    let tpl = two_packets(dir.path(), "two.template", &peer.base(), &grant);
    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "1"]);
    says_the_dispatch_s_name_is_lost(&above, &out, &o);
    verify(&out).unwrap();

    // The last child's command moves the folder away and puts another at its
    // name: the record goes with the folder, and nothing into the other one.
    let (out, away) = (above.join("moved"), above.join("away"));
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, edits(&swap(&out, &away)))]);
    let grant = ["--shell-write", s(&above)];
    set_mode(&above, 0o700);
    let tpl = two_packets(dir.path(), "moved.template", &peer.base(), &grant);
    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "1"]);
    let txt = says_the_dispatch_was_moved(&out, &away, &o);
    assert!(txt.contains("\nslice packet-a: ok "), "{txt}");
    verify(&away).unwrap();
}

/// A command that moves `out` away and makes another directory at its name.
pub(super) fn swap(out: &Path, away: &Path) -> String {
    format!("mv {0} {1} && mkdir -m 700 {0}", s(out), s(away))
}

pub(super) fn set_mode(dir: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode)).unwrap();
}

/// Every file under `dir`. Directories are not listed: the look at a run's
/// folder makes one again, empty and closed, where nothing stands at its name.
pub(super) fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let path = e.unwrap().path();
        if path.is_dir() {
            found.extend(files_under(&path));
        } else {
            found.push(path);
        }
    }
    found
}

/// What a dispatch leaves whose folder was moved from `out` to `away`; gives
/// its summary.
pub(super) fn says_the_dispatch_was_moved(out: &Path, away: &Path, o: &Output) -> String {
    assert!(matches!(code(o), 1 | 3), "{}", shown(o));
    let txt = std::fs::read_to_string(away.join("dispatch.txt"))
        .unwrap_or_else(|e| panic!("{e}: {}", shown(o)));
    assert!(
        txt.contains("the name holds another directory than the one this process was given"),
        "{txt}"
    );
    assert_eq!(files_under(out), Vec::<PathBuf>::new(), "{}", shown(o));
    assert_eq!([mode_of(out), mode_of(away)], [0o700; 2]);
    says_the_loss_once(&String::from_utf8_lossy(&o.stderr));
    txt
}

/// What such a dispatch leaves: its exit code, the modes, the one line of
/// its summary and the error.
pub(super) fn says_the_dispatch_s_name_is_lost(above: &Path, out: &Path, o: &Output) {
    assert_eq!(code(o), 1, "{}", shown(o));
    assert_eq!((mode_of(above), mode_of(out)), (0o777, 0o700));
    let txt = std::fs::read_to_string(out.join("dispatch.txt"))
        .unwrap_or_else(|e| panic!("{e}: {}", shown(o)));
    let folder = lines_with(&txt, "run-folder:");
    assert!(
        folder.len() == 1
            && folder[0].starts_with("run-folder: closed to other accounts (mode 0700), but its name is not safe to use: "),
        "{txt}"
    );
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        err.contains("om-loop dispatch: the dispatch's folder is closed to other accounts, but its name is not safe to use (see dispatch.txt): ")
            && !err.contains("is not closed"),
        "{err}"
    );
    says_the_loss_once(&err);
}

/// A loss the record holds is said by the command's error once.
pub(super) fn says_the_loss_once(err: &str) {
    let said = err.matches("its name is not safe to use").count();
    assert_eq!(said, 1, "{err}");
}

/// Finding H4-1, the way out after the end check. The last child's command
/// opens the dispatch's folder and makes a directory at the name of the
/// summary (the template grants it the folder to write). The end check
/// closes the folder; the summary then cannot be written. The dispatch
/// ended there with the end check's line lost. Now the line is printed on
/// standard error before the error.
#[test]
fn a_dispatch_whose_summary_cannot_be_written_still_says_what_its_end_check_found() {
    let dir = TempDir::new("dispatch-no-summary");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let out = dir.path().canonicalize().unwrap().join("out");
    let last = format!(
        "chmod 755 {0} && mkdir {0}/dispatch.txt && {B_SCRIPT}",
        s(&out)
    );
    let peer = RoutedPeer::start(&[(ALPHA, edits(A_SCRIPT)), (BRAVO, edits(&last))]);
    let tpl = two_packets(
        dir.path(),
        "two.template",
        &peer.base(),
        &["--shell-write", s(&out)],
    );
    let o = dispatch(&root, &decomp, &tpl, &out, &["--parallel", "1"]);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let said =
        (err.lines()).position(|l| l == format!("om-loop dispatch: run-folder: {FOLDER_OPENED}"));
    let error = format!(
        "om-loop dispatch: cannot write {}: ",
        out.join("dispatch.txt").display()
    );
    let failed = err.lines().position(|l| l.starts_with(&error));
    assert!(
        matches!((said, failed), (Some(said), Some(failed)) if said < failed),
        "{err}"
    );
    assert_eq!(mode_of(&out), 0o700);
    assert!(out.join("dispatch.txt").is_dir());
}

/// A child that is killed from outside wrote nothing about it: the record
/// says that, and not the last thing the child had said.
#[test]
fn a_child_ended_by_a_signal_is_said_to_be() {
    let dir = TempDir::new("dispatch-signal");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let peer = RoutedPeer::start(&[(ALPHA, vec!["hold".to_string()]), (BRAVO, edits(B_SCRIPT))]);
    let tasks = [("packet-a", TASK_A), ("packet-b", TASK_B)];
    let tpl = template(dir.path(), "run.template", &peer.base(), 120, &tasks);
    let out = dir.path().join("out");
    let mut running = Command::new(recorder_path())
        .args(["dispatch", "--workspace", s(&root), "--workspace-commit"])
        .args([COMMIT, "--decomposition", s(&decomp), "--template", s(&tpl)])
        .args(["--out", s(&out), "--parallel", "2"])
        .spawn()
        .unwrap();
    // `packet-b` has ended and `packet-a` waits for its model.
    let ended = out.join("slices/packet-b/run/loop.head");
    let began = out.join("slices/packet-a/run/work");
    while !(ended.exists() && began.exists()) {
        assert!(running.try_wait().unwrap().is_none());
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let killed = Command::new("pkill")
        .args(["-KILL", "-P", &running.id().to_string()])
        .status();
    assert!(killed.unwrap().success());
    assert_eq!(running.wait().unwrap().code(), Some(3));
    let rec = record(&out);
    let cause = "failed-at child-exit\ncause the child was ended by a signal\nexit none\n";
    assert!(rec.contains(cause), "{rec}");
}

/// Second review, finding HV2-4. A child stopped at its wall never reaches
/// its own end check, so the dispatcher closes the child's run folder and
/// says in its summary what it found. The child's command opens the run
/// folder and the child then waits for a reply that does not come.
///
/// The wall is 4 seconds of the real clock, as in the other wall tests of
/// this file: the child must have started and run its one command by then.
/// On a machine too slow for that the test fails with no `run-folder` line;
/// it does not pass wrongly.
#[test]
fn a_child_stopped_at_its_wall_has_its_folder_closed_by_the_dispatcher() {
    let dir = TempDir::new("dispatch-wall-folder");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let peer = RoutedPeer::start(&[
        (ALPHA, vec![shell("c1", "chmod 755 .."), "hold".to_string()]),
        (BRAVO, edits(B_SCRIPT)),
    ]);
    let out = dir.path().join("wall");
    let grant = may_chmod(&out);
    let tpl = template_with(
        dir.path(),
        "run.template",
        &peer.base(),
        4,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
        &grant,
    );
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let txt = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
    // The slice's line may end with how many other processes of the child's
    // tree were still alive when it was ended (` strays-ended=N`, finding
    // H-04). That number is a matter of the moment, and the summary alone
    // carries it; the words before it are the same every time.
    let stopped =
        "slice packet-a: failed at=child-wall cause=stopped at the template's wall of 4 s";
    assert!(
        txt.lines()
            .any(|l| l == stopped || l.starts_with(&format!("{stopped} strays-ended="))),
        "{txt}"
    );
    assert_eq!(
        lines_with(&txt, "run-folder"),
        [format!(
            "run-folder of slices/packet-a/run: {FOLDER_OPENED}"
        )],
        "{txt}"
    );
    assert_eq!(mode_of(&out.join("slices/packet-a/run")), 0o700);
    // The control: the slice that ended by itself, whose folder stood.
    assert_eq!(mode_of(&out.join("slices/packet-b/run")), 0o700);
    verify(&out).unwrap();
}

/// Second review, finding HV2-8. Each child of a dispatch holds the token
/// the template names, and each child's own warning goes to a file under
/// the dispatch's folder. The dispatcher says it once on its own standard
/// error when its children would, and its summary carries the line the
/// children's records carry, word for word. With `--unjailed-shell` the
/// shell is a reader, for root and for an ordinary user (finding HV2-2). The
/// control is the default jail: the line is there and nothing is warned.
#[test]
fn a_dispatch_says_once_who_can_read_the_token_its_children_hold() {
    let dir = TempDir::new("dispatch-token");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let a = [edits(A_SCRIPT), edits(A_SCRIPT)].concat();
    let b = [edits(B_SCRIPT), edits(B_SCRIPT)].concat();
    let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
    let of = |file: &str, more: &[&str]| two_packets(dir.path(), file, &peer.base(), more);
    let unjailed = of(
        "unjailed.template",
        &["--api-key-env", "OM_T_KEY", "--unjailed-shell"],
    );
    let jailed = of("jailed.template", &["--api-key-env", "OM_T_KEY"]);
    for (tpl, name, warned) in [(&unjailed, "unjailed", true), (&jailed, "jailed", false)] {
        let out = dir.path().join(name);
        let o = Command::new(recorder_path())
            .args([
                "dispatch",
                "--workspace",
                s(&root),
                "--workspace-commit",
                COMMIT,
            ])
            .args([
                "--decomposition",
                s(&decomp),
                "--template",
                s(tpl),
                "--out",
                s(&out),
            ])
            .args(["--parallel", "1"])
            .env("OM_T_KEY", "a-token-of-the-test")
            .output()
            .expect("om-loop did not start");
        assert_eq!(code(&o), 0, "{name}: {}", shown(&o));
        let txt = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
        let said = lines_with(&txt, "credential-reach: ");
        assert_eq!(said.len(), 1, "{name}: {txt}");
        assert!(
            said[0].starts_with("credential-reach: --api-key-env OM_T_KEY: "),
            "{name}: {txt}"
        );
        // Linux names the reader where there is one. A Mac can hide the
        // variable from nothing of this user, and says that of every run.
        let (says, warned) = match MAC {
            true => (said[0].contains(NOT_HIDDEN), true),
            false => (
                said[0].contains("the shell (--unjailed-shell)") == warned,
                warned,
            ),
        };
        assert!(says, "{name}: {txt}");
        for slice in ["packet-a", "packet-b"] {
            let run = out.join("slices").join(slice).join("run/run.txt");
            let text = std::fs::read_to_string(run).unwrap();
            assert_eq!(
                lines_with(&text, "credential-reach: "),
                said,
                "{name} {slice}"
            );
        }
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        let warnings = lines_with(&err, "om-loop dispatch: warning: its runs: ");
        let want = format!("om-loop dispatch: warning: its runs: {}", said[0]);
        assert_eq!(
            warnings,
            vec![want.as_str(); usize::from(warned)],
            "{name}: {err}"
        );
        assert!(!txt.contains("a-token-of-the-test") && !err.contains("a-token-of-the-test"));
    }
}

/// A template may give `--no-executor`, and its children then run with none:
/// the dispatcher hands them no label for one.
#[test]
fn a_template_with_no_executor_starts_its_children() {
    let dir = TempDir::new("dispatch-no-executor");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let done = vec!["finish-call".to_string()];
    let peer = RoutedPeer::start(&[(ALPHA, done.clone()), (BRAVO, done)]);
    let tasks = [("packet-a", TASK_A), ("packet-b", TASK_B)];
    let base = peer.base();
    let tpl = template_with(dir.path(), "t", &base, 60, &tasks, &["--no-executor"]);
    let out = dir.path().join("out");
    let o = dispatch(&root, &decomp, &tpl, &out, &[]);
    for name in ["packet-a", "packet-b"] {
        let run = out.join("slices").join(name).join("run/run.txt");
        let text = std::fs::read_to_string(run).unwrap_or_else(|e| panic!("{e}: {}", shown(&o)));
        assert!(text.contains("outcome: Finished"), "{text}");
    }
}

/// `template check` of a coordinated plan reads its settings as a child is
/// given them: with a workspace.
#[test]
fn a_coordinated_plan_may_give_what_needs_a_workspace() {
    let dir = TempDir::new("plan-code");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    let tasks = [("packet-a", TASK_A), ("packet-b", TASK_B)];
    let more = [
        "--code",
        "--reset-trigger-permille",
        "500",
        "--graph-depth",
        "1",
        "--no-executor",
    ];
    let tpl = template_with(dir.path(), "t", "http://127.0.0.1:1", 60, &tasks, &more);
    let coord = dir.path().join("coord.txt");
    std::fs::write(&coord, "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 0\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges on\ngoverned off\nseat off\n").unwrap();
    let o = om_loop(&[
        "template",
        "coordinated",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--decomposition",
        s(&decomp),
        "--template",
        s(&tpl),
        "--coord",
        s(&coord),
        "--wall-seconds",
        "90",
    ]);
    assert!(o.status.success(), "{}", shown(&o));
    let plan = dir.path().join("plan.txt");
    std::fs::write(&plan, o.stdout).unwrap();
    let o = om_loop(&["template", "check", s(&plan)]);
    assert!(o.status.success(), "{}", shown(&o));
}
