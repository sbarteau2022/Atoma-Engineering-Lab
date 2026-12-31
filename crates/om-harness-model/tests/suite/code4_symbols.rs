//! The code graph through `om-loop` as the program it is (packet CODE-4):
//! `om-loop code digest` and `code seams` over a small cargo workspace the
//! test writes, a version 2 decomposition (symbol slices) through `slice
//! check`, `slice submit` and `slice merge` with the seams the graph
//! computes, and a run under `--code` whose model reads a symbol and walks
//! its seams. The protocol peer is a conformance fixture, not a model: each
//! test chooses the replies.
//!
//! Provenance: written in this repository (packet CODE-4, 2026-12-19). No
//! code from other repositories; every file below is written by the test.

use super::common::om_loop_args as om_loop;
use super::common::*;
use om_harness::ir::harness_loop::{CallRefusal, CodeFault, Disposition, EntryKind, LoopPlan};
use om_harness::{replay_loop, sha256, DirStore, LoopLog};
use std::path::{Path, PathBuf};
use std::process::Command;

const SOFT_RS: &str = "\
use crate::kind::Kind;

pub fn is_a(k: &Kind) -> bool {
    match k {
        Kind::A => true,
        _ => false,
    }
}
";

/// One cargo workspace of one member: an enum, a match over it with no
/// catch-all arm in another file, one with a catch-all arm in a third, and
/// one C file.
pub(super) fn repo(dir: &TempDir, name: &str) -> PathBuf {
    let root = dir.path().join(name);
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
    write(
        &root,
        "k/src/lib.rs",
        "pub mod kind;\npub mod soft;\npub mod user;\n",
    );
    write(&root, "k/src/kind.rs", KIND_RS);
    write(&root, "k/src/user.rs", USER_RS);
    write(&root, "k/src/soft.rs", SOFT_RS);
    write(
        &root,
        "native/add.c",
        "int add(int a, int b) { return a + b; }\n",
    );
    root
}

pub(super) fn code_args<'a>(command: &'a str, root: &'a Path) -> Vec<&'a str> {
    vec![
        "code",
        command,
        "--workspace",
        s(root),
        "--workspace-commit",
        COMMIT,
    ]
}

/// The graph digest `code digest` printed.
fn graph_digest(printed: &str) -> String {
    let rest = printed
        .lines()
        .find_map(|l| l.strip_prefix("code_graph: sha256="))
        .unwrap();
    rest[..64].to_string()
}

/// The line a build states about C-family files: the feature decides it.
fn c_family_line() -> &'static str {
    if cfg!(feature = "c-family") {
        "code_c_family: read (this build has the c-family feature)\n"
    } else {
        "code_c_family: not read (this build has no c-family feature): 1 C-family files are at file level only\n"
    }
}

/// `code digest` is a function of the listed bytes: two runs print the
/// same bytes, one changed byte moves the digest, and the C file's standing
/// is stated. `code seams` names the hard and the soft seam of the enum and
/// refuses the holes by name.
#[test]
fn the_code_commands_are_a_function_of_the_bytes_and_name_their_holes() {
    let dir = TempDir::new("code4-cli");
    let root = repo(&dir, "repo");
    let first = ok_stdout(&om_loop(&code_args("digest", &root)));
    let again = ok_stdout(&om_loop(&code_args("digest", &root)));
    assert_eq!(first, again);
    let floored = if cfg!(feature = "c-family") { 0 } else { 1 };
    assert!(
        first.starts_with(&format!(
            "code_graph: sha256={} files=5 file_level_only={floored}\n{}",
            graph_digest(&first),
            c_family_line()
        )),
        "{first}"
    );
    assert!(
        first.contains("listed_paths: 7 (code files: 5, "),
        "{first}"
    );

    let mut seams = code_args("seams", &root);
    seams.push("k/src/kind.rs::Kind");
    let listed = ok_stdout(&om_loop(&seams));
    assert_eq!(listed, ok_stdout(&om_loop(&seams)));
    assert!(
        listed.starts_with(&format!("code sha256={}\n", graph_digest(&first))),
        "{listed}"
    );
    for line in [
        "changed k/src/kind.rs::Kind line=1 bytes=0..31 surface=",
        "soft k/src/soft.rs:4 in is_a: ",
        "hard k/src/kind.rs:8 in <impl Kind>::tag: ",
        "hard k/src/user.rs:4 in name: ",
        "seams: 13 (soft=1 hard=2 file=0 abi=0 use=10)\n",
        "definitions: 31 bytes\n",
        "every placed seam with the definitions, enclosing symbols (FILE seams left out): 378 bytes in 3 files of 423 bytes: 89.3%\n",
        "the whole seam set (a FILE seam is its whole file): 378 bytes in 3 files of 423 bytes: 89.3%\n",
    ] {
        assert!(listed.contains(line), "{line:?} not in {listed}");
    }

    // The holes, each by name, exit 1; nothing is guessed.
    let mut missing = code_args("seams", &root);
    missing.push("k/src/kind.rs::Nope");
    assert_eq!(
        refused(&om_loop(&missing), 1),
        "om-loop: the file holds no symbol of that name (path=\"k/src/kind.rs\", name=\"Nope\")\n"
    );
    let mut no_file = code_args("seams", &root);
    no_file.push("k/src/gone.rs::Kind");
    let e = refused(&om_loop(&no_file), 1);
    assert!(e.contains("path=\"k/src/gone.rs\""), "{e}");
    if !cfg!(feature = "c-family") {
        let mut c_file = code_args("seams", &root);
        c_file.push("native/add.c::add");
        let e = refused(&om_loop(&c_file), 1);
        assert!(
            e.starts_with("om-loop: the code graph holds this file at file level only")
                && e.contains("the c-family feature is off"),
            "{e}"
        );
    }
    // A symbol in an excluded file is in no graph.
    let mut excluded = code_args("seams", &root);
    excluded.extend_from_slice(&[
        "--workspace-exclude",
        "k/src/user.rs",
        "k/src/user.rs::name",
    ]);
    let e = refused(&om_loop(&excluded), 1);
    assert!(e.contains("path=\"k/src/user.rs\""), "{e}");

    // Usage errors exit 2.
    for (args, words) in [
        (
            &["code", "digest", "--workspace", s(&root)][..],
            "om-loop code: --workspace and --workspace-commit are required",
        ),
        (
            &code_args("seams", &root)[..],
            "om-loop code: code seams needs at least one PATH::NAME",
        ),
        (&["code"][..], "om-loop code: a code command is required"),
    ] {
        let e = refused(&om_loop(args), 2);
        assert!(e.starts_with(words), "{e}");
    }

    // One changed byte of one listed file is another graph.
    write(&root, "k/src/soft.rs", &SOFT_RS.replace("true", "!false"));
    let moved = ok_stdout(&om_loop(&code_args("digest", &root)));
    assert_ne!(graph_digest(&moved), graph_digest(&first));
}

/// The case of card section 20 in small, through the commands: one slice
/// owns the enum as a symbol and names nothing else; another owns the file
/// with a match over it and no catch-all arm. The check accepts the two
/// (different things of the code are owned), the submission that adds a
/// variant inside the enum's span is accepted, one that also edits the
/// method beside it is refused, and the merge states the hard seam in the
/// other slice's file without anyone having named that file as boundary.
#[test]
fn a_symbol_slice_is_checked_submitted_and_merged_with_computed_seams() {
    let dir = TempDir::new("code4-slices");
    let root = repo(&dir, "base");
    let base_path = dir.path().join("base.manifest");
    let manifest = |root: &Path, out: &Path| {
        ok_stdout(&om_loop(&[
            "manifest",
            "--workspace",
            s(root),
            "--workspace-commit",
            COMMIT,
            s(out),
        ]));
        std::fs::read(out).unwrap()
    };
    let base = manifest(&root, &base_path);
    let code = graph_digest(&ok_stdout(&om_loop(&code_args("digest", &root))));
    let decomp = dir.path().join("symbols.decomp");
    std::fs::write(
        &decomp,
        format!(
            "om-decomposition v2\nbase {}\ncode {code}\nslice enum\ninterior-symbol k/src/kind.rs::Kind\n\
             slice report\ninterior k/src/user.rs\nslice soft\ninterior k/src/soft.rs\n",
            om_harness::sha256(&base)
        ),
    )
    .unwrap();

    // Without the base tree a version 2 decomposition is not checked.
    let e = refused(&om_loop(&["slice", "check", s(&decomp), s(&base_path)]), 1);
    assert!(
        e.starts_with("om-loop: the decomposition names symbols (version 2): give --workspace DIR"),
        "{e}"
    );
    let check = ok_stdout(&om_loop(&[
        "slice",
        "check",
        s(&decomp),
        s(&base_path),
        "--workspace",
        s(&root),
    ]));
    assert_eq!(
        check,
        ok_stdout(&om_loop(&[
            "slice",
            "check",
            s(&decomp),
            s(&base_path),
            "--workspace",
            s(&root),
        ]))
    );
    assert!(check.contains(&format!("code sha256={code}\n")), "{check}");
    assert!(
        check.contains("  enum interior-symbol k/src/kind.rs::Kind bytes 0..31 surface="),
        "{check}"
    );
    assert!(check.contains("partial 1\n  k/src/kind.rs\n"), "{check}");

    // The submission: one variant more, inside the enum's span.
    let sub = repo(&dir, "sub");
    write(
        &sub,
        "k/src/kind.rs",
        &KIND_RS.replace("    B,\n}", "    B,\n    C,\n}"),
    );
    let sub_manifest = dir.path().join("sub.manifest");
    manifest(&sub, &sub_manifest);
    let submitted = ok_stdout(&om_loop(&[
        "slice",
        "submit",
        s(&decomp),
        s(&base_path),
        "enum",
        s(&sub_manifest),
        "--workspace",
        s(&root),
        "--submitted-workspace",
        s(&sub),
    ]));
    assert!(
        submitted.contains("slice enum changes=1\n")
            && submitted.contains("  symbol k/src/kind.rs::Kind surface\n"),
        "{submitted}"
    );

    // One that also changes the method beside the enum: bytes outside the
    // owned symbol's span, refused.
    let wide = repo(&dir, "wide");
    write(
        &wide,
        "k/src/kind.rs",
        &KIND_RS
            .replace("    B,\n}", "    B,\n    C,\n}")
            .replace("Kind::B => 2,", "Kind::B => 2,\n            Kind::C => 3,"),
    );
    let wide_manifest = dir.path().join("wide.manifest");
    manifest(&wide, &wide_manifest);
    let e = refused(
        &om_loop(&[
            "slice",
            "submit",
            s(&decomp),
            s(&base_path),
            "enum",
            s(&wide_manifest),
            "--workspace",
            s(&root),
            "--submitted-workspace",
            s(&wide),
        ]),
        1,
    );
    assert!(
        e.starts_with("om-loop: harness.slice:") && e.contains("k/src/kind.rs"),
        "{e}"
    );

    // The merge computes the seams from the graph.
    let named = format!("enum={}@{}", s(&sub_manifest), s(&sub));
    let merge_args = [
        "slice",
        "merge",
        s(&decomp),
        s(&base_path),
        &named,
        "--workspace",
        s(&root),
    ];
    let merged = ok_stdout(&om_loop(&merge_args));
    assert_eq!(merged, ok_stdout(&om_loop(&merge_args)));
    for line in [
        "moved seams 0\n",
        "computed seams 13\n  soft 1\n  hard 2\n  file 0\n  abi 0\n  use 10\n",
        "  soft owner=enum reader=soft tree=base k/src/soft.rs:4 in is_a: ",
        "  hard owner=enum reader=report tree=base k/src/user.rs:4 in name: ",
        "  hard owner=enum reader=- tree=base k/src/kind.rs:8 in <impl Kind>::tag: ",
    ] {
        assert!(merged.contains(line), "{line:?} not in {merged}");
    }

    // An option of another command is refused, and read against the
    // decomposition: exit 1.
    let e = refused(
        &om_loop(&[
            "slice",
            "check",
            s(&decomp),
            s(&base_path),
            "--workspace",
            s(&root),
            "--spliced-out",
            s(&dir.path().join("x")),
        ]),
        1,
    );
    assert!(e.contains("--spliced-out belongs to slice merge"), "{e}");
}

/// Two slices change different symbols of one file: the merge puts the
/// file together, builds the graph of the merged tree with the real parser
/// and proves the spliced file in it before it writes anything. The soft
/// and use seams are bounded in the text, the full list goes to the file
/// asked for, and the text carries that list's digest.
#[test]
fn a_file_two_slices_changed_is_spliced_proven_and_its_seams_bounded() {
    let dir = TempDir::new("code4-splice");
    let root = repo(&dir, "base");
    let manifest = |root: &Path, out: &Path| {
        ok_stdout(&om_loop(&[
            "manifest",
            "--workspace",
            s(root),
            "--workspace-commit",
            COMMIT,
            s(out),
        ]));
        std::fs::read(out).unwrap()
    };
    let base_path = dir.path().join("base.manifest");
    let base = manifest(&root, &base_path);
    let code = graph_digest(&ok_stdout(&om_loop(&code_args("digest", &root))));
    let decomp = dir.path().join("two.decomp");
    std::fs::write(
        &decomp,
        format!(
            "om-decomposition v2\nbase {}\ncode {code}\nslice enum\ninterior-symbol k/src/kind.rs::Kind\n\
             slice meth\ninterior-symbol k/src/kind.rs::<impl Kind>::tag\nslice report\ninterior k/src/user.rs\n",
            om_harness::sha256(&base)
        ),
    )
    .unwrap();
    let with_c = KIND_RS.replace("    B,\n}", "    B,\n    C,\n}");
    let with_20 = KIND_RS.replace("Kind::B => 2,", "Kind::B => 20,");
    let both = with_c.replace("Kind::B => 2,", "Kind::B => 20,");
    let enum_tree = repo(&dir, "enum");
    write(&enum_tree, "k/src/kind.rs", &with_c);
    let meth_tree = repo(&dir, "meth");
    write(&meth_tree, "k/src/kind.rs", &with_20);
    let enum_manifest = dir.path().join("enum.manifest");
    manifest(&enum_tree, &enum_manifest);
    let meth_manifest = dir.path().join("meth.manifest");
    manifest(&meth_tree, &meth_manifest);
    let enum_sub = format!("enum={}@{}", s(&enum_manifest), s(&enum_tree));
    let meth_sub = format!("meth={}@{}", s(&meth_manifest), s(&meth_tree));
    let spliced_out = dir.path().join("spliced");
    let seams_out = dir.path().join("seams.txt");
    let args = [
        "slice",
        "merge",
        s(&decomp),
        s(&base_path),
        &enum_sub,
        &meth_sub,
        "--workspace",
        s(&root),
        "--spliced-out",
        s(&spliced_out),
        "--seams-out",
        s(&seams_out),
    ];
    let merged = ok_stdout(&om_loop(&args));
    assert_eq!(merged, ok_stdout(&om_loop(&args)));
    // The spliced file holds both changes and is proven: the enum and its
    // three variants are the slice enum's, the method and the block around
    // it the slice meth's; nothing is the base's and nothing is uncompared.
    assert_eq!(
        std::fs::read_to_string(spliced_out.join("k/src/kind.rs")).unwrap(),
        both
    );
    assert!(
        merged.contains(&format!(
            "spliced 1\n  k/src/kind.rs sha256={} proven in the merged graph: definitions=6 owned=6 base=0 enclosing=0\n",
            om_harness::sha256(both.as_bytes())
        )),
        "{merged}"
    );
    // The full seam list is the file, and its digest is in the text.
    let full = std::fs::read(&seams_out).unwrap();
    assert!(
        merged.contains(&format!(
            "computed seams 16\n  soft 1\n  hard 3\n  file 0\n  abi 0\n  use 12\ncomputed seams sha256={}\n",
            om_harness::sha256(&full)
        )),
        "{merged}"
    );
    let full = String::from_utf8(full).unwrap();
    assert_eq!(full.lines().count(), 16);
    // Hard seams in full: the other slice's match and the method the
    // second owner changed (in the base tree and in its own).
    for line in [
        "  hard owner=enum reader=report tree=base k/src/user.rs:4 in name: ",
        "  hard owner=enum reader=meth tree=base k/src/kind.rs:8 in <impl Kind>::tag: ",
        "  hard owner=enum reader=meth tree=meth k/src/kind.rs:8 in <impl Kind>::tag: ",
    ] {
        assert!(
            merged.lines().any(|l| l.starts_with(line)),
            "{line:?} not in {merged}"
        );
    }
    // Four use sites of one reader and file: three shown, one counted.
    let block: Vec<&str> = merged
        .lines()
        .skip_while(|l| *l != "  use reader=report file=k/src/user.rs sites=4")
        .take(5)
        .collect();
    assert_eq!(block.len(), 5, "{merged}");
    assert!(block[1..4]
        .iter()
        .all(|l| l.starts_with("    use owner=enum reader=report tree=base k/src/user.rs:")));
    assert_eq!(block[4], "    and 1 more");
    // Exactly three sites: all shown, and no line for a rest of none.
    let block: Vec<&str> = merged
        .lines()
        .skip_while(|l| *l != "  use reader=- file=k/src/soft.rs sites=3")
        .take(5)
        .collect();
    assert!(block[1..4]
        .iter()
        .all(|l| l.starts_with("    use owner=enum reader=- tree=base k/src/soft.rs:")));
    assert!(block[4].starts_with("  use reader="), "{merged}");
    assert!(!merged.contains("and 0 more"), "{merged}");
    assert_eq!(
        full.lines()
            .filter(|l| l.starts_with("  use owner=enum reader=report tree=base k/src/user.rs:"))
            .count(),
        4
    );

    // A submitted tree that moved after its manifest was taken: its graph
    // is not the manifest's, refused, and nothing is written.
    write(&meth_tree, "k/src/kind.rs", &with_20.replace("20", "21"));
    let late = dir.path().join("late");
    let e = refused(
        &om_loop(&[
            "slice",
            "merge",
            s(&decomp),
            s(&base_path),
            &enum_sub,
            &meth_sub,
            "--workspace",
            s(&root),
            "--spliced-out",
            s(&late),
        ]),
        1,
    );
    assert!(e.starts_with("om-loop: harness.slice:"), "{e}");
    assert!(!late.exists());

    // The options of the merge are refused elsewhere.
    let e = refused(
        &om_loop(&[
            "slice",
            "check",
            s(&decomp),
            s(&base_path),
            "--workspace",
            s(&root),
            "--seams-out",
            s(&seams_out),
        ]),
        1,
    );
    assert!(e.contains("--seams-out belongs to slice merge"), "{e}");
}

/// A run under `--code`: the plan is version 10 and carries the graph's
/// digest, the run record states the graph and what the build read of the
/// C family, the model's symbol read and seam walk are receipts that replay
/// from the store alone, and a symbol that does not exist is a refusal that
/// names the graph. The flag without its workspace fails loud before
/// anything is written.
#[test]
fn a_run_under_code_reads_a_symbol_walks_its_seams_and_replays() {
    let dir = TempDir::new("code4-run");
    let root = repo(&dir, "repo");
    let code = graph_digest(&ok_stdout(&om_loop(&code_args("digest", &root))));
    let peer = Peer::start(&[
        &json_call(
            "c1",
            "symbol_read",
            serde_json::json!({"path": "k/src/kind.rs", "name": "Kind"}),
        ),
        &json_call(
            "c2",
            "seam_walk",
            serde_json::json!({"path": "k/src/kind.rs", "name": "Kind"}),
        ),
        &json_call(
            "c3",
            "symbol_read",
            serde_json::json!({"path": "k/src/kind.rs", "name": "Nope"}),
        ),
        "finish-call",
    ]);
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Add a variant to Kind.").unwrap();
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

    // Fail loud, before a plan exists.
    for (flags, words) in [
        (&["--code"][..], "om-loop: --code needs --workspace"),
        (
            &[
                "--workspace",
                s(&root),
                "--workspace-commit",
                COMMIT,
                "--code-max-seams",
                "8",
            ][..],
            "om-loop: --code-max-seams needs --code",
        ),
    ] {
        let usage = dir.path().join("usage");
        let e = refused(&run(flags, &usage), 2);
        assert!(e.starts_with(words), "{e}");
        assert!(!usage.join("plan.bin").exists());
    }

    let out = dir.path().join("run");
    ok_stdout(&run(
        &[
            "--workspace",
            s(&root),
            "--workspace-commit",
            COMMIT,
            "--code",
            "--code-max-seams",
            "8",
        ],
        &out,
    ));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    let floored = if cfg!(feature = "c-family") { 0 } else { 1 };
    assert!(
        text.contains(&format!(
            "code_graph: sha256={code} files=5 file_level_only={floored}\n{}",
            c_family_line()
        )),
        "{text}"
    );

    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    // Version 10's code policy, in a version 20 plan: every plan `om-loop`
    // builds has the live policy since packet HAR-LIVE and typed calls since
    // packet KIT-3.
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    assert!(plan.parts().policy.live.is_some());
    let policy = plan.parts().policy.code.as_ref().unwrap();
    assert_eq!(policy.graph, hex_unchecked(&code));
    assert_eq!(policy.c_family, cfg!(feature = "c-family"));
    assert_eq!(policy.max_seams, 8);

    let head = hex_unchecked(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    // Replay asks no code port and no workspace: the store alone.
    let again = replay_loop(&plan, &log, &DirStore::open(out.join("store")).unwrap()).unwrap();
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
    match &dispositions[0] {
        Disposition::SymbolRead {
            graph, start, end, ..
        } => {
            assert_eq!(*graph, hex_unchecked(&code));
            assert_eq!((*start, *end), (0, 31));
        }
        other => panic!("{other:?}"),
    }
    match &dispositions[1] {
        Disposition::SeamWalked {
            graph,
            seams,
            listed,
            ..
        } => {
            assert_eq!(*graph, hex_unchecked(&code));
            // Thirteen seams, the plan's bound of eight listed.
            assert_eq!((*seams, *listed), (13, 8));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        dispositions[2],
        Disposition::Refused(CallRefusal::CodeRefused {
            fault: CodeFault::NoSuchSymbol,
            graph: hex_unchecked(&code),
        })
    );
    // The tool's name and the symbol's are two roles: under one role the
    // telemetry store refused every such run.
    indexed(&dir, &out);
    let projected = om_telemetry::project_folder(&out).unwrap();
    let of_role = |role: &str, text: &str| {
        let is = |i: &&om_telemetry::DecisionInputRow| {
            i.role == role && i.digest == sha256(text.as_bytes())
        };
        projected.decision_inputs.iter().filter(is).count()
    };
    assert_eq!(of_role("symbol", "Kind"), 2);
    assert_eq!(of_role("name", "Kind"), 0);
    assert_eq!(of_role("name", "symbol_read"), 2);
    assert_eq!(of_role("name", "seam_walk"), 1);

    // Without the flag the plan is what it was: version 9, no code policy.
    let peer = Peer::start(&["finish-call"]);
    let plain = dir.path().join("plain");
    let result = Command::new(recorder_path())
        .args([
            "--endpoint",
            &peer.base(),
            "--model",
            "peer-model",
            "--out",
            s(&plain),
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--workspace",
            s(&root),
            "--workspace-commit",
            COMMIT,
            s(&task),
        ])
        .output()
        .unwrap();
    ok_stdout(&result);
    let plan = LoopPlan::decode(&std::fs::read(plain.join("plan.bin")).unwrap()).unwrap();
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    assert!(plan.parts().policy.code.is_none());
    let text = std::fs::read_to_string(plain.join("run.txt")).unwrap();
    assert!(!text.contains("code_graph:"), "{text}");
}

/// The sizes `code seams --symbol-pins` reports, whole: two changed
/// definitions, one of which holds a seam of the other, so their spans
/// overlap. The C file's one level is counted by `code digest`.
#[test]
fn the_reported_sizes_count_each_byte_once() {
    let dir = TempDir::new("code4-sizes");
    let root = repo(&dir, "repo");
    let mut seams = code_args("seams", &root);
    seams.extend([
        "--symbol-pins",
        "k/src/kind.rs::Kind",
        "k/src/soft.rs::is_a",
    ]);
    let printed = ok_stdout(&om_loop(&seams));
    let sizes = &printed[printed.find("seams: ").unwrap()..];
    assert_eq!(
        sizes,
        "\
        seams: 13 (soft=1 hard=2 file=0 abi=0 use=10)\n\
        definitions: 129 bytes\n\
        hard seams with the definitions, the sites alone: 266 bytes in 3 files of 423 bytes: 62.8%\n\
        hard seams with the definitions, their enclosing symbols: 352 bytes in 3 files of 423 bytes: 83.2%\n\
        hard and soft seams with the definitions, the sites alone: 266 bytes in 3 files of 423 bytes: 62.8%\n\
        hard and soft seams with the definitions, their enclosing symbols: 352 bytes in 3 files of 423 bytes: 83.2%\n\
        every placed seam with the definitions, enclosing symbols (FILE seams left out): 378 bytes in 3 files of 423 bytes: 89.3%\n\
        the whole seam set (a FILE seam is its whole file): 378 bytes in 3 files of 423 bytes: 89.3%\n\
        symbol pins of the hard seams with the definitions: 1021 bytes pinned of 1021 bytes of whole-file pins in 3 files (0 by symbols, 3 whole): 100.0%\n\
        \x20\x20pin k/src/kind.rs: whole pinned=366 whole=366\n\
        \x20\x20pin k/src/soft.rs: whole pinned=322 whole=322\n\
        \x20\x20pin k/src/user.rs: whole pinned=333 whole=333\n\
        symbol pins of the hard and soft seams with the definitions: 1021 bytes pinned of 1021 bytes of whole-file pins in 3 files (0 by symbols, 3 whole): 100.0%\n\
        \x20\x20pin k/src/kind.rs: whole pinned=366 whole=366\n\
        \x20\x20pin k/src/soft.rs: whole pinned=322 whole=322\n\
        \x20\x20pin k/src/user.rs: whole pinned=333 whole=333\n\
        "
    );
    if !cfg!(feature = "c-family") {
        let printed = ok_stdout(&om_loop(&code_args("digest", &root)));
        assert!(printed.contains("\nfile_level_only: 1: "), "{printed}");
    }
    let mut digest = code_args("digest", &root);
    digest.push("k/src/kind.rs::Kind");
    let refused = om_loop(&digest);
    assert_eq!(refused.status.code(), Some(2));
    let said = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(said.contains("code digest takes no symbol"), "{said}");
}

/// A C macro's span ends with its line break, and its lines are still the
/// lines it is written on.
#[cfg(feature = "c-family")]
#[test]
fn a_definition_that_ends_in_a_line_break_takes_its_own_lines_only() {
    let dir = TempDir::new("slice-macro");
    let root = dir.path().join("tree");
    let source = "#define A 1\n#define B 2\n#define C 3\n";
    write(&root, "src/a.c", source);
    let cargo = "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    write(&root, "Cargo.toml", cargo);
    write(&root, "src/lib.rs", "");
    let out = dir.path().join("d");
    let said = ok_stdout(&om_loop(&[
        "slice",
        "plan",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--area",
        "src/a.c",
        "--max-lines",
        "1",
        s(&out),
    ]));
    assert!(said.contains("allocations=3 allocated_lines=3 "), "{said}");
}
