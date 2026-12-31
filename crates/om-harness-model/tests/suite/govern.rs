//! `om-loop govern` and `om-loop dispatch --prereg` (packet GOVERN-1,
//! ONE_MIND.md §8.4.36), driven as the program against the protocol peer,
//! as the dispatch tests are. The criteria G1 to G7 of §8.4.36 are checked
//! here, each named where it is.
//!
//! Provenance: written in this repository (packet GOVERN-1, 2026-12-23).
//! No code from other repositories; every file below is written by the
//! test.

use super::common::om_loop_args as om_loop;
use super::common::*;
use super::dispatch::{
    code, decomposition, dispatch, repo, s, shell, shown, two_packets, write, RoutedPeer, ALPHA,
    A_SCRIPT, BRAVO, B_SCRIPT, SLICES,
};
use super::handbacks::{finish, Work};
use om_harness_model::govern::{parse_governed_block, parse_record, record_text, verify_governed};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const ID: &str = "PR-GOV-T";

const BLOCK: &str = "\n**Design.** Two slices raise a() to ten and b() to twenty.\n\n**Predictions.**\n\n| Id | Prediction | Falsified if |\n|---|---|---|\n| P1 | the merge has a() return 10 | a() returns anything else |\n| P2 | the merge has b() return 20 | b() returns anything else |\n";

fn sha_hex(bytes: &[u8]) -> String {
    om_harness::sha256(bytes).to_string()
}

/// A preregistration root: ONE_MIND.md holding the block, and a freeze file
/// with its digest when `frozen`.
fn prereg_root(dir: &Path, block: &str, frozen: bool) -> PathBuf {
    let root = dir.join("plan-root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("ONE_MIND.md"),
        format!("# plan\n\n<!-- PREREG:{ID}:BEGIN -->{block}<!-- PREREG:{ID}:END -->\n"),
    )
    .unwrap();
    let line = if frozen {
        format!(
            "{ID} {} 0123456789abcdef0123456789abcdef01234567 2026-12-23\n",
            sha_hex(block.as_bytes())
        )
    } else {
        "OTHER-1 0000000000000000000000000000000000000000000000000000000000000000 0123456789abcdef0123456789abcdef01234567 2026-12-23\n".to_string()
    };
    std::fs::write(root.join("preregistrations.freeze"), line).unwrap();
    root
}

/// A review file and its evidence files in `dir`.
fn review(
    dir: &Path,
    name: &str,
    who: &str,
    model: &str,
    head: &str,
    verdict: &str,
    p2: &str,
) -> PathBuf {
    let d = dir.join(name);
    std::fs::create_dir_all(d.join("ev")).unwrap();
    for (f, text) in [
        ("p1.txt", "merged/src/a.rs returns 10\n"),
        ("p2.txt", "merged/src/b.rs returns 20\n"),
        (
            "try.txt",
            "tried: deleted the ledger line and re-ran the merge check\n",
        ),
        ("f1.txt", "the ledger line was missing in an early draft\n"),
    ] {
        std::fs::write(d.join("ev").join(f), text).unwrap();
    }
    // The tree has no Cargo package, so nobody could say what else uses the
    // files: an accept rules on that (packet GOVERN-2).
    let graph = match verdict {
        "accept" => "point graph:1 settled ev/try.txt no other file of the tree names a or b\n",
        _ => "",
    };
    let text = format!(
        "om-govern review v1\nreviewer {who}\nreviewer-model {model}\ndispatch-head {head}\nverdict {verdict}\nprediction P1 held ev/p1.txt\nprediction P2 {p2} ev/p2.txt\nattempt ev/try.txt removed the ledger line and re-ran the merge check\nfinding F1 minor fixed ev/f1.txt the ledger line was missing in a draft\n{graph}"
    );
    let path = d.join("review.txt");
    std::fs::write(&path, text).unwrap();
    path
}

/// G1 (no run without frozen predictions), G2 (claim before any child),
/// G3 (no self-approval), G4 (integration only on an independent accept of
/// the recorded head, onto the base), G5 (findings, outcomes and evidence
/// bound in the chain and proven again), G6 (an interrupted integration is
/// finished, never doubled).
#[test]
fn governed_work_needs_frozen_predictions_and_an_independent_accept_to_land() {
    let dir = TempDir::new("govern");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // Each child hands back what its slice asks for (packet GOVERN-2).
    let after = |name: &str, files: &[(&str, &str)]| -> PathBuf {
        let at = dir.path().join(name);
        copy_tree(&root, &at);
        for (path, text) in files {
            write(&at, path, text);
        }
        at
    };
    let after_a = after(
        "after-a",
        &[
            ("src/a.rs", "pub fn a() -> u32 {\n    10\n}\n"),
            ("src/a/extra.rs", "pub fn extra() {}\n"),
            ("ledger.md", "# ledger\n- packet zero\n- packet a\n"),
        ],
    );
    let after_b = after(
        "after-b",
        &[("src/b.rs", "pub fn b() -> u32 {\n    20\n}\n")],
    );
    let predictions = parse_governed_block(BLOCK).unwrap().predictions;
    let replies = |slice: &str, script: &str, after: &Path| {
        let work = Work {
            id: ID,
            slice,
            predictions: &predictions,
            touched: &[],
            earlier: &[],
            base: &root,
            after,
        };
        let (_, last) = work.contracts();
        let text = work.answers(&last).render();
        vec![shell("c1", script), finish("c2", &text)]
    };
    // One child's command opens OUT to the other accounts of the machine
    // (Linux's jail governs no mode): the dispatcher closes it, says so in
    // the summary, and the governed record holds that summary like any other.
    // A Mac's jail refuses that change, and a governed child is given nothing
    // that reaches OUT: there the folder never stood open.
    let opens = format!("chmod 755 {}; {B_SCRIPT}", s(&dir.path().join("governed")));
    let peer = RoutedPeer::start(&[
        (ALPHA, replies("packet-a", A_SCRIPT, &after_a)),
        (BRAVO, replies("packet-b", &opens, &after_b)),
    ]);
    let tpl = two_packets(dir.path(), "run.template", &peer.base(), &[]);
    let gov = |r: &Path| -> Vec<String> {
        vec![
            "--prereg".into(),
            ID.into(),
            "--prereg-root".into(),
            s(r).into(),
            "--author".into(),
            "builder".into(),
        ]
    };
    let call = |out: &Path, extra: &[String]| {
        let e: Vec<&str> = extra.iter().map(String::as_str).collect();
        dispatch(&root, &decomp, &tpl, out, &e)
    };

    // G1: a block with no freeze line, one changed after its freeze, and
    // one with no falsifier are each refused before OUT holds anything.
    let unfrozen = prereg_root(&dir.path().join("u"), BLOCK, false);
    let out0 = dir.path().join("refused");
    let o = call(&out0, &gov(&unfrozen));
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(err(&o).contains("is not frozen"), "{}", shown(&o));
    assert!(!out0.exists(), "a refused governed dispatch wrote {out0:?}");
    let changed = prereg_root(&dir.path().join("c"), BLOCK, true);
    let doc = std::fs::read_to_string(changed.join("ONE_MIND.md")).unwrap();
    std::fs::write(
        changed.join("ONE_MIND.md"),
        doc.replace("return 20", "return 21"),
    )
    .unwrap();
    let o = call(&out0, &gov(&changed));
    assert!(
        err(&o).contains("changed after it was frozen"),
        "{}",
        shown(&o)
    );
    let nofalsifier = BLOCK.replace("| b() returns anything else |", "|  |");
    let nf = prereg_root(&dir.path().join("n"), &nofalsifier, true);
    let o = call(&out0, &gov(&nf));
    assert!(err(&o).contains("nothing would falsify"), "{}", shown(&o));
    assert!(!out0.exists());
    let o = call(&out0, &gov(&unfrozen)[..2]);
    assert_eq!(code(&o), 2, "partial governed flags: {}", shown(&o));

    // The governed dispatch.
    let plan = prereg_root(dir.path(), BLOCK, true);
    let o = om_loop(&["govern", "check", "--root", s(&plan), ID]);
    assert!(o.status.success(), "{}", shown(&o));
    let out = dir.path().join("governed");
    let o = call(&out, &gov(&plan));
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let summary = std::fs::read_to_string(out.join("dispatch.txt")).unwrap();
    assert_eq!(summary.contains("\nrun-folder: "), !MAC, "{summary}");
    let mode = std::fs::metadata(&out).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
    let head = head_of(&out);
    // G2: the claim is entry 1 and binds the block and each prediction.
    let (bodies, _) =
        parse_record(&std::fs::read(out.join("govern/govern.record")).unwrap()).unwrap();
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].starts_with(&format!(
        "kind claim\nprereg {ID}\nblock {}",
        sha_hex(BLOCK.as_bytes())
    )));
    assert!(
        bodies[0].contains("\nimplementer-model peer-model\n"),
        "{}",
        bodies[0]
    );
    assert!(bodies[0].contains("\nimplementer-agent slice:packet-a\n"));
    assert!(bodies[1].contains(&format!("dispatch-head {head}\nmerge merged")));
    let v = verify_governed(&out, Some(&plan)).unwrap();
    assert!(v.dispatched && !v.integrated && v.reviews.is_empty());

    let before = std::fs::read_to_string(root.join("src/a.rs")).unwrap();
    // G4: no review, no integration.
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&root)]);
    assert_eq!(code(&o), 1);
    assert!(err(&o).contains("no independent review"), "{}", shown(&o));

    // G3: the author, a slice agent and the builders' model may not review.
    let revs = dir.path().join("reviews");
    for (n, who, model) in [
        ("self-author", "builder", "none"),
        ("self-agent", "slice:packet-b", "none"),
        ("self-model", "challenger", "peer-model"),
    ] {
        let f = review(&revs, n, who, model, &head, "accept", "held");
        let o = om_loop(&["govern", "review", s(&out), s(&f)]);
        assert_eq!(code(&o), 1, "{n}: {}", shown(&o));
        assert!(
            err(&o).contains("self-approval refused"),
            "{n}: {}",
            shown(&o)
        );
    }
    // A review of another head, and an accept with an untested prediction.
    let other = "0".repeat(64);
    let f = review(
        &revs,
        "stale",
        "challenger",
        "judge-model",
        &other,
        "accept",
        "held",
    );
    assert!(err(&om_loop(&["govern", "review", s(&out), s(&f)])).contains("is of the dispatch"));
    let f = review(
        &revs,
        "untested",
        "challenger",
        "judge-model",
        &head,
        "accept",
        "untested",
    );
    assert!(err(&om_loop(&["govern", "review", s(&out), s(&f)])).contains("P2 is untested"));
    assert_eq!(
        parse_record(&std::fs::read(out.join("govern/govern.record")).unwrap())
            .unwrap()
            .0
            .len(),
        2
    );

    // A reject is recorded, and integration follows the latest review.
    let f = review(
        &revs,
        "reject",
        "challenger",
        "judge-model",
        &head,
        "reject",
        "untested",
    );
    let o = om_loop(&["govern", "review", s(&out), s(&f)]);
    assert!(o.status.success(), "{}", shown(&o));
    // The reply names the entry the review became.
    let said = shown(&o);
    assert!(
        said.contains("review recorded: entry 3, reject by challenger"),
        "{said}"
    );
    // The record states each prediction's outcome in its own word.
    let record = std::fs::read_to_string(out.join("govern/govern.record")).unwrap();
    for line in ["prediction P1 held ", "prediction P2 untested "] {
        assert!(record.contains(line), "{record}");
    }
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&root)]);
    assert!(err(&o).contains("rejects the work"), "{}", shown(&o));
    // A name that the record could not hold is refused before it is written.
    let f = review(
        &revs,
        "odd-name",
        "two\twords",
        "judge-model",
        &head,
        "accept",
        "held",
    );
    let said = err(&om_loop(&["govern", "review", s(&out), s(&f)]));
    assert!(
        said.contains("the reviewer \"two\\twords\" is not"),
        "{said}"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("src/a.rs")).unwrap(),
        before
    );

    // An independent accept: integration lands exactly the merge.
    let f = review(
        &revs,
        "accept",
        "challenger",
        "judge-model",
        &head,
        "accept",
        "held",
    );
    let o = om_loop(&["govern", "review", s(&out), s(&f)]);
    assert!(o.status.success(), "{}", shown(&o));
    // G4: not onto a directory that moved from the base.
    let moved = dir.path().join("moved");
    copy_tree(&root, &moved);
    std::fs::write(moved.join("src/b.rs"), "moved\n").unwrap();
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&moved)]);
    assert!(
        err(&o).contains("is not the dispatch's base"),
        "{}",
        shown(&o)
    );
    assert_eq!(
        std::fs::read_to_string(moved.join("src/b.rs")).unwrap(),
        "moved\n"
    );

    // G6: an integration killed after its intent and after one file finishes
    // on the next call. The intent is forged as the program writes it.
    let mut b2 = parse_record(&std::fs::read(out.join("govern/govern.record")).unwrap())
        .unwrap()
        .0;
    let snapshot = b2.clone();
    let land = om_harness_model::govern::verify_governed(&out, None).unwrap();
    assert_eq!(land.reviews.len(), 2);
    let base_m = std::fs::read(out.join("plan/base.manifest")).unwrap();
    let base_d = sha_hex(&base_m);
    let merged_d = bodies[1]
        .lines()
        .find_map(|l| l.strip_prefix("merged "))
        .unwrap()
        .to_string();
    b2.push(format!(
        "kind integrating\nreview {}\nbase {base_d}\nmerged {merged_d}",
        b2.len()
    ));
    // The intent is in the record and not in the head yet, which is where a
    // kill between the two writes leaves it: every command still reads the
    // folder. It could not be read at all before (2026-12-25).
    let (text, gh) = record_text(&b2);
    let head_before = std::fs::read(out.join("govern/govern.head")).unwrap();
    assert_ne!(head_before, format!("{gh}\n").into_bytes());
    std::fs::write(out.join("govern/govern.record"), text).unwrap();
    std::fs::copy(out.join("merged/src/a.rs"), root.join("src/a.rs")).unwrap();
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&root)]);
    assert!(o.status.success(), "{}", shown(&o));
    assert!(String::from_utf8_lossy(&o.stdout).contains("finished an interrupted integration"));
    assert_eq!(
        std::fs::read_to_string(root.join("src/b.rs")).unwrap(),
        "pub fn b() -> u32 {\n    20\n}\n"
    );
    assert!(root.join("src/a/extra.rs").is_file());
    assert_eq!(
        std::fs::read_to_string(root.join(".git/HEAD")).unwrap(),
        "ref: refs/heads/main\n"
    );
    let v = verify_governed(&out, Some(&plan)).unwrap();
    assert!(v.integrated, "{v:?}");
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&root)]);
    assert!(err(&o).contains("already integrated"), "{}", shown(&o));
    let o = om_loop(&["govern", "verify", s(&out), "--root", s(&plan)]);
    assert!(o.status.success(), "{}", shown(&o));
    assert!(String::from_utf8_lossy(&o.stdout)
        .contains("review: accept by challenger\nintegrated: yes"));
    // The entry after an integration's intent is its integrated entry, and
    // names the same review.
    refuses_altered(
        &out,
        "kind integrated\n",
        "review ",
        "followed by something other",
    );

    // A command stopped after its entry and before the head file: `verify`
    // says it, and the next command sets the head right though it refuses.
    let head = out.join("govern/govern.head");
    let right = std::fs::read_to_string(&head).unwrap();
    let all = parse_record(&std::fs::read(out.join("govern/govern.record")).unwrap()).unwrap();
    std::fs::write(
        &head,
        format!("{}\n", record_text(&all.0[..all.0.len() - 1]).1),
    )
    .unwrap();
    let o = om_loop(&["govern", "verify", s(&out)]);
    let said = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(
        o.status.success() && said.contains("one entry behind the record"),
        "{said}"
    );
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&root)]);
    assert!(err(&o).contains("already integrated"), "{}", shown(&o));
    assert_eq!(std::fs::read_to_string(&head).unwrap(), right);
    refuses_unfinished_over_a_foreign_tree(&out, &root);
    let o = om_loop(&["govern", "verify", s(&out)]);
    assert!(
        !String::from_utf8_lossy(&o.stdout).contains("behind"),
        "{}",
        shown(&o)
    );

    // Packet DEC-1: the report made at close has the claim and no review;
    // each review and the integration compiled one of their own, whose
    // decision log holds them. A finding's words are not in it.
    let decisions = |suffix: &str| {
        let at = dir
            .path()
            .join(format!("governed.report{suffix}/task.json"));
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&at).unwrap_or_else(|e| panic!("{}: {e}", at.display())),
        )
        .unwrap();
        v["decisions"].clone()
    };
    let at_close = decisions("");
    assert_eq!(
        at_close["reviews"].as_array().unwrap().len(),
        0,
        "{at_close}"
    );
    assert_eq!(at_close["integrated"], false);
    let rejected = decisions(".govern-3");
    assert_eq!(rejected["reviews"][0]["verdict"], "reject", "{rejected}");
    let last = decisions(".govern-6");
    let reviews = last["reviews"].as_array().unwrap();
    assert_eq!(reviews.len(), 2, "{last}");
    assert_eq!(reviews[1]["verdict"], "accept");
    assert_eq!(reviews[1]["reviewer"], "challenger");
    assert_eq!(last["integrated"], true);
    assert!(last["predictions"]
        .as_array()
        .is_some_and(|p| !p.is_empty()));
    assert!(!dir.path().join("governed.report.govern-5").exists());

    // Packet AGG-2: the index of the folder holds the latest report to the
    // record and says the earlier ones no longer hold, since it has grown.
    let o = Command::new(report_path_beside(&recorder_path()))
        .args(["index", s(dir.path())])
        .output()
        .unwrap();
    let table = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(o.status.success(), "{}", shown(&o));
    let line = |name: &str| {
        table
            .lines()
            .find(|l| l.starts_with(&format!("{name}\t")))
            .unwrap_or_else(|| panic!("{name} not in {table}"))
            .to_string()
    };
    assert!(
        line("governed.report.govern-6").contains("\tholds sums="),
        "{table}"
    );
    assert!(
        line("governed.report.govern-6").contains("integrated=yes"),
        "{table}"
    );
    assert!(
        line("governed.report").contains("\tdoes-not-hold"),
        "{table}"
    );

    // Packet DEC-2: a rollback undoes the integration and is the decision
    // log's rollback. Refused while the tree moved since the integration, or
    // with a cause that is not one of the four.
    let rb = |name: &str, cause: &str| {
        let f = revs.join(name);
        std::fs::write(revs.join("why-back.txt"), "the merge broke the build\n").unwrap();
        std::fs::write(
            &f,
            format!("om-govern rollback v1\nby owner\ncause {cause}\nevidence why-back.txt\n"),
        )
        .unwrap();
        f
    };
    let o = om_loop(&[
        "govern",
        "rollback",
        s(&out),
        s(&rb("bad", "boredom")),
        "--into",
        s(&root),
    ]);
    assert!(
        err(&o).contains("is not a cause of a rollback"),
        "{}",
        shown(&o)
    );
    let b_now = std::fs::read_to_string(root.join("src/b.rs")).unwrap();
    std::fs::write(root.join("src/b.rs"), "edited after\n").unwrap();
    let file = rb("rollback", "regression");
    let o = om_loop(&["govern", "rollback", s(&out), s(&file), "--into", s(&root)]);
    assert!(
        err(&o).contains("changed since the integration"),
        "{}",
        shown(&o)
    );
    std::fs::write(root.join("src/b.rs"), &b_now).unwrap();
    let o = om_loop(&["govern", "rollback", s(&out), s(&file), "--into", s(&root)]);
    assert!(o.status.success(), "{}", shown(&o));
    assert_eq!(
        std::fs::read_to_string(root.join("src/a.rs")).unwrap(),
        before
    );
    assert!(!root.join("src/a/extra.rs").exists());
    let v = verify_governed(&out, Some(&plan)).unwrap();
    let r = v.rollback.as_ref().unwrap();
    assert!(!v.integrated && r.finished && r.entry == 7, "{v:?}");
    assert_eq!(
        (r.file.by.as_str(), r.file.cause.as_str()),
        ("owner", "regression")
    );
    let o = om_loop(&["govern", "verify", s(&out)]);
    assert!(String::from_utf8_lossy(&o.stdout)
        .contains("integrated: no\nrollback: entry 7 by owner (regression)\n"));
    let back = decisions(".govern-8");
    assert_eq!(back["integrated"], false, "{back}");
    let rolled = &back["rollbacks"][0];
    assert_eq!(rolled["entry"], 7, "{back}");
    assert_eq!(rolled["by"], "owner");
    assert_eq!(rolled["cause"], "regression");
    assert_eq!(rolled["finished"], true);
    refuses_altered(
        &out,
        "kind rolled-back\n",
        "rolling-back ",
        "followed by something other than its rolled-back entry",
    );
    // A rollback names the integration right before it.
    refuses_altered(
        &out,
        "kind rolling-back\n",
        "integrated ",
        "goes on after the integration with something other",
    );
    assert!(!back.to_string().contains("broke the build"));
    for again in [
        &["govern", "rollback", s(&out), s(&file), "--into", s(&root)][..],
        &["govern", "integrate", s(&out), "--into", s(&root)][..],
    ] {
        let o = om_loop(again);
        assert!(err(&o).contains("rolled back"), "{}", shown(&o));
    }
    // A rollback killed after its intent and one file finishes on the next
    // call: the record without its last entry, the tree half way.
    let mut cut = parse_record(&std::fs::read(out.join("govern/govern.record")).unwrap())
        .unwrap()
        .0;
    cut.pop();
    let (text, gh) = record_text(&cut);
    std::fs::write(out.join("govern/govern.record"), text).unwrap();
    std::fs::write(out.join("govern/govern.head"), format!("{gh}\n")).unwrap();
    std::fs::copy(out.join("merged/src/b.rs"), root.join("src/b.rs")).unwrap();
    std::fs::remove_dir_all(dir.path().join("governed.report.govern-8")).unwrap();
    let o = om_loop(&["govern", "rollback", s(&out), s(&file), "--into", s(&root)]);
    assert!(o.status.success(), "{}", shown(&o));
    assert!(String::from_utf8_lossy(&o.stdout).contains("finished an interrupted rollback"));
    assert!(
        verify_governed(&out, None)
            .unwrap()
            .rollback
            .unwrap()
            .finished
    );
    let o = Command::new(report_path_beside(&recorder_path()))
        .args(["index", s(dir.path())])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&o.stdout)
        .lines()
        .any(|l| l.starts_with("governed.report.govern-8\t")
            && l.contains("\tholds sums=")
            && l.contains("integrated=no rolled_back=yes")));

    // G5: stored evidence, a stored review and the bound block are proven
    // again by digest; a forged accept by the author is refused even with a
    // valid chain.
    let ev = std::fs::read_dir(out.join("govern/evidence"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let keep = std::fs::read(&ev).unwrap();
    std::fs::write(&ev, b"forged\n").unwrap();
    assert!(verify_governed(&out, None)
        .unwrap_err()
        .contains("not the bytes"));
    std::fs::write(&ev, &keep).unwrap();
    let keep = std::fs::read(out.join("govern/prereg.txt")).unwrap();
    std::fs::write(
        out.join("govern/prereg.txt"),
        BLOCK.replace("ten", "eleven"),
    )
    .unwrap();
    assert!(verify_governed(&out, None)
        .unwrap_err()
        .contains("not the block the claim binds"));
    std::fs::write(out.join("govern/prereg.txt"), &keep).unwrap();
    // The forged record: the last accept's reviewer renamed to the author.
    let mut forged = snapshot;
    let last = forged.len() - 1;
    forged[last] = forged[last].replace("reviewer challenger", "reviewer builder");
    let (text, gh) = record_text(&forged);
    std::fs::write(out.join("govern/govern.record"), text).unwrap();
    std::fs::write(out.join("govern/govern.head"), format!("{gh}\n")).unwrap();
    assert!(verify_governed(&out, None).is_err());
    let _ = std::fs::remove_dir_all(&moved);
    // The rollback left the base in place.
    assert_eq!(
        before,
        std::fs::read_to_string(root.join("src/a.rs")).unwrap()
    );
}

/// An integration that was interrupted is finished only over a tree that is
/// part base and part merge: not over a file of neither, and not where a file
/// both have is gone.
fn refuses_unfinished_over_a_foreign_tree(out: &Path, root: &Path) {
    let gdir = out.join("govern");
    let files = [gdir.join("govern.record"), gdir.join("govern.head")];
    let was = files.clone().map(|f| std::fs::read(f).unwrap());
    let bodies = parse_record(&was[0]).unwrap().0;
    let (text, head) = record_text(&bodies[..bodies.len() - 1]);
    std::fs::write(&files[0], text).unwrap();
    std::fs::write(&files[1], format!("{head}\n")).unwrap();
    let b = root.join("src/b.rs");
    let merged = std::fs::read(&b).unwrap();
    for foreign in [Some("neither\n"), None] {
        match foreign {
            Some(text) => std::fs::write(&b, text).unwrap(),
            None => std::fs::remove_file(&b).unwrap(),
        }
        let o = om_loop(&["govern", "integrate", s(out), "--into", s(root)]);
        assert_eq!(code(&o), 1, "{foreign:?}: {}", shown(&o));
        assert!(
            std::fs::read(&b).ok() != Some(merged.clone()),
            "{foreign:?}"
        );
        std::fs::write(&b, &merged).unwrap();
    }
    for (file, bytes) in files.iter().zip(&was) {
        std::fs::write(file, bytes).unwrap();
    }
}

/// `verify_governed` refuses, with `why`, the record whose entry of `kind`
/// names one more on its `key` line, chained again; the record is put back.
fn refuses_altered(out: &Path, kind: &str, key: &str, why: &str) {
    let gdir = out.join("govern");
    let was = [
        std::fs::read(gdir.join("govern.record")).unwrap(),
        std::fs::read(gdir.join("govern.head")).unwrap(),
    ];
    let mut bodies = parse_record(&was[0]).unwrap().0;
    let body = bodies.iter_mut().find(|b| b.starts_with(kind)).unwrap();
    let line = body
        .lines()
        .find(|l| l.starts_with(key))
        .unwrap()
        .to_string();
    let n: usize = line[key.len()..].parse().unwrap();
    *body = body.replace(&line, &format!("{key}{}", n + 1));
    let (text, head) = record_text(&bodies);
    std::fs::write(gdir.join("govern.record"), text).unwrap();
    std::fs::write(gdir.join("govern.head"), format!("{head}\n")).unwrap();
    let e = verify_governed(out, None).unwrap_err();
    assert!(e.contains(why), "{e}");
    std::fs::write(gdir.join("govern.record"), &was[0]).unwrap();
    std::fs::write(gdir.join("govern.head"), &was[1]).unwrap();
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let t = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &t);
        } else {
            std::fs::copy(e.path(), &t).unwrap();
        }
    }
}
