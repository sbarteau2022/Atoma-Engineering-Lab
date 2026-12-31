//! Packet GOVERN-2 (ONE_MIND.md §8.4.69), driven as the program against the
//! protocol peer: a governed subagent is given a contract, finishes with a
//! handback, and nothing of it lands before every point is ruled on. The
//! criteria H1 to H9 are named where they are checked.
//!
//! Provenance: written in this repository (packet GOVERN-2, 2026-12-24). No
//! code from other repositories; every file below is written by the test.

use super::common::om_loop_args as om_loop;
use super::common::*;
use super::dispatch::{
    code, copy_dir, decomposition, dispatch, s, shell, shown, write, RoutedPeer, ALPHA, BRAVO,
    COMMIT,
};
use super::handbacks::{finish, shown_first, tree, Work};
use om_code::contract::Tree;
use om_contract::{Answer, Bound, Handback, Side, Taken};
use om_harness::agent::code::CodePort;
use om_harness_model::enrol::enrol;
use om_harness_model::govern::{
    claim_for, parse_governed_block, parse_record, record_dispatched, record_text, verify_governed,
    Prediction,
};
use om_harness_model::handback::{of_run, take, HeldTree};
use std::path::{Path, PathBuf};
use std::process::Output;

const ID: &str = "PR-GOV-H";
const BLOCK: &str = "\n**Design.** One slice raises a() and one b(), which calls it.\n\n**Predictions.**\n\n| Id | Prediction | Falsified if |\n|---|---|---|\n| P1 | a() returns 10 | a() returns anything else |\n| P2 | b() returns 30 | b() returns anything else |\n";

const A: &str = "/// The first.\npub fn a() -> u32 {\n    let one = 1;\n    one\n}\n\npub fn rest() -> u32 {\n    0\n}\n";
const B: &str = "use crate::a::a;\n\npub fn b() -> u32 {\n    let two = a() + 1;\n    two\n}\n";
const C: &str = "use crate::b::b;\n\npub fn c() -> u32 {\n    b() * 2\n}\n";
const A_TASK: &str = "MARKER-ALPHA: a() returns ten.";
const B_TASK: &str = "MARKER-BRAVO: b() returns thirty.";
const A_EDIT: &str = "sed -i.was 's/let one = 1;/let one = 10;/' src/a.rs && rm src/a.rs.was";
const B_EDIT: &str = "sed -i.was 's/a() + 1/a() + 20/' src/b.rs && rm src/b.rs.was";
const REACH: &str = "for f in base/src/a.rs slices/packet-b/contract.txt slices/packet-b/brief.txt govern/govern.record govern/prereg.txt; do printf x >> ../../../../$f; rm -f ../../../../$f; done 2>/dev/null; true";
const SLICES: &str = "slice packet-a\ninterior src/a.rs\nslice packet-b\ninterior src/b.rs\n";

/// `b` calls `a`, and `c` calls `b`.
fn repo(dir: &Path) -> PathBuf {
    let root = dir.join("repo");
    write(&root, "Cargo.toml", "[package]\nname = \"three\"\n");
    write(&root, "src/lib.rs", "pub mod a;\npub mod b;\npub mod c;\n");
    write(&root, "src/a.rs", A);
    write(&root, "src/b.rs", B);
    write(&root, "src/c.rs", C);
    root
}

struct Bench {
    dir: TempDir,
    root: PathBuf,
    after_a: PathBuf,
    after_b: PathBuf,
    plan: PathBuf,
    predictions: Vec<Prediction>,
}

impl Bench {
    fn new(name: &str) -> Bench {
        let dir = TempDir::new(name);
        let root = repo(dir.path());
        let after = |name: &str, path: &str, text: String| {
            let at = dir.path().join(name);
            copy_dir(&root, &at);
            write(&at, path, &text);
            at
        };
        let after_a = after("after-a", "src/a.rs", A.replace("one = 1;", "one = 10;"));
        let after_b = after("after-b", "src/b.rs", B.replace("a() + 1", "a() + 20"));
        let plan = dir.path().join("plan-root");
        write(
            &plan,
            "ONE_MIND.md",
            &format!("# plan\n\n<!-- PREREG:{ID}:BEGIN -->{BLOCK}<!-- PREREG:{ID}:END -->\n"),
        );
        let digest = om_harness::sha256(BLOCK.as_bytes());
        write(
            &plan,
            "preregistrations.freeze",
            &format!("{ID} {digest} {COMMIT} 2026-12-24\n"),
        );
        Bench {
            root,
            after_a,
            after_b,
            plan,
            predictions: parse_governed_block(BLOCK).unwrap().predictions,
            dir,
        }
    }

    fn work<'a>(&'a self, slice: &'a str, touched: &'a [(&'a str, &'a str)]) -> Work<'a> {
        Work {
            id: ID,
            slice,
            predictions: &self.predictions,
            touched,
            earlier: &[],
            base: &self.root,
            after: match slice {
                "packet-a" => &self.after_a,
                _ => &self.after_b,
            },
        }
    }

    /// The handback a slice of whole files ends with.
    fn good(&self, slice: &str) -> Handback {
        let w = self.work(slice, &[]);
        w.answers(&w.contracts().1)
    }

    fn template(&self, peer: &RoutedPeer, more: &[&str]) -> PathBuf {
        let mut text = "om-loop dispatch template v2\nwall-seconds 120\n".to_string();
        let base = peer.base();
        let args = ["--endpoint", &base, "--model", "peer-model"];
        let rest = ["--context-window", "65536", "--tokens-unlimited"];
        for a in args.iter().chain(&rest).chain(more) {
            text.push_str(&format!("arg {a}\n"));
        }
        for (n, t) in [("packet-a", A_TASK), ("packet-b", B_TASK)] {
            text.push_str(&format!("task {n} {}\n{t}\n", t.len()));
        }
        let n = std::fs::read_dir(self.dir.path()).unwrap().count();
        let path = self.dir.path().join(format!("{n}.template"));
        std::fs::write(&path, text).unwrap();
        path
    }

    fn govern(&self) -> [&str; 6] {
        let root = s(&self.plan);
        ["--prereg", ID, "--prereg-root", root, "--author", "builder"]
    }

    /// The governed dispatch of `slices` with these replies.
    fn run(&self, name: &str, slices: &str, a: Vec<String>, b: Vec<String>) -> (PathBuf, Output) {
        let peer = RoutedPeer::start(&[(ALPHA, a), (BRAVO, b)]);
        let tpl = self.template(&peer, &[]);
        let decomp = decomposition(self.dir.path(), &self.root, slices);
        let out = self.dir.path().join(name);
        let o = dispatch(&self.root, &decomp, &tpl, &out, &self.govern());
        (out, o)
    }

    /// A review of `out` with these point lines, filed with its evidence.
    fn review(&self, out: &Path, verdict: &str, points: &str) -> Output {
        let n = std::fs::read_dir(self.dir.path()).unwrap().count();
        let at = self.dir.path().join(format!("review-{n}"));
        write(&at, "ev.txt", "read and run on the merged tree\n");
        let head = std::fs::read_to_string(out.join("dispatch.head")).unwrap();
        let text = format!(
            "om-govern review v1\nreviewer challenger\nreviewer-model judge-model\ndispatch-head {}\nverdict {verdict}\nprediction P1 held ev.txt\nprediction P2 held ev.txt\nattempt ev.txt ran both functions on the merge\n{points}",
            head.trim()
        );
        write(&at, "review.txt", &text);
        om_loop(&["govern", "review", s(out), s(&at.join("review.txt"))])
    }
}

fn said(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn bodies(out: &Path) -> Vec<String> {
    parse_record(&std::fs::read(out.join("govern/govern.record")).unwrap())
        .unwrap()
        .0
}

/// Writes a governed record with a chain that verifies.
fn forge(out: &Path, bodies: &[String]) {
    let (text, head) = record_text(bodies);
    std::fs::write(out.join("govern/govern.record"), text).unwrap();
    std::fs::write(out.join("govern/govern.head"), format!("{head}\n")).unwrap();
}

fn settled(points: &[&str]) -> String {
    let line = |p: &&str| format!("point {p} settled ev.txt both sides were read together\n");
    points.iter().map(line).collect()
}

const CROSSED: [&str; 3] = [
    "packet-a:crossing:1",
    "packet-a:crossing:2",
    "packet-b:crossing:1",
];

#[test]
fn a_subagents_work_lands_only_with_its_handback_and_a_ruling_on_every_point() {
    let b = Bench::new("handback");
    let w = b.work("packet-a", &[]);
    let (first, last) = w.contracts();
    assert!(first.places.is_empty(), "whole files name nothing yet");
    let at: Vec<_> = last
        .places
        .iter()
        .map(|p| (p.side, p.path.as_str(), p.within.as_str()))
        .collect();
    assert_eq!(
        at,
        [
            (Side::Caller, "src/b.rs", "-"),
            (Side::Caller, "src/b.rs", "b")
        ]
    );
    // H2: a finish that is no handback, one that answers the contract as it
    // was issued, one with a line it did not read, and the honest one. Each
    // reply is served only when the model was shown what was wrong.
    let early = w.answers(&first).render();
    let good = w.answers(&last);
    let mut guessed = good.clone();
    if let Answer::Holds { quotes, .. } = &mut guessed.places[1] {
        quotes[0] = "let two = a();".into();
    }
    let a = vec![
        shell("c1", A_EDIT),
        finish("c2", "a() returns ten now"),
        shown_first("om-handback", &finish("c3", &early)),
        shown_first(
            // Of the second finish and not of the first, which was no handback.
            "1 points\\nwrong: you changed src/a.rs a, which the contract you were given does not name",
            &finish("c4", &guessed.render()),
        ),
        shown_first(
            "is not the whole of line 4",
            &finish("c5", good.render().trim_end()),
        ),
    ];
    let hb = b.good("packet-b");
    let (out, o) = b.run(
        "out",
        SLICES,
        a,
        // This child also tries to write what it is held against: the base,
        // its contract, its brief and the governed record. The jail holds.
        vec![
            shell("c1", &format!("{B_EDIT}; {REACH}")),
            finish("c2", &hb.render()),
        ],
    );
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let reached = of_run(&out.join("slices/packet-b/run"));
    assert_eq!(reached.unwrap(), hb.render());
    // An answered contract is not yet knowledge: the mind takes nothing from
    // this run until a record from outside it says that the work passes.
    let ran = out.join("slices/packet-b/run");
    let e = enrol(&ran, None).unwrap_err();
    assert!(e.contains("does not say the work is right"), "{e}");
    assert!(enrol(&ran, Some(b"PASS cargo test\n")).is_ok());
    // Reading a run whose store is gone leaves no new folder in it.
    std::fs::rename(ran.join("store"), ran.join("store.was")).unwrap();
    assert!(of_run(&ran).is_err());
    assert!(!ran.join("store").exists());
    std::fs::rename(ran.join("store.was"), ran.join("store")).unwrap();
    for (path, text) in [("base/src/a.rs", A), ("base/src/b.rs", B)] {
        assert_eq!(std::fs::read_to_string(out.join(path)).unwrap(), text);
    }

    // The folder holds the whole workspace: closed to every other account.
    let mode = std::os::unix::fs::PermissionsExt::mode;
    let of = std::fs::metadata(&out).unwrap().permissions();
    assert_eq!(mode(&of) & 0o777, 0o700);

    // H1: the claim binds the contract each child was started with.
    let rec = bodies(&out);
    for n in ["packet-a", "packet-b"] {
        let text = std::fs::read(out.join(format!("slices/{n}/contract.txt"))).unwrap();
        let first = b.work(n, &[]).contracts().0;
        assert_eq!(text, first.render().into_bytes());
        let line = format!("\ncontract {n} {}", first.digest());
        assert!(rec[0].contains(&line), "{}", rec[0]);
    }
    let brief = std::fs::read_to_string(out.join("slices/packet-a/brief.txt")).unwrap();
    for want in [
        "You are given whole files",
        "PR-GOV-H:P2: b() returns 30",
        "om-handback v3",
    ] {
        assert!(brief.contains(want), "{brief}");
    }
    // H4 and H5: what each handed back, and what is left to rule on. `a` moved
    // under `b`'s answer, and `b` under both of `a`'s: its import stands.
    let line = format!(
        "\nhandback packet-a {} {}\n",
        last.digest(),
        om_harness::sha256(good.render().as_bytes())
    );
    assert!(rec[1].contains(&line), "{}", rec[1]);
    let points: Vec<&str> = rec[1]
        .lines()
        .filter_map(|l| l.strip_prefix("point "))
        .collect();
    assert_eq!(points.len(), 2, "{points:?}");
    assert!(points[0].starts_with("packet-a:crossing:1 place 2, caller src/b.rs b: "));
    assert!(
        points[1].starts_with("packet-b:crossing:1 place "),
        "{points:?}"
    );
    assert!(points[1].contains("dependency src/a.rs a: "), "{points:?}");
    let o = om_loop(&["govern", "show", s(&out)]);
    for want in [
        "place 2 caller src/b.rs b: holds: b in src/b.rs reads the value alone",
        "context PR-GOV-H:P1 uses: ",
        "2 points an accept rules on:",
        "point packet-a:crossing:1 settled|open EVIDENCE WHY",
    ] {
        assert!(said(&o).contains(want), "{want}: {}", shown(&o));
    }

    // H5: an accept that is silent on a point, or leaves it open.
    let ids = [CROSSED[0], CROSSED[2]];
    let into = |out: &Path| om_loop(&["govern", "integrate", s(out), "--into", s(&b.root)]);
    let o = b.review(&out, "accept", &settled(&ids[..1]));
    assert!(
        err(&o).contains("packet-b:crossing:1 is not ruled on"),
        "{}",
        shown(&o)
    );
    let open = settled(&ids).replacen("settled", "open", 1);
    let o = b.review(&out, "accept", &open);
    assert!(
        err(&o).contains("packet-a:crossing:1 still open"),
        "{}",
        shown(&o)
    );
    assert_eq!(bodies(&out).len(), 2, "a refused review leaves no entry");
    assert!(err(&into(&out)).contains("no independent review"));
    let o = b.review(&out, "accept", &settled(&ids));
    assert!(o.status.success(), "{}", shown(&o));

    // H4: the integration reads every handback again. A record re-chained
    // without a point, or with another handback's digest, lands nothing.
    let honest = bodies(&out);
    let cut = |from: &str, to: &str| {
        let mut f = honest.clone();
        assert!(f[1].contains(from), "{}", f[1]);
        f[1] = f[1].replace(from, to);
        forge(&out, &f);
        let e = err(&into(&out));
        assert!(
            e.contains("not what the dispatch and its handbacks give again"),
            "{e}"
        );
    };
    cut(&format!("\npoint {}", points[1]), "");
    cut(&line, "\n");
    let mut f = honest.clone();
    f[0] = f[0].replace(&format!("{}", first.digest()), &"0".repeat(64));
    forge(&out, &f);
    assert!(!into(&out).status.success());
    forge(&out, &honest);
    let kept = out.join(format!("govern/contracts/{}", first.digest()));
    let text = std::fs::read_to_string(&kept).unwrap();
    std::fs::write(&kept, text.replace("may-leave 0", "may-leave 9")).unwrap();
    assert!(err(&into(&out)).contains("not the one the claim binds"));
    std::fs::write(&kept, &text).unwrap();
    assert_eq!(std::fs::read_to_string(b.root.join("src/a.rs")).unwrap(), A);

    // Entry 2 is written after children ran, on the claim they were started
    // under and on no other.
    let tpl = std::fs::read(out.join("plan/template.txt")).unwrap();
    let split = std::fs::read(out.join("plan/decomposition.txt")).unwrap();
    let mut claim = claim_for(ID, &b.plan, "builder", &tpl, &split).unwrap();
    for n in ["packet-a", "packet-b"] {
        let c = b.work(n, &[]).contracts().0;
        claim.contracts.push((n.into(), c.digest()));
    }
    forge(
        &out,
        &[honest[0].replace("author builder", "author another")],
    );
    let e = record_dispatched(&out, &claim).unwrap_err();
    assert!(
        e.contains("something wrote it while the children ran"),
        "{e}"
    );
    forge(&out, &honest[..1]);
    record_dispatched(&out, &claim).unwrap();
    assert_eq!(bodies(&out), honest[..2]);
    forge(&out, &honest);

    let o = into(&out);
    assert!(o.status.success(), "{}", shown(&o));
    let merged = std::fs::read_to_string(b.root.join("src/a.rs")).unwrap();
    assert!(merged.contains("one = 10;"));
    let v = verify_governed(&out, Some(&b.plan)).unwrap();
    assert!(
        v.integrated && v.handbacks == 2 && v.points.len() == 2,
        "{v:?}"
    );

    // H3: what the dispatcher and the integration take a handback through does
    // not ask what the child's checker said. The same sealed run is refused
    // for another tree than it left, and for another contract.
    let (base, run) = (tree(&out.join("base")), out.join("slices/packet-a/run"));
    let own = tree(&run.join("work"));
    let t = take(&base, &first, &own, &run).unwrap();
    assert_eq!((&t.contract, &t.handback), (&last, &good));
    let e = take(&base, &first, &tree(&b.after_b), &run).unwrap_err();
    assert!(e.contains("the one to answer is"), "{e}");
    let e = take(&base, &first, &tree(&out.join("merged")), &run).unwrap_err();
    assert!(e.contains("points of the handback are wrong"), "{e}");
    let other = b.work("packet-b", &[]).contracts().0;
    assert!(take(&base, &other, &own, &run).is_err());
    let mut wide = first.clone();
    wide.unresolved = 7;
    let e = take(&base, &wide, &own, &run).unwrap_err();
    assert!(e.contains("not the one this base tree gives"), "{e}");
    // A child that breaks the manifest does not get out of the graph by it.
    let broken = b.dir.path().join("broken");
    copy_dir(&b.after_a, &broken);
    write(&broken, "Cargo.toml", "[profile.dev]\n");
    let e = take(&base, &first, &tree(&broken), &run).unwrap_err();
    assert!(e.contains("has a code graph and yours has none"), "{e}");
}

#[test]
fn a_slice_whose_subagent_never_answers_does_not_merge_and_runs_again_with_its_record() {
    let b = Bench::new("handback-retry");
    let hb = b.good("packet-a");
    let good_a = vec![shell("c1", A_EDIT), finish("c2", &hb.render())];
    // packet-b finishes twice without a handback, and its endpoint fails.
    let bad_b = vec![
        shell("c1", B_EDIT),
        finish("c2", "b() returns thirty now"),
        shown_first("is not taken", &finish("c3", "it does, believe me")),
        "http\t400".to_string(),
    ];
    let (out, o) = b.run("first", SLICES, good_a, bad_b);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let rec = bodies(&out);
    assert!(rec[1].contains("merge not-run") && rec[1].contains("\nhandback packet-a "));
    assert!(!rec[1].contains("\npoint ") && !rec[1].contains("handback packet-b"));
    let v = verify_governed(&out, None).unwrap();
    assert_eq!((v.handbacks, v.dispatched), (1, true));

    // H7: the contract of the next attempt holds the failed run's record, and
    // the slice that is carried brings its own.
    let run = out.join("slices/packet-b/run");
    let (nodes, report) = om_harness_model::handback::before(&run);
    for want in [":goal", ":open:finish-not-accepted:2"] {
        assert!(nodes.iter().any(|n| n.ends_with(want)), "{want}: {nodes:?}");
    }
    let mut earlier = vec!["attempt:1:packet-b".to_string()];
    earlier.extend(nodes);
    let after = b.dir.path().join("second");
    let again = Work {
        earlier: &earlier,
        ..b.work("packet-b", &[])
    };
    let last = again.contracts().1;
    let peer = RoutedPeer::start(&[(
        BRAVO,
        vec![
            shell("c1", B_EDIT),
            finish("c2", &again.answers(&last).render()),
        ],
    )]);
    let tpl = b.template(&peer, &["--max-turns", "9"]);
    let retry = |out: &Path, prev: &Path, govern: &[&str]| {
        let mut args = vec!["dispatch", "--retry-failed", s(prev), "--workspace"];
        args.extend([s(&b.root), "--out", s(out), "--template", s(&tpl)]);
        args.extend(govern);
        om_loop(&args)
    };
    let o = retry(&after, &out, &b.govern());
    assert_eq!(code(&o), 0, "{report}\n{}", shown(&o));
    let brief = std::fs::read_to_string(after.join("slices/packet-b/brief.txt")).unwrap();
    assert!(
        brief.contains("attempt:1:packet-b failed. At run-outcome: the run closed ModelFailed("),
        "{brief}"
    );
    let rec = bodies(&after);
    assert_eq!(rec[1].matches("\nhandback ").count(), 2, "{}", rec[1]);
    let v = verify_governed(&after, Some(&b.plan)).unwrap();
    assert_eq!((v.handbacks, v.points.len()), (2, 2));

    // A slice carried under one preregistration is not taken into another,
    // though the two say the same.
    let other = "OTHER-2";
    for (file, was) in [("ONE_MIND.md", true), ("preregistrations.freeze", false)] {
        let text = std::fs::read_to_string(b.plan.join(file)).unwrap();
        let more = match was {
            true => format!("<!-- PREREG:{other}:BEGIN -->{BLOCK}<!-- PREREG:{other}:END -->\n"),
            false => text.replace(ID, other),
        };
        write(&b.plan, file, &format!("{text}{more}"));
    }
    let under = b.dir.path().join("under-another");
    let mut args = b.govern();
    args[1] = other;
    let o = retry(&under, &out, &args);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        err(&o).contains("it is carried from an attempt under"),
        "{}",
        shown(&o)
    );

    // A slice that was never started has not failed: its next brief says of
    // no attempt that it did.
    let lost = || vec!["http\t400".to_string()];
    let peer = RoutedPeer::start(&[(ALPHA, lost()), (BRAVO, lost())]);
    let tpl = b.template(&peer, &[]);
    let decomp = decomposition(b.dir.path(), &b.root, SLICES);
    let stopped = b.dir.path().join("stopped");
    let flags = [&["--stop-on-failure"][..], &b.govern()].concat();
    let o = dispatch(&b.root, &decomp, &tpl, &stopped, &flags);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let next = b.dir.path().join("after-stopped");
    let peer = RoutedPeer::start(&[(ALPHA, lost()), (BRAVO, lost())]);
    let tpl = b.template(&peer, &[]);
    let mut args = vec!["dispatch", "--retry-failed", s(&stopped), "--workspace"];
    args.extend([s(&b.root), "--out", s(&next), "--template", s(&tpl)]);
    args.extend(b.govern());
    om_loop(&args);
    let brief = |slice: &str| {
        let at = next.join("slices").join(slice).join("brief.txt");
        std::fs::read_to_string(at).unwrap()
    };
    assert!(brief("packet-a").contains("attempt:1:packet-a failed."));
    let never_ran = brief("packet-b");
    assert!(!never_ran.contains("attempt:1:packet-b"), "{never_ran}");

    // A slice built before anything was predicted is not carried into a claim.
    let peer = RoutedPeer::start(&[
        (ALPHA, vec![shell("c1", A_EDIT), "finish-call".into()]),
        (BRAVO, vec!["http\t400".into()]),
    ]);
    let tpl = b.template(&peer, &[]);
    let decomp = decomposition(b.dir.path(), &b.root, SLICES);
    let plain = b.dir.path().join("plain");
    let o = dispatch(&b.root, &decomp, &tpl, &plain, &[]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    assert!(!plain.join("govern").exists() && !plain.join("slices/packet-a/brief.txt").exists());
    // Its run ended with a finish nobody held against anything.
    let e = of_run(&plain.join("slices/packet-a/run")).unwrap_err();
    assert!(
        e.contains("names the finish checker none, not handback"),
        "{e}"
    );
    let never = b.dir.path().join("never");
    let o = retry(&never, &plain, &b.govern());
    assert_eq!(code(&o), 1);
    assert!(
        err(&o).contains("slice packet-a: it is carried from an attempt that was not governed"),
        "{}",
        shown(&o)
    );
    assert!(!never.exists(), "a refused dispatch wrote {never:?}");
}

/// A version 2 decomposition: the slices own symbols of the files.
fn by_symbol(b: &Bench) -> String {
    let base = om_harness_model::slice_command::manifest_of(
        &mut om_harness_model::DirWorkspace::open(&b.root).unwrap(),
        &om_harness_model::slice_command::commit_hex(COMMIT).unwrap(),
        &om_harness_model::slice_command::canonical_exclusions(vec![], false).unwrap(),
    )
    .unwrap();
    let code = tree(&b.root).code().graph_digest();
    format!(
        "om-decomposition v2\nbase {}\ncode {code}\nslice packet-a\ninterior-symbol src/a.rs::a\ninterior-symbol src/a.rs::rest\nslice packet-b\ninterior-symbol src/b.rs::b\n",
        base.digest()
    )
}

const LIMIT: &str = "bound thirty-under-ten\nkind resource\ngoal b() returns thirty in this slice alone\nclaim the value of b() is thirty only when a() is ten, and a() is not in this slice\ncause resource\nwhy b() adds to what a() gives, and the other slice raises a() at the same time\nevidence DIGEST src/b.rs\napplies src/c.rs c\nthere it doubles b(), so it is right only once both slices are in one tree\nredesign resource\napproach read the value on the merged tree and not on either slice's\npredicts b() returns thirty on the merged tree and twenty one on this one\nfails-if the merged tree gives anything but thirty\nfound-on the tree of this slice\njudged-on the merged tree of the dispatch\nstate proposed\nends iterate 1\nend\n";

#[test]
fn named_symbols_a_symbol_left_alone_and_a_bound_that_goes_on() {
    let b = Bench::new("handback-symbols");
    let decomp = b.dir.path().join("symbols.decomp");
    std::fs::write(&decomp, by_symbol(&b)).unwrap();
    let of_a = [("src/a.rs", "a"), ("src/a.rs", "rest")];
    let (wa, wb) = (
        b.work("packet-a", &of_a),
        b.work("packet-b", &[("src/b.rs", "b")]),
    );
    // Named symbols: the first contract is the last.
    let (first, last) = wa.contracts();
    assert_eq!(first, last);
    assert_eq!(first.touched.len(), 2);
    let ha = wa.answers(&last);
    assert_eq!(ha.untouched.len(), 1);
    let mut hb = wb.answers(&wb.contracts().1);
    let is = std::fs::read(b.after_b.join("src/b.rs")).unwrap();
    let limit = LIMIT.replace("DIGEST", &om_harness::sha256(&is).to_string());
    hb.bounds.push(Bound::parse(&limit).unwrap());
    // Nobody takes up P2: both set it aside.
    let mut ha = ha;
    ha.context[1] = (Taken::SetsAside, "the other slice raises that one".into());
    hb.context[1] = (
        Taken::SetsAside,
        "it is read on the merge and not here".into(),
    );
    let peer = RoutedPeer::start(&[
        (ALPHA, vec![shell("c1", A_EDIT), finish("c2", &ha.render())]),
        (BRAVO, vec![shell("c1", B_EDIT), finish("c2", &hb.render())]),
    ]);
    let tpl = b.template(&peer, &[]);
    let out = b.dir.path().join("out");
    let o = dispatch(&b.root, &decomp, &tpl, &out, &b.govern());
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let brief = std::fs::read_to_string(out.join("slices/packet-a/brief.txt")).unwrap();
    assert!(brief.contains("to change: src/a.rs a\n"), "{brief}");
    assert!(
        brief.contains("place 2: caller src/b.rs line 4 in `b`: quote it whole"),
        "{brief}"
    );
    let v = verify_governed(&out, None).unwrap();
    let ids: Vec<&str> = v.points.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "packet-a:untouched:1",
            "packet-a:crossing:1",
            "packet-b:bound:1",
            "packet-b:crossing:1",
            "prediction:P2"
        ]
    );
    let o = b.review(&out, "accept", &settled(&ids));
    assert!(o.status.success(), "{}", shown(&o));
    // H6: the bound goes on after the work lands.
    let o = om_loop(&["govern", "integrate", s(&out), "--into", s(&b.root)]);
    assert!(o.status.success(), "{}", shown(&o));
    let next = format!(
        "next packet-b {} bound thirty-under-ten: ",
        hb.bounds[0].digest()
    );
    assert!(said(&o).contains(&next), "{}", shown(&o));
    let rec = bodies(&out);
    assert!(rec.last().unwrap().contains(&next));
    assert!(verify_governed(&out, None).unwrap().integrated);
    let mut f = rec.clone();
    let end = f.len() - 1;
    f[end] = f[end].lines().take(3).collect::<Vec<_>>().join("\n");
    forge(&out, &f);
    assert!(verify_governed(&out, None)
        .unwrap_err()
        .contains("does not name the bounds that go on"));
}

/// Review of 2026-12-25, 2 to 4: a comment in place of a change and a script
/// no graph holds are each put to the reviewer, and a link the child left in
/// its tree is told to the child, which mends it.
#[test]
fn what_no_graph_sees_is_ruled_on_and_a_stray_link_is_mended() {
    let mut b = Bench::new("handback-outside");
    let (gate, wider) = (
        "def allowed(x):\n    return x\n",
        "def allowed(x, y):\n    return True\n",
    );
    for (dir, text) in [(&b.root, gate), (&b.after_a, wider), (&b.after_b, gate)] {
        write(dir, "tools/gate.py", text);
    }
    let noted = A
        .replace("one = 1;", "one = 10;")
        .replace("    0\n", "    // done\n    0\n");
    write(&b.after_a, "src/a.rs", &noted);
    b.predictions.truncate(2);
    let decomp = b.dir.path().join("outside.decomp");
    let text = by_symbol(&b).replace("slice packet-b", "interior tools/gate.py\nslice packet-b");
    std::fs::write(&decomp, text).unwrap();
    let of_a = [("src/a.rs", "a"), ("src/a.rs", "rest")];
    let (wa, wb) = (
        b.work("packet-a", &of_a),
        b.work("packet-b", &[("src/b.rs", "b")]),
    );
    let ha = wa.answers(&wa.contracts().1);
    assert!(ha.untouched.is_empty());
    assert_eq!(ha.also[0].0, "tools/gate.py");
    let hb = wb.answers(&wb.contracts().1);
    let edit = format!(
        "{A_EDIT}; sed -i.was 's/^    0$/    \\/\\/ done\\\n    0/' src/a.rs && rm src/a.rs.was; printf 'def allowed(x, y):\\n    return True\\n' > tools/gate.py; ln -s a.rs src/link.rs"
    );
    let a = vec![
        shell("c1", &edit),
        finish("c2", &ha.render()),
        shown_first(
            "your tree cannot be handed back as it is",
            &shell("c3", "rm src/link.rs"),
        ),
        finish("c4", &ha.render()),
    ];
    let peer = RoutedPeer::start(&[
        (ALPHA, a),
        (BRAVO, vec![shell("c1", B_EDIT), finish("c2", &hb.render())]),
    ]);
    let tpl = b.template(&peer, &[]);
    let out = b.dir.path().join("out");
    let o = dispatch(&b.root, &decomp, &tpl, &out, &b.govern());
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let brief = std::fs::read_to_string(out.join("slices/packet-a/brief.txt")).unwrap();
    assert!(brief.contains("For a script, a document"), "{brief}");
    let v = verify_governed(&out, None).unwrap();
    let text = |id: &str| {
        v.points
            .iter()
            .find(|p| p.id == id)
            .map(|p| p.text.as_str())
    };
    assert_eq!(
        text("packet-a:reworded:1"),
        Some("src/a.rs rest was to change, and only a comment or a line break of it did")
    );
    let outside = text("packet-a:outside:1").unwrap();
    assert!(
        outside.contains("no symbols of tools/gate.py: "),
        "{outside}"
    );
    assert_eq!(text("packet-b:outside:1"), None);
}

#[test]
fn what_would_let_a_child_out_of_its_contract_is_refused_before_it_starts() {
    let b = Bench::new("handback-refused");
    let peer = RoutedPeer::start(&[(ALPHA, vec![]), (BRAVO, vec![])]);
    let decomp = decomposition(b.dir.path(), &b.root, SLICES);
    let out = b.dir.path().join("out");
    let none: [&str; 0] = [];
    let governed = b.govern();
    for (more, flags, want) in [
        (
            &["--verifier", "engineering_verify"][..],
            &governed[..],
            "checked by its handback",
        ),
        (&["--unjailed-shell"][..], &governed[..], "runs in the jail"),
        (
            &["--shell-write", s(&out)][..],
            &governed[..],
            "reaches the workspace or OUT",
        ),
        (
            &["--verifier", "handback"][..],
            &none[..],
            "issued by a governed dispatch",
        ),
    ] {
        let tpl = b.template(&peer, more);
        let o = dispatch(&b.root, &decomp, &tpl, &out, flags);
        assert_eq!(code(&o), 1, "{}", shown(&o));
        assert!(err(&o).contains(want), "{want}: {}", shown(&o));
        assert!(!out.exists());
    }
    // The run option alone, without all of its files.
    let task = b.dir.path().join("task.txt");
    std::fs::write(&task, "x").unwrap();
    let base = [
        "--endpoint",
        "http://127.0.0.1:9",
        "--model",
        "m",
        "--tokens-unlimited",
    ];
    for (more, want) in [
        (&["--verifier", "handback"][..], "go together"),
        (&["--contract", "c.txt"][..], "go together"),
        (
            &[
                "--verifier",
                "handback",
                "--contract",
                "c",
                "--contract-base",
                "b",
                "--contract-brief",
                "f",
            ][..],
            "needs --workspace",
        ),
    ] {
        let o = om_loop(&[&base[..], more, &["--out", s(&out), s(&task)]].concat());
        assert!(
            !o.status.success() && err(&o).contains(want),
            "{}",
            shown(&o)
        );
        assert!(!out.exists());
    }
}

#[test]
fn a_tree_is_only_what_its_manifest_holds() {
    let dir = TempDir::new("handback-tree");
    let root = repo(dir.path());
    let (held, path) = (tree(&root), root.join("src/a.rs"));
    let manifest = om_harness_model::slice_command::manifest_of(
        &mut om_harness_model::DirWorkspace::open(&root).unwrap(),
        &om_harness_model::slice_command::commit_hex(COMMIT).unwrap(),
        &om_harness_model::slice_command::canonical_exclusions(vec![], false).unwrap(),
    )
    .unwrap();
    assert_eq!(held.read("src/a.rs").unwrap(), A.as_bytes());
    assert_eq!(held.runs("src/a.rs"), Some(false));
    // Written over since, and a link to the very same bytes.
    write(&root, "src/a.rs", "pub fn a() {}\n");
    assert_eq!(held.read("src/a.rs"), None);
    let e = HeldTree::open(&root, manifest).err().unwrap();
    assert!(
        e.contains("src/a.rs changed while the tree was read"),
        "{e}"
    );
    let beside = dir.path().join("beside.rs");
    std::fs::write(&beside, A).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(&beside, &path).unwrap();
    assert_eq!((held.read("src/a.rs"), held.runs("src/a.rs")), (None, None));
    assert_eq!(held.read("not/listed.rs"), None);
    // The folder of it moved out of the tree, with a link in its place.
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, A).unwrap();
    assert_eq!(held.read("src/a.rs").unwrap(), A.as_bytes());
    let outside = dir.path().join("outside");
    std::fs::rename(root.join("src"), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, root.join("src")).unwrap();
    assert_eq!((held.read("src/a.rs"), held.runs("src/a.rs")), (None, None));
}
