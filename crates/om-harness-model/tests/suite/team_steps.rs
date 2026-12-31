//! A finished team run started again from any turn of any of its agents
//! (packet TEAM-STEP, ONE_MIND.md §8.4.66.1). The replies are chosen by the
//! test (the protocol peer, not a model); the runs, the coordinator, the
//! gate, the merge and every log are the real ones.
//!
//! Provenance: written in this repository (packet TEAM-STEP, 2026-12-25).

use super::common::*;
use super::coord_runs::{attempt, clean_manifest, policy_file};
use super::dispatch::{code, copy_dir, s, shown, B_SCRIPT};
use super::report::{call, copy_tree, flip, redesigned, shell, team, text, Team};
use om_coord::spool::lay;
use om_coord::{tap_frame, CoordLog, Place, SpoolEndpoint};
use om_harness::ir::harness_loop::{bus::CoordKind, EntryKind};
use om_harness::{LoopLog, LoopReceipt};
use om_harness_model::dispatch::{parse_record_of, record_text_of};
use om_harness_model::tree::Tree;
use serde_json::json;
use std::path::Path;
use std::process::{Command, Output};

const KEEP: &[&str] = &["--keep-steps"];
const AGENTS: [&str; 2] = ["packet-a", "packet-b"];

/// The two agents of a team that both stall and are answered, `packet-b` the
/// second: its first command waits for the sign that `packet-a` gives in
/// `sign` once it has its answer. The turns these tests go back to need that
/// order. Had the coordinator read the start of `packet-b`'s turn 4 before it
/// answered `packet-a`, no line would have `packet-a` past its answer and
/// `packet-b` before its own, and turn 5 of `packet-a` would be refused, as it
/// must be (`om_coord::line`, where both orders are tested). Until 2026-12-25
/// a sleep of 1.5 s stood for the order, and a loaded machine broke it once.
fn both(sign: &Path) -> [Vec<String>; 2] {
    std::fs::create_dir(sign).unwrap();
    let sign = s(&sign.join("answered")).to_string();
    let mut a = redesigned();
    let edit = format!("{} && touch '{sign}'", super::dispatch::A_SCRIPT);
    a[4] = shell("c2", &edit);
    let wait = format!("until [ -e '{sign}' ]; do sleep 0.02; done; echo look");
    let b = vec![
        shell("bc1", &wait),
        attempt("bf0", 0, "{}"),
        attempt("bf1", 1, "{}"),
        call(
            "bp1",
            "propose",
            json!({"approach": "write b(), then send the clean manifest",
                "why": "an empty manifest is refused"}),
        ),
        shell("bc2", B_SCRIPT),
        attempt("bf2", 2, &clean_manifest()),
    ];
    [a, b]
}

fn answered(dir: &Path) -> Team {
    let policy = policy_file(dir, 16, 30_000, "close", "off");
    let sign = dir.join("sign");
    let more = [KEEP, &["--shell-write", s(&sign)]].concat();
    team(dir, both(&sign), &more, Some(&policy))
}

fn again(prev: &Path, root: &Path, agent: &str, turn: u32, out: &Path, more: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["dispatch", "--from", s(prev), "--from-agent", agent])
        .args(["--from-turn", &turn.to_string(), "--workspace", s(root)])
        .args(["--out", s(out)])
        .args(more)
        .output()
        .unwrap()
}

fn verify(out: &Path) -> Output {
    Command::new(recorder_path())
        .args(["dispatch", "verify", s(out)])
        .output()
        .unwrap()
}

fn run_log(out: &Path, agent: &str) -> LoopLog {
    let run = out.join("slices").join(agent).join("run");
    LoopLog::read_verified(&run.join("loop.log"), hex(&text(&run.join("loop.head")))).unwrap()
}

fn coord_log(out: &Path) -> CoordLog {
    let head = hex(&text(&out.join("coord/coord.head")));
    CoordLog::read_verified(&out.join("coord/coord.log"), head).unwrap()
}

fn merged(out: &Path) -> String {
    Tree::read(&out.join("merged"))
        .unwrap()
        .digest()
        .unwrap()
        .to_string()
}

/// The number after `key` on the line of `from.txt` that starts with `line`.
fn number(from: &str, line: &str, key: &str) -> Option<usize> {
    let line = from.lines().find(|l| l.starts_with(line)).unwrap();
    line.split(' ')
        .find_map(|w| w.strip_prefix(key))
        .map(|n| n.parse().unwrap())
}

/// Starts the team again and holds the new record to the old one: what was
/// kept is the same by digest, and the work comes out the same. Returns the
/// turn each agent was put back to; `None` is its end.
fn held(team: &Team, agent: &str, turn: u32, out: &Path) -> [Option<usize>; 2] {
    let done = again(
        &team.out,
        &team.root,
        agent,
        turn,
        out,
        &["--parallel", "2"],
    );
    assert_eq!(code(&done), 0, "{agent} {turn}: {}", shown(&done));
    let settings = "the settings of --from: [\"--endpoint\", \"http://127.0.0.1:";
    assert!(shown(&done).contains(settings), "{}", shown(&done));
    ok(&verify(out));
    // Every agent began, now or in the first run, with the plan's base.
    assert!(!text(&out.join("dispatch.record")).contains("\ncopy none\n"));
    let from = text(&out.join("from.txt"));
    if from.contains("coordinator: entries=") {
        let kept = number(&from, "coordinator: ", "entries=").unwrap();
        let (was, is) = (coord_log(&team.out), coord_log(out));
        assert_eq!(was.entries()[..kept], is.entries()[..kept], "{from}");
    }
    assert_eq!(merged(&team.out), merged(out), "{from}");
    AGENTS.map(|a| {
        let line = format!("slice {a}: ");
        let place = number(&from, &line, "turn=");
        let (was, is) = (run_log(&team.out, a), run_log(out, a));
        match number(&from, &line, "entry=") {
            None => assert_eq!(was.head(), is.head(), "{from}"),
            Some(n) => {
                assert_eq!(was.entries()[..n], is.entries()[..n], "{from}");
                // It asked the model again, once for each turn after what was
                // kept. (Not that the logs differ: they do by measured times
                // alone, and all of them were the same milliseconds once.)
                let turn = |e: &&LoopReceipt| matches!(e.body().kind, EntryKind::Turn(_));
                let turns = is.entries()[n..].iter().filter(turn).count();
                let sent = out.join("slices").join(a).join("run/transcript");
                let sent = std::fs::read_dir(sent).unwrap().map(|f| f.unwrap().path());
                let sent = sent.filter(|f| s(f).ends_with("-request.json")).count();
                assert!(turns > 0 && turns == sent, "{turns} {sent} {from}");
            }
        }
        place
    })
}

#[test]
fn a_team_goes_on_from_every_turn_of_every_agent() {
    let dir = TempDir::new("team-steps");
    let team = answered(dir.path());
    let mut both = 0;
    for (i, agent) in AGENTS.iter().enumerate() {
        for turn in 1..=6 {
            let out = dir.path().join(format!("{agent}-{turn}"));
            let places = held(&team, agent, turn, &out);
            assert_eq!(places[i], Some(turn as usize));
            // An agent goes back only for an answer it had taken in, and
            // then to the turn in which it proposed.
            if let Some(t) = places[1 - i] {
                assert_eq!(t, 4, "{agent} {turn}");
                both += 1;
            }
            // `packet-b` was answered long after `packet-a` began.
            if (*agent, turn) == ("packet-a", 1) {
                assert_eq!(places, [Some(1), Some(4)]);
            }
            // `packet-a` had ended when `packet-b` proposed.
            if (*agent, turn) == ("packet-b", 5) {
                assert_eq!(places, [None, Some(5)]);
            }
        }
    }
    assert!((1..12).contains(&both), "{both}");
    // A run started again is a run like any other: it is reported, shown
    // and started again.
    let first = dir.path().join("packet-a-3");
    om_report::compile(&first, &[], &dir.path().join("report")).unwrap();
    om_ares::record::events_of(&first).unwrap();
    let second = Team { out: first, ..team };
    // Here the two went on at once, and nothing says who was answered first:
    // turn 4, in which `packet-a` proposes, fits either order.
    held(&second, "packet-a", 4, &dir.path().join("twice"));
    let to = dir.path().join("before");
    let o = again(&second.out, &second.root, "packet-a", 2, &to, &[]);
    let e = refused(&o, 1);
    assert!(e.contains("which has the turns before it"), "{e}");
}

/// A nudge comes without being asked for: a run from before it is nudged by
/// the coordinator again, one from after it has it from the record.
#[test]
fn a_nudge_is_taken_in_once_from_every_turn() {
    let dir = TempDir::new("team-steps-nudge");
    let a = vec![
        shell("c1", "echo same"),
        shell("c2", "echo same"),
        shell("c3", "echo same"),
        shell("c4", "sleep 1.5"),
        shell("c5", super::dispatch::A_SCRIPT),
        attempt("f0", 0, &clean_manifest()),
    ];
    let b = vec![shell("bc1", B_SCRIPT), attempt("bf0", 0, &clean_manifest())];
    let policy = policy_file(dir.path(), 3, 0, "own", "on");
    let team = team(dir.path(), [a, b], KEEP, Some(&policy));
    let nudged = |out: &Path| {
        let log = run_log(out, "packet-a");
        Place::before(7, log.entries()).taken.len()
    };
    assert_eq!(nudged(&team.out), 1);
    for turn in 1..=6 {
        let out = dir.path().join(format!("again-{turn}"));
        let places = held(&team, "packet-a", turn, &out);
        assert_eq!(places, [Some(turn as usize), None]);
        assert_eq!(nudged(&out), 1, "{turn}");
    }
}

#[test]
fn without_a_coordinator_the_others_are_kept() {
    let dir = TempDir::new("team-steps-apart");
    let edit = |id: &str, script: &str, end: &str| {
        let done = json!({ "summary": clean_manifest() });
        vec![shell(id, script), call(end, "finish", done)]
    };
    let a = edit("c1", super::dispatch::A_SCRIPT, "f0");
    let team = team(dir.path(), [a, edit("bc1", B_SCRIPT, "bf0")], KEEP, None);
    // What a kept agent's child said has no bound where it is written, so
    // the attempt that keeps the agent copies it whatever its length.
    let said = "slices/packet-a/child.stderr";
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(team.out.join(said));
    file.unwrap().set_len((128 << 20) + 1).unwrap();
    let next = dir.path().join("again");
    let places = held(&team, "packet-b", 2, &next);
    assert_eq!(places, [None, Some(2)]);
    let kept = std::fs::metadata(next.join(said)).unwrap();
    assert_eq!(kept.len(), (128 << 20) + 1);
}

#[test]
fn what_cannot_be_gone_on_from_is_refused_by_name() {
    let dir = TempDir::new("team-steps-refused");
    let at = |name: &str| dir.path().join(name);
    let team = answered(dir.path());
    let out = at("again");
    let says =
        |prev: &Path, root: &Path, agent: &str, turn: u32, out: &Path, more: &[&str], why| {
            let o = again(prev, root, agent, turn, out, more);
            assert_ne!(code(&o), 0, "{}", shown(&o));
            assert!(shown(&o).contains(why), "{why}: {}", shown(&o));
            assert!(!out.join("slices").exists(), "{why}");
        };
    let (prev, root) = (&*team.out, &*team.root);
    says(
        prev,
        root,
        "packet-c",
        1,
        &out,
        &[],
        "no agent of that name ran",
    );
    says(prev, root, "packet-a", 7, &out, &[], "turn");
    says(
        prev,
        root,
        "packet-a",
        2,
        &prev.join("in"),
        &[],
        "only read",
    );
    let settled = "takes the plan, the settings and the coordinator";
    says(
        prev,
        root,
        "packet-a",
        2,
        &out,
        &["--template", "t"],
        settled,
    );
    let alone = Command::new(recorder_path())
        .args([
            "dispatch",
            "--from",
            s(prev),
            "--workspace",
            s(root),
            "--out",
            s(&out),
        ])
        .output()
        .unwrap();
    assert!(shown(&alone).contains("come together"), "{}", shown(&alone));
    // Another tree than the one the team began with.
    let other = at("other");
    copy_dir(root, &other);
    std::fs::write(other.join("src/b.rs"), "pub fn b() {}\n").unwrap();
    says(prev, &other, "packet-a", 2, &out, &[], "base");
    // A record that was changed.
    let cut = at("cut");
    copy_tree(prev, &cut);
    flip(&cut.join("slices/packet-b/run/loop.log"));
    says(&cut, root, "packet-a", 2, &out, &[], "does not verify");
}

/// An agent that was put to a turn and stopped before it made an entry of
/// its own leaves a record that is as true as any other (found by the second
/// reader).
#[test]
fn an_agent_stopped_before_its_first_new_entry_is_verified() {
    let dir = TempDir::new("team-steps-early");
    // A variable that is set here and not at the start again: the agents
    // then refuse their options, before their runs begin.
    let set = "CARGO_PKG_NAME";
    let policy = policy_file(dir.path(), 16, 30_000, "close", "off");
    let sign = dir.path().join("sign");
    let more = [
        "--keep-steps",
        "--api-key-env",
        set,
        "--shell-write",
        s(&sign),
    ];
    let team = team(dir.path(), both(&sign), &more, Some(&policy));
    let start = |name: &str, more: &[&str]| {
        let out = dir.path().join(name);
        let o = Command::new(recorder_path())
            .args(["dispatch", "--from", s(&team.out), "--from-agent"])
            .args(["packet-a", "--from-turn", "1", "--workspace"])
            .args([s(&team.root), "--out", s(&out)])
            .args(more)
            .env_remove(set)
            .output()
            .unwrap();
        assert_eq!(code(&o), 3, "{}", shown(&o));
        ok(&verify(&out));
        out
    };
    // Both refuse; and the first one's refusal keeps the other from starting.
    start("both", &["--parallel", "2"]);
    let one = start("one", &["--stop-on-failure"]);
    assert!(text(&one.join("dispatch.record")).contains("status not-started"));
    // Stopped once its run had said where it starts.
    let whole = dir.path().join("whole");
    assert_eq!(held(&team, "packet-a", 1, &whole), [Some(1), Some(4)]);
    let run = "slices/packet-b/run";
    std::fs::create_dir_all(one.join(run)).unwrap();
    std::fs::copy(
        whole.join(run).join("from.txt"),
        one.join(run).join("from.txt"),
    )
    .unwrap();
    ok(&verify(&one));
    an_agent_lost_before_what_was_laid_was_read_is_verified(&one, &dir.path().join("lost"));
    // What is said of such an agent is held to what was laid for it.
    let was = text(&one.join("from.txt"));
    let b = was
        .lines()
        .find(|l| l.starts_with("slice packet-b: "))
        .unwrap();
    let n = number(&was, "slice packet-b: ", "entry=").unwrap();
    for with in [
        b.replace("turn=4", "turn=3"),
        b.replace(&format!("entry={n}"), &format!("entry={}", n - 1)),
        b.replace(&format!("entry={n}"), "entry=99999"),
        format!("{b}0"),
    ] {
        let e = shown(&forged(&one, &was.replace(b, &with)));
        assert!(
            e.contains("slice packet-b is not what the record holds"),
            "{with}: {e}"
        );
    }
    // The same of one that had gone on for a while: of every place in its
    // chain only the true one passes.
    let tap = "spool/packet-b/tap.log";
    std::fs::copy(whole.join(tap), one.join(tap)).unwrap();
    let log = run_log(&whole, "packet-b");
    assert!(log.entries().len() > n + 5);
    let (start, _) = b.split_once(" entry=").unwrap();
    let passes = |k: &usize| {
        let line = format!("{start} entry={k} after={}", log.entries()[k - 1].digest());
        code(&forged(&one, &was.replace(b, &line))) == 0
    };
    let passed: Vec<usize> = (1..=log.entries().len()).filter(passes).collect();
    assert_eq!(passed, [n]);
}

/// Review 2 of om-coord: `packet-b` spoiled the tap laid for it before the
/// coordinator had read it, and is lost there. The record of the team stands.
/// The coordinator of `one` is made to die where the first run's was put back
/// to, and recovered.
fn an_agent_lost_before_what_was_laid_was_read_is_verified(one: &Path, out: &Path) {
    copy_tree(one, out);
    let kept = number(&text(&out.join("from.txt")), "coordinator: ", "entries=").unwrap();
    let journal = out.join("coord/coord.log");
    let bytes = std::fs::read(&journal).unwrap();
    let frames = |mut at: usize, bytes: &[u8], n: usize| {
        for _ in 0..n {
            at += 36 + u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        }
        at
    };
    std::fs::write(&journal, &bytes[..frames(14, &bytes, kept)]).unwrap();
    std::fs::remove_file(out.join("coord/coord.head")).unwrap();
    let tap = out.join("spool/packet-b/tap.log");
    let laid = std::fs::read(&tap).unwrap();
    let spoiled = [&laid[..frames(0, &laid, 3)], &[0; 40]].concat();
    std::fs::write(&tap, spoiled).unwrap();
    let args = ["dispatch", "recover-coord", s(out)];
    ok(&Command::new(recorder_path()).args(args).output().unwrap());
    let log = coord_log(out);
    assert!(log.lost(b"packet-b").is_some() && log.lost(b"packet-a").is_none());
    assert_eq!(log.read_of(b"packet-b").unwrap().0, 3);

    let CoordKind::Close { sent, took } = log.entries().last().unwrap().body().kind else {
        panic!("not closed");
    };
    let done = format!(
        "head {}\nentries {}\nsent {sent}\ntook {took}\n",
        log.head(),
        log.len()
    );
    let record = std::fs::read(out.join("dispatch.record")).unwrap();
    let (coordinated, mut bodies, _) = parse_record_of(&record).unwrap();
    let of = |b: &&mut String| b.starts_with("kind coordinator\n");
    let body = bodies.iter_mut().find(of).unwrap();
    let from = body.find("\nhead ").unwrap() + 1;
    let to = body.find("faults ").unwrap();
    body.replace_range(from..to, &done);
    let (now, head) = record_text_of(coordinated, &bodies);
    std::fs::write(out.join("dispatch.record"), now).unwrap();
    std::fs::write(out.join("dispatch.head"), format!("{head}\n")).unwrap();
    let o = verify(out);
    ok(&o);
    let said = shown(&o);
    assert!(
        said.contains("agent packet-b not watched to its end"),
        "{said}"
    );
    // The turn it was put to is still held to the one it was told.
    let was = text(&out.join("from.txt"));
    let with = was.replace("slice packet-b: turn=4 ", "slice packet-b: turn=3 ");
    assert_ne!(was, with);
    let e = shown(&forged(out, &with));
    assert!(
        e.contains("slice packet-b is not what the record holds"),
        "{e}"
    );
}

/// Review 3 of om-coord, finding 8: a run whose up queue no longer holds what
/// its coordinator took is not gone on from.
#[test]
fn a_run_whose_sent_messages_were_changed_is_not_gone_on_from() {
    let dir = TempDir::new("team-steps-up");
    let team = answered(dir.path());
    let up = team.out.join("spool/packet-a/up");
    let mut files: Vec<_> = std::fs::read_dir(&up)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let done = files.last().unwrap();
    let bytes = std::fs::read(done).unwrap();
    std::fs::remove_file(done).unwrap();
    let place = files.len();
    let other = up.join(om_coord::spool::file_name(
        place as u64,
        &om_harness::sha256(b"x"),
    ));
    std::fs::write(&other, b"x").unwrap();
    for out in ["changed", "gone"] {
        let out = dir.path().join(out);
        let o = again(&team.out, &team.root, "packet-b", 4, &out, &[]);
        let e = shown(&o);
        assert!(!o.status.success(), "{e}");
        let said = "an agent's message is not there as its coordinator took it (agent=packet-a, ";
        assert!(
            e.contains(said) && e.contains(&format!("message={place})")),
            "{e}"
        );
        std::fs::remove_file(&other).ok();
    }
    std::fs::write(done, bytes).unwrap();
    let out = dir.path().join("whole");
    ok(&again(&team.out, &team.root, "packet-b", 4, &out, &[]));
}

/// Writes `from.txt` of the dispatch in `out`, with a record forged to name
/// it, and verifies.
fn forged(out: &Path, from: &str) -> Output {
    std::fs::write(out.join("from.txt"), from).unwrap();
    let record = std::fs::read(out.join("dispatch.record")).unwrap();
    let (coordinated, mut bodies, _) = parse_record_of(&record).unwrap();
    let was = bodies[0].lines().find(|l| l.starts_with("from ")).unwrap();
    let with = format!("from {}", om_harness::sha256(from.as_bytes()));
    bodies[0] = bodies[0].replace(was, &with);
    let (text, head) = record_text_of(coordinated, &bodies);
    std::fs::write(out.join("dispatch.record"), text).unwrap();
    std::fs::write(out.join("dispatch.head"), format!("{head}\n")).unwrap();
    verify(out)
}

/// Hypothesis H-TEAM-4.
#[test]
fn an_edit_of_what_was_laid_is_refused() {
    let dir = TempDir::new("team-steps-edits");
    let team = answered(dir.path());
    let out = dir.path().join("again");
    held(&team, "packet-a", 5, &out);

    // from.txt, each line of it; and left out.
    let from = out.join("from.txt");
    let was = text(&from);
    for i in 0..was.lines().count() {
        let mut lines: Vec<String> = was.lines().map(str::to_string).collect();
        lines[i].push('0');
        std::fs::write(&from, lines.join("\n") + "\n").unwrap();
        let e = shown(&verify(&out));
        assert!(e.contains("not the one the plan names"), "{e}");
    }
    let record = ["dispatch.record", "dispatch.head"].map(|f| std::fs::read(out.join(f)).unwrap());
    // With the plan's digest made to match: its lines are held to the
    // coordinator's chain, to each slice's arguments and to each agent's own
    // record.
    let names = |text: &str| forged(&out, text);
    ok(&names(&was));
    let line = |start: &str| was.lines().find(|l| l.starts_with(start)).unwrap();
    let chain = coord_log(&out);
    let (a, b) = (line("slice packet-a: "), line("slice packet-b: "));
    let a_end = format!(
        "slice packet-a: end run={}",
        run_log(&out, "packet-a").head()
    );
    let all = format!("coordinator: entries={} head={}", chain.len(), chain.head());
    for (line, with) in [
        (line("agent: "), "agent: packet-b"),
        (line("turn: "), "turn: 4"),
        (line("coordinator: "), "coordinator: x"),
        (line("coordinator: "), "coordinator: none"),
        (line("coordinator: "), &all),
        (a, "slice packet-a: x"),
        (a, "slice packet-a: new"),
        (a, &a_end),
        (b, "slice packet-b: x"),
        (b, "slice packet-b: new"),
        (b, ""),
        (b, &format!("{b}\nslice packet-c: new")),
    ] {
        let e = shown(&names(&was.replace(line, with)));
        assert!(e.contains("is not what the record holds"), "{with}: {e}");
    }
    for (file, bytes) in ["dispatch.record", "dispatch.head"].iter().zip(&record) {
        std::fs::write(out.join(file), bytes).unwrap();
    }
    std::fs::write(&from, &was).unwrap();
    ok(&verify(&out));
    std::fs::remove_file(&from).unwrap();
    assert!(!verify(&out).status.success());
    std::fs::write(team.out.join("from.txt"), &was).unwrap();
    let e = shown(&verify(&team.out));
    assert!(e.contains("a plan that names none"), "{e}");
    std::fs::remove_file(team.out.join("from.txt")).unwrap();

    // The queues an agent at a turn is given.
    let log = run_log(&team.out, "packet-a");
    let start = om_harness::start_of_turn(&log, 5).unwrap();
    let shared = &log.entries()[..start.entry];
    let place = Place::before(5, shared);
    assert_eq!((place.sent.len(), place.taken.len()), (1, 1));
    let agent = b"packet-a";
    let old = team.out.join("spool");
    let laid = |name: &str| {
        let to = dir.path().join(name);
        std::fs::create_dir(&to).unwrap();
        lay(&old, &to, agent, Some(&place), &[]).unwrap();
        // The coordinator puts its answers back; here they are copied.
        copy_dir(&old.join("packet-a/down"), &to.join("packet-a/down"));
        to
    };
    SpoolEndpoint::reopen(&laid("whole"), agent, shared).unwrap();
    let files = |q: &Path| {
        let mut names: Vec<_> = std::fs::read_dir(q)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        names.sort();
        names
    };
    // Its tap: the last entry cut off, a byte of it changed, bytes after it.
    let whole = std::fs::read(laid("tap").join("packet-a/tap.log")).unwrap();
    let last = tap_frame(shared.last().unwrap()).len();
    let mut edit = whole.clone();
    *edit.last_mut().unwrap() ^= 1;
    for (i, bytes) in [
        whole[..whole.len() - last].to_vec(),
        edit,
        [&whole[..], &[1]].concat(),
    ]
    .iter()
    .enumerate()
    {
        let to = laid(&format!("tap-{i}"));
        std::fs::write(to.join("packet-a/tap.log"), bytes).unwrap();
        let e = SpoolEndpoint::reopen(&to, agent, shared);
        assert!(e.err().unwrap().to_string().contains("tap"), "{i}");
    }
    for (queue, why) in [
        ("up", "the agent's messages before the turn"),
        ("down", "the agent's messages before the turn"),
    ] {
        let to = laid(&format!("{queue}-cut"));
        std::fs::remove_file(files(&to.join("packet-a").join(queue)).last().unwrap()).unwrap();
        let e = SpoolEndpoint::reopen(&to, agent, shared)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains(why), "{queue}: {e}");
        let to = laid(&format!("{queue}-edit"));
        flip(files(&to.join("packet-a").join(queue)).last().unwrap());
        assert!(
            SpoolEndpoint::reopen(&to, agent, shared).is_err(),
            "{queue}"
        );
    }
    // A message the agent had not sent by then.
    let early = &log.entries()[..om_harness::start_of_turn(&log, 3).unwrap().entry];
    let to = dir.path().join("sent-early");
    std::fs::create_dir(&to).unwrap();
    lay(&old, &to, agent, Some(&Place::before(3, early)), &[]).unwrap();
    SpoolEndpoint::reopen(&to, agent, early).unwrap();
    copy_dir(&old.join("packet-a/up"), &to.join("packet-a/up"));
    let e = SpoolEndpoint::reopen(&to, agent, early)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("queue=up"), "{e}");
    // One entry more or fewer than the turn has.
    let to = laid("other-turn");
    assert!(SpoolEndpoint::reopen(&to, agent, &shared[..shared.len() - 1]).is_err());
}

/// An agent that never began, because the other failed first, runs as new
/// when the team is gone on with: the record says so, `dispatch.txt` says
/// where each agent goes on from, and it verifies.
#[test]
fn an_agent_that_never_began_runs_as_new() {
    use super::dispatch::*;
    let dir = TempDir::new("team-steps-new");
    let root = repo(dir.path());
    let decomp = decomposition(dir.path(), &root, SLICES);
    // packet-a writes the test list no slice owns, so its submission fails.
    let peer = RoutedPeer::start(&[
        (
            ALPHA,
            [
                edits("printf x >> tests/main.rs"),
                edits("printf x >> tests/main.rs"),
            ]
            .concat(),
        ),
        (BRAVO, edits(B_SCRIPT)),
    ]);
    let tpl = template_with(
        dir.path(),
        "new.template",
        &peer.base(),
        120,
        &[("packet-a", TASK_A), ("packet-b", TASK_B)],
        &[KEEP, &["--tap"]].concat(),
    );
    let prev = dir.path().join("prev");
    let o = dispatch(&root, &decomp, &tpl, &prev, &["--stop-on-failure"]);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let out = dir.path().join("again");
    let o = again(&prev, &root, "packet-a", 1, &out, &[]);
    assert!(out.join("dispatch.record").is_file(), "{}", shown(&o));
    let from = text(&out.join("from.txt"));
    assert!(from.contains("slice packet-b: new\n"), "{from}");
    let summary = text(&out.join("dispatch.txt"));
    assert!(summary.contains("from slice packet-b: new\n"), "{summary}");
    let o = verify(&out);
    assert_eq!(code(&o), 0, "{}", shown(&o));
}
