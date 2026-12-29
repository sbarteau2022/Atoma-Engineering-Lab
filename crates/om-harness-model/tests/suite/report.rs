//! The report of a finished task (packet REPORT, ONE_MIND.md §8.4.65), made
//! from runs recorded here: a coordinated dispatch whose agents are timed, a
//! run answered by this repository's own server, one that ended in an error
//! and one that was never timed. The replies are chosen by the test (the
//! protocol peer, not a model); the runs, the coordinator, the gate and every
//! log are the real ones.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use super::coord_runs::{attempt, clean_manifest, policy_file, TASK};
use super::dispatch::{
    code, decomposition, dispatch, repo, s, shown, template_with, RoutedPeer, ALPHA, A_SCRIPT,
    BRAVO, B_SCRIPT, SLICES, TASK_B,
};
use om_report::{check, compile, read};
use om_task::By;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// A `call` fixture as a paced stream: its arguments in pieces of 24
/// characters, `ms` between two events, and what it cost at the end.
fn streamed(ms: u32, line: &str, prompt: u32) -> String {
    let f: Vec<&str> = line.splitn(4, '\t').collect();
    let delta = |d: Value| json!({"choices": [{"index": 0, "delta": d}]}).to_string();
    let mut events = vec![delta(json!({"tool_calls": [{"index": 0, "id": f[1],
        "type": "function", "function": {"name": f[2], "arguments": ""}}]}))];
    let chars: Vec<char> = f[3].chars().collect();
    for piece in chars.chunks(24) {
        let text: String = piece.iter().collect();
        events.push(delta(
            json!({"tool_calls": [{"index": 0, "function": {"arguments": text}}]}),
        ));
    }
    events.push(
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": chars.len().div_ceil(4)}})
        .to_string(),
    );
    format!("stream\t{ms}\t{}\t[DONE]", events.join("\t"))
}

pub(super) fn call(id: &str, tool: &str, args: Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

pub(super) fn shell(id: &str, script: &str) -> String {
    call(id, "shell", json!({ "script": script }))
}

/// A dispatch of two timed agents, with the peer that answers it and any
/// later one from the same place: which reply a request gets depends only on
/// the last call it holds.
pub(super) struct Team {
    pub _peer: RoutedPeer,
    pub root: PathBuf,
    pub out: PathBuf,
}

/// `a` and `b` are the replies of `packet-a` and `packet-b`, no call id
/// twice; without `policy`, the coordinator's file, the two share nothing.
pub(super) fn team(
    dir: &Path,
    [a, b]: [Vec<String>; 2],
    more: &[&str],
    policy: Option<&Path>,
) -> Team {
    let mut routes: Vec<(String, Vec<String>)> = Vec::new();
    for (task, ms, lines) in [(ALPHA, 4, a), (BRAVO, 6, b)] {
        let mut last = task.to_string();
        for (i, line) in lines.iter().enumerate() {
            let id = line.split('\t').nth(1).unwrap();
            let reply = streamed(ms, line, 900 + 700 * i as u32);
            // The first route that fits is taken, so the latest call's
            // stands first.
            routes.insert(0, (last, vec![reply; 40]));
            // A call of a tool that is not offered is answered in words,
            // without its id.
            last = match line.contains("MARKER-tool") {
                true => "is not a tool you have".to_string(),
                false => format!("\"{id}\""),
            };
        }
    }
    let routes: Vec<(&str, Vec<String>)> = routes
        .iter()
        .map(|(m, l)| (m.as_str(), l.clone()))
        .collect();
    let peer = RoutedPeer::start(&routes);
    let root = repo(dir);
    let decomp = decomposition(dir, &root, SLICES);
    let stall = ["--verifier", "engineering_verify", "--stall-limit", "1"];
    let stall = if policy.is_some() {
        &stall[..]
    } else {
        &stall[..2]
    };
    let tpl = template_with(
        dir,
        "template.txt",
        &peer.base(),
        120,
        &[("packet-a", TASK), ("packet-b", TASK_B)],
        &[stall, &["--tap"], more].concat(),
    );
    let out = dir.join("task");
    let mut extra = vec!["--parallel", "2"];
    if let Some(policy) = policy {
        extra.extend(["--coord", s(policy)]);
    }
    let o = dispatch(&root, &decomp, &tpl, &out, &extra);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    Team {
        _peer: peer,
        root,
        out,
    }
}

/// `packet-a` is refused at the gate twice, told to redesign, and finishes.
pub(super) fn redesigned() -> Vec<String> {
    vec![
        attempt("f0", 0, "{}"),
        shell("c1", "sleep 0.3; echo look"),
        attempt("f1", 1, "{}"),
        call(
            "p1",
            "propose",
            json!({"approach": "edit a() and the ledger, then send the clean manifest",
                "why": "the check refuses an empty manifest, twice"}),
        ),
        shell("c2", A_SCRIPT),
        attempt("f2", 2, &clean_manifest()),
    ]
}

/// Two timed agents under a coordinator: [`redesigned`], and `packet-b`,
/// which runs a command that fails and calls a tool that is not offered,
/// then finishes.
pub(super) fn coordinated(dir: &Path, more: &[&str]) -> PathBuf {
    let b = vec![
        shell("bc1", "sleep 0.2; test -e src/none.rs"),
        call("bx1", "MARKER-tool", json!({})),
        shell("bc2", B_SCRIPT),
        attempt("bf0", 0, &clean_manifest()),
    ];
    let policy = policy_file(dir, 16, 30_000, "close", "off");
    team(dir, [redesigned(), b], more, Some(&policy)).out
}

pub(super) fn copy_tree(from: &Path, to: &Path) {
    let o = std::process::Command::new("cp")
        .args(["-a", s(from), s(to)])
        .output()
        .unwrap();
    assert!(o.status.success(), "{o:?}");
}

pub(super) fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

pub(super) fn text(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Flips the last bit of a file's middle byte.
pub(super) fn flip(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn a_coordinated_task_gives_one_report_anywhere_and_an_edit_is_refused() {
    let dir = TempDir::new("report-coord");
    let task = coordinated(dir.path(), &[]);
    let out = dir.path().join("report");
    let sums = compile(&task, &[], &out).unwrap();
    assert_eq!(check(&task, &[], &out).unwrap(), sums);
    if let Ok(keep) = std::env::var("OM_REPORT_KEEP") {
        copy_tree(&out, Path::new(&keep));
    }

    // Each agent's log against its own record.
    for (name, calls, refusals) in [("packet-a", 6, 2), ("packet-b", 4, 0)] {
        let log = read_json(&out.join(format!("agents/{name}.json")));
        let (_, chain) = read_run(&task.join("slices").join(name).join("run"));
        let turns = turns(&chain);
        assert_eq!(turns.len(), calls, "{name}");
        assert_eq!(log["model_calls"].as_array().unwrap().len(), calls);
        let input: u32 = (0..calls as u32).map(|i| 900 + 700 * i).sum();
        assert_eq!(log["tokens"]["input"], json!(input), "{name}: {log}");
        assert!(log["tokens"]["cached"]["absent"].is_string());
        let first = log["time_to_first_token_ns"]["median"].as_u64().unwrap();
        // The peer waits 4 ms or more before the first event, the tool's name.
        assert!(first >= 4_000_000, "{first}");
        let time = &log["time_in_task_ms"];
        let part = |k: &str| time[k].as_u64().unwrap_or_else(|| panic!("{k}: {time}"));
        assert!(part("tools") >= 200 && part("model") > 0);
        assert!(part("model") + part("tools") + part("waiting") <= part("total"));
        let refused = log["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["kind"] == "attempt" && d["choice"] != "passed")
            .count();
        assert_eq!(refused, refusals, "{name}: {}", log["decisions"]);
    }
    let b = read_json(&out.join("agents/packet-b.json"));
    let failed = b["tool_call_rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|t| t["ending"] == "ran_and_failed")
        .count();
    assert_eq!(failed, 1, "{}", b["tool_call_rows"]);

    let refused = &b["tool_call_rows"][1];
    assert_eq!(refused["ending"], "refused_for_form", "{refused}");
    assert!(refused["tool"]
        .as_str()
        .unwrap()
        .starts_with("not offered ("));

    // The task's order holds both agents and the coordinator's answer.
    let read = read(&task, &[]).unwrap();
    let by = |who: &By| read.order.iter().filter(|e| e.by == *who).count();
    for name in ["packet-a", "packet-b"] {
        let (_, chain) = read_run(&task.join("slices").join(name).join("run"));
        assert_eq!(by(&By::Agent(name.into())), chain.entries().len());
    }
    assert!(read
        .order
        .iter()
        .any(|e| e.by == By::Coordinator && e.word == "sent_answer"));

    // No text of the run, and nothing the page could fetch.
    let page = text(&out.join("index.html"));
    let mut all = page.clone();
    for f in ["task.json", "agents/packet-a.json", "agents/packet-b.json"] {
        all += &text(&out.join(f));
    }
    for said in [
        "MARKER",
        "raise a()",
        "echo look",
        "src/none",
        "empty manifest",
    ] {
        assert!(!all.contains(said), "the report holds {said:?}");
    }
    assert!(!all.contains(s(dir.path())), "the report names a folder");
    assert!(!page.contains("http://") && !page.contains("https://"));

    // The same record somewhere else gives the same bytes.
    let moved = dir.path().join("elsewhere/task");
    std::fs::create_dir_all(moved.parent().unwrap()).unwrap();
    copy_tree(&task, &moved);
    let again = dir.path().join("again");
    assert_eq!(compile(&moved, &[], &again).unwrap(), sums);

    // What does not hold is refused, by name.
    let run = "slices/packet-b/run";
    for file in ["loop.log", "times.log"] {
        let copy = dir.path().join(format!("edited-{file}"));
        copy_tree(&task, &copy);
        flip(&copy.join(run).join(file));
        let err = compile(&copy, &[], &dir.path().join("never")).unwrap_err();
        assert!(!dir.path().join("never").exists());
        assert!(
            err.contains("packet-b") || err.contains(file),
            "{file}: {err}"
        );
    }
    let inside = task.join("report");
    let err = compile(&task, &[], &inside).unwrap_err();
    assert!(!inside.exists(), "{err}");
    assert!(compile(&task, &[], &out).unwrap_err().contains("holds"));
    std::fs::write(again.join("more.txt"), "x").unwrap();
    let err = check(&task, &[], &again).unwrap_err();
    assert!(err.contains("more.txt"), "{err}");
    std::fs::remove_file(again.join("more.txt")).unwrap();
    flip(&again.join("agents/packet-a.json"));
    let err = check(&task, &[], &again).unwrap_err();
    assert!(err.contains("agents/packet-a.json"), "{err}");
}

#[test]
fn our_own_server_s_record_adds_each_step_and_the_seal() {
    let dir = TempDir::new("report-seal");
    let at = |n: &str| dir.path().join(n);
    std::fs::create_dir_all(at("model")).unwrap();
    std::fs::write(at("task.txt"), "Say ab.").unwrap();
    super::seal_e2e::sealed_run(
        &at("model"),
        &at("server"),
        &at("run"),
        &at("task.txt"),
        om_server::backend::PrefixChoice::Pages,
    );
    let sums = compile(&at("run"), &[at("server")], &at("with")).unwrap();
    assert_eq!(
        check(&at("run"), &[at("server")], &at("with")).unwrap(),
        sums
    );
    let with = read_json(&at("with").join("agents/loop.json"));
    assert!(with["record"]["seal_body"].is_string(), "{with}");
    // B13: beside its record, the index cannot hold such a report to the
    // server records it does not name, and does not call it broken. The one
    // om-loop compiled at close, without them, makes way for it.
    std::fs::remove_dir_all(at("run.report")).unwrap();
    compile(&at("run"), &[at("server")], &at("run.report")).unwrap();
    let listed = om_report::index::index(dir.path()).unwrap();
    let line = listed.lines().find(|l| l.starts_with("run.report\t"));
    assert!(
        line.is_some_and(|l| l.contains("\tneeds-record (")),
        "{listed}"
    );
    std::fs::remove_dir_all(at("run.report")).unwrap();
    assert!(
        with["gap_between_token_steps_ns"]["median"].is_u64(),
        "{with}"
    );

    // A times log that lost its end, or is gone, while the run closed.
    let times = std::fs::read(at("run").join("times.log")).unwrap();
    let copy = at("cut");
    copy_tree(&at("run"), &copy);
    let open = || om_seal::LoopRun::open(&copy).err().unwrap().to_string();
    std::fs::write(copy.join("times.log"), &times[..times.len() - 1]).unwrap();
    for e in [open(), compile(&copy, &[], &at("never")).unwrap_err()] {
        assert!(e.contains("not the one run.txt names"), "{e}");
    }
    std::fs::remove_file(copy.join("times.log")).unwrap();
    assert!(open().contains("not the one run.txt names"));
    std::fs::write(copy.join("times.log"), &times[..times.len() - 1]).unwrap();
    std::fs::remove_file(copy.join("run.txt")).unwrap();
    assert!(open().contains("frames were cut"));

    compile(&at("run"), &[], &at("without")).unwrap();
    let without = read_json(&at("without").join("agents/loop.json"));
    assert!(without["record"]["seal_body"]["absent"].is_string());
    assert!(without["gap_between_token_steps_ns"]["absent"].is_string());
}

#[test]
fn an_unfinished_run_and_an_untimed_one_say_what_they_lack() {
    let dir = TempDir::new("report-lacks");
    let task = task_file(&dir);
    let run = |name: &str, script: &[&str], flags: &[&str]| {
        let out = dir.path().join(name);
        let peer = Peer::start(script);
        (om_loop(&peer, &out, &task, flags), out)
    };
    let (done, plain) = run("plain", &["finish-call"], &[]);
    ok(&done);
    let report = dir.path().join("plain-report");
    compile(&plain, &[], &report).unwrap();
    let log = read_json(&report.join("agents/loop.json"));
    for field in ["time_to_first_token_ns", "gap_between_pieces_ns"] {
        assert!(log[field]["absent"].is_string(), "{field}: {log}");
    }
    assert!(text(&report.join("index.html")).contains("om-loop --tap"));

    // The run's own command puts a file where its store was, so the next
    // write fails and the run ends in an error (unjailed, or it could not).
    let breaks = "call\tc1\tshell\t{\"script\":\"rm -rf ../store && : > ../store\"}";
    let (done, broken) = run(
        "broken",
        &[breaks, "finish-call"],
        &["--tap", "--unjailed-shell"],
    );
    assert!(!done.status.success());
    assert!(broken.join("loop.partial.head").is_file(), "{done:?}");
    let report = dir.path().join("broken-report");
    compile(&broken, &[], &report).unwrap();
    let log = read_json(&report.join("agents/loop.json"));
    assert_eq!(log["record"]["finished"], json!(false), "{log}");
    assert!(text(&report.join("index.html")).contains("ended in an error"));

    // The files can no longer be kept, so the loop fails its next call
    // before anything is sent: no call of times.log, and still a report.
    let breaks = "call\tc1\tshell\t{\"script\":\"rm -rf ../steps && echo x > x\"}";
    let flags = ["--tap", "--keep-steps", "--unjailed-shell"];
    let (_, stopped) = run("stopped", &[breaks], &flags);
    let facts = text(&stopped.join("run.txt"));
    assert!(facts.contains("steps: not whole"), "{facts}");
    let report = dir.path().join("stopped-report");
    compile(&stopped, &[], &report).unwrap();
    let log = read_json(&report.join("agents/loop.json"));
    let calls = log["model_calls"].as_array().unwrap();
    let why = calls[1]["first_token_ns"]["absent"].as_str().unwrap();
    assert!(
        calls.len() == 2 && why.contains("nothing was sent"),
        "{log}"
    );

    // Counts no sum holds are said to be that.
    let huge = |id: &str| {
        let line = streamed(1, &shell(id, "true"), 9);
        let usage =
            "\"usage\":{\"completion_tokens_details\":{\"reasoning_tokens\":9223372036854775807},";
        line.replace("\"usage\":{", usage)
    };
    let [a, b, c] = ["c1", "c2", "c3"].map(huge);
    let (_, much) = run("much", &[&a, &b, &c], &["--tap", "--max-turns", "3"]);
    let report = dir.path().join("much-report");
    compile(&much, &[], &report).unwrap();
    let log = read_json(&report.join("agents/loop.json"));
    let why = log["tokens"]["thinking"]["absent"].as_str();
    assert!(why.is_some_and(|w| w.contains("too large")), "{log}");

    // A folder with no head is a run that is still going, or none.
    std::fs::remove_file(plain.join("loop.head")).unwrap();
    let err = compile(&plain, &[], &dir.path().join("none")).unwrap_err();
    assert!(err.contains("no head"), "{err}");
}

/// Packet ENERGY-1: a run keeps its model's name and the machine's energy
/// counters beside its chain; its report prices the calls by a dated list it
/// keeps, says what the machine used (or why it cannot), and sums the task.
#[test]
fn a_run_s_cost_energy_and_outcome_are_in_its_report() {
    let dir = TempDir::new("report-cost");
    let task = task_file(&dir);
    let out = dir.path().join("priced");
    let peer = Peer::start(&[&streamed(1, &shell("c1", "true"), 120), "finish-call"]);
    ok(&om_loop(&peer, &out, &task, &["--tap"]));
    let facts = text(&out.join("run.txt"));
    assert!(facts.contains("energy_head: "), "{facts}");
    let name = text(&out.join("model.name"));
    assert!(name.ends_with("\nname peer-model\n"), "{name}");

    // A list that prices the model: 3 and 5 pico-dollars a token.
    let list = dir.path().join("prices.txt");
    std::fs::write(
        &list,
        "om-prices v1\nmodel peer-model read 2026-12-28 source https://example.org/test input 3 output 5 thinking in_output\n",
    )
    .unwrap();
    let prices = om_report::read_prices(&list).unwrap();
    let report = dir.path().join("priced-report");
    om_report::compile_priced(&out, &[], Some(&prices), &report).unwrap();
    // The list is kept, so the report checks again with nothing else.
    check(&out, &[], &report).unwrap();
    assert_eq!(
        std::fs::read(report.join("prices.txt")).unwrap(),
        std::fs::read(&list).unwrap()
    );

    let log = read_json(&report.join("agents/loop.json"));
    let (i, o) = (&log["tokens"]["input"], &log["tokens"]["output"]);
    let want = i.as_u64().unwrap() * 3 + o.as_u64().unwrap() * 5;
    assert_eq!(log["cost"]["pico_usd"], json!(want), "{log}");
    assert_eq!(log["cost"]["model"], json!("peer-model"));
    // This machine's counters, or why it has none: never a zero by default.
    let energy = &log["energy"];
    assert!(
        energy["microjoules"].is_u64() || energy["microjoules"]["absent"].is_string(),
        "{energy}"
    );
    assert!(energy["model_provider"]["absent"].is_string(), "{energy}");

    let summary = &read_json(&report.join("task.json"))["summary"];
    assert_eq!(summary["cost"]["pico_usd"], json!(want), "{summary}");
    match energy["microjoules"].as_u64() {
        Some(uj) => assert_eq!(summary["energy_microjoules"], json!(uj)),
        None => {
            let why = summary["energy_microjoules"]["absent"].as_str().unwrap();
            assert!(
                why.ends_with(energy["microjoules"]["absent"].as_str().unwrap()),
                "{why}"
            );
        }
    }
    assert_eq!(summary["model_calls"], json!(2));
    // The shell call and the finish call; each ended in one way.
    assert_eq!(summary["tool_calls"], json!(2));
    let ends = summary["tool_calls_by_ending"].as_object().unwrap();
    assert_eq!(ends.values().map(|v| v.as_u64().unwrap()).sum::<u64>(), 2);
    assert!(summary["time_in_task_ms"]["wall"].is_u64(), "{summary}");
    assert!(summary["pass"]["verdict"].is_string(), "{summary}");

    // Without a list the cost is absent and says how to give one.
    let bare = dir.path().join("bare-report");
    compile(&out, &[], &bare).unwrap();
    let log = read_json(&bare.join("agents/loop.json"));
    let why = log["cost"]["absent"].as_str().unwrap();
    assert!(why.contains("--prices"), "{why}");

    // A model name that is not the run's own is refused by name.
    std::fs::remove_file(out.join("model.name")).unwrap();
    om_harness_model::meter::write_model_name(&out, om_ir::digest::Digest32([1; 32]), "x").unwrap();
    let err = compile(&out, &[], &dir.path().join("wrong")).unwrap_err();
    assert!(err.contains("another model identity"), "{err}");
}
