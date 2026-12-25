//! Packet KIT-4 (ONE_MIND.md §8.4.67) through the `om-loop` binary and the
//! protocol peer: a workflow and two hooks the agent writes during a run land
//! through the whole governed path and act in the next run; a hook that never
//! passes lets a finish through after its bound.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried.

use super::common::*;
use super::kit::{
    call, kit, line_value, plan_of, review_citing, run_with_kit, worthy_trial, write_tool,
};
use om_harness::sha256;
use om_harness_model::enrol::enrol;
use std::path::Path;

/// A tool that looks: it passes when `file` holds `word`.
fn holds(word: &str, file: &str) -> String {
    serde_json::json!({
        "params": [],
        "plan": {"order": "one_at_a_time", "scope": [], "solutions": [
            {"steps": [{"kind": "read", "run": format!("grep {word} {file}")}]},
        ]},
    })
    .to_string()
}

/// The shell script that writes `files` into the draft.
fn draft(files: &[(&str, String)]) -> String {
    let mut s = "cd ../kit-draft".to_string();
    for (path, text) in files {
        let dir = Path::new(path).parent().unwrap().display();
        s.push_str(&format!(
            " && mkdir -p ./{dir} && printf '%s\\n' '{text}' > {path}"
        ));
    }
    s
}

fn front(name: &str, more: &str) -> String {
    format!("---\nname: {name}\ndescription: About {name}.\n{more}---\n")
}

const WELCOME: &str = "Greet, then sign.\n\n## Greet\nCall greet for the world.\ncheck: greeted_ok\n\n## Sign\nMARK-TWO: write your name to signed.\ncheck: signed_ok";

fn files() -> Vec<(&'static str, String)> {
    vec![
        ("tools/greeted_ok/TOOL.md", front("greeted_ok", "")),
        ("tools/greeted_ok/plan.json", holds("hello", "greeted")),
        ("tools/signed_ok/TOOL.md", front("signed_ok", "")),
        ("tools/signed_ok/plan.json", holds("agent", "signed")),
        (
            "workflows/welcome/WORKFLOW.md",
            front("welcome", "") + WELCOME,
        ),
        (
            "hooks/greeting-there/HOOK.md",
            front("greeting-there", "check: greeted_ok\nbefore: finish\n") + "Greet first.",
        ),
        (
            "hooks/after-greet/HOOK.md",
            front("after-greet", "check: greeted_ok\nafter: greet\n"),
        ),
    ]
}

/// A kit with `greet` and `files` live, through every gate.
fn landed(dir: &TempDir, k: &Path, files: &[(&str, String)]) {
    let kp = k.to_str().unwrap();
    ok(&kit(&["init", kp]));
    land(dir, k, "1", &[&write_tool()], files);
}

/// `files` proposed after the calls `first`, tried, accepted and live.
/// Returns the trial's receipt.
fn land(dir: &TempDir, k: &Path, tag: &str, first: &[&str], files: &[(&str, String)]) -> String {
    let kp = k.to_str().unwrap();
    let write = call("c3", "shell", serde_json::json!({ "script": draft(files) }));
    let peer = Peer::start(&[first, &[write.as_str(), "finish-call"][..]].concat());
    let run1 = dir.path().join(format!("landing-{tag}"));
    ok(&run_with_kit(&peer, &run1, dir, k));
    let proposed = ok_stdout(&kit(&[
        "propose",
        kp,
        run1.to_str().unwrap(),
        "--author",
        "agent-a",
    ]));
    let p = line_value(&proposed, "proposal: ");
    let receipt = worthy_trial(dir.path(), k, &p, &format!("trial-{tag}"), false);
    let text = std::fs::read_to_string(&receipt).unwrap();
    assert!(
        text.lines()
            .any(|l| l.starts_with("changed ") && l.contains("hook:")),
        "{text}"
    );
    let name = receipt.file_name().unwrap().to_str().unwrap().to_string();
    std::fs::write(dir.path().join("evidence.txt"), "ran greet\n").unwrap();
    let f = review_citing(dir.path(), &format!("accept-{tag}.txt"), &p, &name);
    ok(&kit(&["review", kp, &p, &f]));
    ok(&kit(&["apply", kp, &p]));
    ok(&kit(&["verify", kp]));
    text
}

/// A run with the kit and `more` options.
fn run(peer: &Peer, out: &Path, dir: &TempDir, k: &Path, more: &[&str]) -> std::process::Output {
    let mut args = vec!["--context-window", "8192", "--tokens-unlimited", "--kit"];
    args.push(k.to_str().unwrap());
    args.extend(more);
    record(peer, out, &task_file(dir), &args)
}

/// KP3: a change of one hook and nothing else is judged by the runs of that
/// hook, which no call of the model carries.
#[test]
fn a_change_of_a_hook_alone_is_tried_by_its_own_runs() {
    let dir = TempDir::new("kit-flow-hook-only");
    let k = dir.path().join("kit");
    let mut all = files();
    let hook = all.pop().unwrap();
    landed(&dir, &k, &all);
    let proposal = (
        "PROPOSAL.md",
        "**Design.** Look at the greeting after each greet.\n\n**Predictions.**\n\n| Id | Prediction | Falsified if |\n|---|---|---|\n| P1 | the hook runs after greet | no event names it |".to_string(),
    );
    let greet = call("g0", "greet", serde_json::json!({"who": "world"}));
    let receipt = land(&dir, &k, "2", &[&greet], &[hook, proposal]);
    assert!(
        receipt.contains("\nchanged hook:after-greet\n"),
        "{receipt}"
    );
}

fn body(peer: &Peer, n: usize) -> String {
    String::from_utf8_lossy(&peer.request_body(n)).into_owned()
}

#[test]
fn a_workflow_and_hooks_the_agent_wrote_land_and_act_in_the_next_run() {
    let dir = TempDir::new("kit-flow");
    let k = dir.path().join("kit");
    landed(&dir, &k, &files());

    let flow = |id: &str, act: &str| {
        call(
            id,
            "workflow",
            serde_json::json!({"name": "welcome", "do": act}),
        )
    };
    let sh = |id: &str, s: &str| call(id, "shell", serde_json::json!({ "script": s }));
    let greet = |id: &str| call(id, "greet", serde_json::json!({"who": "world"}));
    let peer = Peer::start(&[
        &flow("w1", "open"),
        "finish-call",                                // refused by the hook
        &flow("w2", "done"),                          // step 1 does not hold
        &greet("g1"),                                 // the hook after greet
        &flow("w3", "done"),                          // step 2 is shown
        &sh("s1", "rm greeted; echo agent > signed"), // no hook after shell
        &flow("w4", "done"),                          // step 1 is lost
        &greet("g2"),
        &flow("w5", "done"), // step 2 holds already
        &flow("w6", "done"), // complete
        "finish-call",
    ]);
    let run2 = dir.path().join("run2");
    let stdout = ok_stdout(&run_with_kit(&peer, &run2, &dir, &k));

    let system = String::from_utf8_lossy(&plan_of(&run2).parts().system).into_owned();
    assert!(system.contains("\n- welcome: About welcome."), "{system}");
    assert!(system.contains("\n- greeting-there: About greeting-there."));

    // KW2: step 2 is in no request before the check of step 1 passed.
    for n in 1..=5 {
        assert!(!body(&peer, n).contains("MARK-TWO"), "request {n}");
    }
    assert!(body(&peer, 2).contains("Call greet for the world."));
    assert!(body(&peer, 3).contains("refusal 1 of 3") && body(&peer, 3).contains("Greet first."));
    assert!(body(&peer, 5).contains("[kit hook after-greet] passed"));
    assert!(body(&peer, 6).contains("MARK-TWO"));

    let events = std::fs::read_to_string(run2.join("kit-events.txt")).unwrap();
    assert_eq!(
        events,
        "workflow welcome 1 opened greeted_ok\n\
         hook greeting-there finish failed greeted_ok\n\
         finish refused 1\n\
         workflow welcome 1 failed greeted_ok\n\
         hook after-greet after passed greeted_ok\n\
         workflow welcome 1 passed greeted_ok\n\
         workflow welcome 2 opened signed_ok\n\
         workflow welcome 2 passed signed_ok\n\
         workflow welcome 1 lost greeted_ok\n\
         hook after-greet after passed greeted_ok\n\
         workflow welcome 1 passed greeted_ok\n\
         workflow welcome 2 already signed_ok\n\
         workflow welcome 2 idle signed_ok\n\
         workflow welcome 2 complete -\n\
         hook greeting-there finish passed greeted_ok\n"
    );
    assert!(
        stdout.contains("kit_flow: workflows=1 hooks=2 hook_runs=4 finish_refused=1 let_through=0 workflows_complete=1"),
        "{stdout}"
    );

    // KW6: the run replays with no model and no tool.
    assert!(stdout.contains("replay: the same chain"), "{stdout}");
}

#[test]
fn a_hook_that_never_passes_refuses_three_finishes_and_no_more() {
    let dir = TempDir::new("kit-flow-stuck");
    let k = dir.path().join("kit");
    let mut all = files();
    // The finish hook now asks for a file no step makes; the trial's own
    // runs meet it too, and their gates are still what judges them.
    all.retain(|(p, _)| !p.starts_with("workflows/"));
    all[5 - 1].1 = front("greeting-there", "check: greeted_ok\nbefore: finish\n");
    landed(&dir, &k, &all);
    let peer = Peer::start(&["finish-call", "finish-call", "finish-call", "finish-call"]);
    let run2 = dir.path().join("run2");
    let more = ["--campaign", "kit-flow", "--judge", "task_passed"];
    let stdout = ok_stdout(&run(&peer, &run2, &dir, &k, &more));
    assert!(
        stdout.contains("finish_refused=3 let_through=1"),
        "{stdout}"
    );
    // KW5: what the agent's own hooks say is no judge and no knowledge.
    assert!(
        stdout.contains("judge task_passed: refused: at least one judge is required"),
        "{stdout}"
    );
    let why = enrol(&run2, None).unwrap_err();
    assert!(why.contains("only the kit's own hooks"), "{why}");
    assert!(stdout.contains("outcome: Finished"), "{stdout}");
}

/// KW3 and KW4: the operator's checker is asked first, and a pass of the
/// hooks does not stand in for it; a hook after the shell runs on the shell
/// alone, and with a pack that does not offer its check.
#[test]
fn the_operators_checker_comes_first_and_a_pack_does_not_silence_a_hook() {
    let dir = TempDir::new("kit-flow-checker");
    let k = dir.path().join("kit");
    let mut all = files();
    all.retain(|(p, _)| *p != "hooks/after-greet/HOOK.md");
    all.push((
        "hooks/after-shell/HOOK.md",
        front("after-shell", "check: greeted_ok\nafter: shell\n"),
    ));
    all.push((
        "packs/greeting/PACK.md",
        front("greeting", "tools: greet\n"),
    ));
    landed(&dir, &k, &all);
    let gate = "om-loop gate v1\nprogram grep\narg ready\narg state\nwall-seconds 30\nexpect-output ready\n";
    let gate_file = dir.path().join("gate.txt");
    std::fs::write(&gate_file, gate).unwrap();
    let peer = Peer::start(&[
        "finish-call", // refused by the checker; no hook runs
        &call(
            "s1",
            "shell",
            serde_json::json!({"script": "echo ready > state"}),
        ),
        "finish-call", // passed by the checker, refused by the hook
        &call("g1", "greet", serde_json::json!({"who": "world"})),
        "finish-call",
    ]);
    let run2 = dir.path().join("run2");
    let work = run2.join("work");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("README.md"), "a workspace\n").unwrap();
    let stdout = ok_stdout(&run(
        &peer,
        &run2,
        &dir,
        &k,
        &[
            "--pack",
            "greeting",
            "--verifier",
            "test_command",
            "--gate",
            gate_file.to_str().unwrap(),
            "--workspace",
            work.to_str().unwrap(),
            "--workspace-commit",
            &sha256(b"start").to_string(),
        ],
    ));
    let events = std::fs::read_to_string(run2.join("kit-events.txt")).unwrap();
    assert_eq!(
        events,
        "hook after-shell after failed greeted_ok\n\
         hook greeting-there finish failed greeted_ok\n\
         finish refused 1\n\
         hook greeting-there finish passed greeted_ok\n",
        "{stdout}"
    );
    assert!(body(&peer, 3).contains("[kit hook after-shell] did not pass"));
    // The receipt of the pass is the checker's own.
    let kept: Vec<String> = std::fs::read_dir(run2.join("store"))
        .unwrap()
        .map(|f| std::fs::read(f.unwrap().path()).unwrap())
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .collect();
    let starts = |s: &str| kept.iter().any(|t| t.starts_with(s));
    assert!(starts("exit=0\ngate test_command passed\n"));
    assert!(!starts("the kit's own hooks"));
    let plan = plan_of(&run2);
    assert_eq!(
        plan.parts().verifier.as_ref().unwrap().name,
        b"test_command"
    );
    assert!(plan.tool(b"greet").is_some() && plan.tool(b"workflow").is_some());
    assert!(plan.tool(b"greeted_ok").is_none());
    assert!(stdout.contains("replay: the same chain"), "{stdout}");
}

/// KW3: a hook runs within the time of the call it follows, and not after a
/// call that ran out of it.
#[test]
fn a_hook_has_only_the_time_its_call_left() {
    let dir = TempDir::new("kit-flow-time");
    let k = dir.path().join("kit");
    let slow = holds("hello", "greeted").replace("grep", "sleep 8; grep");
    let kit_files = [
        ("tools/slow_ok/TOOL.md", front("slow_ok", "")),
        ("tools/slow_ok/plan.json", slow),
        (
            "hooks/after-shell/HOOK.md",
            front("after-shell", "check: slow_ok\nafter: shell\n"),
        ),
    ];
    landed(&dir, &k, &kit_files);
    let sh = |id: &str, s: &str| call(id, "shell", serde_json::json!({ "script": s }));
    let peer = Peer::start(&[
        &sh("s1", "echo hello > greeted"),
        &sh("s2", "sleep 30"),
        "finish-call",
    ]);
    let run2 = dir.path().join("run2");
    let stdout = ok_stdout(&run(&peer, &run2, &dir, &k, &["--shell-seconds", "3"]));
    let events = std::fs::read_to_string(run2.join("kit-events.txt")).unwrap();
    assert_eq!(
        events, "hook after-shell after failed slow_ok\n",
        "{stdout}"
    );
}
