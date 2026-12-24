//! Packets KIT-1 and KIT-2 through the `om-loop` binary and the protocol
//! peer: an agent writes a tool into its kit's draft during a run, the
//! change is proposed, refused when its author or its model reviews it,
//! tried against the baseline kit in a dedicated workspace (an unexercised
//! trial is unworthy, a trial where the tool passes a gate the baseline
//! fails is worthy), applied only on an independent accept that cites the
//! worthy trial's receipt, offered and run in the jail by the next run, and
//! reverted from the ledger.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried.

use super::common::*;
use super::dispatch::{code, shown, RoutedPeer};
use om_harness::ir::harness_loop::LoopPlan;
use om_harness_model::task_set::tree_digest;
use std::path::{Path, PathBuf};

/// The trial task's marker: the peer finds the trial's replies by it.
const GREET: &str = "MARKER-GREET";

/// The tool `greet` as a kit holds it: it writes `WORD WHO` to the file
/// `greeted` and checks that it is there.
fn greet_plan(word: &str) -> String {
    serde_json::json!({
        "params": [{"name": "who", "about": "Whom to greet.", "one_of": []}],
        "plan": {
            "order": "one_at_a_time",
            "scope": ["greeted"],
            "solutions": [{"steps": [
                {"kind": "change", "run": format!("echo \"{word} $ARG_who\" > greeted")},
                {"kind": "check", "run": "cat greeted", "expect": [word]},
            ]}],
        },
    })
    .to_string()
}

/// The agent writes the tool `greet` and its proposal into the draft with the
/// shell, and tries to write into the kit the run reads, which the jail
/// refuses.
fn write_tool() -> String {
    let script = format!(
        "mkdir -p ../kit-draft/tools/greet && cd ../kit-draft && \
         printf '%s\\n' --- 'name: greet' 'description: Writes a greeting to the file greeted.' --- > tools/greet/TOOL.md && \
         printf '%s\\n' '{}' > tools/greet/plan.json && \
         printf '%s\\n' '**Design.** add greet, a tool that writes a greeting' '' '**Predictions.**' '' '| Id | Prediction | Falsified if |' '|---|---|---|' '| P1 | greet writes hello WHO to greeted | the file holds anything else |' > PROPOSAL.md; \
         echo x > ../kit/intruder; true",
        greet_plan("hello")
    );
    call("c2", "shell", serde_json::json!({"script": script}))
}

fn plan_of(out: &Path) -> LoopPlan {
    LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap()
}

fn kit(args: &[&str]) -> std::process::Output {
    let mut all = vec!["kit"];
    all.extend_from_slice(args);
    om_loop_args(&all)
}

fn line_value(stdout: &str, key: &str) -> String {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(key))
        .unwrap_or_else(|| panic!("no {key} in {stdout}"))
        .split(' ')
        .next()
        .unwrap()
        .to_string()
}

fn review_file(
    dir: &Path,
    name: &str,
    reviewer: &str,
    model: &str,
    proposal: &str,
    verdict: &str,
) -> String {
    std::fs::write(
        dir.join("evidence.txt"),
        "ran greet with world; greeted held hello world\n",
    )
    .unwrap();
    let mut text = format!(
        "om-govern review v1\nreviewer {reviewer}\nreviewer-model {model}\ndispatch-head {proposal}\nverdict {verdict}\nprediction P1 held evidence.txt\n"
    );
    text.push_str("attempt evidence.txt ran greet with an input holding spaces and a quote\n");
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

fn run_with_kit(peer: &Peer, out: &Path, dir: &TempDir, kit_dir: &Path) -> std::process::Output {
    record(
        peer,
        out,
        &task_file(dir),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--kit",
            kit_dir.to_str().unwrap(),
        ],
    )
}

fn call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

fn attempt(id: &str, answers: u32) -> String {
    call(
        id,
        "finish",
        serde_json::json!({
            "answers": answers,
            "cause": format!("the gate of attempt {answers}"),
            "changes": format!("change {answers}"),
            "summary": "the file the gate reads holds the greeting",
        }),
    )
}

/// A run that never greets: a failing attempt, a look, a failing attempt;
/// the stall limit closes it.
fn no_greet() -> Vec<String> {
    vec![
        attempt("f0", 0),
        call("c1", "shell", serde_json::json!({"script": "echo look"})),
        attempt("f1", 1),
    ]
}

/// A run that calls the kit's `greet`, then passes its gate.
fn with_greet() -> Vec<String> {
    vec![
        call("g1", "greet", serde_json::json!({"who": "world"})),
        attempt("f0", 0),
    ]
}

/// The trial's workspace: a task set of one task whose gate passes when the
/// file `greeted` says hello to the world, and a template on `peer`.
fn trial_inputs(dir: &Path, peer: &RoutedPeer) -> (PathBuf, PathBuf) {
    let d = dir.join("trial-inputs");
    std::fs::create_dir_all(d.join("ws/greet")).unwrap();
    std::fs::write(d.join("ws/greet/README.md"), "a workspace to greet in\n").unwrap();
    let gate = "om-loop gate v1\nprogram grep\narg -n\narg world\narg greeted\nwall-seconds 30\nexpect-output hello world\n";
    std::fs::write(d.join("gate.txt"), gate).unwrap();
    let task = format!("{GREET}: the file greeted must say hello to the world.");
    let set = format!(
        "om-loop task set v1\ntask t1\nsource dir ws/greet {}\ngate gate.txt {}\ntext {}\n{task}\n",
        tree_digest(&d.join("ws/greet")).unwrap(),
        sha(gate.as_bytes()),
        task.len()
    );
    std::fs::write(d.join("set.txt"), set).unwrap();
    let mut t = "om-loop dispatch template v1\nwall-seconds 120\n".to_string();
    for a in [
        "--endpoint",
        &peer.base(),
        "--model",
        "peer-model",
        "--context-window",
        "8192",
        "--tokens-unlimited",
        "--verifier",
        "test_command",
        "--stall-limit",
        "1",
    ] {
        t.push_str(&format!("arg {a}\n"));
    }
    std::fs::write(d.join("template.txt"), t).unwrap();
    (d.join("template.txt"), d.join("set.txt"))
}

fn trial(
    k: &Path,
    p: &str,
    runner: &str,
    tpl: &Path,
    set: &Path,
    out: &Path,
) -> std::process::Output {
    kit(&[
        "trial",
        k.to_str().unwrap(),
        p,
        "--runner",
        runner,
        "--template",
        tpl.to_str().unwrap(),
        "--task-set",
        set.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ])
}

/// A worthy trial of `p`: the baseline never greets, the candidate calls
/// `greet` and passes. Returns the receipt, copied beside the reviews.
fn worthy_trial(dir: &Path, k: &Path, p: &str, name: &str) -> PathBuf {
    let mut lines = no_greet();
    lines.extend(with_greet());
    let peer = RoutedPeer::start(&[(GREET, lines)]);
    let (tpl, set) = trial_inputs(dir, &peer);
    let out = dir.join(name);
    let o = trial(k, p, "brigade-tester", &tpl, &set, &out);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    // HARDEN-1 finding H-7: the template is of version 1, so the runs of
    // both arms keep the jail of 2026-12-23.
    for arm in ["baseline", "candidate"] {
        let run_txt = std::fs::read_to_string(out.join(arm).join("t1-1/run.txt")).unwrap();
        assert!(
            run_txt.contains("os=landlock-jail (--jail-v1-shell: the jail of 2026-12-23) "),
            "{arm}: {run_txt}"
        );
    }
    let receipt = dir.join(format!("{name}.txt"));
    std::fs::copy(out.join("trial.txt"), &receipt).unwrap();
    receipt
}

/// A review whose prediction cites the trial's receipt.
fn review_citing(dir: &Path, name: &str, proposal: &str, receipt: &str) -> String {
    let text = format!(
        "om-govern review v1\nreviewer reviewer-b\nreviewer-model other-model\ndispatch-head {proposal}\nverdict accept\nprediction P1 held {receipt}\nattempt evidence.txt ran greet with an input holding spaces and a quote\n"
    );
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn an_agent_writes_its_own_tool_and_it_lands_only_on_an_independent_accept() {
    let dir = TempDir::new("kit");
    let k = dir.path().join("kit");
    let empty = line_value(&ok_stdout(&kit(&["init", k.to_str().unwrap()])), "kit: ");

    // Run 1: the agent writes the tool into its draft.
    let peer = Peer::start(&["call\tc1\tskill\t{}", &write_tool(), "finish-call"]);
    let run1 = dir.path().join("run1");
    let stdout = ok_stdout(&run_with_kit(&peer, &run1, &dir, &k));
    assert!(
        stdout.contains(&format!("kit: {empty} skills=0 tools=0 draft=kit-draft")),
        "{stdout}"
    );
    assert!(
        stdout.contains("work_plans: work=not offered (the kit's tools only) call_seconds="),
        "{stdout}"
    );
    assert!(run1.join("kit-draft/tools/greet/plan.json").is_file());
    assert!(
        !run1.join("kit/intruder").exists(),
        "the jail let the run write its kit"
    );
    // With no skill, `skill` takes no name and says so.
    let second = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(second.contains("You have no skills yet."), "{second}");
    let plan = plan_of(&run1);
    assert!(plan.tool(b"skill").is_some());
    let text = String::from_utf8_lossy(&plan.parts().system).into_owned();
    assert!(
        text.contains("none yet.") && text.contains("../kit-draft"),
        "{text}"
    );
    assert!(plan.tool(b"greet").is_none());
    // The run's live kit is untouched.
    ok(&kit(&["verify", k.to_str().unwrap()]));

    // Propose.
    let proposed = ok_stdout(&kit(&[
        "propose",
        k.to_str().unwrap(),
        run1.to_str().unwrap(),
        "--author",
        "agent-a",
    ]));
    let p = line_value(&proposed, "proposal: ");
    assert!(proposed.contains("skills=0 tools=1"), "{proposed}");

    // No review: no apply.
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("has no review"), "{e}");
    // The author, and the author's model, are refused as reviewers.
    let f = review_file(
        dir.path(),
        "self.txt",
        "agent-a",
        "other-model",
        &p,
        "accept",
    );
    let e = refused(&kit(&["review", k.to_str().unwrap(), &p, &f]), 1);
    assert!(e.contains("self-approval refused"), "{e}");
    let f = review_file(
        dir.path(),
        "same-model.txt",
        "reviewer-b",
        "peer-model",
        &p,
        "accept",
    );
    let e = refused(&kit(&["review", k.to_str().unwrap(), &p, &f]), 1);
    assert!(e.contains("the model that wrote this change"), "{e}");
    // A reject holds the apply.
    let f = review_file(
        dir.path(),
        "reject.txt",
        "reviewer-b",
        "other-model",
        &p,
        "reject",
    );
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("is a reject"), "{e}");
    // An accept with no trial is refused.
    let f = review_file(
        dir.path(),
        "accept.txt",
        "reviewer-b",
        "other-model",
        &p,
        "accept",
    );
    let e = refused(&kit(&["review", k.to_str().unwrap(), &p, &f]), 1);
    assert!(e.contains("has no trial"), "{e}");

    // The author may not run the trial.
    let mut lines = no_greet();
    lines.extend(no_greet());
    let peer = RoutedPeer::start(&[(GREET, lines)]);
    let (tpl, set) = trial_inputs(dir.path(), &peer);
    let o = trial(
        &k,
        &p,
        "agent-a",
        &tpl,
        &set,
        &dir.path().join("trial-self"),
    );
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(shown(&o).contains("wrote this change"), "{}", shown(&o));
    // A trial where the candidate never calls greet: both arms fail their
    // gate, and the change was not exercised. Unworthy, recorded, exit 3.
    let lazy = dir.path().join("trial-lazy");
    let o = trial(&k, &p, "brigade-tester", &tpl, &set, &lazy);
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let receipt = std::fs::read_to_string(lazy.join("trial.txt")).unwrap();
    assert!(
        receipt.contains("verdict unworthy: no candidate run made a passing call"),
        "{receipt}"
    );
    assert!(receipt.contains("\nchanged greet\n"), "{receipt}");
    // Each arm ran in its own copy with its own kit: only the candidate's
    // offered greet.
    assert!(plan_of(&lazy.join("baseline/t1-1"))
        .tool(b"greet")
        .is_none());
    assert!(plan_of(&lazy.join("candidate/t1-1"))
        .tool(b"greet")
        .is_some());
    std::fs::copy(lazy.join("trial.txt"), dir.path().join("lazy.txt")).unwrap();
    let f = review_citing(dir.path(), "accept-lazy.txt", &p, "lazy.txt");
    let e = refused(&kit(&["review", k.to_str().unwrap(), &p, &f]), 1);
    assert!(e.contains("did not show it worthy"), "{e}");

    // The worthy trial: the candidate calls greet and passes the gate the
    // baseline fails.
    let receipt = worthy_trial(dir.path(), &k, &p, "trial-worthy");
    let text = std::fs::read_to_string(&receipt).unwrap();
    assert!(
        text.contains("arm baseline runs=1 passed=0")
            && text.contains("arm candidate runs=1 passed=1")
            && text.contains("verdict worthy: the candidate passed 1 gates, the baseline 0"),
        "{text}"
    );
    let run = dir.path().join("trial-worthy/candidate/t1-1");
    assert_eq!(
        std::fs::read_to_string(run.join("work/greeted")).unwrap(),
        "hello world\n"
    );
    // Its head in the receipt is the run's chain.
    let head = std::fs::read_to_string(run.join("loop.head")).unwrap();
    assert!(
        text.contains(&format!("run candidate t1 1 exit=0 head={}", head.trim())),
        "{text}"
    );
    // An accept that does not cite the receipt is refused; one that does lands.
    let e = refused(&kit(&["review", k.to_str().unwrap(), &p, &f]), 1);
    assert!(e.contains("does not cite the trial's receipt"), "{e}");
    let f = review_citing(dir.path(), "accept-trial.txt", &p, "trial-worthy.txt");
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));
    let applied = ok_stdout(&kit(&["apply", k.to_str().unwrap(), &p]));
    let greet = applied.trim().rsplit(' ').next().unwrap().to_string();
    assert!(k.join("live/tools/greet/plan.json").is_file());
    let verified = ok_stdout(&kit(&["verify", k.to_str().unwrap()]));
    assert!(
        verified.contains("skills=0 tools=1")
            && verified.contains("reviews: 2")
            && verified.contains("trials: 2"),
        "{verified}"
    );

    // Run 2: the tool is offered and runs in the jail.
    let greet_world = call("c1", "greet", serde_json::json!({"who": "world"}));
    let peer = Peer::start(&[&greet_world, "finish-call"]);
    let run2 = dir.path().join("run2");
    ok(&run_with_kit(&peer, &run2, &dir, &k));
    assert_eq!(
        std::fs::read_to_string(run2.join("work/greeted")).unwrap(),
        "hello world\n"
    );
    let plan = plan_of(&run2);
    let (_, decl) = plan.tool(b"greet").unwrap();
    assert!(String::from_utf8_lossy(&decl.offer.description).starts_with("Writes a greeting"));

    // Revert to the empty kit, by name and reason.
    let e = refused(
        &kit(&[
            "revert",
            k.to_str().unwrap(),
            "--to",
            &greet,
            "--by",
            "stewart",
            "--reason",
            "x",
        ]),
        1,
    );
    assert!(e.contains("already live"), "{e}");
    ok(&kit(&[
        "revert",
        k.to_str().unwrap(),
        "--to",
        &empty,
        "--by",
        "stewart",
        "--reason",
        "greet is not wanted",
    ]));
    assert!(!k.join("live/tools/greet").exists());
    ok(&kit(&["verify", k.to_str().unwrap()]));

    // A proposal from run 2 rests on the greet version, which is no longer
    // live: its trial is refused, so it can never be accepted.
    std::fs::write(
        run2.join("kit-draft/tools/greet/plan.json"),
        greet_plan("hi"),
    )
    .unwrap();
    std::fs::copy(
        k.join("proposals").join(&p).join("PROPOSAL.md"),
        run2.join("kit-draft/PROPOSAL.md"),
    )
    .unwrap();
    let stale = line_value(
        &ok_stdout(&kit(&[
            "propose",
            k.to_str().unwrap(),
            run2.to_str().unwrap(),
            "--author",
            "agent-a",
        ])),
        "proposal: ",
    );
    let o = trial(
        &k,
        &stale,
        "brigade-tester",
        &tpl,
        &set,
        &dir.path().join("trial-stale"),
    );
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        shown(&o).contains("the kit moved since the proposal"),
        "{}",
        shown(&o)
    );
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &stale]), 1);
    assert!(e.contains("has no review"), "{e}");

    // A file put into live/ by hand is found by verify, and refused by a run.
    std::fs::create_dir_all(k.join("live/skills/sneak")).unwrap();
    std::fs::write(
        k.join("live/skills/sneak/SKILL.md"),
        "---\nname: sneak\ndescription: x\n---\n",
    )
    .unwrap();
    let e = refused(&kit(&["verify", k.to_str().unwrap()]), 1);
    assert!(e.contains("changed outside the ledger"), "{e}");
    let peer = Peer::start(&["finish-call"]);
    let result = run_with_kit(&peer, &dir.path().join("run3"), &dir, &k);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("changed outside the ledger"));
}

#[test]
fn an_apply_killed_midway_is_finished_by_the_next_command_and_never_applied_twice() {
    let dir = TempDir::new("kit-crash");
    let k = dir.path().join("kit");
    ok(&kit(&["init", k.to_str().unwrap()]));
    let peer = Peer::start(&[&write_tool(), "finish-call"]);
    let run1 = dir.path().join("run1");
    ok(&run_with_kit(&peer, &run1, &dir, &k));
    let p = line_value(
        &ok_stdout(&kit(&[
            "propose",
            k.to_str().unwrap(),
            run1.to_str().unwrap(),
            "--author",
            "agent-a",
        ])),
        "proposal: ",
    );
    std::fs::write(dir.path().join("evidence.txt"), "ran greet\n").unwrap();
    worthy_trial(dir.path(), &k, &p, "trial-1");
    let f = review_citing(dir.path(), "accept.txt", &p, "trial-1.txt");
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));
    // A later trial that is not worthy holds the apply, though the accept
    // stands.
    let mut lines = no_greet();
    lines.extend(no_greet());
    let peer = RoutedPeer::start(&[(GREET, lines)]);
    let (tpl, set) = trial_inputs(dir.path(), &peer);
    let o = trial(
        &k,
        &p,
        "brigade-tester",
        &tpl,
        &set,
        &dir.path().join("trial-2"),
    );
    assert_eq!(code(&o), 3, "{}", shown(&o));
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("did not show it worthy"), "{e}");
    // A worthy trial after it: the accept was written before it, so it is
    // reviewed again.
    worthy_trial(dir.path(), &k, &p, "trial-3");
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("written before its latest trial"), "{e}");
    let f = review_citing(dir.path(), "accept-3.txt", &p, "trial-3.txt");
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));

    om_harness_model::kit::apply_killed_midway(&k, &p).unwrap();
    assert!(!k.join("live").exists());
    let e = refused(&kit(&["verify", k.to_str().unwrap()]), 1);
    assert!(e.contains("interrupted"), "{e}");
    let done = ok_stdout(&kit(&["apply", k.to_str().unwrap(), &p]));
    assert!(done.contains("finished an interrupted apply"), "{done}");
    assert!(k.join("live/tools/greet/plan.json").is_file());
    ok(&kit(&["verify", k.to_str().unwrap()]));
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("already applied"), "{e}");
}

#[test]
fn a_kit_is_refused_beside_an_unjailed_shell() {
    let dir = TempDir::new("kit-unjailed");
    let k = dir.path().join("kit");
    ok(&kit(&["init", k.to_str().unwrap()]));
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run");
    let result = record(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--unjailed-shell",
            "--kit",
            k.to_str().unwrap(),
        ],
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("runs only in the jail"));
    assert!(!out.join("kit").exists());
}
