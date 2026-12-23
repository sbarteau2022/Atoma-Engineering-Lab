//! Packet KIT-1 through the `om-loop` binary and the protocol peer: an agent
//! writes a tool into its kit's draft during a run, the change is proposed,
//! refused when its author or its model reviews it, applied on an
//! independent accept, offered and run in the jail by the next run, and
//! reverted from the ledger.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried.

use super::common::*;
use om_harness::ir::harness_loop::LoopPlan;
use std::path::Path;

/// The agent asks for a skill that is not there, then writes a tool
/// `greet` and its proposal into the draft with the shell, and tries to
/// write into the kit the run reads, which the jail refuses.
const WRITE_TOOL: &str = r#"call	c2	shell	{"script":"mkdir -p ../kit-draft/tools/greet && printf '%s\\n' --- 'name: greet' 'description: Writes a greeting to the file greeted.' --- > ../kit-draft/tools/greet/TOOL.md && printf '%s\\n' 'echo \"hello $1\" > greeted' > ../kit-draft/tools/greet/run && printf '%s\\n' '**Design.** add greet, a tool that writes a greeting' '' '**Predictions.**' '' '| Id | Prediction | Falsified if |' '|---|---|---|' '| P1 | greet writes hello INPUT to greeted | the file holds anything else |' > ../kit-draft/PROPOSAL.md; echo x > ../kit/intruder; true"}"#;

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

#[test]
fn an_agent_writes_its_own_tool_and_it_lands_only_on_an_independent_accept() {
    let dir = TempDir::new("kit");
    let k = dir.path().join("kit");
    let empty = line_value(&ok_stdout(&kit(&["init", k.to_str().unwrap()])), "kit: ");

    // Run 1: the agent writes the tool into its draft.
    let peer = Peer::start(&[
        r#"call	c1	skill	{"name":"debugging"}"#,
        WRITE_TOOL,
        "finish-call",
    ]);
    let run1 = dir.path().join("run1");
    let stdout = ok_stdout(&run_with_kit(&peer, &run1, &dir, &k));
    assert!(
        stdout.contains(&format!("kit: {empty} skills=0 tools=0 draft=kit-draft")),
        "{stdout}"
    );
    assert!(run1.join("kit-draft/tools/greet/run").is_file());
    assert!(
        !run1.join("kit/intruder").exists(),
        "the jail let the run write its kit"
    );
    // The skill that is not there is answered as such.
    let second = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(second.contains("no skill named debugging"), "{second}");
    let plan = plan_of(&run1);
    let (_, skill) = plan.tool(b"skill").unwrap();
    let text = String::from_utf8_lossy(&skill.offer.description).into_owned();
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
    // An independent accept lands it.
    let f = review_file(
        dir.path(),
        "accept.txt",
        "reviewer-b",
        "other-model",
        &p,
        "accept",
    );
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));
    let applied = ok_stdout(&kit(&["apply", k.to_str().unwrap(), &p]));
    let greet = applied.trim().rsplit(' ').next().unwrap().to_string();
    assert!(k.join("live/tools/greet/run").is_file());
    let verified = ok_stdout(&kit(&["verify", k.to_str().unwrap()]));
    assert!(
        verified.contains("skills=0 tools=1") && verified.contains("reviews: 2"),
        "{verified}"
    );

    // Run 2: the tool is offered and runs in the jail.
    let peer = Peer::start(&[r#"call	c1	greet	{"input":"world"}"#, "finish-call"]);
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
    // live: accepted, it is still refused.
    std::fs::write(
        run2.join("kit-draft/tools/greet/run"),
        "echo \"hi $1\" > greeted\n",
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
    let f = review_file(
        dir.path(),
        "stale.txt",
        "reviewer-b",
        "other-model",
        &stale,
        "accept",
    );
    ok(&kit(&["review", k.to_str().unwrap(), &stale, &f]));
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &stale]), 1);
    assert!(e.contains("the kit moved since the proposal"), "{e}");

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
    let peer = Peer::start(&[WRITE_TOOL, "finish-call"]);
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
    let f = review_file(
        dir.path(),
        "accept.txt",
        "reviewer-b",
        "other-model",
        &p,
        "accept",
    );
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));

    om_harness_model::kit::apply_killed_midway(&k, &p).unwrap();
    assert!(!k.join("live").exists());
    let e = refused(&kit(&["verify", k.to_str().unwrap()]), 1);
    assert!(e.contains("interrupted"), "{e}");
    let done = ok_stdout(&kit(&["apply", k.to_str().unwrap(), &p]));
    assert!(done.contains("finished an interrupted apply"), "{done}");
    assert!(k.join("live/tools/greet/run").is_file());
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
    assert!(String::from_utf8_lossy(&result.stderr).contains("run only in the jail"));
    assert!(!out.join("kit").exists());
}
