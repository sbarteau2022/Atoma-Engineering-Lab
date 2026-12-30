//! Small bounds of the request writer, the model name file, the dispatch
//! arms and a dispatch template's reach.
//!
//! Provenance: written in this repository (2026-12-30), for planted faults
//! that no test noticed.

use super::common::*;
use super::{coord_runs, dispatch};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{
    ArgValue, Confinement, ModelRequest, ProcessTool, Sampling, MAX_REPLY_CALLS,
    MAX_USER_TURN_BYTES,
};
use om_harness::ir::work_plan::{Order, Solution, Step, WorkPlan};
use om_harness::JournalPort;
use om_harness_model::arms::{cell_args, Arm, Cell};
use om_harness_model::campaign::utc;
use om_harness_model::coord_run::parse_dispatch_coord;
use om_harness_model::journal::{recover_bytes, stopped, FileJournal};
use om_harness_model::kit_trial::{parse_receipt, verdict, Totals};
#[cfg(not(feature = "edge"))]
use om_harness_model::memory::ShardMemory;
use om_harness_model::meter::{read_model_name, write_model_name, FILE_MODEL_NAME, MAX_NAME};
use om_harness_model::record_lines::Reach;
use om_harness_model::steps::decode;
use om_harness_model::stream::assemble;
use om_harness_model::task_set::parse_task_set;
use om_harness_model::turns_file::parse_turns;
use om_harness_model::wire;
use om_harness_model::work_core::{End, StepId, WorkCore};
use std::path::Path;
use std::time::{Duration, UNIX_EPOCH};

#[test]
fn a_map_argument_is_written_with_commas_between_its_members_only() {
    let member = |k: &str, v| (k.as_bytes().to_vec(), ArgValue::Int(v));
    let map = ArgValue::Map(vec![member("a", 1), member("b", 2)]);
    assert_eq!(wire::render_argument(&map).unwrap(), r#"{"a":1,"b":2}"#);
    let list = ArgValue::List(vec![ArgValue::Int(1), ArgValue::Int(2)]);
    let map = ArgValue::Map(vec![(b"a".to_vec(), list)]);
    assert_eq!(wire::render_argument(&map).unwrap(), r#"{"a":[1,2]}"#);
}

#[test]
fn a_template_s_reach_says_whose_run_it_is() {
    let reach = Reach::of_template(&[]);
    assert_eq!(reach.root, om_private::user() == Some(0));
    assert!(reach.shell);
}

/// A cell says for itself whether nudges are on, whatever the policy says.
#[test]
fn an_arm_takes_its_nudges_from_its_cell() {
    let policy = "om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count 9\nfailing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 0\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges on\n";
    let dc = parse_dispatch_coord(policy.as_bytes()).unwrap();
    for arm in [Arm::C1, Arm::C2] {
        for nudges in [false, true] {
            let args = cell_args(Cell { arm, nudges }, &dc, "a");
            let on = args.iter().any(|a| a == "--coord-nudges");
            assert_eq!(on, nudges, "{args:?}");
        }
    }
}

#[test]
fn a_model_name_file_is_read_only_with_a_name_of_its_form() {
    let dir = TempDir::new("model-name");
    let file = dir.path().join(FILE_MODEL_NAME);
    let longest = "n".repeat(MAX_NAME);
    let long = "n".repeat(MAX_NAME + 1);
    for (name, read) in [
        ("m", true),
        (longest.as_str(), true),
        (long.as_str(), false),
        ("", false),
        ("a\tb", false),
    ] {
        let id = "0".repeat(64);
        let text = format!("om-model-name v1\nidentity {id}\nname {name}\n");
        std::fs::write(&file, text).unwrap();
        assert_eq!(read_model_name(dir.path()).is_ok(), read, "{name:?}");
    }
    // Nothing may follow the name line, not even a lost blank end.
    for tail in ["name m\nmore\n", "name m"] {
        let id = "0".repeat(64);
        let text = format!("om-model-name v1\nidentity {id}\n{tail}");
        std::fs::write(&file, text).unwrap();
        assert!(read_model_name(dir.path()).is_err(), "{tail:?}");
    }
    // Only a run without the file has no name: one that cannot be read is
    // a fault.
    std::fs::remove_file(&file).unwrap();
    assert_eq!(read_model_name(dir.path()), Ok(None));
    std::fs::create_dir(&file).unwrap();
    let why = read_model_name(dir.path()).unwrap_err();
    assert!(why.contains("cannot be read"), "{why}");
}

#[test]
fn a_time_is_written_to_its_millisecond() {
    for (millis, says) in [
        (0, "1970-01-01T00:00:00.000Z"),
        (951_868_799_999, "2000-02-29T23:59:59.999Z"),
        (1_709_210_096_007, "2024-02-29T12:34:56.007Z"),
        (4_107_542_400_000, "2100-03-01T00:00:00.000Z"),
    ] {
        let at = UNIX_EPOCH + Duration::from_millis(millis);
        assert_eq!(utc(at).as_deref(), Some(says));
    }
}

#[test]
fn a_request_that_offers_no_tool_offers_no_typed_one() {
    let sampling = Sampling {
        temperature_milli: 0,
        top_p_milli: 1000,
        max_output_tokens: 1,
        seed: None,
    };
    let request = ModelRequest {
        messages: Vec::new(),
        tools: Vec::new(),
        sampling,
    };
    assert!(!wire::offers_typed(&request));
}

fn arms(d: &Path, with_set: bool, flags: &[&str], cells: &str) -> std::process::Output {
    let peer = Peer::start(&["finish-call"]);
    // With a task set, the set gives the tasks.
    let tasks: &[(&str, &str)] = match with_set {
        true => &[],
        false => &[("t1", "Do it.")],
    };
    let tpl = dispatch::template_with(d, "tpl.txt", &peer.base(), 120, tasks, flags);
    let policy = coord_runs::policy_file(d, 16, 30_000, "own", "off");
    std::fs::write(d.join("set.txt"), "not read\n").unwrap();
    let out = d.join("out");
    let mut args = vec!["arms", "--template", s(&tpl), "--coord", s(&policy)];
    args.extend(["--cells", cells, "--out", s(&out)]);
    let set = d.join("set.txt");
    if with_set {
        args.extend(["--task-set", s(&set)]);
    }
    std::process::Command::new(recorder_path())
        .args(&args)
        .env("OM_T_ARMS_KEY", "k-4721")
        .output()
        .unwrap()
}

/// Cells that only plan have no shell, so their runs are not said to reach
/// the credential through one; and a task set wants the gate in the
/// template.
#[test]
fn arms_says_who_reaches_the_key_and_wants_the_gate_with_a_task_set() {
    let dir = TempDir::new("arms-plans");
    let flags = [
        "--verifier",
        "engineering_verify",
        "--stall-limit",
        "1",
        "--unjailed-shell",
        "--api-key-env",
        "OM_T_ARMS_KEY",
    ];
    let o = arms(dir.path(), false, &flags, "W0-off");
    let said = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{said}");
    assert!(!said.contains("the shell (--unjailed-shell)"), "{said}");

    let dir = TempDir::new("arms-no-gate");
    let why = refused(
        &arms(dir.path(), true, &["--verifier", "test_command"], "C0-off"),
        1,
    );
    assert!(
        why.contains("with --task-set the template must give"),
        "{why}"
    );
}

/// `om-loop context RUN` alone is the command's whole form.
#[test]
fn context_takes_a_run_alone() {
    let o = om_loop_args(&["context", "no-such-run"]);
    let why = refused(&o, 1);
    assert!(why.contains("context no-such-run: "), "{why}");
    let why = refused(
        &om_loop_args(&["context", "no-such-run", "--bogus", "3"]),
        2,
    );
    assert!(why.contains("usage: om-loop context"), "{why}");
}

/// Only a solution that passed is checked again alone, whatever became of
/// the ones before it.
#[test]
fn a_solution_that_did_not_pass_is_not_checked_again() {
    let solution = |run: &str| Solution {
        steps: vec![
            Step::Change { run: run.into() },
            Step::Check {
                run: "true".into(),
                expect: Vec::new(),
            },
        ],
    };
    let plan = WorkPlan {
        order: Order::Parallel,
        scope: vec!["src".into()],
        solutions: vec![solution("false"), solution("true")],
    };
    let mut core = WorkCore::new(&plan, plan.check().unwrap());
    let mut again = Vec::new();
    loop {
        let ready = core.start();
        if ready.is_empty() {
            break;
        }
        for id in ready {
            // The first solution's change fails, and the untouched
            // workspace does not pass the checks.
            let end = match id {
                StepId::Untouched { .. } | StepId::Step { solution: 0, .. } => End::Failed,
                StepId::Again { solution, .. } => {
                    again.push(solution);
                    End::Passed
                }
                StepId::Step { .. } => End::Passed,
            };
            core.done(id, end).unwrap();
        }
    }
    assert!(
        !again.is_empty() && again.iter().all(|s| *s == 1),
        "{again:?}"
    );
}

/// A run with no record is counted in its arm, and the trial is void.
#[test]
fn a_trial_run_with_no_record_voids_the_receipt() {
    let d = "05".repeat(32);
    let text = format!(
        "om-kit trial v2\nproposal {d}\nbase {d}\ncandidate {d}\nrunner r\nmodel m\ntemplate sha256={d}\ntask-set sha256={d} tasks=1\nrepeats 1\nchanged greet\n\
         run baseline t1 1 exit=3 head={d} passed=no tokens=30 calls=1 changed_calls=0\n\
         run candidate t1 1 exit=none no_record: stopped at the wall\n\
         arm baseline runs=1 passed=0 tokens=30 changed_calls=0 no_record=0\n\
         arm candidate runs=1 passed=0 tokens=0 changed_calls=0 no_record=1\n\
         verdict void: 0 baseline and 1 candidate runs left no record that replays\n"
    );
    assert_eq!(parse_receipt(&text).unwrap().verdict, "void");
}

/// An arm with no run is void, and a receipt's run lines are read whole.
#[test]
fn a_trial_with_an_empty_arm_is_void_and_a_bad_run_line_is_refused() {
    let none = Totals::default();
    let ran = Totals {
        runs: 1,
        passed: 1,
        changed_calls: 1,
        ..none
    };
    for (base, cand) in [(none, ran), (ran, none)] {
        assert_eq!(verdict(base, cand, true).0, "void");
    }
    let d = "05".repeat(32);
    let head = format!(
        "om-kit trial v2\nproposal {d}\nbase {d}\ncandidate {d}\nrunner r\nmodel m\ntemplate sha256={d}\ntask-set sha256={d} tasks=1\nrepeats 1\nchanged greet\n"
    );
    for line in [
        "run baseline t1 1",
        "run other t1 1 exit=3 head=x passed=no tokens=30 calls=1 changed_calls=0",
    ] {
        let why = parse_receipt(&format!("{head}{line}\n")).unwrap_err();
        assert!(why.contains("the run line"), "{line}: {why}");
    }
    // A reason of no words is still a reason.
    let text = format!(
        "{head}run baseline t1 1 exit=none no_record:\n\
         run candidate t1 1 exit=none no_record:\n\
         arm baseline runs=1 passed=0 tokens=0 changed_calls=0 no_record=1\n\
         arm candidate runs=1 passed=0 tokens=0 changed_calls=0 no_record=1\n\
         verdict void: 1 baseline and 1 candidate runs left no record that replays\n"
    );
    assert_eq!(parse_receipt(&text).unwrap().verdict, "void");
    // Four tasks of one repeat are not two tasks of two, though the run
    // lines number the same.
    let mut text = head
        .replace("tasks=1", "tasks=2")
        .replace("repeats 1", "repeats 2");
    for arm in ["baseline", "candidate"] {
        for task in 1..=4 {
            text += &format!("run {arm} t{task} 1 exit=none no_record: x\n");
        }
    }
    for arm in ["baseline", "candidate"] {
        text += &format!("arm {arm} runs=4 passed=0 tokens=0 changed_calls=0 no_record=4\n");
    }
    text += "verdict void: 4 baseline and 4 candidate runs left no record that replays\n";
    let why = parse_receipt(&text).unwrap_err();
    assert!(why.contains("do not cover the declared tasks"), "{why}");
    // A receipt of no task is no receipt.
    let mut text = head.replace("tasks=1", "tasks=0");
    for arm in ["baseline", "candidate"] {
        text += &format!("arm {arm} runs=0 passed=0 tokens=0 changed_calls=0 no_record=0\n");
    }
    text += "verdict void: 0 baseline and 0 candidate runs left no record that replays\n";
    let why = parse_receipt(&text).unwrap_err();
    assert!(why.contains("invalid task count"), "{why}");
}

/// `--parallel` is a number from 1 to the bound, or the command is refused.
#[test]
fn arms_refuses_a_parallel_out_of_its_bounds() {
    for n in ["0", "1000", "x"] {
        let o = om_loop_args(&["arms", "--parallel", n]);
        let why = refused(&o, 2);
        assert!(why.contains("--parallel needs a number"), "{n}: {why}");
    }
}

/// A model's name is one to the bound's bytes with no control character.
#[test]
fn a_model_name_is_written_only_in_its_bounds() {
    let dir = TempDir::new("model-name-write");
    for (i, (name, kept)) in [
        ("m".to_string(), true),
        ("n".repeat(MAX_NAME), true),
        ("n".repeat(MAX_NAME + 1), false),
        (String::new(), false),
        ("a\nb".to_string(), false),
    ]
    .iter()
    .enumerate()
    {
        let at = dir.path().join(format!("{i}"));
        std::fs::create_dir(&at).unwrap();
        let wrote = write_model_name(&at, Digest32([1; 32]), name);
        assert_eq!(wrote.is_ok(), *kept, "{i}");
    }
}

/// Where a run stopped is named by its last receipt's kind.
#[test]
fn a_log_of_only_its_opening_stopped_at_open() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("stopped-open");
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
    let (_, log) = read_run(&out);
    let file = dir.path().join("journal");
    let mut journal = FileJournal::create(&file).unwrap();
    journal.append(&log.entries()[0]).unwrap();
    drop(journal);
    let one = recover_bytes(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(stopped(&one.log).last_kind, "Open");
    // Zeros that reach no sector's end, then bytes no frame starts with,
    // are damage and not a torn end.
    let mut damaged = std::fs::read(&file).unwrap();
    assert!(damaged.len() % 512 < 500, "{}", damaged.len());
    damaged.push(0);
    damaged.extend([0xff; 8]);
    assert!(recover_bytes(&damaged).is_err());
    // Zeros up to a sector's end are what an interrupted append leaves.
    let mut torn = std::fs::read(&file).unwrap();
    torn.resize(torn.len().next_multiple_of(512), 0);
    torn.extend([0xff; 40]);
    assert!(recover_bytes(&torn).is_ok());
}

/// Without the edge memory a run that asks for it is refused by name.
#[cfg(not(feature = "edge"))]
#[test]
fn a_build_without_the_edge_memory_refuses_it() {
    let dir = TempDir::new("no-edge");
    let e = ShardMemory::open(dir.path(), b"m")
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("this build has no memory store"), "{e}");
}

/// Enrolment reads an attempt's shell exit code as a pipeline's only when the
/// tool is bash with `pipefail`: the program and the arguments both.
#[test]
fn a_tool_has_pipefail_only_by_its_program_and_its_arguments() {
    use om_harness_model::shell::{has_pipefail, FIXED_ARGS, PROGRAM};
    let tool = |program: &str, args: &[&str]| ProcessTool {
        program: program.as_bytes().to_vec(),
        fixed_args: args.iter().map(|a| a.as_bytes().to_vec()).collect(),
        confinement: Confinement::Unconfined,
        max_calls: 1,
        wall_millis: 1,
        max_output_bytes: 1,
    };
    assert!(has_pipefail(&tool(PROGRAM, &FIXED_ARGS)));
    assert!(!has_pipefail(&tool(PROGRAM, &["-c"])));
    assert!(!has_pipefail(&tool("/bin/sh", &FIXED_ARGS)));
}

/// A time before 1970 on a whole second is kept as that many seconds below 0.
#[test]
fn a_whole_second_before_1970_is_listed_as_it_is() {
    let dir = TempDir::new("steps-old");
    let root = dir.path().join("tree");
    write(&root, "f", "x\n");
    let file = std::fs::File::options()
        .write(true)
        .open(root.join("f"))
        .unwrap();
    file.set_modified(UNIX_EPOCH - Duration::from_secs(2))
        .unwrap();
    let tree = om_harness_model::tree::Tree::read(&root).unwrap();
    let listed = om_harness_model::steps::encode(&tree).unwrap();
    let want = (-2i64).to_le_bytes();
    assert!(listed.windows(8).any(|w| w == want), "{listed:?}");
}

/// A streamed piece may say `tool_calls` is null: it adds no call. A call's
/// id may come after its first part, which its index joins it to.
#[test]
fn a_streamed_piece_with_null_tool_calls_is_read() {
    let nil = r#"{"choices":[{"delta":{"tool_calls":null}}]}"#;
    let first = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"type":"function","function":{"name":"finish","arguments":"{\"summary\":"}}]}}]}"#;
    let rest = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"arguments":"\"done\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":6}}"#;
    let peer = Peer::start(&[&format!("stream\t5\t{nil}\t{first}\t{rest}\t[DONE]")]);
    let dir = TempDir::new("stream-null");
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(
        &peer,
        &out,
        &task_file(&dir),
        &["--tap"],
    ));
    let said = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(said.contains("outcome: Finished\n"), "{said}");
    assert!(said.contains("turns: 1\n"), "{said}");
}

/// A whole reply may say `tool_calls` is null: it asks for no call.
#[test]
fn a_whole_reply_with_null_tool_calls_is_read() {
    let dir = TempDir::new("reply-null");
    let body = dir.path().join("reply.json");
    write(
        dir.path(),
        "reply.json",
        r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"thinking","tool_calls":null},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":6}}"#,
    );
    let peer = Peer::start(&[&format!("file\t{}", s(&body)), "finish-call"]);
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
    let said = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(said.contains("outcome: Finished\n"), "{said}");
}

/// Each of these readers holds its bound and its form to the byte.
#[test]
fn the_readers_of_a_run_s_files_hold_their_bounds_exactly() {
    // A turn of the most bytes a turn holds.
    let mut turns = format!("om-loop turns v1\nturn 2 {MAX_USER_TURN_BYTES}\n").into_bytes();
    turns.extend(vec![b'x'; MAX_USER_TURN_BYTES]);
    turns.push(b'\n');
    assert_eq!(parse_turns(&turns).unwrap().len(), 1);
    // A path of a task set holds no control character.
    let d = "05".repeat(32);
    let set = format!("om-loop task set v1\ntask t1\nsource dir ws/a\u{1}b {d}\n");
    let why = parse_task_set(set.as_bytes()).err().unwrap();
    assert!(why.contains("not a relative path"), "{why}");
    // A listing names a path once.
    let mut entry = b"d\x01\0\0\0a".to_vec();
    entry.extend_from_slice(&[0; 16]);
    assert!(decode(&entry).is_ok());
    let why = decode(&[&entry[..], &entry].concat()).err().unwrap();
    assert!(why.contains("cannot stand there"), "{why}");
    // A streamed reply holds no more calls than the loop takes.
    for (calls, taken) in [(MAX_REPLY_CALLS, true), (MAX_REPLY_CALLS + 1, false)] {
        let calls: Vec<String> = (0..calls)
            .map(|i| format!(r#"{{"index":{i},"id":"c{i}","type":"function","function":{{"name":"f","arguments":"{{}}"}}}}"#))
            .collect();
        let chunk = format!(
            r#"{{"choices":[{{"index":0,"delta":{{"tool_calls":[{}]}},"finish_reason":"tool_calls"}}]}}"#,
            calls.join(",")
        );
        let body = format!("data: {chunk}\n\ndata: [DONE]\n\n");
        match assemble(body.as_bytes()) {
            Ok(_) => assert!(taken),
            Err(e) => assert!(!taken && e.to_string().contains("more calls"), "{e}"),
        }
    }
}
