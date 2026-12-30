//! `om-loop --work-plans` (packet KIT-3, ONE_MIND.md §8.4.43, criterion W7),
//! driven as the program it is against the protocol peer: a run offers
//! `finish` and `work` and no shell; a call that is not a plan is refused and
//! nothing of it is kept or run; a plan that looks, one that fails its gate
//! and one that meets it do what their reports say; the run replays to the
//! same chain. The options it cannot stand beside are refused by name, the
//! children of a dispatch take it, and `om-loop arms` runs it against the
//! shell.
//!
//! The peer is a conformance fixture, not a model: the test writes the
//! replies.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use super::common::*;
use super::dispatch as d;
use super::gate_runs::{attempt, gate_text};
use om_harness::ir::harness_loop::Disposition;
use om_harness_model::task_set::tree_digest;
use om_harness_model::work_run::MAX_COPY;
use serde_json::{json, Value};

/// A `work` call with `args`.
fn work(id: &str, args: Value) -> String {
    format!("call\t{id}\twork\t{args}")
}

fn change(find: &str, put: &str, expect: &str) -> Value {
    json!({"order": "one_at_a_time", "scope": ["n.txt"], "solutions": [{"steps": [
        {"kind": "edit", "path": "n.txt", "find": find, "put": put},
        {"kind": "check", "run": "cat n.txt", "expect": [expect]},
    ]}]})
}

fn look() -> Value {
    json!({"order": "parallel", "scope": [], "solutions": [
        {"steps": [{"kind": "read", "run": "cat n.txt"}]},
        {"steps": [{"kind": "read", "run": "ls"}]},
    ]})
}

#[test]
fn a_run_works_by_typed_plans_and_replays() {
    // The second call has a step of no known kind, the third no scope.
    let peer = Peer::start(&[
        &work("c1", look()),
        &work(
            "c2",
            json!({"order": "parallel", "scope": [], "solutions": [{"steps": [{"kind": "peek", "run": "touch ran-anyway"}]}]}),
        ),
        &work(
            "c3",
            json!({"order": "parallel", "solutions": [{"steps": [{"kind": "read", "run": "touch ran-anyway"}]}]}),
        ),
        &work("c4", change("one", "1", "two")),
        "call\tc5\tshell\t{\"script\":\"touch ran-anyway\"}",
        &work("c6", change("one", "1", "1")),
        "finish-call",
    ]);
    let dir = TempDir::new("work-plans");
    let out = dir.path().join("run");
    let work = out.join("work");
    write(&work, "n.txt", "one\n");
    let flags = [
        "--work-plans",
        "--work-seconds",
        "60",
        "--workspace",
        d::s(&work),
        "--workspace-commit",
        COMMIT,
    ];
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));

    // What the model is offered and told.
    for n in 1..=7 {
        let body: Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
        let tools = body["tools"].as_array().unwrap();
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["finish", "file_read", "work"], "request {n}");
        let system = body["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("export type WorkPlan"), "{system}");
        // HARDEN-1 finding H-7: the rules end with what network a command
        // has, and nowhere name a shell, which the run does not offer.
        assert!(
            system.ends_with(&format!(
                "does not run.\n{}",
                om_harness_model::shell::INTERNET_NOTE.trim_start()
            )),
            "{system}"
        );
        assert!(!system.contains("shell"), "{system}");
    }

    // A call that is not one is refused; it ran nothing and left nothing.
    let (_, log) = read_run(&out);
    let calls: Vec<Disposition> = turns(&log)
        .iter()
        .flat_map(|t| t.calls.iter().map(|c| c.disposition.clone()))
        .collect();
    assert_eq!(calls.len(), 7);
    let refused = |i: usize| matches!(calls[i], Disposition::Refused { .. });
    let ran: Vec<bool> = (0..7).map(|i| !refused(i)).collect();
    assert_eq!(ran, [true, false, false, true, false, true, true]);
    assert!(!work.join("ran-anyway").exists());
    let mut plans: Vec<String> = std::fs::read_dir(out.join("plan"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    plans.sort();
    assert_eq!(plans, ["1", "2", "3"]);

    // The model reads what each plan came to and why a call did not run, and
    // nothing of that call.
    let sent = peer.request_body(7);
    assert!(!String::from_utf8_lossy(&sent).contains("ran-anyway"));
    let results: Vec<String> = messages(&sent)
        .iter()
        .skip(2)
        .filter(|m| m["role"] != "assistant")
        .map(|m| format!("{}: {}", m["role"], m["content"].as_str().unwrap()))
        .collect();
    let refused = "\"user\": Not run: a call did not typecheck.\n- ";
    let says = [
        ("\"tool\": plan 1\npassed: every step passed\n", "== solutions[0].steps[0] read: passed ==\none\n"),
        (refused, "\"solutions[0].steps[0].kind\": must be \"read\", \"edit\", \"change\" or \"check\", not \"peek\"\n"),
        (refused, "\"scope\": is missing"),
        ("\"tool\": error: the tool reported an error\nplan 2\nnothing kept", "did not print \"two\""),
        (refused, "\"shell\" is not a tool you have"),
        ("\"tool\": plan 3\nkept: solutions[0]\n", "changed: n.txt\n"),
    ];
    assert_eq!(results.len(), says.len(), "{results:?}");
    for (result, (opens, says)) in results.iter().zip(says) {
        assert!(result.starts_with(opens), "wants {opens}\n{result}");
        assert!(result.contains(says), "wants {says}\n{result}");
    }
    assert_eq!(std::fs::read_to_string(work.join("n.txt")).unwrap(), "1\n");
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    let confined = format!(
        "work_plans: work=offered (no shell) call_seconds=60 confinement={}{} process-tree=ended-with-each-step records=plan/\nwork_checks: ran=2 not_run=2 (",
        jail_words("network=internet (--offline-shell closes it)").trim_start_matches("os="),
        closes_word(om_harness::jail::Network::Internet)
    );
    for line in [
        confined.as_str(),
        "replay: the same chain\n",
        "tool_calls: 3\nuntyped_calls: 3 (",
    ] {
        assert!(text.contains(line), "wants {line}\n{text}");
    }
    assert!(!text.contains("shell_confinement"), "{text}");
}

/// Review finding JW-5. The jail of a work plan's step, seen from inside the
/// step in a whole run of the program: one step prints the state the kernel
/// gives its own process and tries to send a line to a listener on this
/// machine's loopback. By default the step holds no capability, the call
/// filter is on and the line arrives; `--offline-shell` closes the network
/// and changes nothing else. Before, the one whole-run check read a line the run prints from
/// its options, which a run that gave its steps another jail would still
/// have printed.
#[test]
fn a_step_of_a_plan_runs_in_the_jail_the_run_chose() {
    use std::io::Read;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    // What a step can see of its jail. Linux's kernel says it of the process;
    // a Mac has no such file, and there the jail is seen by what it refuses.
    let (state, states): (&str, &[&str]) = match MAC {
        true => ("ls /Users >/dev/null 2>&1; echo users=$?", &["users=1\n"]),
        false => (
            "grep ^Seccomp: /proc/self/status; grep ^CapEff: /proc/self/status",
            &["Seccomp:\t2\n", "CapEff:\t0000000000000000\n"],
        ),
    };
    let probe = format!(
        "{state}; if (echo hi > /dev/tcp/127.0.0.1/{port}) 2>/dev/null; then echo network=open; else echo network=closed; fi"
    );
    let plan = json!({"order": "parallel", "scope": [], "solutions": [
        {"steps": [{"kind": "read", "run": probe}]},
    ]});
    let dir = TempDir::new("work-plans-jail");
    let runs: [(&[&str], bool); 2] = [(&[], true), (&["--offline-shell"], false)];
    for (i, (jail, reaches)) in runs.iter().enumerate() {
        let peer = Peer::start(&[&work("c1", plan.clone()), "finish-call"]);
        let out = dir.path().join(format!("run-{i}"));
        let work = out.join("work");
        write(&work, "n.txt", "one\n");
        let mut flags = vec![
            "--work-plans",
            "--work-seconds",
            "60",
            "--workspace",
            d::s(&work),
            "--workspace-commit",
            COMMIT,
        ];
        flags.extend_from_slice(jail);
        ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));
        let arrived = listener.accept().ok().map(|(mut stream, _)| {
            stream.set_nonblocking(false).unwrap();
            let mut got = String::new();
            stream.read_to_string(&mut got).unwrap();
            got
        });
        // What the step printed, as the model was sent it.
        let sent = messages(&peer.request_body(2));
        let report = sent
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap().to_string())
            .next_back()
            .unwrap_or_else(|| panic!("{jail:?}: no report of the plan: {sent:?}"));
        assert!(report.contains("read: passed"), "{jail:?}: {report}");
        // The filter is on, and the jail drops every capability, whoever
        // runs it.
        for state in states {
            assert!(
                report.contains(state),
                "{jail:?}: wants {state:?}\n{report}"
            );
        }
        if *reaches {
            assert_eq!(arrived.as_deref(), Some("hi\n"), "{jail:?}");
            assert!(report.contains("network=open"), "{jail:?}: {report}");
        } else {
            assert_eq!(
                arrived, None,
                "{jail:?}: a step of an offline run connected"
            );
            assert!(report.contains("network=closed"), "{jail:?}: {report}");
        }
    }
}

/// The options `--work-plans` cannot stand beside, each refused by name
/// before anything is written.
#[test]
fn what_it_cannot_stand_beside_is_refused() {
    let dir = TempDir::new("work-refused");
    let task = task_file(&dir);
    let out = dir.path().join("run");
    let elsewhere = dir.path().join("elsewhere");
    write(&elsewhere, "n.txt", "one\n");
    let dead = dead_base();
    let run = |extra: &[&str]| {
        let mut args = vec!["--endpoint", &dead, "--model", "peer-model", "--out"];
        args.extend([d::s(&out), "--context-window", "8192", "--tokens-unlimited"]);
        args.extend(extra);
        args.push(d::s(&task));
        om_loop_args(&args)
    };
    let cases: &[(&[&str], &str)] = &[
        (&["--work-plans", "--no-executor"], "--no-executor"),
        (&["--work-plans", "--unjailed-shell"], "--unjailed-shell"),
        (&["--work-seconds", "5"], "--work-plans or --kit"),
        (&["--rerun-checks"], "--rerun-checks needs --work-plans"),
        (&["--work-plans", "--work-seconds", "0"], "--work-seconds"),
        (
            &[
                "--work-plans",
                "--workspace",
                d::s(&elsewhere),
                "--workspace-commit",
                COMMIT,
            ],
            "the workspace must be that directory",
        ),
    ];
    for (flags, says) in cases {
        let result = run(flags);
        let said = d::shown(&result);
        assert!(!result.status.success(), "{flags:?} {said}");
        assert!(said.contains(says), "{flags:?} wants {says}: {said}");
        assert!(!out.join("run.txt").exists(), "{flags:?}");
    }
}

/// A dispatch whose children work by plans: each changes its own copy, and
/// the merge takes the changes.
#[test]
fn the_children_of_a_dispatch_take_it() {
    let dir = TempDir::new("work-dispatch");
    let root = d::repo(dir.path());
    let decomp = d::decomposition(dir.path(), &root, d::SLICES);
    let plan = |file: &str, from: &str, to: &str| {
        json!({"order": "one_at_a_time", "scope": [file], "solutions": [{"steps": [
            {"kind": "edit", "path": file, "find": from, "put": to},
            {"kind": "check", "run": format!("cat {file}"), "expect": [to]},
        ]}]})
    };
    let child = |plan: Value| vec![work("c1", plan), "finish-call".to_string()];
    let peer = d::RoutedPeer::start(&[
        (d::ALPHA, child(plan("src/a.rs", "    1\n", "    10\n"))),
        (d::BRAVO, child(plan("src/b.rs", "    2\n", "    20\n"))),
    ]);
    let tpl = d::template_with(
        dir.path(),
        "run.template",
        &peer.base(),
        120,
        &[("packet-a", d::TASK_A), ("packet-b", d::TASK_B)],
        &["--work-plans", "--work-seconds", "60"],
    );
    let out = dir.path().join("dispatched");
    let o = d::dispatch(&root, &decomp, &tpl, &out, &["--parallel", "2"]);
    assert_eq!(d::code(&o), 0, "{}", d::shown(&o));
    for (file, holds) in [("a", "    10\n"), ("b", "    20\n")] {
        let text = std::fs::read_to_string(out.join(format!("merged/src/{file}.rs"))).unwrap();
        assert!(text.contains(holds), "{text}");
    }
    om_harness_model::dispatch::verify(&out).unwrap();
}

/// The trial of typed plans: `om-loop arms --cells W1-off,W0-off,C0-off` runs
/// the shell's cell and the plans' cells, no other, on the same task, start
/// and gate, and counts what ran and what did not pass its type. The plans'
/// cells differ in whether a check that ran on the same files runs again.
#[test]
fn the_trial_against_the_shell_runs_the_cells_it_names() {
    let start = "pub fn a() -> u32 {\n    1\n}\n";
    let edit = json!({"order": "one_at_a_time", "scope": ["src"], "solutions": [{"steps": [
        {"kind": "edit", "path": "src/a.rs", "find": "    1\n", "put": "    10\n"},
        {"kind": "check", "run": "grep 10 src/a.rs", "expect": ["10"]},
    ]}]});
    let shell = json!({"script": "sed -i.was s/1/10/ src/a.rs && rm src/a.rs.was"});
    let again = json!({"order": "one_at_a_time", "scope": [], "solutions": [{"steps": [
        {"kind": "check", "run": "grep 10 src/a.rs", "expect": []},
    ]}]});
    let plans = [
        work("c1", json!({"solutions": edit["solutions"]})),
        work("c2", edit),
        work("c3", again),
        attempt("f0", 0),
    ];
    let shell = [format!("call\tc1\tshell\t{shell}"), attempt("f0", 0)];
    let replies = [&shell[..], &plans, &plans].concat();
    let peer = d::RoutedPeer::start(&[(d::ALPHA, replies)]);
    let dir = TempDir::new("work-arms");
    let at = dir.path();
    let gate = gate_text("10", "src/a.rs");
    write(&at.join("ws"), "src/a.rs", start);
    write(at, "gate.txt", &gate);
    let set = format!(
        "om-loop task set v1\ntask t1\nsource dir ws {}\ngate gate.txt {}\ntext {}\n{}\n",
        tree_digest(&at.join("ws")).unwrap(),
        sha(gate.as_bytes()),
        d::TASK_A.len(),
        d::TASK_A
    );
    write(at, "set.txt", &set);
    let flags = ["--verifier", "test_command", "--stall-limit", "1"];
    let tpl = d::template_with(at, "tpl.txt", &peer.base(), 120, &[], &flags);
    let policy = "om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count 16\nfailing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges off\n";
    write(at, "coord.txt", policy);
    let out = at.join("out");
    let file = |name: &str| d::s(&at.join(name)).to_string();
    let (coord, set) = (file("coord.txt"), file("set.txt"));
    let o = om_loop_args(&[
        "arms",
        "--template",
        d::s(&tpl),
        "--coord",
        &coord,
        "--task-set",
        &set,
        "--cells",
        "W1-off,W0-off,C0-off",
        "--out",
        d::s(&out),
    ]);
    assert_eq!(d::code(&o), 0, "{}", d::shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    let cells: Vec<&str> = text.lines().skip(3).map(|l| &l[..6]).collect();
    assert_eq!(
        cells,
        ["C0-off", "W0-off", "W1-off", "run C0", "run W0", "run W1", "start "],
        "{text}"
    );
    for (cell, counts) in [
        ("C0-off", "calls=1 untyped=0 checks=0 checks_not_run=0"),
        ("W0-off", "calls=2 untyped=1 checks=2 checks_not_run=1"),
        ("W1-off", "calls=2 untyped=1 checks=3 checks_not_run=0"),
    ] {
        let line = text
            .lines()
            .find(|l| l.starts_with(&format!("run {cell} t1 exit=0 passed=yes ")));
        let line = line.unwrap_or_else(|| panic!("no passing run of {cell}: {text}"));
        assert!(line.contains(&format!(" {counts} millis=")), "{text}");
        let made = std::fs::read_to_string(out.join(cell).join("t1/work/src/a.rs")).unwrap();
        assert_eq!(made, start.replace('1', "10"));
    }
    assert!(!out.join("C1-off").exists());
}

/// A step's script can leave a file of any length, sparse and at no cost. The
/// harness, which has no jail, must not read it whole: the step fails by the
/// limit a copy of the workspace has.
#[test]
fn a_step_that_grows_the_copy_past_its_limit_fails_by_that_limit() {
    let grow = json!({"order": "one_at_a_time", "scope": ["n.txt"], "solutions": [{"steps": [
        {"kind": "change", "run": "truncate -s 600M n.txt"},
        {"kind": "check", "run": "stat -c %s n.txt", "expect": ["629145600"]},
    ]}]});
    let peer = Peer::start(&[&work("c1", grow), "finish-call"]);
    let dir = TempDir::new("work-grown");
    let out = dir.path().join("run");
    let tree = out.join("work");
    write(&tree, "n.txt", "one\n");
    let flags = [
        "--work-plans",
        "--work-seconds",
        "60",
        "--workspace",
        d::s(&tree),
        "--workspace-commit",
        COMMIT,
    ];
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));
    let sent = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(
        sent.contains("holds 629145600 bytes; the most is 536870912"),
        "{sent}"
    );
    assert_eq!(std::fs::read(tree.join("n.txt")).unwrap(), b"one\n");
}

/// A run whose workspace is past a copy's limit is refused at its start; one
/// that holds the limit is not.
#[test]
fn a_workspace_past_the_limit_of_a_copy_is_refused_before_the_run() {
    let dir = TempDir::new("work-too-large");
    for (over, len) in [(false, MAX_COPY), (true, MAX_COPY + 1)] {
        let out = dir.path().join(format!("run-{over}"));
        let tree = out.join("work");
        std::fs::create_dir_all(&tree).unwrap();
        let big = std::fs::File::create(tree.join("big")).unwrap();
        big.set_len(len).unwrap();
        let flags = [
            "--work-plans",
            "--workspace",
            d::s(&tree),
            "--workspace-commit",
            COMMIT,
        ];
        let peer = Peer::start(&["finish-call"]);
        let o = om_loop_unlimited(&peer, &out, &task_file(&dir), &flags);
        match over {
            true => {
                let why = refused(&o, 1);
                assert!(why.contains("the workspace holds"), "{why}");
            }
            false => ok(&o),
        };
    }
}

/// What a step builds outside scope is not read back: a large output, hard
/// linked, does not fail the step or lose what it printed.
#[test]
fn a_large_hard_linked_output_outside_scope_does_not_fail_a_step() {
    let build = "head -c 314572800 /dev/zero > out.bin && ln out.bin same.bin && echo built";
    let plan = json!({"order": "one_at_a_time", "scope": ["n.txt"], "solutions": [{"steps": [
        {"kind": "change", "run": format!("{build} && echo two > n.txt")},
        {"kind": "check", "run": format!("grep two n.txt && {build}"), "expect": ["built"]},
    ]}]});
    let peer = Peer::start(&[&work("c1", plan), "finish-call"]);
    let dir = TempDir::new("work-built");
    let out = dir.path().join("run");
    let tree = out.join("work");
    write(&tree, "n.txt", "one\n");
    let flags = [
        "--work-plans",
        "--work-seconds",
        "60",
        "--workspace",
        d::s(&tree),
        "--workspace-commit",
        COMMIT,
    ];
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &flags));
    assert_eq!(std::fs::read(tree.join("n.txt")).unwrap(), b"two\n");
}
