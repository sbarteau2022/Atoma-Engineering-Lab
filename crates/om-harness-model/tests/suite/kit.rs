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

/// What the tool's check runs to see its jail. Linux's kernel says it of the
/// process; a Mac has no such file, and there the jail is seen by what it
/// refuses.
const JAIL_PROBE: &str = if MAC {
    "ls /Users >/dev/null 2>&1; echo users=$?"
} else {
    "grep ^Seccomp: /proc/self/status; grep ^CapEff: /proc/self/status"
};

/// The lines that probe prints in the jail.
const JAIL_STATE: &[&str] = if MAC {
    &["users=1\n"]
} else {
    &["Seccomp:\t2\n", "CapEff:\t0000000000000000\n"]
};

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
                // The check also prints the state of the jail it ran in
                // (review finding JW-5): a whole trial then shows the jail
                // of a kit tool's step, not the line a run prints of it.
                {"kind": "check", "run": format!("cat greeted; {JAIL_PROBE}"), "expect": [word]},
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
    no_greet_running("echo look")
}

/// The same run, whose look is the shell script `script`.
fn no_greet_running(script: &str) -> Vec<String> {
    vec![
        attempt("f0", 0),
        call("c1", "shell", serde_json::json!({ "script": script })),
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
    let mut t = "om-loop dispatch template v2\nwall-seconds 120\n".to_string();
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
///
/// Second review, findings HV2-4, HV2-5 and HV2-8. The trial with `eventful`
/// is also the one where things happen to the folder and a credential is
/// named: the baseline run's command opens the trial's folder by its path
/// (no jail governs a mode), and the template names a key. The folder ends
/// closed and the receipt says it stood open; the trial warns once that
/// the gate's command can read the key, and the receipt carries the line
/// the runs' own records carry. The trial without it is the control: its
/// receipt has neither line. In both, no run records that its folder stood
/// open before it began: the trial makes each closed.
///
/// Review of the second round's fixes, finding H4-1. The baseline run's
/// command opens the trial's folder to every account (`chmod 777`). The
/// candidate run's folder is made under it by a rule that refuses such a
/// directory, and the trial ended there with its folder open and no
/// receipt. Now the trial closes its folder before the candidate's run and
/// keeps a line for the receipt. The candidate's first command opens the
/// folder once more (`chmod 755`), after that close, so the end check has
/// a folder to close and its line is shown too. The baseline run itself
/// says in its own record that its folder stood under a directory every
/// account could write when it ended, and the trial's look at that run's
/// folder says the same: both are true of that moment.
fn worthy_trial(dir: &Path, k: &Path, p: &str, name: &str, eventful: bool) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let out = dir.join(name);
    let mut lines = match eventful {
        true => no_greet_running(&format!("chmod 777 {}", out.display())),
        false => no_greet(),
    };
    if eventful {
        lines.push(call(
            "c0",
            "shell",
            serde_json::json!({ "script": format!("chmod 755 {}", out.display()) }),
        ));
    }
    lines.extend(with_greet());
    let peer = RoutedPeer::start(&[(GREET, lines)]);
    let (tpl, set) = trial_inputs(dir, &peer);
    if eventful {
        let mut text = std::fs::read_to_string(&tpl).unwrap();
        text.push_str("arg --api-key-env\narg OM_T_KEY\n");
        for option in may_chmod(&out) {
            text.push_str(&format!("arg {option}\n"));
        }
        std::fs::write(&tpl, text).unwrap();
    }
    let o = std::process::Command::new(recorder_path())
        .args(["kit", "trial", k.to_str().unwrap(), p])
        .args([
            "--runner",
            "brigade-tester",
            "--template",
            tpl.to_str().unwrap(),
        ])
        .args([
            "--task-set",
            set.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .env("OM_T_KEY", "a-token-of-the-test")
        .output()
        .expect("om-loop did not start");
    assert_eq!(code(&o), 0, "{}", shown(&o));
    // Review finding HC-2: the trial's folder holds every task's text and
    // the runs' output, and no other account can enter it.
    let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o7777;
    assert_eq!(mode, 0o700, "{}", out.display());
    let with = |text: &str, prefix: &str| -> Vec<String> {
        (text.lines().filter(|l| l.starts_with(prefix)))
            .map(str::to_string)
            .collect()
    };
    let receipt = std::fs::read_to_string(out.join("trial.txt")).unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    // Each run that passed made calls, and its line says how many.
    let passed = receipt.lines().filter(|l| l.contains(" passed=yes "));
    assert!(passed.clone().count() > 0, "{receipt}");
    assert!(
        passed.clone().all(|l| !l.contains(" calls=0 ")),
        "{receipt}"
    );
    let (folder, said) = (
        with(&receipt, "run-folder"),
        with(&receipt, "credential-reach: "),
    );
    let warned = with(&err, "om-loop kit trial: warning: its runs: ");
    if eventful {
        assert_eq!(folder.len(), 3, "{receipt}");
        assert!(
            folder[0].starts_with("run-folder of baseline/t1-1: closed to other accounts (mode 0700), but its name is not safe to use: ")
                && folder[0].contains("can be written by every account (mode 777, no sticky bit)"),
            "{receipt}"
        );
        assert_eq!(
            folder[1..],
            [
                "run-folder: a command changed its mode during the run; closed again before the next run was started (mode 0700). Other accounts could read what it held if that mode let them.",
                "run-folder: a command changed its mode during the run; closed again at the end (mode 0700). Other accounts could read what it held if that mode let them."
            ],
            "{receipt}"
        );
        // The receipt stands with the lines in it: none is said a second
        // time on standard error.
        assert!(!err.contains("om-loop kit trial: run-folder"), "{err}");
        assert_eq!(said.len(), 1, "{receipt}");
        // Linux names the gate's command; a Mac can hide the variable from
        // nothing of this user, and says that.
        let reader = if MAC {
            NOT_HIDDEN
        } else {
            "the gate's command (no jail)"
        };
        assert!(
            said[0].starts_with("credential-reach: --api-key-env OM_T_KEY: ")
                && said[0].contains(reader),
            "{receipt}"
        );
        assert_eq!(
            warned,
            [format!("om-loop kit trial: warning: its runs: {}", said[0])],
            "{err}"
        );
    } else {
        assert!(folder.is_empty() && said.is_empty(), "{receipt}");
        assert!(warned.is_empty(), "{err}");
    }
    assert!(!receipt.contains("a-token-of-the-test") && !err.contains("a-token-of-the-test"));
    for arm in ["baseline", "candidate"] {
        let run = out.join(arm).join("t1-1");
        assert_eq!(
            std::fs::metadata(&run).unwrap().permissions().mode() & 0o7777,
            0o700
        );
        let run_txt = std::fs::read_to_string(run.join("run.txt")).unwrap();
        let own = with(&run_txt, "run-folder");
        if eventful && arm == "baseline" {
            assert!(
                own.len() == 1 && own[0].starts_with("run-folder: closed to other accounts (mode 0700), but its name is not safe to use: "),
                "{arm}: {run_txt}"
            );
        } else {
            assert!(own.is_empty(), "{arm}: {run_txt}");
        }
        assert_eq!(
            with(&run_txt, "credential-reach: "),
            said,
            "{arm}: {run_txt}"
        );
    }
    if !umask_leaves_a_new_folder_open(dir) {
        say_the_umask_hides(
            "that the kit trial makes its own folder and each run's folder closed, so that no \
             run records that its folder stood open",
        );
    }
    // HARDEN-1 finding H-7: the runs of both arms are in the jail with the
    // internet open.
    let wants = format!(
        "{}{} ",
        jail_words("network=internet (--offline-shell closes it)"),
        closes_word(om_harness::jail::Network::Internet)
    );
    for arm in ["baseline", "candidate"] {
        let run_txt = std::fs::read_to_string(out.join(arm).join("t1-1/run.txt")).unwrap();
        assert!(run_txt.contains(&wants), "{arm}: wants {wants}\n{run_txt}");
    }
    // Review finding JW-5: and that is the jail the kit's tool ran in. The
    // candidate called `greet`, whose check printed the state of its own
    // process, kept in the plan's record: the call filter and no capability.
    // The line above is printed from the run's options; this is what the step
    // itself saw.
    let state = jail_state(&out.join("candidate/t1-1/plan"));
    for line in JAIL_STATE {
        assert!(state.contains(line), "wants {line:?}: {state}");
    }
    let receipt = dir.join(format!("{name}.txt"));
    std::fs::copy(out.join("trial.txt"), &receipt).unwrap();
    receipt
}

/// What a step printed of the jail it ran in: the first, by name, of the
/// files a step's output is written to (`*.out`) under a run's plan records
/// that holds the kernel's own line, `Seccomp:` and a tab.
///
/// Second review, finding TS-2. The first form took the first file in the
/// order the folder was listed that held the word `Seccomp:`. `plan.bin`
/// holds the step's command text (`grep ^Seccomp: /proc/self/status`), so on
/// a filesystem that listed it first the test failed with no defect: the
/// order follows the filesystem, not the run.
fn jail_state(plans: &Path) -> String {
    let (mut outputs, mut dirs) = (Vec::new(), vec![plans.to_path_buf()]);
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            let kind = std::fs::symlink_metadata(&path).unwrap().file_type();
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file() && path.extension().is_some_and(|e| e == "out") {
                outputs.push(path);
            }
        }
    }
    outputs.sort();
    for path in &outputs {
        let text = String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned();
        if text.contains(if MAC { "users=" } else { "Seccomp:\t" }) {
            return text;
        }
    }
    panic!(
        "no step under {} printed its jail's state (output files: {outputs:?})",
        plans.display()
    );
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
    // A kit of no pack says nothing of packs.
    assert!(!second.contains("A pack is packs/NAME"), "{second}");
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
    // Every run is judged by its task's gate: a template that lacks the
    // verifier, or the stall limit, is refused.
    let whole = std::fs::read_to_string(&tpl).unwrap();
    for lacks in [
        "arg --verifier\narg test_command\n",
        "arg --stall-limit\narg 1\n",
    ] {
        let short = dir.path().join("template-short.txt");
        assert!(whole.contains(lacks));
        std::fs::write(&short, whole.replace(lacks, "")).unwrap();
        let out = dir.path().join("trial-ungated");
        let o = trial(&k, &p, "brigade-tester", &short, &set, &out);
        assert_eq!(code(&o), 1, "{}", shown(&o));
        assert!(
            shown(&o).contains("the template must give --verifier"),
            "{}",
            shown(&o)
        );
        std::fs::remove_dir_all(&out).ok();
    }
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
    let receipt = worthy_trial(dir.path(), &k, &p, "trial-worthy", false);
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
    super::faults_kit::a_changed_ledger_entry_is_refused(&k);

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
    let said = ok_stdout(&kit(&[
        "propose",
        k.to_str().unwrap(),
        run1.to_str().unwrap(),
        "--author",
        "agent-a",
    ]));
    let p = line_value(&said, "proposal: ");
    std::fs::write(dir.path().join("evidence.txt"), "ran greet\n").unwrap();
    worthy_trial(dir.path(), &k, &p, "trial-1", true);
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
    worthy_trial(dir.path(), &k, &p, "trial-3", false);
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("written before its latest trial"), "{e}");
    let f = review_citing(dir.path(), "accept-3.txt", &p, "trial-3.txt");
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));

    // An apply before it was stopped while it wrote the kept version.
    let kept = k.join("versions").join(line_value(&said, "kit: "));
    std::fs::create_dir_all(kept.join("tools/greet")).unwrap();
    om_harness_model::kit::apply_killed_midway(&k, &p).unwrap();
    assert!(!k.join("live").exists());
    let e = refused(&kit(&["verify", k.to_str().unwrap()]), 1);
    assert!(e.contains("interrupted"), "{e}");
    let head = std::fs::read(k.join("kit.head")).unwrap();
    let done = ok_stdout(&kit(&["apply", k.to_str().unwrap(), &p]));
    assert!(done.contains("finished an interrupted apply"), "{done}");
    assert!(k.join("live/tools/greet/plan.json").is_file());
    let verify = || ok_stdout(&kit(&["verify", k.to_str().unwrap()]));
    assert!(!verify().contains("behind"));
    // Stopped after the `applied` entry and before the head file.
    std::fs::write(k.join("kit.head"), head).unwrap();
    assert!(verify().contains("one entry behind the record"));
    let e = refused(&kit(&["apply", k.to_str().unwrap(), &p]), 1);
    assert!(e.contains("already applied"), "{e}");
}

/// Review of the second round's fixes, finding H4-1, the way out after the
/// end check. The candidate run's command opens the trial's folder and
/// makes a directory at the name of the receipt (the template grants it
/// the folder to write). The end check closes the folder; the receipt then
/// cannot be written. The trial ended there with the end check's line
/// lost. Now the line is printed on standard error before the error.
#[test]
fn a_trial_whose_receipt_cannot_be_written_still_says_what_its_end_check_found() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("kit-no-receipt");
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
    let out = dir.path().canonicalize().unwrap().join("trial");
    let mut lines = no_greet();
    lines.push(call(
        "c0",
        "shell",
        serde_json::json!({
            "script": format!("chmod 755 {0} && mkdir {0}/trial.txt", out.display())
        }),
    ));
    lines.extend(with_greet());
    let peer = RoutedPeer::start(&[(GREET, lines)]);
    let (tpl, set) = trial_inputs(dir.path(), &peer);
    let mut text = std::fs::read_to_string(&tpl).unwrap();
    text.push_str(&format!("arg --shell-write\narg {}\n", out.display()));
    std::fs::write(&tpl, text).unwrap();
    let o = trial(&k, &p, "brigade-tester", &tpl, &set, &out);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let said = err.lines().position(|l| {
        l == "om-loop kit trial: run-folder: a command changed its mode during the run; closed again at the end (mode 0700). Other accounts could read what it held if that mode let them."
    });
    let error = format!(
        "om-loop kit trial: cannot rename onto {}: ",
        out.join("trial.txt").display()
    );
    let failed = err.lines().position(|l| l.starts_with(&error));
    assert!(
        matches!((said, failed), (Some(said), Some(failed)) if said < failed),
        "{err}"
    );
    let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o7777;
    assert_eq!(mode, 0o700, "{}", out.display());
    assert!(out.join("trial.txt").is_dir());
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

/// Packet PACK-1: a pack lands in the kit as a tool does (propose, a worthy
/// trial, an accept that cites it, apply), and a run given `--pack` loads it
/// whole with one call and is offered only the kit tools the pack names.
#[test]
fn a_pack_lands_like_a_tool_and_one_call_loads_it_whole() {
    let dir = TempDir::new("kit-pack");
    let k = dir.path().join("kit");
    ok(&kit(&["init", k.to_str().unwrap()]));

    // Run 1 writes the tool `greet` and the pack `greeting` that holds it.
    let pack = "mkdir -p ../kit-draft/packs/greeting && printf '%s\\n' --- 'name: greeting' \
                'description: Greeting people.' 'tools: greet' 'calc: greet' --- \
                'Greet each person once.' > ../kit-draft/packs/greeting/PACK.md";
    let peer = Peer::start(&[
        &write_tool(),
        &call("c3", "shell", serde_json::json!({ "script": pack })),
        "finish-call",
    ]);
    let run1 = dir.path().join("run1");
    ok(&run_with_kit(&peer, &run1, &dir, &k));
    let proposed = ok_stdout(&kit(&[
        "propose",
        k.to_str().unwrap(),
        run1.to_str().unwrap(),
        "--author",
        "agent-a",
    ]));
    let p = line_value(&proposed, "proposal: ");
    let receipt = worthy_trial(dir.path(), &k, &p, "trial-worthy", false);
    let name = receipt.file_name().unwrap().to_str().unwrap().to_string();
    std::fs::write(dir.path().join("evidence.txt"), "ran greet\n").unwrap();
    let f = review_citing(dir.path(), "accept.txt", &p, &name);
    ok(&kit(&["review", k.to_str().unwrap(), &p, &f]));
    ok(&kit(&["apply", k.to_str().unwrap(), &p]));
    assert!(k.join("live/packs/greeting/PACK.md").is_file());

    // `--pack` needs the kit, and a pack the kit holds.
    let refused_out = dir.path().join("run-no-kit");
    let o = record(
        &peer,
        &refused_out,
        &task_file(&dir),
        &["--context-window", "8192", "--pack", "greeting"],
    );
    assert!(shown(&o).contains("--pack needs --kit"), "{}", shown(&o));

    // Run 2 loads the pack, then calls its tool.
    let peer = Peer::start(&[
        &call("l1", "load_pack", serde_json::json!({"name": "greeting"})),
        &call("c1", "greet", serde_json::json!({"who": "world"})),
        "finish-call",
    ]);
    let run2 = dir.path().join("run2");
    let stdout = ok_stdout(&record(
        &peer,
        &run2,
        &task_file(&dir),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--kit",
            k.to_str().unwrap(),
            "--pack",
            "greeting",
        ],
    ));
    assert!(
        stdout.contains("kit_packs: 1 chosen=greeting rendered=kit-packs"),
        "{stdout}"
    );
    let rendered = "pack greeting: Greeting people.\n\nGreet each person once.\n\nTools of this pack: greet.\nCalculate with greet: do no arithmetic in your head.\n";
    assert_eq!(
        std::fs::read_to_string(run2.join("kit-packs/greeting.md")).unwrap(),
        rendered
    );
    let second = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(
        second.contains("pack greeting: Greeting people."),
        "{second}"
    );
    assert!(second.contains("Calculate with greet"), "{second}");
    assert_eq!(
        std::fs::read_to_string(run2.join("work/greeted")).unwrap(),
        "hello world\n"
    );
    let plan = plan_of(&run2);
    assert!(plan.tool(b"load_pack").is_some() && plan.tool(b"greet").is_some());
    let text = String::from_utf8_lossy(&plan.parts().system).into_owned();
    assert!(text.contains("\n- greeting: Greeting people."), "{text}");

    // Run 3 adds a skill and a pack that holds it. A candidate that passes
    // after it loaded the other pack, which did not change, used nothing of
    // the change; one that loaded the new pack did.
    let add = "cd ../kit-draft && mkdir -p skills/beams packs/spans && \
               printf '%s\\n' --- 'name: beams' 'description: Size a beam.' --- 'Use steel.' > skills/beams/SKILL.md && \
               printf '%s\\n' --- 'name: spans' 'description: Beams.' 'skills: beams' --- 'Check units.' > packs/spans/PACK.md && \
               printf '%s\\n' '**Design.** a pack for beams' '' '**Predictions.**' '' '| Id | Prediction | Falsified if |' \
               '|---|---|---|' '| P1 | spans is loaded | it is not |' > PROPOSAL.md";
    let shell = call("c1", "shell", serde_json::json!({ "script": add }));
    let peer = Peer::start(&[&shell, "finish-call"]);
    let run3 = dir.path().join("run3");
    ok(&run_with_kit(&peer, &run3, &dir, &k));
    let p = line_value(
        &ok_stdout(&kit(&[
            "propose",
            k.to_str().unwrap(),
            run3.to_str().unwrap(),
            "--author",
            "agent-a",
        ])),
        "proposal: ",
    );
    for (pack, exit, verdict) in [("greeting", 3, "unworthy"), ("spans", 0, "worthy")] {
        let mut lines = no_greet();
        lines.push(call("l1", "load_pack", serde_json::json!({ "name": pack })));
        lines.extend(with_greet());
        let peer = RoutedPeer::start(&[(GREET, lines)]);
        let (tpl, set) = trial_inputs(dir.path(), &peer);
        let out = dir.path().join(format!("trial-{pack}"));
        let o = trial(&k, &p, "brigade-tester", &tpl, &set, &out);
        assert_eq!(code(&o), exit, "{pack}: {}", shown(&o));
        let receipt = std::fs::read_to_string(out.join("trial.txt")).unwrap();
        assert!(receipt.contains("\nchanged load_pack skill\n"), "{receipt}");
        assert!(
            receipt.contains(&format!("\nverdict {verdict}: ")),
            "{receipt}"
        );
    }
}

/// `kit check` takes a file of the largest size and no larger, a tool's name
/// only in its form, and an unknown command is a usage error.
#[test]
fn a_kit_s_files_and_names_are_held_to_their_bounds() {
    let dir = TempDir::new("kit-bounds");
    let k = dir.path().join("kit");
    std::fs::create_dir_all(k.join("tools")).unwrap();
    let check = || kit(&["check", k.to_str().unwrap()]);
    let proposal = k.join("PROPOSAL.md");
    let most = om_harness_model::kit::MAX_KIT_FILE as usize;
    std::fs::write(&proposal, "x".repeat(most)).unwrap();
    ok(&check());
    std::fs::write(&proposal, "x".repeat(most + 1)).unwrap();
    assert!(
        shown(&check()).contains("longer than"),
        "{}",
        shown(&check())
    );
    std::fs::remove_file(&proposal).unwrap();
    std::fs::create_dir(k.join("tools/Bad")).unwrap();
    assert!(
        shown(&check()).contains("a tool's name is"),
        "{}",
        shown(&check())
    );
    assert_eq!(kit(&["bogus"]).status.code(), Some(2));
}
