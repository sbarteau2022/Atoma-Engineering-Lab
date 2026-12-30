//! A check that ran before on the same files is not run again (RECALL-CHECK,
//! packet KIT-3, ONE_MIND.md §8.4.43): criteria RC1 to RC8, against the
//! runner as the harness runs it. The scripts here leave a line in a file
//! outside their copy each time they do run, which is what is counted.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use super::work_run::*;
use om_harness::ir::harness_loop::{ArgValue, CallArgs};
use om_harness::ir::work_plan::{KitTool, WorkForm};
use om_harness::jail::Network;
use om_harness_model::call_command::typecheck;
use om_harness_model::wire::parse_arguments_typed;
use om_harness_model::work_recall::checks_of;
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::PermissionsExt;

/// A script that says it ran, then does `run`.
fn says(run: &str) -> String {
    format!("echo ran >> $SHARED/ran; {run}")
}

fn look(steps: Vec<Value>) -> Value {
    one(&[], steps)
}

/// How often a script that [`says`] so has run.
fn ran(b: &Bench) -> usize {
    let lines = fs::read_to_string(b.shared.join("ran")).unwrap_or_default();
    lines.lines().count()
}

fn label(of: &str) -> String {
    format!("(not run: the result of {of}, on the same files) ==")
}

/// RC1, and RC4 for `expect`.
#[test]
fn a_check_that_ran_on_the_same_files_is_not_run_again() {
    let mut b = Bench::new("recall-same");
    let total = says("bash total.sh");
    let fix = |from: &str, to: &str, expect: &str| {
        let steps = vec![edit("total.sh", from, to), check(&total, &[expect])];
        one(&["total.sh"], steps)
    };
    // A look before the change: the plan does not run the check untouched.
    let (passed, report) = b.call(look(vec![check(&total, &[])]));
    assert!(passed && !report.contains("not run"), "{report}");
    assert_eq!(ran(&b), 1);
    let (passed, report) = b.call(fix("b=1", "b=2", "3"));
    assert!(passed, "{report}");
    assert_eq!(ran(&b), 2, "{report}");
    let events = fs::read_to_string(b.out.join("plan/2/events.txt")).unwrap();
    let untouched = "did not pass solutions[0].steps[1] check on the untouched workspace, \
                     not run: the result of solutions[0].steps[0] check in plan 1\n";
    assert!(events.contains(untouched), "{events}");
    // After a plan that was kept, neither does the next one.
    let (passed, report) = b.call(fix("b=2", "b=3", "4"));
    assert!(passed, "{report}");
    assert_eq!(ran(&b), 3, "{report}");
    // A look after it, whatever it expects.
    for (expect, passes) in [("4", true), ("5", false)] {
        let (passed, report) = b.call(look(vec![check(&total, &[expect])]));
        assert_eq!(passed, passes, "{report}");
        let says = label("solutions[0].steps[1] check in plan 3");
        assert!(report.contains(&format!("{says}\n4\n")), "{report}");
        assert_eq!(report.contains("did not print \"5\""), !passes, "{report}");
    }
    // The name is that of the run there was, not of the last use.
    assert_eq!(ran(&b), 3);
    assert_eq!(checks_of(&b.out), (3, 4));
}

/// RC2: whatever is different in what the check sees, it runs.
#[test]
fn a_check_runs_when_anything_in_its_copy_is_different() {
    let mut b = Bench::with("recall-other", |c| {
        for d in ["kit", "kit-draft"] {
            fs::create_dir(c.out.join(d)).unwrap();
        }
        fs::write(c.out.join("kit-draft/note"), "n").unwrap();
        c.kit = true;
    });
    let work = b.out.join("work");
    let draft = b.out.join("kit-draft/note");
    let mode = |path: &str, mode: u32| {
        fs::set_permissions(work.join(path), fs::Permissions::from_mode(mode)).unwrap()
    };
    let plan = || look(vec![check(&says("true"), &[])]);
    b.call(plan());
    // Each is done, seen to run the check, and undone, which finds the
    // first result again.
    type Act<'a> = Box<dyn Fn() + 'a>;
    let acts: Vec<(&str, Act, Act)> = vec![
        (
            "one byte",
            Box::new(|| fs::write(work.join("docs/a.md"), "aab\n").unwrap()),
            Box::new(|| fs::write(work.join("docs/a.md"), "aaa\n").unwrap()),
        ),
        (
            "a permission bit",
            Box::new(|| mode("n.txt", 0o604)),
            Box::new(|| mode("n.txt", 0o644)),
        ),
        (
            "a directory's",
            Box::new(|| mode("docs", 0o700)),
            Box::new(|| mode("docs", 0o755)),
        ),
        (
            "one file more",
            Box::new(|| fs::write(work.join("docs/.x"), "").unwrap()),
            Box::new(|| fs::remove_file(work.join("docs/.x")).unwrap()),
        ),
        (
            "one file less",
            Box::new(|| fs::remove_file(work.join("n.txt")).unwrap()),
            Box::new(|| fs::write(work.join("n.txt"), "one\ntwo\n").unwrap()),
        ),
        (
            "the kit's draft",
            Box::new(|| fs::write(&draft, "m").unwrap()),
            Box::new(|| fs::write(&draft, "n").unwrap()),
        ),
    ];
    mode("n.txt", 0o644);
    mode("docs", 0o755);
    b.call(plan());
    let mut count = ran(&b);
    for (what, act, undo) in acts {
        act();
        let (passed, report) = b.call(plan());
        assert!(passed && !report.contains("not run"), "{what}: {report}");
        count += 1;
        assert_eq!(ran(&b), count, "{what}");
        undo();
        let (_, report) = b.call(plan());
        assert!(report.contains("(not run: "), "{what} undone: {report}");
        assert_eq!(ran(&b), count, "{what} undone");
    }
}

/// RC2, for the texts of a kit's tool.
#[test]
fn a_check_of_a_kit_s_tool_runs_for_another_text() {
    let args = json!({
        "params": [{"name": "who", "about": "a name", "one_of": []}],
        "plan": look(vec![check(&says("echo \"$ARG_who\""), &[])]),
    });
    let CallArgs::Parsed { values, .. } = parse_arguments_typed(args.to_string().as_bytes()) else {
        panic!("the plan of the kit's tool is not a typed object");
    };
    let kit = KitTool::from_args(&values).unwrap();
    let id = om_harness::tool::tool_id(b"who", b"1");
    let mut b = Bench::with("recall-kit", |c| {
        for d in ["kit", "kit-draft"] {
            fs::create_dir(c.out.join(d)).unwrap();
        }
        c.kit = true;
        c.tools.push((id, Some(kit.clone())));
    });
    let form = WorkForm::Kit(kit.plan.check().unwrap());
    for (who, runs) in [("ann", 1), ("bob", 2), ("ann", 2)] {
        let text = ArgValue::Str(who.into());
        let sent = WorkForm::call_bytes(form, &[(b"who".to_vec(), text)]).unwrap();
        let (passed, report) = b.send(id, &sent, 60_000).unwrap();
        assert!(passed && report.contains(who), "{report}");
        assert_eq!(ran(&b), runs, "{who}");
    }
}

/// RC3: what did not end by itself, or did not run alone, answers nothing.
#[test]
fn only_a_check_that_ended_by_itself_and_alone_is_a_result() {
    let mut b = Bench::new("recall-ended");
    let ends = [
        ("sleep 60", "ran out of time"),
        ("yes", "wrote more than"),
        ("kill -9 $$", "was ended by a signal"),
    ];
    for (i, (run, why)) in ends.into_iter().enumerate() {
        for _ in 0..2 {
            let plan = look(vec![check(&says(run), &[])]);
            let (passed, report) = b.call_within(700, &plan).unwrap();
            assert!(!passed && report.contains(why), "{report}");
        }
        assert_eq!(ran(&b), 2 * (i + 1), "{run}");
    }
    let two = |order: &str| {
        let of = |s: &str| vec![check(&says(s), &[])];
        plan(order, &[], vec![of("echo a"), of("echo b")])
    };
    // Beside each other twice, then in turn: six runs. Then there are two
    // results, for either order.
    for (order, runs) in [("parallel", 8), ("parallel", 10), ("one_at_a_time", 12)] {
        b.call(two(order));
        assert_eq!(ran(&b), runs, "{order}");
    }
    for order in ["parallel", "one_at_a_time"] {
        let (_, report) = b.call(two(order));
        assert_eq!(report.matches("(not run: ").count(), 2, "{report}");
        assert_eq!(ran(&b), 12, "{order}");
    }
    // One solution runs beside no other, whatever the order says.
    for _ in 0..2 {
        b.call(plan(
            "parallel",
            &[],
            vec![vec![check(&says("echo c"), &[])]],
        ));
        assert_eq!(ran(&b), 13);
    }
}

/// RC4, for the scope: what a check changed is held to the scope of the plan
/// that uses its result.
#[test]
fn a_result_is_held_to_the_plan_that_uses_it() {
    let mut b = Bench::new("recall-scope");
    let total = says("echo y > n.txt; bash total.sh");
    let of = |scope: &[&str], expect: &str| {
        let steps = vec![edit("total.sh", "b=1", "b=2"), check(&total, &[expect])];
        one(scope, steps)
    };
    let (passed, report) = b.call(of(&["total.sh"], "nope"));
    assert!(!passed && report.contains("did not print"), "{report}");
    assert_eq!(ran(&b), 2);
    let (passed, report) = b.call(of(&["total.sh", "n.txt"], "3"));
    assert!(!passed, "{report}");
    assert!(
        report.contains("changed n.txt, which is in scope"),
        "{report}"
    );
    let (passed, report) = b.call(of(&["total.sh"], "3"));
    assert!(passed, "{report}");
    assert!(
        report.contains(&label("solutions[0].steps[1] check in plan 1")),
        "{report}"
    );
    assert_eq!(ran(&b), 2);
}

/// RC5: checks that follow each other share a copy, so one of them alone is
/// not used again when a later one has to run in it.
#[test]
fn checks_that_share_a_copy_are_used_again_together_or_run() {
    let mut b = Bench::new("recall-all");
    let make = || check(&says("echo made > made; echo a"), &["a"]);
    let made = |more: &str| check(&says(&format!("cat made{more}")), &["made"]);
    b.call(look(vec![make(), made("")]));
    assert_eq!(ran(&b), 2);
    // Both, and the first alone; a read between them is no part of it.
    for steps in [
        vec![make(), made("")],
        vec![make()],
        vec![make(), read("cat n.txt"), made("")],
    ] {
        let (passed, report) = b.call(look(steps));
        assert!(passed && report.contains("(not run: "), "{report}");
        assert_eq!(ran(&b), 2, "{report}");
    }
    // Another second: the first runs too, and the second finds what it made.
    let (passed, report) = b.call(look(vec![make(), made("; true")]));
    assert!(passed && !report.contains("(not run: "), "{report}");
    assert_eq!(ran(&b), 4);
    // Up to the first that does not pass: what follows it was never asked.
    let first = check(&says("echo made > made; echo a"), &["z"]);
    let (passed, report) = b.call(look(vec![first, made("; false")]));
    assert!(!passed && report.contains("(not run: "), "{report}");
    assert_eq!(ran(&b), 4);
    // The second alone is in a copy without the first.
    let (passed, report) = b.call(look(vec![made("")]));
    assert!(!passed && !report.contains("(not run: "), "{report}");
    assert_eq!(ran(&b), 5);
}

/// RC6: a look's checks work in a copy, and nothing of it is kept. A check
/// that cuts its own output is no plan.
#[test]
fn a_look_with_checks_keeps_nothing_and_shows_everything() {
    let mut b = Bench::new("recall-look");
    let before = b.tree();
    let (passed, report) = b.call(look(vec![
        read("cat n.txt"),
        check("echo x > n.txt; rm docs/a.md; seq 1 9000", &["9000"]),
        read("cat n.txt docs/a.md"),
    ]));
    assert!(passed, "{report}");
    assert!(
        report.starts_with("plan 1\npassed: every step passed\n"),
        "{report}"
    );
    assert!(
        report.ends_with("read: passed ==\none\ntwo\naaa\n"),
        "{report}"
    );
    assert_eq!(b.tree(), before);
    let (_, whole) = b.call(look(vec![read("wc -l < ../plan/1/0.1.out | tr -d ' '")]));
    assert!(whole.ends_with("\n9000\n"), "{whole}");
    let cut = look(vec![check("seq 1 9000 | tail -3", &[])]);
    let refused = typecheck(cut.to_string().as_bytes())
        .unwrap_err()
        .to_string();
    assert!(refused.contains("solutions[0].steps[0].run"), "{refused}");
    assert!(refused.contains("tail"), "{refused}");
    let test = look(vec![check("test \"$(seq 1 9 | tail -1)\" = 9", &[])]);
    assert!(b.call(test).0);
}

/// RC7: a `change` may write where every script can, so what was found
/// before it is not used after it. Without such a path it is.
#[test]
fn a_change_ends_every_result_when_scripts_share_a_path() {
    let plain = || look(vec![check("cat n.txt", &["one"])]);
    let fails = || one(&["n.txt"], vec![change("exit 3"), check("false", &[])]);
    for shared in [true, false] {
        let mut b = Bench::with(&format!("recall-shared-{shared}"), |c| {
            if !shared {
                c.grants = grants(Network::Internet, &[]);
            }
        });
        b.call(plain());
        assert!(b.call(plain()).1.contains("(not run: "));
        assert!(!b.call(fails()).0);
        let (passed, report) = b.call(plain());
        assert!(passed);
        assert_eq!(report.contains("(not run: "), !shared, "{report}");
    }
    // Beside each other: the first solution's check on the untouched files
    // may come before or after the second's change, and runs either way.
    let mut b = Bench::new("recall-shared-beside");
    let same = || check("cat n.txt", &["1"]);
    let any = || check("cat n.txt", &[]);
    b.call(look(vec![any()]));
    let solutions = vec![
        vec![any(), edit("n.txt", "one", "1"), same()],
        vec![change("echo 1 > n.txt"), same()],
    ];
    let (passed, report) = b.call(plan("parallel", &["n.txt"], solutions));
    assert!(passed, "{report}");
    let events = fs::read_to_string(b.out.join("plan/2/events.txt")).unwrap();
    assert!(!events.contains("not run"), "{events}");
}

/// RC8: with the store taken out the same plans come to the same outcome,
/// tree and output; only the labels are not there.
#[test]
fn the_outcome_is_the_one_without_the_store() {
    let total = |expect: &str| check("bash total.sh; ls", &[expect]);
    let fix = |put: &str, expect: &str| vec![edit("total.sh", "b=1", put), total(expect)];
    let both = |order: &str| {
        let solutions = vec![fix("b=5", "3"), fix("b=2", "3")];
        plan(order, &["total.sh"], solutions)
    };
    let plans = [
        look(vec![total("2"), read("cat n.txt")]),
        one(&["total.sh"], fix("b=9", "3")),
        one(&["total.sh"], fix("b=9", "2")),
        both("parallel"),
        look(vec![total("3")]),
        one(&["n.txt"], vec![edit("n.txt", "one", "1"), total("3")]),
        one(&["n.txt"], vec![edit("n.txt", "one", "1"), total("n.txt")]),
        both("one_at_a_time"),
    ];
    let run = |recall: bool| {
        let mut b = Bench::with(&format!("recall-out-{recall}"), |c| c.recall = recall);
        let said: Vec<(bool, String, String)> = plans
            .iter()
            .map(|p| {
                let (passed, report) = b.call(p.clone());
                let plain = |l: &str| match l.split_once(" (not run: ") {
                    Some((head, _)) => format!("{head} =="),
                    None => l.to_string(),
                };
                let report: Vec<String> = report.lines().map(plain).collect();
                (passed, report.join("\n"), b.tree())
            })
            .collect();
        (said, checks_of(&b.out))
    };
    let ((with, (some, used)), (without, (all, none))) = (run(true), run(false));
    assert_eq!(with, without);
    assert_eq!((some + used, none), (all, 0));
    assert!(used >= 5, "{used}");
}

/// Which checks on the untouched workspace ran alone, and so are a result:
/// every one of a plan whose solutions run in turn, and of solutions beside
/// each other only a list all of them share.
#[test]
fn an_untouched_check_is_a_result_where_it_ran_alone() {
    for (name, order, lists, alone) in [
        ("turn-two", "one_at_a_time", ["a", "b"], true),
        ("beside-one", "parallel", ["a", "a"], true),
        ("beside-two", "parallel", ["a", "b"], false),
    ] {
        let mut b = Bench::new(&format!("recall-untouched-{name}"));
        let of = |said: &str| check(&says(&format!("echo {said}")), &["z"]);
        let solutions = ["1", "2"]
            .iter()
            .zip(lists)
            .map(|(n, said)| vec![edit("n.txt", "two", n), of(said)])
            .collect();
        let (passed, report) = b.call(plan(order, &["n.txt"], solutions));
        assert!(!passed, "{name}: {report}");
        let (_, report) = b.call(look(vec![check(&says("echo a"), &[])]));
        assert_eq!(report.contains("(not run: "), alone, "{name}: {report}");
    }
}
