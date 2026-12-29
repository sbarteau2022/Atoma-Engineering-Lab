//! The bound judge: what a report has to show, and each way it is refused.
//!
//! Provenance: moved from the contract tests of `om-code` (packet WHY-1,
//! 2026-12-23), written in this repository; no source carried.

use crate::evidence;
use crate::fixtures::{measured, sha, RUN, WORLDS};
use om_contract::{judge_bound, open_points, Bound, BoundKind, Standing, MAX_EVIDENCE};
use std::collections::BTreeSet;

/// A law: what it assumes holds, and two ways round it were tried.
fn law() -> String {
    let e = sha(RUN);
    let tried = |cause: &str, file: &str| {
        format!(
            "redesign {cause}\napproach read it another way\npredicts a gain in warning time\n\
             fails-if there is no such gain\n\
             found-on the first runs\njudged-on the later runs\nstate refuted {file}\n"
        )
    };
    format!(
        "bound inclusion\nkind derived\ngoal an earlier warning\n\
         claim no reading of the offset beats the best reading of its pushes\n\
         assume held the offset is a function of the pushes\ncause law\n\
         why a function of a series holds nothing the series does not\n\
         evidence {e} run.txt\nevidence {} worlds.txt\napplies every derived gauge\n\
         there it can be cheaper and never better informed\n{}{}ends law\nend\n",
        sha(WORLDS),
        tried("representation", "run.txt"),
        tried("question", "worlds.txt")
    )
}

fn judged(text: &str) -> Vec<String> {
    let b = Bound::parse(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(format!("{}end\n", b.render()), text);
    judge_bound(&b, &evidence)
}

#[test]
fn a_bound_that_was_pushed_on_stands() {
    assert_eq!(judged(&measured()), [""; 0]);
    assert_eq!(judged(&law()), [""; 0]);
}

/// Review of 2026-12-25, 7: an evidence file is named once and has a limit,
/// and it is read once however many bounds rest on it.
#[test]
fn evidence_is_read_once_and_has_a_limit() {
    let b = Bound::parse(&measured()).unwrap();
    let mut twice = b.clone();
    twice.evidence.push(b.evidence[0].clone());
    assert_eq!(
        judge_bound(&twice, &evidence),
        ["bound step-phase: evidence run.txt is named twice"]
    );
    let big = |p: &str| match p {
        "run.txt" => Some(vec![b'x'; usize::try_from(MAX_EVIDENCE).unwrap() + 1]),
        _ => evidence(p),
    };
    let e = judge_bound(&b, &big);
    assert_eq!(e.len(), 1);
    assert!(e[0].contains("run.txt is over 67108864 bytes"), "{e:?}");
}

/// Each edit of a report that stands, and what the judge says of it.
#[test]
fn a_bound_that_turns_away_is_refused_by_name() {
    let m = measured();
    let l = law();
    let share = |text: &str| text.replace("6/200", "170/200");
    for (text, words) in [
        // Closing on a reading nobody checked the instrument of.
        (
            m.replace("null 6/200 worlds.txt\n", "")
                .replace("cause question", "cause law")
                .replace("ends iterate 1", "ends law"),
            "not a law while this is open: the instrument was not tried where nothing is there",
        ),
        (
            m.replace("power 43/60", "power 6/60")
                .replace("cause question", "cause law")
                .replace("ends iterate 1", "ends law"),
            "sees the planted effect in 6 of 60 worlds only",
        ),
        // The instrument is broken and something else is blamed.
        (
            share(&m),
            "cries in 170 of 200 worlds where nothing is there; so its cause is instrument",
        ),
        // Going on with nothing, with what failed, or on the same data.
        (
            m.replace("ends iterate 1", "ends iterate 2"),
            "which it does not have",
        ),
        (
            m.replace("state proposed", "state refuted run.txt"),
            "goes on with redesign 1, which was refuted",
        ),
        (
            m.replace("judged-on corpus c4", "judged-on corpus c2"),
            "judged on what suggested it (corpus c2)",
        ),
        (
            m.replace("state proposed", "state refuted run.txt")
                .replace("ends iterate 1", "ends owner may we stop here now?"),
            "no redesign ready beside the question",
        ),
        (
            m.replace(
                "ends iterate 1",
                "ends owner I am blocked, please close this",
            ),
            "asks the owner nothing",
        ),
        (
            m.replace("judged-on corpus c4", "judged-on Corpus c2."),
            "judged on what suggested it (corpus c2)",
        ),
        // Words without a ground.
        (
            m.replace(
                "applies PR-MEM-2D\nthere its target is any later read too\n",
                "",
            ),
            "does not say where else the reason applies",
        ),
        (
            m.replace(
                "why the target was any later read, which mixes the steps the key tells apart",
                "why the step of the session does not say which file is read",
            ),
            "the why repeats the claim",
        ),
        (
            m.replace(&sha(RUN).to_string(), &sha("x").to_string()),
            "is not the file it names",
        ),
        (
            m.replace(" run.txt", " gone.txt"),
            "evidence gone.txt is not a file of the tree",
        ),
        (
            m.replace("power 43/60 worlds.txt", "power 43/60 other.txt"),
            "cites other.txt, which is not among its evidence",
        ),
        (
            m.replace(&format!("evidence {} run.txt\n", sha(RUN)), "")
                .replace(&format!("evidence {} worlds.txt\n", sha(WORLDS)), ""),
            "it names no evidence",
        ),
        (
            m.replace("redesign question", "redesign law"),
            "attacks a law and names no cause",
        ),
        // A law with a premise nobody tested, or that nobody pushed on.
        (
            l.replace("assume held", "assume broken"),
            "not a law while this is open: it assumes, broken",
        ),
        (
            l.replace("assume held", "assume untested"),
            "not a law while this is open: it assumes, untested",
        ),
        (
            l.replace("cause law", "cause assumption"),
            "its cause is assumption",
        ),
        (
            l.replace("kind derived", "kind frozen"),
            "a preregistration judges one test; it never closes an idea",
        ),
        (
            l.replace("kind derived", "kind resource"),
            "a missing resource is a need, not a law",
        ),
        (
            l.replace("assume held the offset is a function of the pushes\n", ""),
            "lists what it assumes",
        ),
        (
            l.replace("ends law", "ends iterate 1"),
            "does not end as one",
        ),
    ] {
        let wrong = judged(&text);
        assert!(
            wrong.iter().any(|w| w.contains(words)),
            "{wrong:?} does not say {words:?}"
        );
    }
}

/// Review F4: what is wrong is said whatever the report ends in.
#[test]
fn an_instrument_nobody_tried_stops_every_ending() {
    let m = measured();
    let null = "null 6/200 worlds.txt\n";
    let power = "power 43/60 worlds.txt\n";
    for ends in ["ends iterate 1", "ends owner may we buy the runner?"] {
        let m = m.replace("ends iterate 1", ends);
        for (text, words) in [
            (m.replace(null, ""), "not tried where nothing is there"),
            (m.replace(power, ""), "not tried on a planted effect"),
            // The edges: 20 worlds, one in ten, one in two.
            (m.replace("6/200", "1/19"), "null has under 20 worlds"),
            (m.replace("6/200", "2/20"), ""),
            (m.replace("6/200", "20/200"), ""),
            (m.replace("6/200", "21/200"), "cries in 21 of 200"),
            (m.replace("6/200", "101/1000"), "cries in 101 of 1000"),
            (m.replace("6/200", "19/19"), "cries in 19 of 19"),
            (m.replace("43/60", "30/60"), ""),
            (
                m.replace("43/60", "29/60"),
                "sees the planted effect in 29 of 60",
            ),
            (m.replace("43/60", "10/20"), ""),
            (m.replace("43/60", "19/19"), "power has under 20 worlds"),
            // Review F10: a product that does not fit in 32 bits.
            (m.replace("43/60", "1/85899346"), "in 1 of 85899346"),
            (m.replace("43/60", "85899346/85899346"), ""),
        ] {
            let wrong = judged(&text);
            if words.is_empty() {
                assert_eq!(wrong, [""; 0]);
            } else {
                let of_it = |w: &String| w.contains("its cause is instrument");
                let next = |w: &String| w.contains("its instrument is open and it goes on");
                assert!(wrong.iter().all(|w| of_it(w) || next(w)), "{wrong:?}");
                assert_eq!(wrong.iter().any(next), ends == "ends iterate 1");
                assert!(
                    wrong.iter().any(|w| w.contains(words)),
                    "{wrong:?}: {words}"
                );
            }
        }
    }
    // It may be handed in when the instrument is what is worked on.
    let at_it = m
        .replace("6/200", "170/200")
        .replace("cause question\n", "cause instrument\ncause question\n")
        .replace("redesign question", "redesign instrument");
    assert_eq!(judged(&at_it), [""; 0]);
    let b = Bound::parse(&at_it).unwrap();
    assert!(open_points(&b)[0].contains("cries in 170 of 200"));
    // Named as the cause and left alone, or tried and failed.
    let left = at_it.replace("redesign instrument", "redesign question");
    assert!(judged(&left)[0].contains("a redesign goes at that first"));
    let failed = at_it
        .replace("state proposed", "state refuted run.txt")
        .replace("ends iterate 1", "ends owner may we buy the runner?");
    assert!(judged(&failed)[0].contains("a redesign goes at that first"));
    // Second read, S6: two redesigns, and it goes on with the one that leaves
    // the instrument as it is. Only when a better one is in use.
    let (head, tail) = at_it.split_once("redesign instrument").unwrap();
    let (one, end) = tail.split_once("ends iterate 1").unwrap();
    let two = |state: &str, next: &str| {
        let first = one.replace("state proposed", state);
        judged(&format!(
            "{head}redesign instrument{first}redesign question{one}{next}{end}"
        ))
    };
    assert_eq!(two("state proposed", "ends iterate 1"), [""; 0]);
    let wrong = two("state proposed", "ends iterate 2");
    assert_eq!(wrong.len(), 1, "{wrong:?}");
    assert!(wrong[0].contains("goes on with redesign 2, which does not go at that"));
    assert_eq!(two("state kept run.txt", "ends iterate 2"), [""; 0]);
}

/// Review F4: lines with nothing on them.
#[test]
fn a_line_that_says_nothing_is_refused() {
    let m = measured();
    for (from, to) in [
        ("approach score the reads of the same step", "approach -"),
        ("predicts an odds ratio above 1", "predicts more"),
        ("fails-if the interval holds 1", "fails-if 1 2 3 4"),
        (
            "why the target was any later read, which mixes the steps the key tells apart",
            "why blocked",
        ),
        ("there its target is any later read too", "there -"),
        ("goal a key that finds files recency misses", "goal g"),
    ] {
        let wrong = judged(&m.replace(from, to));
        assert_eq!(wrong, [format!("bound step-phase: `{to}` says nothing")]);
    }
}

/// Review F9: what an honest report has to be able to say.
#[test]
fn an_honest_report_is_not_pushed_into_an_untruth() {
    let m = measured();
    let l = law();
    let applies = "applies PR-MEM-2D\nthere its target is any later read too\n";
    let looked = "applies none-found\nthere looked in the memory and the scheduler\n";
    let failed = "redesign question\napproach ask it of the next read only\n\
                  predicts an odds ratio above 1\nfails-if the interval holds 1\n\
                  found-on corpus c2\njudged-on corpus c2\nstate refuted run.txt\n";
    for text in [
        // No other place is known, and it says where that was looked for.
        m.replace(applies, looked),
        // The owner is asked with a redesign that was tried and works.
        m.replace("state proposed", "state kept run.txt")
            .replace("ends iterate 1", "ends owner may we pay for the runner?"),
        // A question of three words is one.
        m.replace("state proposed", "state kept run.txt")
            .replace("ends iterate 1", "ends owner may we pay?"),
        // One that failed even on the data that suggested it.
        m.replace(
            "redesign question\n",
            &format!("{failed}redesign question\n"),
        )
        .replace("ends iterate 1", "ends iterate 2"),
        // Two causes.
        m.replace("cause question\n", "cause question\ncause representation\n"),
        // A proof with one way round it to try, and it was tried.
        l.replace(
            &l[l.find("redesign question").unwrap()..l.find("ends law").unwrap()],
            "",
        ),
    ] {
        assert_eq!(judged(&text), [""; 0], "{text}");
    }
    let both = m.replace(applies, &format!("{applies}{looked}"));
    assert!(judged(&both)[0].contains("and also `none-found`"));
}

/// A law on a measurement needs two ways round it to have failed, by two
/// causes, each with evidence of its own.
#[test]
fn a_measured_law_is_dearer_than_a_derived_one() {
    let measured_law = law()
        .replace("kind derived", "kind measured")
        .replace("assume held the offset is a function of the pushes\n", "");
    let at = measured_law.find("cause law").unwrap();
    let shares = "null 1/100 worlds.txt\npower 90/100 worlds.txt\n";
    let l = format!("{}{shares}{}", &measured_law[..at], &measured_law[at..]);
    assert_eq!(judged(&l), [""; 0]);
    for text in [
        l.replace("redesign question", "redesign representation"),
        l.replace("state refuted worlds.txt", "state refuted run.txt"),
        l.replace("state refuted worlds.txt", "state proposed"),
    ] {
        let wrong = judged(&text);
        assert_eq!(wrong.len(), 1, "{wrong:?}");
        assert!(wrong[0].contains("needs 2 redesigns refuted") && wrong[0].ends_with("it has 1"));
    }
    // A file beside them that no redesign rests on changes nothing.
    let third = format!("evidence {} run.txt\n", sha(RUN));
    let beside =
        Bound::parse(&l.replace(&third, &format!("evidence {} other.txt\n{third}", sha("o"))));
    let other = |p: &str| {
        if p == "other.txt" {
            Some(b"o".to_vec())
        } else {
            evidence(p)
        }
    };
    assert_eq!(judge_bound(&beside.unwrap(), &other), [""; 0]);
    // The same bytes under another name are the same evidence.
    let copy = Bound::parse(&l.replace(&sha(WORLDS).to_string(), &sha(RUN).to_string())).unwrap();
    let wrong = judge_bound(&copy, &|_| evidence("run.txt"));
    assert_eq!(wrong.len(), 1, "{wrong:?}");
    assert!(wrong[0].ends_with("it has 1"));
    let none = law().replace("state refuted run.txt", "state proposed");
    let none = none.replace("state refuted worlds.txt", "state proposed");
    assert!(judged(&none)[0].contains("needs 1 redesigns refuted"));
}

/// There is no way to write "blocked" down.
#[test]
fn blocked_is_not_an_end_state() {
    for ends in ["ends blocked", "ends", "ends owner", "ends iterate"] {
        let e = Bound::parse(&measured().replace("ends iterate 1", ends)).unwrap_err();
        assert!(e.to_string().contains("line="), "{e}");
    }
    let e = Bound::parse(&measured().replace("ends iterate 1", "ends blocked")).unwrap_err();
    assert!(e.to_string().contains("being blocked is not an end"), "{e}");
}

/// The bound reports on file are held to the rule they were written for.
#[test]
fn every_bound_on_file_stands() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut names = BTreeSet::new();
    for f in std::fs::read_dir(root.join("evidence/bounds")).unwrap() {
        let path = f.unwrap().path();
        assert_eq!(path.extension().unwrap(), "bound", "{path:?}");
        let text = std::fs::read_to_string(&path).unwrap();
        let b = Bound::parse(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        assert_eq!(b.name, stem);
        assert_eq!(
            judge_bound(&b, &|p| std::fs::read(root.join(p)).ok()),
            [""; 0]
        );
        names.insert(stem);
    }
    assert!(names.contains("helix-step-phase"), "{names:?}");
}

/// The two ends of the limits that no test above stands on.
#[test]
fn a_bound_at_a_limit_stands() {
    let m = measured();
    // Three words say something, two do not, and a number is no word.
    let goal = "goal a key that finds files recency misses";
    assert_eq!(judged(&m.replace(goal, "goal find more files")), [""; 0]);
    assert_eq!(
        judged(&m.replace(goal, "goal more files 7")),
        ["bound step-phase: `goal more files 7` says nothing"]
    );
    // A file of the largest size is weighed.
    let size = usize::try_from(MAX_EVIDENCE).unwrap();
    let big = |p: &str| match p {
        "run.txt" => Some(vec![b'x'; size]),
        _ => evidence(p),
    };
    assert_eq!(
        judge_bound(&Bound::parse(&m).unwrap(), &big),
        ["bound step-phase: evidence run.txt is not the file it names"]
    );
}

/// The findings no edit above comes to.
#[test]
fn a_bound_with_a_part_missing_is_refused() {
    let m = measured();
    let at = m.find("redesign question").unwrap();
    let none = format!("{}ends owner may we stop here now?\nend\n", &m[..at]);
    let wrong = judged(&none);
    assert!(wrong.contains(&"bound step-phase: nothing was tried or proposed against it".into()));
    let two = law().replace("cause law\n", "cause law\ncause question\n");
    assert_eq!(
        judged(&two),
        ["bound inclusion: its cause is law and it does not end as one, or has another cause"]
    );
    let mut empty = Bound::parse(&m).unwrap();
    empty.evidence[0].1 = sha("");
    assert_eq!(
        judge_bound(&empty, &|p| match p {
            "run.txt" => Some(Vec::new()),
            _ => evidence(p),
        }),
        ["bound step-phase: evidence run.txt is empty"]
    );
}

/// What is open by the kind of the limit, with no judge asked.
#[test]
fn what_is_open_goes_by_the_kind() {
    let mut b = Bound::parse(&measured()).unwrap();
    assert_eq!(open_points(&b), [""; 0]);
    b.null = None;
    b.power = None;
    assert_eq!(open_points(&b).len(), 2);
    b.kind = BoundKind::Derived;
    assert_eq!(open_points(&b), [""; 0]);
    b.assumptions = vec![(Standing::Untested, "the files are read in order".into())];
    assert_eq!(
        open_points(&b),
        ["it assumes, untested: the files are read in order"]
    );
    b.kind = BoundKind::Frozen;
    assert_eq!(open_points(&b).len(), 2);
    b.kind = BoundKind::Resource;
    assert_eq!(
        open_points(&b)[0],
        "a missing resource is a need, not a law"
    );
}
