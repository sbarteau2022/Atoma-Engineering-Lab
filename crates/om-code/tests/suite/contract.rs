//! Packet WHY-1: the contract an orchestrator issues from the linked graph,
//! the handback it takes or refuses, and the judging of a bound. The trees
//! are small real Rust workspaces, built as the `om-code` command builds one.
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried. Every file of the trees is written in this file.

use om_code::contract::{issue, moved, Ask, LeftOut};
use om_code::port::LinkedCode;
use om_harness::coord::contract::{
    check_handback, judge_bound, Answer, Bound, Contract, Ends, Handback, Place, Side, Taken,
    Verdict,
};
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

type Files = Vec<(&'static str, String)>;

const POOL: &str = "use crate::unit::round;\n\npub struct Pool {\n    pub sum: u64,\n}\n\nimpl Pool {\n    pub fn push(&mut self, x: u64) {\n        self.sum += round(x);\n    }\n\n    pub fn total(&self) -> u64 {\n        self.sum\n    }\n}\n";
const UNIT: &str = "/// Rounds down to an even number.\npub fn round(x: u64) -> u64 {\n    x - x % 2\n}\n\npub fn idle() -> u64 {\n    7\n}\n";
const USER: &str = "use a::pool::Pool;\n\npub fn fill(p: &mut Pool) {\n    p.push(3);\n}\n\npub fn hold() -> Pool {\n    Pool { sum: 0 }\n}\n";
// Gets a Pool through `hold` and never writes its name: tied by a chain.
const CHAIN: &str =
    "use crate::user::hold;\n\npub fn through() {\n    let mut p = hold();\n    p.push(4);\n}\n";
// Calls some other `push`; nothing ties it to a Pool.
const APART: &str = "pub fn apart(v: &mut Vec<u64>) {\n    v.push(5);\n}\n";
const MAIN: &str = "fn main() {\n    run();\n}\n\nfn run() {\n    println!(\"b\");\n}\n";

fn tree() -> Files {
    [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\", \"b\"]\n"),
        ("a/Cargo.toml", "[package]\nname = \"a\"\n"),
        ("a/src/lib.rs", "pub mod pool;\npub mod unit;\n"),
        ("a/src/pool.rs", POOL),
        ("a/src/unit.rs", UNIT),
        (
            "b/Cargo.toml",
            "[package]\nname = \"b\"\n[dependencies]\na = { path = \"../a\" }\n",
        ),
        (
            "b/src/lib.rs",
            "pub mod apart;\npub mod chain;\npub mod user;\n",
        ),
        ("b/src/main.rs", MAIN),
        ("b/src/apart.rs", APART),
        ("b/src/chain.rs", CHAIN),
        ("b/src/user.rs", USER),
    ]
    .map(|(p, t)| (p, t.to_string()))
    .to_vec()
}

fn with(mut files: Files, path: &str, from: &str, to: &str) -> Files {
    let f = files.iter_mut().find(|f| f.0 == path).unwrap();
    assert!(f.1.contains(from), "{path} has no {from:?}");
    f.1 = f.1.replace(from, to);
    files
}

fn build(files: &Files) -> LinkedCode {
    let paths: BTreeSet<String> = files.iter().map(|(p, _)| p.to_string()).collect();
    LinkedCode::build(&paths, b"c0", &mut |p| {
        read(files, p).ok_or("not listed".into())
    })
    .unwrap_or_else(|e| panic!("{e}"))
}

fn read(files: &Files, path: &str) -> Option<Vec<u8>> {
    let f = files.iter().find(|f| f.0 == path)?;
    Some(f.1.clone().into_bytes())
}

fn ask(touched: &[(&str, &str)]) -> Ask {
    Ask {
        packet: "T-1".into(),
        base: "c0".into(),
        touched: touched
            .iter()
            .map(|(p, n)| (p.to_string(), n.to_string()))
            .collect(),
        context: vec!["R-050".into()],
        may_leave: 0,
    }
}

// Uses the type through its functions, one written and one derived.
const MADE: &str = "use a::pool::Pool;\n\npub fn made() -> u64 {\n    Pool::default().total() + Pool::empty().sum\n}\n";

const PUSH: (&str, &str) = ("a/src/pool.rs", "<impl Pool>::push");

fn issued(files: &Files, touched: &[(&str, &str)]) -> (Contract, LeftOut) {
    issue(&build(files), &ask(touched)).unwrap()
}

/// Side, path, enclosing symbol and lines of every place.
fn shape(c: &Contract) -> Vec<(Side, &str, &str, Vec<u32>)> {
    c.places
        .iter()
        .map(|p| {
            let lines = p.sites.iter().map(|s| s.line).collect();
            (p.side, p.path.as_str(), p.within.as_str(), lines)
        })
        .collect()
}

#[test]
fn a_contract_holds_both_directions_and_what_a_chain_ties() {
    let (c, left_out) = issued(&tree(), &[PUSH]);
    assert_eq!(
        shape(&c),
        [
            // `x.push(..)` has no type in the graph, so the file is the place.
            (Side::Caller, "b/src/chain.rs", "-", vec![]),
            (Side::Caller, "b/src/user.rs", "-", vec![]),
            // What push itself leans on, two files away from any caller.
            (Side::Dependency, "a/src/unit.rs", "round", vec![1]),
        ]
    );
    assert_eq!(left_out.untied, 1, "apart.rs calls another push");
    // A dependency of the untouched method is not here.
    let (c, _) = issued(&tree(), &[("a/src/pool.rs", "<impl Pool>::total")]);
    assert_eq!(shape(&c), []);
    // A type is tied to the places that write it, with their lines.
    let (c, _) = issued(&tree(), &[("a/src/pool.rs", "Pool")]);
    assert!(shape(&c).contains(&(Side::Caller, "b/src/user.rs", "fill", vec![3])));
    assert!(shape(&c).contains(&(Side::Caller, "b/src/user.rs", "hold", vec![7, 8])));
    // `Pool::empty()` is linked to `empty`, and `Pool::default()`, which a
    // derive writes, to nothing. Both are places of `Pool`.
    let derived = with(
        tree(),
        "a/src/pool.rs",
        "pub struct Pool",
        "#[derive(Default)]\npub struct Pool",
    );
    let mut derived = with(
        derived,
        "a/src/pool.rs",
        "impl Pool {\n",
        "impl Pool {\n    pub fn empty() -> Pool {\n        Pool { sum: 0 }\n    }\n",
    );
    derived.push(("b/src/made.rs", MADE.to_string()));
    let derived = with(
        derived,
        "b/src/lib.rs",
        "pub mod user;",
        "pub mod made;\npub mod user;",
    );
    let (c, _) = issued(&derived, &[("a/src/pool.rs", "Pool")]);
    let made: Vec<&Place> = c.places.iter().filter(|p| p.within == "made").collect();
    assert_eq!(made.len(), 1);
    let quote = |a: u32, b: u32| &MADE[a as usize..b as usize];
    let written: Vec<&str> = made[0]
        .sites
        .iter()
        .map(|s| quote(s.start, s.end))
        .collect();
    assert_eq!(written, ["Pool::default", "Pool::empty"]);
    // Nothing outside a binary can name what is in it.
    let (c, _) = issued(&tree(), &[("b/src/main.rs", "run")]);
    assert_eq!(
        shape(&c),
        [(Side::Caller, "b/src/main.rs", "main", vec![2])]
    );
    let unknown = issue(&build(&tree()), &ask(&[("a/src/pool.rs", "Tank")]));
    assert!(unknown.unwrap_err().contains("Tank"));
}

#[test]
fn a_contract_has_one_text() {
    let (c, _) = issued(&tree(), &[PUSH, ("a/src/pool.rs", "Pool")]);
    let text = c.render();
    assert_eq!(Contract::parse(&text), Ok(c.clone()));
    assert_eq!(Contract::parse(&text).unwrap().digest(), c.digest());
    for (from, to) in [
        ("may-leave 0", "may-leave 00"),
        ("may-leave 0\n", "may-leave 0 \n"),
        ("om-contract v1", "om-contract v2"),
        ("place caller", "place  caller"),
        ("place caller", "place nearby"),
        ("graph ", "graph 0"),
        ("\nend\n", "\nend"),
        ("\nend\n", "\n\nend\n"),
        ("\nend\n", "\nend\nend\n"),
        ("context R-050\n", ""),
    ] {
        let changed = text.replacen(from, to, 1);
        assert_ne!(changed, text, "{from:?}");
        let got = Contract::parse(&changed);
        if from.starts_with("context") {
            assert_ne!(got.unwrap().digest(), c.digest());
        } else {
            assert!(got.is_err(), "{from:?} to {to:?}");
        }
    }
}

/// The change: push no longer rounds.
fn sent() -> Files {
    with(
        tree(),
        "a/src/pool.rs",
        "self.sum += round(x);",
        "self.sum += x;",
    )
}

fn good(c: &Contract) -> Handback {
    let holds = |quote: &str| Answer::Holds {
        quote: quote.into(),
        because: "it adds and asks nothing of parity".into(),
    };
    Handback {
        contract: c.digest(),
        places: vec![
            holds("p.push(4);"),
            holds("p.push(3);"),
            holds("pub fn round(x: u64) -> u64 {"),
        ],
        context: vec![(Taken::Uses, "the measured drift is why".into())],
        bounds: Vec::new(),
    }
}

fn check(c: &Contract, h: &Handback, sent: &Files) -> Verdict {
    let base = tree();
    let changed = moved(&build(&base), &build(sent));
    check_handback(c, h, &|p| read(&base, p), &|p| read(sent, p), &changed)
}

fn refused(v: &Verdict, words: &str) {
    assert!(
        v.wrong.iter().any(|w| w.contains(words)),
        "{:?} does not say {words:?}",
        v.wrong
    );
}

#[test]
fn a_handback_is_taken_only_with_every_place_answered_from_its_line() {
    let (c, _) = issued(&tree(), &[PUSH]);
    let h = good(&c);
    assert_eq!(Handback::parse(&h.render()), Ok(h.clone()));
    let v = check(&c, &h, &sent());
    assert_eq!(
        (v.wrong.len(), v.held, v.changed, v.unread),
        (0, 3, 0, 0),
        "{:?}",
        v.wrong
    );

    // Answers are read by their place in the list, so a number that says
    // otherwise is refused and not passed over.
    for (from, to) in [
        ("place 2 holds", "place 3 holds"),
        ("context 1 ", "context 2 "),
    ] {
        let text = h.render().replacen(from, to, 1);
        let e = Handback::parse(&text).unwrap_err().to_string();
        assert!(e.contains("not the canonical form"), "{e}");
    }
    // An answer left out.
    let mut short = h.clone();
    short.places.pop();
    refused(
        &check(&c, &short, &sent()),
        "3 places were issued and 2 answered",
    );
    let mut silent = h.clone();
    silent.context.clear();
    refused(
        &check(&c, &silent, &sent()),
        "1 context nodes were issued and 0 answered",
    );
    // A quote that is not there, one that is too thin, one from elsewhere.
    for (quote, words) in [
        ("p.push(9);", "not on the line"),
        ("p", "a quote needs 8 characters"),
        ("fn through ( )", "not on the line"),
    ] {
        let mut h = h.clone();
        h.places[0] = Answer::Holds {
            quote: quote.into(),
            because: "-".into(),
        };
        refused(&check(&c, &h, &sent()), words);
    }
    // `round` is a place of its definition: another function's line of the
    // same file is not it.
    let mut wrong_symbol = h.clone();
    wrong_symbol.places[2] = Answer::Holds {
        quote: "pub fn idle() -> u64".into(),
        because: "-".into(),
    };
    refused(&check(&c, &wrong_symbol, &sent()), "place 3");
    // Said to be changed, and it is not.
    let mut claims = h.clone();
    claims.places[1] = Answer::Changed;
    refused(
        &check(&c, &claims, &sent()),
        "said to be changed and its file is not",
    );
    // Unread: allowed by count, with its reason.
    let mut unread = h.clone();
    unread.places[1] = Answer::Unread {
        because: "no time".into(),
    };
    refused(
        &check(&c, &unread, &sent()),
        "1 places were left unread and 0 may be",
    );
    let mut loose = c.clone();
    loose.may_leave = 1;
    unread.contract = loose.digest();
    let v = check(&loose, &unread, &sent());
    assert_eq!((v.wrong.len(), v.unread), (0, 1));
    // Another contract's answers.
    refused(&check(&loose, &h, &sent()), "another contract");
}

#[test]
fn a_change_outside_the_contract_is_found_by_the_graph() {
    let (c, _) = issued(&tree(), &[PUSH]);
    let h = good(&c);
    let wider = with(sent(), "a/src/unit.rs", "    7\n", "    8\n");
    let v = check(&c, &h, &wider);
    refused(&v, "a/src/unit.rs idle changed and is not in the contract");
    assert_eq!(v.wrong.len(), 1);
    // A removed one too; a new one has no neighbours to have read.
    let gone = with(
        sent(),
        "a/src/unit.rs",
        "pub fn idle() -> u64 {\n    7\n}\n",
        "",
    );
    refused(&check(&c, &h, &gone), "idle changed");
    let new = with(
        sent(),
        "a/src/unit.rs",
        "pub fn idle",
        "pub fn fresh() {}\n\npub fn idle",
    );
    assert_eq!(check(&c, &h, &new).wrong, [""; 0]);
    // The innermost symbol is named, not its impl and its module.
    assert_eq!(
        moved(&build(&tree()), &build(&sent())),
        [(PUSH.0.to_string(), PUSH.1.to_string())]
    );
}

// ----------------------------------------------------------------- bounds

const RUN: &str = "the run\n";
const WORLDS: &str = "the worlds\n";

fn sha(text: &str) -> Digest32 {
    Digest32(Sha256::digest(text.as_bytes()).into())
}

fn evidence(p: &str) -> Option<Vec<u8>> {
    match p {
        "run.txt" => Some(RUN.into()),
        "worlds.txt" => Some(WORLDS.into()),
        _ => None,
    }
}

/// A measured limit, found out and pushed on.
fn measured() -> String {
    format!(
        "bound step-phase\nkind measured\ngoal a key that finds files recency misses\n\
         claim the step of the session does not say which file is read\n\
         null 6/200 worlds.txt\npower 43/60 worlds.txt\ncause question\n\
         why the target was any later read, which mixes the steps the key tells apart\n\
         evidence {} run.txt\nevidence {} worlds.txt\napplies PR-MEM-2D\n\
         there its target is any later read too\nredesign question\n\
         approach score the reads of the same step\npredicts an odds ratio above 1\n\
         fails-if the interval holds 1\nfound-on corpus c2\njudged-on corpus c4\n\
         state proposed\nends iterate 1\nend\n",
        sha(RUN),
        sha(WORLDS)
    )
}

/// A law: what it assumes holds, and two ways round it were tried.
fn law() -> String {
    let e = sha(RUN);
    let tried = |cause: &str| {
        format!(
            "redesign {cause}\napproach another way\npredicts a gain\nfails-if no gain\n\
             found-on a\njudged-on b\nstate refuted run.txt\n"
        )
    };
    format!(
        "bound inclusion\nkind derived\ngoal an earlier warning\n\
         claim no reading of the offset beats the best reading of its pushes\n\
         assume held the offset is a function of the pushes\ncause law\n\
         why a function of a series holds nothing the series does not\n\
         evidence {e} run.txt\napplies every derived gauge\n\
         there it can be cheaper and never better informed\n{}{}ends law\nend\n",
        tried("representation"),
        tried("question")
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
        (share(&m), "so the cause is instrument, not question"),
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
            m.replace("state proposed", "state kept run.txt")
                .replace("ends iterate 1", "ends owner may I"),
            "no redesign ready beside the question",
        ),
        // Words without a ground.
        (
            m.replace(
                "applies PR-MEM-2D\nthere its target is any later read too\n",
                "",
            ),
            "nowhere else",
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
            "evidence gone.txt is not there",
        ),
        (
            m.replace("power 43/60 worlds.txt", "power 43/60 other.txt"),
            "cites other.txt, which is not among its evidence",
        ),
        // A law with a premise nobody tested, or that nobody pushed on.
        (
            l.replace("assume held", "assume untested"),
            "not a law while this is open: it assumes, untested",
        ),
        (
            l.replace("redesign question", "redesign representation"),
            "refuted; it has 1",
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

/// There is no way to write "blocked" down.
#[test]
fn blocked_is_not_an_end_state() {
    for ends in ["ends blocked", "ends", "ends owner", "ends iterate"] {
        let e = Bound::parse(&measured().replace("ends iterate 1", ends)).unwrap_err();
        assert!(e.to_string().contains("line="), "{e}");
    }
    let e = Bound::parse(&measured().replace("ends iterate 1", "ends blocked")).unwrap_err();
    assert!(e.to_string().contains("being blocked is not an end"), "{e}");
    // A handback carries its bounds to the judge.
    let (c, _) = issued(&tree(), &[PUSH]);
    let mut h = good(&c);
    let mut b = Bound::parse(&measured()).unwrap();
    b.ends = Ends::Iterate(3);
    h.bounds.push(b);
    assert_eq!(Handback::parse(&h.render()), Ok(h.clone()));
    refused(&check(&c, &h, &sent()), "goes on with redesign 3");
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
