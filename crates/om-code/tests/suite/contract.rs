//! Packet WHY-1: the contract an orchestrator issues from the linked graph,
//! the handback it takes or refuses, and the judging of a bound. The trees
//! are small real Rust workspaces, built as the `om-code` command builds one.
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried. Every file of the trees is written in this file.

use om_code::contract::{issue, moved, seen, Ask};
use om_code::port::LinkedCode;
use om_harness::coord::contract::{
    check_handback, judge_bound, open_points, Answer, Bound, Contract, Ends, Handback, Place, Seen,
    Side, Taken, Verdict,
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

fn issued(files: &Files, touched: &[(&str, &str)]) -> Contract {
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
    let c = issued(&tree(), &[PUSH]);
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
    assert_eq!(
        (c.untied, c.unresolved),
        (1, 2),
        "apart.rs calls another push"
    );
    // A dependency of the untouched method is not here.
    let c = issued(&tree(), &[("a/src/pool.rs", "<impl Pool>::total")]);
    assert_eq!(shape(&c), []);
    // A type is tied to the places that write it, with their lines.
    let c = issued(&tree(), &[("a/src/pool.rs", "Pool")]);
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
    let c = issued(&derived, &[("a/src/pool.rs", "Pool")]);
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
    let c = issued(&tree(), &[("b/src/main.rs", "run")]);
    assert_eq!(
        shape(&c),
        [(Side::Caller, "b/src/main.rs", "main", vec![2])]
    );
    let unknown = issue(&build(&tree()), &ask(&[("a/src/pool.rs", "Tank")]));
    assert!(unknown.unwrap_err().contains("Tank"));
}

#[test]
fn a_contract_has_one_text() {
    let c = issued(&tree(), &[PUSH, ("a/src/pool.rs", "Pool")]);
    let text = c.render();
    assert_eq!(Contract::parse(&text), Ok(c.clone()));
    assert_eq!(Contract::parse(&text).unwrap().digest(), c.digest());
    for (from, to) in [
        ("may-leave 0", "may-leave 00"),
        ("may-leave 0\n", "may-leave 0 \n"),
        ("om-contract v2", "om-contract v1"),
        ("untied 1", "untied 01"),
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

fn holds(quote: &str, because: &str) -> Answer {
    Answer::Holds {
        quotes: vec![quote.into()],
        because: because.into(),
    }
}

fn good(c: &Contract) -> Handback {
    Handback {
        contract: c.digest(),
        places: vec![
            holds("p.push(4);", "it adds and asks nothing of parity"),
            holds("p.push(3);", "as 1"),
            holds("x - x % 2", "push no longer calls it"),
        ],
        context: vec![(Taken::Uses, "the measured drift is why".into())],
        also: Vec::new(),
        bounds: Vec::new(),
    }
}

fn check(c: &Contract, h: &Handback, sent: &Files) -> Verdict {
    let base = tree();
    let both = |of_sent: bool, p: &str| read(if of_sent { sent } else { &base }, p);
    let paths: BTreeSet<String> = base.iter().chain(sent).map(|f| f.0.to_string()).collect();
    let differ = paths
        .into_iter()
        .filter(|p| both(false, p) != both(true, p))
        .collect();
    let seen = seen(&build(&base), &build(sent), &differ, &both);
    check_handback(c, h, &|p| read(&base, p), &|p| read(sent, p), &seen)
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
    let c = issued(&tree(), &[PUSH]);
    let h = good(&c);
    assert_eq!(Handback::parse(&h.render()), Ok(h.clone()));
    let v = check(&c, &h, &sent());
    assert_eq!(v.wrong, [""; 0]);
    assert_eq!((v.held, v.changed, v.unread, v.reasons), (3, 0, 0, 2));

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
    let why = "it adds and asks nothing of parity";
    for (n, answer, words) in [
        (0, holds("p.push(9);", why), "not a whole line of it"),
        // A piece of the line is what a name on the contract is.
        (0, holds("p.push(4)", why), "not a whole line of it"),
        (0, holds("}", why), "under 8 characters"),
        (0, holds("p.push( 4 );", why), "not a whole line of it"),
        // A line anybody could write who knows the name.
        (
            2,
            holds("pub fn round(x: u64) -> u64 {", why),
            "or only names it",
        ),
        // `round` is a place of its definition: another function's line of
        // the same file is not it.
        (2, holds("pub fn idle() -> u64 {", why), "place 3"),
        // A reason that is none, one said twice, one that points nowhere.
        (0, holds("p.push(4);", "-"), "`-` is no reason"),
        (
            2,
            holds("x - x % 2", why),
            "its reason is place 1's; say `because as 1`",
        ),
        (
            2,
            holds("x - x % 2", "as 2"),
            "place 2 is not an earlier one",
        ),
        (
            0,
            holds("p.push(4);", "as 1"),
            "place 1 is not an earlier one",
        ),
    ] {
        let mut h = h.clone();
        h.places[n] = answer;
        refused(&check(&c, &h, &sent()), words);
    }
    let mut two = h.clone();
    two.places[2] = Answer::Holds {
        quotes: vec!["x - x % 2".into(); 2],
        because: why.into(),
    };
    refused(&check(&c, &two, &sent()), "one line of it is to be quoted");
    let mut idle = h.clone();
    idle.context[0].1 = "used".into();
    refused(&check(&c, &idle, &sent()), "context 1: `used` is no reason");
    // Unread: allowed by count, with its reason.
    let mut unread = h.clone();
    unread.places[1] = Answer::Unread {
        because: "no time was left".into(),
    };
    refused(
        &check(&c, &unread, &sent()),
        "1 places were left unread and 0 may be",
    );
    let mut loose = c.clone();
    loose.may_leave = 1;
    unread.contract = loose.digest();
    let v = check(&loose, &unread, &sent());
    assert_eq!((v.wrong.len(), v.unread), (0, 1), "{:?}", v.wrong);
    // Another contract's answers.
    refused(&check(&loose, &h, &sent()), "another contract");
}

/// Review F1: a program that has the contract and no tree.
#[test]
fn the_contract_does_not_hold_the_answers_to_itself() {
    let c = issued(&tree(), &[("a/src/pool.rs", "Pool")]);
    let text = c.render();
    let sites: usize = c.places.iter().map(|p| p.sites.len()).sum();
    assert!(sites >= 4, "{text}");
    let base = tree();
    for p in &c.places {
        let bytes = String::from_utf8(read(&base, &p.path).unwrap()).unwrap();
        for s in &p.sites {
            let line = bytes.lines().nth(s.line as usize - 1).unwrap().trim();
            assert!(!text.contains(line), "{line:?} is in the contract");
        }
    }
    // Every name it lists, as the quote of every place.
    let names = ["Pool", "fill", "hold", "round", "<impl Pool>::push"];
    for name in names {
        let h = Handback {
            contract: c.digest(),
            places: vec![holds(name, "it still holds here"); c.places.len()],
            ..Handback::parse(&good(&issued(&tree(), &[PUSH])).render()).unwrap()
        };
        let wrong = check(&c, &h, &sent()).wrong;
        let quotes = wrong
            .iter()
            .filter(|w| w.contains("whole") || w.contains("sites and"));
        assert_eq!(quotes.count(), c.places.len(), "{name}: {wrong:?}");
    }
}

/// Every site of a place, in its order, by its whole line.
#[test]
fn a_place_with_two_sites_is_answered_twice() {
    let c = issued(&tree(), &[("a/src/pool.rs", "Pool")]);
    let at = c.places.iter().position(|p| p.within == "hold").unwrap();
    let whole = ["pub fn hold() -> Pool {", "Pool { sum: 0 }"];
    let say = |quotes: &[&str]| {
        let mut h = Handback {
            contract: c.digest(),
            places: vec![Answer::Changed; c.places.len()],
            ..good(&c)
        };
        h.places[at] = Answer::Holds {
            quotes: quotes.iter().map(|q| q.to_string()).collect(),
            because: "it makes one and reads nothing".into(),
        };
        let v = check(&c, &h, &sent());
        let own = format!("place {} ", at + 1);
        let mine = v.wrong.into_iter().filter(move |w| w.starts_with(&own));
        mine.collect::<Vec<_>>()
    };
    assert_eq!(say(&whole), [""; 0]);
    assert!(say(&whole[..1])[0].contains("2 sites and 1 quotes"));
    assert!(say(&[whole[1], whole[0]])[0].contains("not the whole of line 7"));
    assert!(say(&[whole[0], "Pool"])[0].contains("not the whole of line 8"));
}

/// Review F2: a tree handed back as it came.
#[test]
fn doing_nothing_needs_a_bound_that_says_why() {
    let c = issued(&tree(), &[PUSH]);
    let mut h = good(&c);
    h.places[2] = holds("x - x % 2", "push still calls it");
    let v = check(&c, &h, &tree());
    assert_eq!(v.wrong.len(), 1, "{:?}", v.wrong);
    refused(&v, "was to be changed and was not, and no bound says why");
    h.bounds.push(Bound::parse(&measured()).unwrap());
    let v = check(&c, &h, &tree());
    assert!(!v.wrong.iter().any(|w| w.contains("was to be changed")));
}

/// Review F3 and F6: `changed` where it changed, `holds` where it did not.
#[test]
fn an_answer_is_held_against_both_trees() {
    let both = [PUSH, ("b/src/user.rs", "fill")];
    let c = issued(&tree(), &both);
    let shape: Vec<&str> = c.places.iter().map(|p| p.path.as_str()).collect();
    assert_eq!(
        shape,
        [
            "b/src/chain.rs",
            "b/src/user.rs",
            "a/src/pool.rs",
            "a/src/unit.rs"
        ]
    );
    let wide = with(sent(), "b/src/user.rs", "p.push(3);", "p.push(4);");
    let mut h = good(&c);
    // `fill` leans on `Pool`, which did not change.
    h.places
        .insert(2, holds("pub sum: u64,", "fill only passes it on"));
    refused(
        &check(&c, &h, &wide),
        "place 2 (caller b/src/user.rs -) is said to hold and its quote is gone",
    );
    h.places[1] = Answer::Changed;
    assert_eq!(check(&c, &h, &wide).wrong, [""; 0]);
    // Said to be changed, and it is not: neither the file nor the symbol, or
    // the file and not the symbol.
    h.places[0] = Answer::Changed;
    refused(
        &check(&c, &h, &wide),
        "place 1 (caller b/src/chain.rs -) is said to be changed and it is not",
    );
    let mut h = good(&c);
    h.places[1] = Answer::Changed;
    h.places.insert(2, Answer::Changed);
    refused(
        &check(&c, &h, &wide),
        "place 3 (dependency a/src/pool.rs Pool) is said to be changed and it is not",
    );

    // A place that names a symbol: the contract is asked for again with it,
    // and then `changed` is the true answer.
    let deeper = with(sent(), "a/src/unit.rs", "x - x % 2", "x - x % 4");
    let c = issued(&tree(), &[PUSH]);
    let mut h = good(&c);
    h.places[2] = Answer::Changed;
    let v = check(&c, &h, &deeper);
    assert_eq!(v.wrong.len(), 1, "{:?}", v.wrong);
    refused(&v, "a/src/unit.rs round changed and is not in the contract");
    h.places[2] = holds("x - x % 2", "push no longer calls it");
    refused(
        &check(&c, &h, &deeper),
        "place 3 (dependency a/src/unit.rs round) is said to hold as it was and it changed",
    );

    // A `use` swapped for another name: the line of the site is gone.
    let c = issued(&tree(), &[("a/src/pool.rs", "Pool")]);
    let at = c
        .places
        .iter()
        .position(|p| p.path == "b/src/user.rs" && p.within == "-");
    let at = at.expect("the `use` line is a place of its own");
    let swapped = with(
        tree(),
        "b/src/user.rs",
        "use a::pool::Pool;",
        "use a::other::Pool;",
    );
    let say = |answer: Answer| {
        let mut h = Handback {
            contract: c.digest(),
            places: vec![Answer::Changed; c.places.len()],
            ..good(&c)
        };
        h.places[at] = answer;
        let v = check(&c, &h, &swapped);
        let own = format!("place {} ", at + 1);
        v.wrong.iter().filter(|w| w.starts_with(&own)).count()
    };
    assert_eq!(
        say(holds("use a::pool::Pool;", "it names the same type")),
        1
    );
    assert_eq!(say(Answer::Changed), 0);
}

#[test]
fn a_change_outside_the_contract_is_found_by_the_graph() {
    let c = issued(&tree(), &[PUSH]);
    let h = good(&c);
    let wider = with(sent(), "a/src/unit.rs", "    7\n", "    8\n");
    let v = check(&c, &h, &wider);
    refused(&v, "a/src/unit.rs idle changed and is not in the contract");
    assert_eq!(v.wrong.len(), 1);
    // A removed one too.
    let gone = with(
        sent(),
        "a/src/unit.rs",
        "pub fn idle() -> u64 {\n    7\n}\n",
        "",
    );
    refused(&check(&c, &h, &gone), "idle changed");
    // The innermost symbol is named, not its impl and its module.
    assert_eq!(
        moved(&build(&tree()), &build(&sent())),
        [(PUSH.0.to_string(), PUSH.1.to_string())]
    );
}

/// Review F6: what the graph has no name for is found by its bytes.
#[test]
fn whatever_else_differs_is_named() {
    let c = issued(&tree(), &[PUSH]);
    let mut script = sent();
    script.push(("a/build.rs", "fn main() {}\n".into()));
    let mut gone = sent();
    gone.retain(|f| f.0 != "a/src/unit.rs");
    let table = "macro_rules! t { ($a:literal) => { const A: u64 = $a; } }\nt!(3);\n";
    let pool = "a/src/pool.rs";
    for (sent, path) in [
        (script, "a/build.rs"),
        (
            with(
                sent(),
                "Cargo.toml",
                "\"b\"]\n",
                "\"b\"]\n[profile.dev]\nopt-level = 1\n",
            ),
            "Cargo.toml",
        ),
        (
            with(
                sent(),
                pool,
                "impl Pool {",
                "impl Drop for Pool {\n    fn drop(&mut self) {}\n}\n\nimpl Pool {",
            ),
            pool,
        ),
        (
            with(
                sent(),
                pool,
                "use crate::unit::round;",
                "use crate::unit::idle as round;",
            ),
            pool,
        ),
        (
            with(
                sent(),
                pool,
                "use crate::unit::round;",
                &format!("use crate::unit::round;\n{table}"),
            ),
            pool,
        ),
        (
            with(
                sent(),
                pool,
                "    pub fn total",
                "    /// All of it.\n    pub fn total",
            ),
            pool,
        ),
        (
            with(
                sent(),
                pool,
                "    pub fn total",
                "    pub fn fresh() {}\n\n    pub fn total",
            ),
            pool,
        ),
    ] {
        let mut h = good(&c);
        let v = check(&c, &h, &sent);
        assert_eq!(v.wrong.len(), 1, "{path}: {:?}", v.wrong);
        refused(
            &v,
            &format!("{path} differs in more than the touched symbols"),
        );
        h.also.push((path.into(), "small".into()));
        refused(&check(&c, &h, &sent), "`small` is no reason");
        h.also[0].1 = "it is what the change needs".into();
        assert_eq!(Handback::parse(&h.render()), Ok(h.clone()));
        assert_eq!(check(&c, &h, &sent).wrong, [""; 0]);
    }
    // Nothing more is claimed than there is, and blank lines are nothing.
    let mut h = good(&c);
    h.also
        .push((pool.into(), "it is what the change needs".into()));
    let blank = with(sent(), pool, "    pub fn total", "\n    pub fn total");
    refused(
        &check(&c, &h, &blank),
        "nothing differs there but touched symbols",
    );
    assert_eq!(check(&c, &good(&c), &blank).wrong, [""; 0]);
    refused(&check(&c, &good(&c), &gone), "a/src/unit.rs round changed");
}

/// Review F5: a caller that has only the trait names nothing of the type.
#[test]
fn a_caller_through_a_trait_is_a_place() {
    let files: Files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"core\", \"imp\", \"app\"]\n"),
        ("core/Cargo.toml", "[package]\nname = \"core_\"\n"),
        ("core/src/lib.rs", "pub mod drive;\npub mod port;\npub mod other;\n"),
        ("core/src/port.rs", "pub trait Port<T> {\n    fn ask(&mut self, x: T) -> u64;\n}\n"),
        (
            "core/src/drive.rs",
            "use crate::port::Port;\n\npub fn drive(p: &mut dyn Port<u64>) -> u64 {\n    p.ask(3)\n}\n",
        ),
        ("core/src/other.rs", "pub fn other(q: &mut Q) -> u64 {\n    q.ask(3)\n}\n\npub struct Q;\n"),
        ("imp/Cargo.toml", "[package]\nname = \"imp\"\n[dependencies]\ncore_ = { path = \"../core\" }\n"),
        (
            "imp/src/lib.rs",
            "use core_::port;\n\npub struct Real;\n\nimpl port::Port<u64> for Real {\n    fn ask(&mut self, x: u64) -> u64 {\n        x\n    }\n}\n",
        ),
        ("app/Cargo.toml", "[package]\nname = \"app\"\n[dependencies]\ncore_ = { path = \"../core\" }\nimp = { path = \"../imp\" }\n"),
        ("app/src/main.rs", "fn main() {\n    core_::drive::drive(&mut imp::Real);\n}\n"),
    ]
    .map(|(p, t)| (p, t.to_string()))
    .to_vec();
    let method = ("imp/src/lib.rs", "<impl port::Port<u64> for Real>::ask");
    for touched in [method, ("imp/src/lib.rs", "Real")] {
        let c = issued(&files, &[touched]);
        let paths: Vec<&str> = c.places.iter().map(|p| p.path.as_str()).collect();
        assert!(
            paths.contains(&"core/src/drive.rs"),
            "{touched:?}: {paths:?}"
        );
        // `other` has a method of that name and neither the type nor the trait.
        assert!(
            !paths.contains(&"core/src/other.rs"),
            "{touched:?}: {paths:?}"
        );
        assert_eq!(c.untied, 1);
    }
}

/// The command itself: one digest, two trees, an exit status.
#[test]
fn the_command_takes_an_honest_handback_and_refuses_the_rest_by_its_exit_status() {
    let dir = std::env::temp_dir().join(format!("om-code-contract-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let write = |name: &str, files: &Files| {
        let mut list = String::new();
        for (p, t) in files {
            let at = dir.join(name).join(p);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, t).unwrap();
            list.push_str(&format!("{p}\n"));
        }
        std::fs::write(dir.join(format!("{name}.list")), list).unwrap();
    };
    write("base", &tree());
    write("sent", &sent());
    let run = |args: &str| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_om-code"))
            .current_dir(&dir)
            .args(args.split(' '))
            .output()
            .unwrap();
        let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
        (out.status.code(), text(out.stdout) + &text(out.stderr))
    };
    let issue = "contract issue base --list base.list --packet T-1 --touch \
                 a/src/pool.rs#<impl_Pool>::push --context R-050 --commit c0 --out c";
    let args: Vec<String> = issue
        .split(' ')
        .map(|a| a.replace("<impl_Pool>", "<impl Pool>"))
        .collect();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_om-code"))
        .current_dir(&dir)
        .args(&args)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let c = Contract::parse(&std::fs::read_to_string(dir.join("c")).unwrap()).unwrap();
    assert_eq!(c, issued(&tree(), &[PUSH]));
    let said = String::from_utf8(out.stdout).unwrap();
    assert!(said.contains(&c.digest().to_string()), "{said}");

    std::fs::write(dir.join("h"), good(&c).render()).unwrap();
    let check = |more: &str| {
        format!(
            "contract check base sent --list base.list --sent-list sent.list --handback h {more}"
        )
    };
    let honest = check(&format!("--contract c --commit c0 --digest {}", c.digest()));
    let (code, said) = run(&honest);
    assert_eq!(code, Some(0), "{said}");
    assert!(
        said.ends_with("TAKEN\n") && said.contains("may-leave 0"),
        "{said}"
    );
    // Without the digest, with another, of another commit.
    assert_eq!(run(&check("--contract c --commit c0")).0, Some(2));
    let other = check(&format!("--contract c --commit c0 --digest {}", sha("x")));
    assert!(run(&other).1.contains("not the one issued"));
    let moved_on = honest.replace("--commit c0", "--commit c1");
    assert!(run(&moved_on).1.contains("is of commit c0"));
    // The trees the wrong way round: what was sent is not what was issued on.
    let (code, said) = run(&honest.replace(
        "base sent --list base.list --sent-list sent.list",
        "sent base --list sent.list --sent-list base.list",
    ));
    assert_eq!(code, Some(1));
    assert!(said.contains("not the one this base tree gives"), "{said}");
    // An edited contract that agrees with itself, and is not what was issued.
    let mut loose = c.clone();
    loose.may_leave = 3;
    std::fs::write(dir.join("c"), loose.render()).unwrap();
    assert!(run(&honest).1.contains("not the one issued"));
    std::fs::write(dir.join("c"), c.render()).unwrap();
    // One answer gone, and the exit status says so.
    let mut bad = good(&c);
    bad.places[0] = holds("p.push(4)", "it adds and asks nothing of parity");
    std::fs::write(dir.join("h"), bad.render()).unwrap();
    let (code, said) = run(&honest);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("wrong: place 1"), "{said}");

    // Evidence is a regular file of the tree.
    std::fs::write(dir.join("base/run.txt"), RUN).unwrap();
    std::fs::write(dir.join("base/worlds.txt"), WORLDS).unwrap();
    std::fs::write(dir.join("outside.txt"), RUN).unwrap();
    std::fs::write(dir.join("base/none.txt"), "").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("run.txt", dir.join("base/link.txt")).unwrap();
    let bound = |text: String| {
        std::fs::write(dir.join("b"), text).unwrap();
        run("contract bound base b")
    };
    assert_eq!(bound(measured()).0, Some(0), "{:?}", bound(measured()));
    for (path, digest) in [
        ("../outside.txt", sha(RUN)),
        ("/dev/null", sha("")),
        ("none.txt", sha("")),
        #[cfg(unix)]
        ("link.txt", sha(RUN)),
    ] {
        let text = measured().replace(
            &format!("{} run.txt", sha(RUN)),
            &format!("{digest} {path}"),
        );
        let (code, said) = bound(text);
        assert_eq!(code, Some(1), "{path}: {said}");
        assert!(said.contains(&format!("evidence {path} is ")), "{said}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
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
                assert!(
                    wrong.iter().all(|w| w.contains(" is instrument")),
                    "{wrong:?}"
                );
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
    let none = law().replace("state refuted run.txt", "state proposed");
    let none = none.replace("state refuted worlds.txt", "state proposed");
    assert!(judged(&none)[0].contains("needs 1 redesigns refuted"));
}

/// Review F21: two texts that read alike are one text or one is refused.
#[test]
fn a_character_nobody_sees_is_refused() {
    for c in [
        '\u{200b}', '\u{202e}', '\u{2028}', '\u{feff}', '\u{2066}', '\u{ad}', '\u{85}',
    ] {
        let text = measured().replace("goal a key", &format!("goal a{c} key"));
        let e = Bound::parse(&text).unwrap_err().to_string();
        assert!(e.contains("needs plain text"), "{c:?}: {e}");
    }
    assert!(Bound::parse(&measured().replace("goal a key", "goal é 键 ≤ a key")).is_ok());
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
    let c = issued(&tree(), &[PUSH]);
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

/// Eight characters are counted without the white space between them, and a
/// bound's evidence is read from the tree that is handed back.
#[test]
fn a_thin_line_is_thin_and_evidence_is_of_the_submitted_tree() {
    let files = with(
        tree(),
        "a/src/unit.rs",
        "    x - x % 2\n",
        "    let y = x % 2;\n    x - y\n",
    );
    let c = issued(&files, &[PUSH]);
    let at = c.places.iter().position(|p| p.within == "round").unwrap();
    let mut h = good(&c);
    h.places[at] = holds("x   -   y", "push no longer calls it");
    let spaced = with(files, "a/src/unit.rs", "    x - y\n", "    x   -   y\n");
    let c = issued(&spaced, &[PUSH]);
    h.contract = c.digest();
    let seen = Seen::default();
    let run = |p: &str| evidence(p).or_else(|| read(&spaced, p));
    let base = |p: &str| read(&spaced, p);
    let v = check_handback(&c, &h, &base, &run, &seen);
    refused(&v, "is a line of under 8 characters");
    // The evidence is there in one tree and not in the other.
    h.bounds.push(Bound::parse(&measured()).unwrap());
    let there = check_handback(&c, &h, &base, &run, &seen);
    assert!(
        !there.wrong.iter().any(|w| w.contains("evidence")),
        "{:?}",
        there.wrong
    );
    refused(
        &check_handback(&c, &h, &run, &base, &seen),
        "evidence run.txt is not a file",
    );
}
