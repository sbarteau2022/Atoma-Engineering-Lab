//! Packet WHY-1: the contract an orchestrator issues from the linked graph,
//! the handback it takes or refuses, and the judging of a bound. The trees
//! are small real Rust workspaces, built as the `om-code` command builds one.
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried. Every file of the trees is written in this file.

use om_code::contract::{check as check_trees, crossings, issue, issue_over, moved, seen};
use om_code::contract::{Ask, Crossing, Tree};
use om_code::port::LinkedCode;
use om_contract::{
    check_handback, judge_bound, open_points, Answer, Bound, Contract, Ends, Handback, Place, Seen,
    Side, Taken, Verdict, MAX_EVIDENCE,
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
        ("om-contract v3", "om-contract v1"),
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
        untouched: Vec::new(),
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
        (
            0,
            holds("p.push(9);", why),
            "not a whole line of it that writes push",
        ),
        // A piece of the line is what a name on the contract is.
        (0, holds("p.push(4)", why), "not a whole line of it"),
        // Second read, S5: a line of the file, and not the one it is there for.
        (0, holds("let mut p = hold();", why), "that writes push"),
        (0, holds("}", why), "that writes push"),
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
    // A comment that writes the name, where code does; and the names of a
    // file are those it calls, not every one it writes.
    let noted = with(
        tree(),
        "b/src/chain.rs",
        "    p.push(4);",
        "    // The push of the chain.\n    let pushed = 1;\n    p.push(4);",
    );
    let of = issued(&noted, &[PUSH]);
    let read_noted = |p: &str| read(&noted, p);
    let mut m = Handback {
        contract: of.digest(),
        ..h.clone()
    };
    let mut say = |quote: &str| {
        m.places[0] = holds(quote, why);
        let v = check_handback(&of, &m, &read_noted, &read_noted, &Seen::default());
        v.wrong.iter().filter(|w| w.starts_with("place 1")).count()
    };
    assert_eq!(say("// The push of the chain."), 1);
    assert_eq!(say("let pushed = 1;"), 1, "a longer word");
    assert_eq!(say("p.push(4);"), 0);
    let all = with(
        tree(),
        "b/src/chain.rs",
        "pub fn through",
        "pub fn total() {}\n\npub fn through",
    );
    for (files, names) in [(&all, ["push"]), (&noted, ["push"])] {
        let c = issued(files, &[PUSH, ("a/src/pool.rs", "<impl Pool>::total")]);
        assert_eq!(
            (c.places[0].path.as_str(), &c.places[0].writes[..]),
            ("b/src/chain.rs", &names.map(String::from)[..])
        );
    }
    // An attribute stands on any definition and says nothing of this one.
    let marked = with(
        tree(),
        "a/src/unit.rs",
        "pub fn round",
        "#[inline(always)]\npub fn round",
    );
    let of = issued(&marked, &[PUSH]);
    let mut m = Handback {
        contract: of.digest(),
        ..h.clone()
    };
    let read_marked = |p: &str| read(&marked, p);
    let mut say = |quote: &str| {
        m.places[2] = holds(quote, "push no longer calls it");
        let v = check_handback(&of, &m, &read_marked, &read_marked, &Seen::default());
        v.wrong.iter().filter(|w| w.starts_with("place 3")).count()
    };
    assert_eq!((say("#[inline(always)]"), say("x - x % 2")), (1, 0));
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
    unread.places[1] = Answer::Unread {
        because: "time".into(),
    };
    refused(&check(&loose, &unread, &sent()), "`time` is no reason");
    // Another contract's answers.
    refused(&check(&loose, &h, &sent()), "another contract");
    // Second read, N1: a number does not make another reason.
    let mut copies = h.clone();
    copies.places[0] = holds("p.push(4);", "it holds here 1");
    copies.places[1] = holds("p.push(3);", "it holds here 2");
    refused(&check(&c, &copies, &sent()), "its reason is place 1's");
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
    refused(&v, "push was to be changed and was not; say why in an");
    refused(
        &v,
        "nothing that was to be changed was, and no bound says why",
    );
    assert_eq!(v.wrong.len(), 2, "{:?}", v.wrong);
    // Saying it is not enough where nothing at all was done, and neither is a
    // bound that names no symbol.
    let line = |why: &str| (PUSH.0.to_string(), PUSH.1.to_string(), why.to_string());
    let why = "the drift was in the caller and not in here";
    h.untouched.push(line(why));
    let v = check(&c, &h, &tree());
    assert_eq!(v.wrong.len(), 1, "{:?}", v.wrong);
    refused(&v, "no bound says why");
    h.bounds.push(Bound::parse(&measured()).unwrap());
    let ours = |h: &Handback| {
        let v = check(&c, h, &tree());
        let of_bound = |w: &String| w.starts_with("bound ");
        v.wrong.into_iter().filter(|w| !of_bound(w)).count()
    };
    assert_eq!(ours(&h), 0);
    h.untouched.clear();
    assert_eq!(ours(&h), 1);
}

/// Second read, S1 and S3: "it needed no change" is an answer, for each
/// symbol, and nobody has to invent a limit to give it.
#[test]
fn a_symbol_that_needed_no_change_is_said_to() {
    let total = ("a/src/pool.rs", "<impl Pool>::total");
    let c = issued(&tree(), &[PUSH, total]);
    let mut h = good(&c);
    let v = check(&c, &h, &sent());
    assert_eq!(v.wrong.len(), 1, "{:?}", v.wrong);
    refused(&v, "total was to be changed and was not");
    // A limit met elsewhere does not say it.
    h.bounds.push(Bound::parse(&measured()).unwrap());
    refused(&check(&c, &h, &sent()), "total was to be changed");
    h.bounds.clear();
    let line = |t: (&str, &str), why: &str| (t.0.to_string(), t.1.to_string(), why.to_string());
    h.untouched = vec![line(total, "it only hands the sum out")];
    assert_eq!(Handback::parse(&h.render()), Ok(h.clone()));
    let v = check(&c, &h, &sent());
    assert_eq!(v.wrong, [""; 0]);
    assert_eq!(v.untouched, [(total.0.to_string(), total.1.to_string())]);
    h.untouched[0].2 = "fine".into();
    refused(&check(&c, &h, &sent()), "`fine` is no reason");
    // Said of one that did change, of one nobody named, and twice.
    for lines in [vec![PUSH, total], vec![("a/src/unit.rs", "idle"), total]] {
        let mut h = h.clone();
        h.untouched = lines
            .into_iter()
            .map(|t| line(t, "it needed no change"))
            .collect();
        let v = check(&c, &h, &sent());
        refused(&v, "it did change, or was not to be");
    }
    h.untouched = vec![line(total, "it needed no change"); 2];
    refused(&check(&c, &h, &sent()), "said twice");
    // A comment put right in a touched symbol is a change of it, and no file
    // has to be named for it; in another symbol the file is.
    let said = with(
        sent(),
        total.0,
        "        self.sum\n",
        "        // Even.\n        self.sum\n",
    );
    let mut h = good(&c);
    assert_eq!(check(&c, &h, &said).wrong, [""; 0]);
    let alone = issued(&tree(), &[PUSH]);
    h.contract = alone.digest();
    refused(
        &check(&alone, &h, &said),
        "differs in more than the touched",
    );
    // The same name in another file did move, and this one did not.
    let twin = |to: &str| {
        let more = "pub mod pool;\npub mod twin;\npub mod unit;\n";
        let mut f = with(
            tree(),
            "a/src/lib.rs",
            "pub mod pool;\npub mod unit;\n",
            more,
        );
        f.push((
            "a/src/twin.rs",
            format!("pub fn idle() -> u64 {{\n    {to}\n}}\n"),
        ));
        f
    };
    let touched = [("a/src/twin.rs", "idle"), ("a/src/unit.rs", "idle")];
    let c = issued(&twin("1"), &touched);
    let seen = Seen {
        moved: moved(&build(&twin("1")), &build(&twin("2"))),
        ..Seen::default()
    };
    let none = |_: &str| None;
    let v = check_handback(&c, &h, &none, &none, &seen);
    assert!(
        v.wrong.len() == 1,
        "another contract stops it: {:?}",
        v.wrong
    );
    h.contract = c.digest();
    let v = check_handback(&c, &h, &none, &none, &seen);
    assert_eq!(v.untouched, [("a/src/unit.rs".into(), "idle".into())]);
}

/// Second read, S4: of a symbol that holds others, and outside every symbol,
/// the place is its own lines.
#[test]
fn a_header_and_what_stands_under_it_are_two_things() {
    let port = "pub trait Valve: Strict {\n    fn turn(&self) -> u64 {\n        1\n    }\n}\n";
    let gate = "pub trait Strict {}\n\npub trait Lax {}\n";
    let top = "use crate::gate::Strict;\n";
    let files = |port: &str| -> Files {
        [
            ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n".to_string()),
            ("a/Cargo.toml", "[package]\nname = \"a\"\n".to_string()),
            ("a/src/lib.rs", "pub mod gate;\npub mod port;\n".to_string()),
            ("a/src/gate.rs", gate.to_string()),
            (
                "a/src/port.rs",
                format!("{top}\n{port}\nmod tests {{\n    use crate::gate::Strict;\n\n    fn f(_: &dyn Strict) {{}}\n}}\n"),
            ),
        ]
        .into()
    };
    let base = files(port);
    let c = issued(
        &base,
        &[
            ("a/src/gate.rs", "Strict"),
            ("a/src/port.rs", "Valve::turn"),
        ],
    );
    let at = |within: &str| {
        let of = |p: &Place| p.path == "a/src/port.rs" && p.within == within;
        c.places
            .iter()
            .position(of)
            .unwrap_or_else(|| panic!("{within}: {c:?}"))
    };
    let say = |n: usize, answer: Answer, sent: &Files| {
        let mut h = Handback {
            contract: c.digest(),
            places: vec![Answer::Changed; c.places.len()],
            ..good(&c)
        };
        h.places[n] = answer;
        let both = |of_sent: bool, p: &str| read(if of_sent { sent } else { &base }, p);
        let differ = ["a/src/port.rs".to_string()].into();
        let seen = seen(&build(&base), &build(sent), &differ, &both);
        let v = check_handback(&c, &h, &|p| read(&base, p), &|p| read(sent, p), &seen);
        let own = format!("place {} ", n + 1);
        v.wrong.into_iter().filter(|w| w.starts_with(&own)).count()
    };
    let head = at("Valve");
    let stays = || {
        holds(
            "pub trait Valve: Strict {",
            "it still asks for a strict one",
        )
    };
    // The method alone, and the header with it.
    let method = files(&port.replace("        1", "        2"));
    assert_eq!(say(head, stays(), &method), 0);
    assert_eq!(say(head, Answer::Changed, &method), 1);
    let header = files(
        &port
            .replace("        1", "        2")
            .replace(": Strict", ": Lax"),
    );
    assert_eq!(say(head, stays(), &header), 1);
    assert_eq!(say(head, Answer::Changed, &header), 0);
    // The `use` at the top is swapped, and the same line stands in the tests.
    let use_ = at("-");
    let swapped = with(
        base.clone(),
        "a/src/port.rs",
        "use crate::gate::Strict;\n\npub",
        "use crate::gate::Lax as Strict;\n\npub",
    );
    let keep = || holds("use crate::gate::Strict;", "it names the same trait");
    assert_eq!(say(use_, keep(), &swapped), 1);
    assert_eq!(say(use_, Answer::Changed, &swapped), 0);
    assert_eq!(say(use_, keep(), &method), 0);
}

/// A place with two lines outside every symbol has changed when one did.
#[test]
fn one_of_two_lines_is_a_change() {
    let two = with(
        tree(),
        "b/src/user.rs",
        "use a::pool::Pool;",
        "use a::pool::Pool;\npub use a::pool::Pool as Basin;",
    );
    let c = issued(&two, &[("a/src/pool.rs", "Pool")]);
    let of = |p: &Place| p.path == "b/src/user.rs" && p.within == "-";
    let at = c.places.iter().position(of).unwrap();
    assert_eq!(c.places[at].sites.len(), 2);
    let sent = with(
        two.clone(),
        "b/src/user.rs",
        "Pool as Basin",
        "Pool as Lake",
    );
    let mut h = Handback {
        contract: c.digest(),
        places: vec![Answer::Changed; c.places.len()],
        ..good(&c)
    };
    let own = format!("place {} ", at + 1);
    let mut say = |answer: Answer| {
        h.places[at] = answer;
        let v = check_handback(
            &c,
            &h,
            &|p| read(&two, p),
            &|p| read(&sent, p),
            &Seen::default(),
        );
        v.wrong.into_iter().filter(|w| w.starts_with(&own)).count()
    };
    assert_eq!(say(Answer::Changed), 0);
    let quotes = ["use a::pool::Pool;", "pub use a::pool::Pool as Basin;"];
    let kept = Answer::Holds {
        quotes: quotes.map(String::from).to_vec(),
        because: "both names are the same type".into(),
    };
    assert_eq!(say(kept), 1);
}

/// Second read, S8: what stands inside a touched symbol was read with it.
#[test]
fn a_change_inside_a_touched_symbol_is_a_change_of_it() {
    let kind = "pub enum Kind {\n    Small { n: u64 },\n    Large,\n}\n\npub trait Turn {\n    fn turn(&self) -> u64;\n}\n\nimpl Kind {\n    pub fn one() -> u64 {\n        1\n    }\n}\n";
    let uses = "use crate::kind::{Kind, Turn};\n\npub fn small() -> Kind {\n    Kind::Small { n: 1 }\n}\n\npub fn go(t: &dyn Turn) -> u64 {\n    t.turn() + Kind::one()\n}\n";
    let files = |kind: &str| -> Files {
        [
            ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n".to_string()),
            ("a/Cargo.toml", "[package]\nname = \"a\"\n".to_string()),
            ("a/src/lib.rs", "pub mod kind;\npub mod uses;\n".to_string()),
            ("a/src/kind.rs", kind.to_string()),
            ("a/src/uses.rs", uses.to_string()),
        ]
        .into()
    };
    let base = files(kind);
    for (outer, inner, from, to) in [
        ("Kind", "Kind::Small", "n: u64", "n: u32"),
        ("Turn", "Turn::turn", "&self) -> u64", "&self) -> u32"),
        ("<impl Kind>", "<impl Kind>::one", "        1", "        2"),
    ] {
        let c = issued(&base, &[("a/src/kind.rs", outer)]);
        // Every place of the inner symbol is a place of the outer one.
        for p in issued(&base, &[("a/src/kind.rs", inner)]).places {
            let has = |q: &Place| {
                q.path == p.path
                    && q.within == p.within
                    && p.sites.iter().all(|s| q.sites.contains(s))
            };
            assert!(c.places.iter().any(has), "{outer}: {p:?} is not in {c:?}");
        }
        let sent = files(&kind.replace(from, to));
        let gone = moved(&build(&base), &build(&sent));
        assert_eq!(gone, [("a/src/kind.rs".to_string(), inner.to_string())]);
        let seen = Seen {
            moved: gone,
            ..Seen::default()
        };
        let h = Handback {
            contract: c.digest(),
            ..good(&c)
        };
        let v = check_handback(&c, &h, &|p| read(&base, p), &|p| read(&sent, p), &seen);
        assert!(
            !v.wrong.iter().any(|w| w.contains("not in the contract")),
            "{:?}",
            v.wrong
        );
        assert_eq!(v.untouched, []);
    }
}

/// Second read, S7: white space inside a string is not white space.
#[test]
fn a_string_in_a_macro_is_read_to_the_letter() {
    let line = "    println!(\"rm -rf ./out\");\n";
    let main = |to: &str| with(tree(), "b/src/main.rs", "    println!(\"b\");\n", to);
    let (was, is) = (main(line), main(&line.replace("./out", ". /out")));
    let both = |sent: bool, p: &str| read(if sent { &is } else { &was }, p);
    let path = "b/src/main.rs".to_string();
    let s = seen(&build(&was), &build(&is), &[path.clone()].into(), &both);
    let run = (path, "run".to_string());
    assert!(s.moved.contains(&run) || s.reworded.contains(&run), "{s:?}");
    // Outside every symbol the file is named.
    let table = "shell!(\"rm -rf ./out\");\n\nfn main";
    let top = |to: &str| with(tree(), "b/src/main.rs", "fn main", to);
    let (old, new) = (top(table), top(&table.replace("./out", ". /out")));
    let both = |sent: bool, p: &str| read(if sent { &new } else { &old }, p);
    let main_rs = ["b/src/main.rs".to_string()];
    let s = seen(&build(&old), &build(&new), &main_rs.clone().into(), &both);
    assert_eq!(
        (s.also, s.moved, s.reworded),
        (main_rs.to_vec(), vec![], vec![])
    );
    // Deeper by a tab, or a blank line more: nothing is said.
    let deep = main(&line.replace("    p", "\n\tp"));
    let both = |sent: bool, p: &str| read(if sent { &deep } else { &was }, p);
    let s = seen(
        &build(&was),
        &build(&deep),
        &["b/src/main.rs".to_string()].into(),
        &both,
    );
    assert_eq!(s, Seen::default());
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

/// Review of 2026-12-25, 1: of two macros of one name the nearer one is meant,
/// so the order of a file's symbols says something and a swap of them is named.
#[test]
fn an_order_that_changed_is_named() {
    let pool = "a/src/pool.rs";
    let limit = |n: u32| format!("macro_rules! limit {{\n    () => {{ {n} }};\n}}\n");
    let two = |mut f: Files, a: u32, b: u32| {
        let at = f.iter_mut().find(|f| f.0 == pool).unwrap();
        at.1 = format!("{}{}\n{}", limit(a), limit(b), at.1);
        f
    };
    let differs = |base: &Files, sent: &Files| {
        let both = |of_sent: bool, p: &str| read(if of_sent { sent } else { base }, p);
        seen(
            &build(base),
            &build(sent),
            &[pool.to_string()].into(),
            &both,
        )
    };
    let base = two(tree(), 10, 1_000_000);
    let push = (PUSH.0.to_string(), PUSH.1.to_string());
    let honest = differs(&base, &two(sent(), 10, 1_000_000));
    assert_eq!((honest.moved, honest.also), (vec![push.clone()], vec![]));
    let swapped = differs(&base, &two(sent(), 1_000_000, 10));
    assert_eq!(swapped.moved, std::slice::from_ref(&push));
    assert_eq!(swapped.also, [pool]);
    // One of them changed: it is named as a symbol, and nothing else is.
    let one = differs(&base, &two(sent(), 10, 7));
    assert_eq!(one.moved, [push.clone(), (pool.into(), "limit".into())]);
    assert_eq!(one.also, [""; 0]);
    // A third of the name, which is no change of the two.
    let mut third = two(sent(), 10, 1_000_000);
    third.iter_mut().find(|f| f.0 == pool).unwrap().1 += &limit(3);
    let third = differs(&base, &third);
    assert_eq!((third.moved, third.also), (vec![push], vec![pool.into()]));
    // Two functions that changed places, and nothing else.
    let unit = "a/src/unit.rs";
    let (first, last) = UNIT.split_once("\n\n").unwrap();
    let turned = with(tree(), unit, UNIT, &format!("{last}\n{first}\n"));
    let base = tree();
    let both = |of_sent: bool, p: &str| read(if of_sent { &turned } else { &base }, p);
    let v = seen(
        &build(&base),
        &build(&turned),
        &[unit.to_string()].into(),
        &both,
    );
    assert_eq!((v.moved, v.also), (vec![], vec![unit.to_string()]));
}

/// Review of 2026-12-25, 2: a comment is an answer where it was the task, and
/// the verdict says that it was no more than that.
#[test]
fn a_comment_alone_is_told_apart() {
    let c = issued(&tree(), &[PUSH]);
    let noted = with(
        tree(),
        PUSH.0,
        "self.sum += round(x);",
        "// done\n        self.sum += round(x);",
    );
    let v = check(&c, &good(&c), &noted);
    assert_eq!(v.wrong, [""; 0]);
    assert_eq!(v.reworded, [(PUSH.0.to_string(), PUSH.1.to_string())]);
    assert_eq!(check(&c, &good(&c), &sent()).reworded, []);
}

/// Review of 2026-12-25, 5: a path is one word in every record, whatever it
/// holds, and reads back as itself.
#[test]
fn a_path_with_a_space_reads_back_as_itself() {
    let odd = "b/src/my 100% \u{200b}file.rs";
    let mut files = tree();
    files.push((
        odd,
        "use a::unit::round;\n\npub fn mine() -> u64 {\n    round(9)\n}\n".into(),
    ));
    let lib = files.iter_mut().find(|f| f.0 == "b/src/lib.rs").unwrap();
    lib.1 += &format!("#[path = \"{}\"]\npub mod mine;\n", &odd["b/src/".len()..]);
    let c = issued(&files, &[ROUND, (odd, "mine")]);
    assert!(c.touched.iter().any(|t| t.0 == odd));
    let from = issued(&files, &[ROUND]);
    assert!(
        from.places
            .iter()
            .any(|p| p.path == odd && p.within == "mine"),
        "{from:?}"
    );
    for c in [&c, &from] {
        let text = c.issued_text().unwrap();
        assert!(
            text.contains(" b/src/my%20100%25%20%E2%80%8Bfile.rs "),
            "{text}"
        );
        assert_eq!(&Contract::parse(&text).unwrap(), c);
    }
    let mut h = good(&c);
    h.also = vec![(odd.into(), "it is what the change needs".into())];
    h.untouched = vec![(odd.into(), "mine".into(), "it needed no change".into())];
    assert_eq!(Handback::parse(&h.render()), Ok(h.clone()));
    let bad = |from: &str, to: &str| Handback::parse(&h.render().replace(from, to)).unwrap_err();
    for (to, want) in [
        ("%2", "no byte"),
        ("%+1", "no byte"),
        ("%FF", "no byte"),
        ("%é", "no byte"),
        ("%2f", "not the canonical form"),
        ("%41", "not the canonical form"),
    ] {
        let e = bad("%25", to).to_string();
        assert!(e.contains(want), "{to}: {e}");
    }
    // A name that no text can hold is refused by who issues it.
    let split = Contract {
        packet: "T\n1".into(),
        ..c
    };
    assert!(split.issued_text().is_err());
}

/// Review of 2026-12-25, 6: a line that holds a tab or a character nobody sees
/// can be quoted, and only as itself.
#[test]
fn a_line_with_a_tab_inside_can_be_quoted() {
    let files = with(
        tree(),
        PUSH.0,
        "self.sum += round(x);",
        "self.sum +=\tround(x); // no\u{200b}te",
    );
    let c = issued(&files, &[ROUND]);
    let at = c.places.iter().position(|p| p.within == PUSH.1).unwrap();
    let said = |quote: &str| {
        let mut h = Handback {
            contract: c.digest(),
            places: vec![Answer::Changed; c.places.len()],
            ..good(&c)
        };
        h.places[at] = holds(quote, "it adds and asks nothing of parity");
        let h = Handback::parse(&h.render()).map_err(|e| e.to_string())?;
        let own = |p: &str| read(&files, p);
        let v = check_handback(&c, &h, &own, &own, &Seen::default());
        let place = format!("place {} ", at + 1);
        Ok::<_, String>(v.wrong.iter().filter(|w| w.starts_with(&place)).count())
    };
    assert_eq!(said("self.sum +=\tround(x); // note"), Ok(0));
    assert_eq!(said("self.sum += round(x); // note"), Ok(0));
    assert_eq!(said("self.sum +=round(x); // note"), Ok(1));
    assert!(said("self.sum +=\tround(x); // no\u{200b}te")
        .unwrap_err()
        .contains("needs plain text"));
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

/// Second read, S2: the chain from a trait goes by what names the trait, and
/// on through what holds it, and not through everything beside it in a file.
#[test]
fn a_chain_from_a_trait_goes_by_symbols() {
    let lib = "pub mod any;\npub mod apart;\npub mod far;\npub mod near;\npub mod port;\npub mod real;\npub mod wrap;\npub mod wrapped;\n";
    let files: Files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", "[package]\nname = \"a\"\n"),
        ("a/src/lib.rs", lib),
        (
            "a/src/port.rs",
            "pub trait Port {\n    fn ask(&mut self) -> u64;\n}\n\npub const PLAIN: u64 = 1;\n",
        ),
        (
            "a/src/real.rs",
            "use crate::port::Port;\n\npub struct Real;\n\nimpl Port for Real {\n    fn ask(&mut self) -> u64 {\n        1\n    }\n}\n",
        ),
        // A variant holds one, so its enum does.
        (
            "a/src/any.rs",
            "use crate::port::Port;\n\npub enum Any {\n    One(Box<dyn Port>),\n}\n",
        ),
        (
            "a/src/far.rs",
            "use crate::any::Any;\n\npub fn far(a: &mut Any) -> u64 {\n    a.first().ask()\n}\n",
        ),
        // A function of a type hands one out, so whoever has the type, or
        // calls another of its functions, can.
        ("a/src/wrap.rs", "pub struct Wrap;\n"),
        (
            "a/src/wrapped.rs",
            "use crate::port::Port;\nuse crate::wrap::Wrap;\n\nimpl Wrap {\n    pub fn port(&mut self) -> &mut dyn Port {\n        todo!()\n    }\n\n    pub fn make() -> Self {\n        Self\n    }\n}\n",
        ),
        (
            "a/src/near.rs",
            "use crate::port::Port;\n\npub fn plain() {}\n\npub fn has(_: &dyn Port) {}\n",
        ),
        // Names a neighbour of the trait, and a module that imports it.
        (
            "a/src/apart.rs",
            "use crate::near;\nuse crate::port::PLAIN;\n\npub fn apart(q: &mut Q) -> u64 {\n    near::plain();\n    q.ask() + PLAIN\n}\n\npub struct Q;\n",
        ),
    ]
    .map(|(p, t)| (p, t.to_string()))
    .to_vec();
    let user = |body: &str| {
        let mut f = files.clone();
        f[2].1.push_str("pub mod user;\n");
        f.push(("a/src/user.rs", body.to_string()));
        f
    };
    let whole = |files: &Files| -> Vec<String> {
        let c = issued(files, &[("a/src/real.rs", "<impl Port for Real>::ask")]);
        let whole = c.places.into_iter().filter(|p| p.sites.is_empty());
        whole.map(|p| p.path).collect()
    };

    assert_eq!(whole(&files), ["a/src/far.rs"]);
    for body in [
        "use crate::wrap::Wrap;\n\npub fn user(w: &mut Wrap) -> u64 {\n    w.port().ask()\n}\n",
        "pub fn user() -> u64 {\n    crate::wrap::Wrap::make().port().ask()\n}\n",
        // Has the trait in scope and nothing else of it: what `q` is, the
        // graph cannot say.
        "use crate::port::Port;\n\npub fn user(q: &mut Q) -> u64 {\n    q.ask()\n}\n\npub struct Q;\n",
    ] {
        assert_eq!(
            whole(&user(body)),
            ["a/src/far.rs", "a/src/user.rs"],
            "{body}"
        );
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

    // Second read, S7 and S9: a file the list does not name is no evidence,
    // and one that only the submitted tree has, one that is a link and one
    // that may be run now are differences.
    let mut full = good(&c);
    full.bounds.push(Bound::parse(&measured()).unwrap());
    std::fs::write(dir.join("h"), full.render()).unwrap();
    std::fs::write(dir.join("sent/run.txt"), RUN).unwrap();
    std::fs::write(dir.join("sent/worlds.txt"), WORLDS).unwrap();
    let (code, said) = run(&honest);
    assert_eq!(code, Some(1));
    assert!(said.contains("evidence run.txt is not a file"), "{said}");
    let list = std::fs::read_to_string(dir.join("sent.list")).unwrap();
    std::fs::write(
        dir.join("sent.list"),
        format!("{list}run.txt\nworlds.txt\n"),
    )
    .unwrap();
    let (code, said) = run(&honest);
    assert_eq!(code, Some(1));
    assert!(
        said.contains("wrong: run.txt differs in more than"),
        "{said}"
    );
    for p in ["run.txt", "worlds.txt"] {
        full.also
            .push((p.into(), "it is what the bound was read from".into()));
    }
    std::fs::write(dir.join("h"), full.render()).unwrap();
    let (code, said) = run(&honest);
    assert_eq!(code, Some(0), "{said}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let main = dir.join("sent/b/src/main.rs");
        std::fs::set_permissions(&main, std::fs::Permissions::from_mode(0o755)).unwrap();
        let (code, said) = run(&honest);
        assert_eq!(code, Some(1));
        assert!(
            said.contains("wrong: b/src/main.rs differs in more"),
            "{said}"
        );
        std::fs::remove_file(&main).unwrap();
        symlink(dir.join("base/b/src/main.rs"), &main).unwrap();
        let (code, said) = run(&honest);
        assert_eq!(code, Some(1));
        assert!(
            said.contains("wrong: b/src/main.rs differs in more"),
            "{said}"
        );
        std::fs::remove_file(&main).unwrap();
        std::fs::write(&main, MAIN).unwrap();
        assert_eq!(run(&honest).0, Some(0));
    }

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
    // What a report leaves open is printed though it stands.
    let open = measured()
        .replace("6/200", "170/200")
        .replace("cause question\n", "cause instrument\n")
        .replace("redesign question", "redesign instrument");
    let (code, said) = bound(open);
    assert_eq!(code, Some(0), "{said}");
    assert!(
        said.contains("  open: its instrument cries in 170 of 200"),
        "{said}"
    );
    // Nothing over the limit is read.
    let big = std::fs::File::create(dir.join("base/big.txt")).unwrap();
    big.set_len(om_contract::MAX_EVIDENCE + 1).unwrap();
    for (path, digest) in [
        ("../outside.txt", sha(RUN)),
        ("/dev/null", sha("")),
        ("none.txt", sha("")),
        ("big.txt", sha("")),
        #[cfg(unix)]
        ("link.txt", sha(RUN)),
    ] {
        let text = measured().replace(
            &format!("{} run.txt", sha(RUN)),
            &format!("{digest} {path}"),
        );
        let (code, said) = bound(text);
        assert_eq!(code, Some(1), "{path}: {said}");
        let why = if path == "none.txt" {
            "empty"
        } else {
            "not a file of"
        };
        assert!(
            said.contains(&format!("evidence {path} is {why}")),
            "{said}"
        );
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
    let c = issued(&tree(), &[PUSH]);
    let mut h = good(&c);
    h.bounds = vec![b; 40];
    let reads = std::cell::Cell::new(0);
    let sent = |p: &str| {
        reads.set(reads.get() + usize::from(p == "run.txt"));
        evidence(p).or_else(|| read(&tree(), p))
    };
    let v = check_handback(&c, &h, &|p| read(&tree(), p), &sent, &Seen::default());
    assert!(!v.wrong.iter().any(|w| w.starts_with("bound")), "{v:?}");
    assert_eq!(reads.get(), 1);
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
        '\u{3164}', '\u{200b}', '\u{202e}', '\u{2028}', '\u{feff}', '\u{2066}', '\u{ad}', '\u{85}',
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

/// A tree of this file with its graph.
struct Held(Files, LinkedCode, BTreeSet<String>);

fn held(files: Files) -> Held {
    let paths = files.iter().map(|(p, _)| p.to_string()).collect();
    let code = build(&files);
    Held(files, code, paths)
}

impl Tree for Held {
    fn code(&self) -> &LinkedCode {
        &self.1
    }
    fn paths(&self) -> &BTreeSet<String> {
        &self.2
    }
    fn read(&self, path: &str) -> Option<Vec<u8>> {
        read(&self.0, path)
    }
    fn runs(&self, path: &str) -> Option<bool> {
        read(&self.0, path).map(|_| false)
    }
}

const ROUND: (&str, &str) = ("a/src/unit.rs", "round");

/// `round` changed, as the first of two siblings changes it.
fn rounded() -> Files {
    with(tree(), ROUND.0, "x - x % 2", "x - x % 4")
}

#[test]
fn the_contract_grows_with_what_was_changed() {
    let base = build(&tree());
    // Whole files were given and no symbol: nothing is tied to nothing.
    let none = issue(&base, &ask(&[])).unwrap();
    assert!(none.places.is_empty() && none.touched.is_empty());
    assert_eq!(Contract::parse(&none.render()).unwrap(), none);
    let did = moved(&base, &build(&rounded()));
    let grown = issue_over(&base, &ask(&[]), &did).unwrap();
    assert_eq!(grown, issue(&base, &ask(&[ROUND])).unwrap());
    assert_eq!(
        shape(&grown),
        [
            (Side::Caller, "a/src/pool.rs", "-", vec![1]),
            (Side::Caller, "a/src/pool.rs", "<impl Pool>::push", vec![9]),
        ]
    );
    // What stands inside a named symbol names nothing new, and what did not
    // change is not asked for.
    let same = issue_over(&base, &ask(&[ROUND]), &did).unwrap();
    assert_eq!(same, grown);
    let of = [("a/src/pool.rs".to_string(), "<impl Pool>".to_string())];
    let whole = Ask {
        touched: of.to_vec(),
        ..ask(&[])
    };
    let push = [(PUSH.0.to_string(), PUSH.1.to_string())];
    assert_eq!(
        issue_over(&base, &whole, &push).unwrap(),
        issue(&base, &whole).unwrap()
    );

    // A handback of the contract that names nothing: nothing changed needs a
    // bound, and any change answers it, a document's too.
    let (was, h) = (held(tree()), |c: &Contract| Handback {
        contract: c.digest(),
        places: vec![],
        context: vec![(Taken::Uses, "the count is read as it was".into())],
        also: vec![],
        untouched: vec![],
        bounds: vec![],
    });
    let (v, _) = check_trees(&none, &h(&none), &was, &held(tree())).unwrap();
    refused(&v, "no bound says why");
    let toml = held(with(tree(), "Cargo.toml", "\"b\"", "\"b\" "));
    let mut said = h(&none);
    said.also = vec![("Cargo.toml".into(), "a space for the reader".into())];
    let (v, seen) = check_trees(&none, &said, &was, &toml).unwrap();
    assert!(v.wrong.is_empty(), "{v:?}");
    assert_eq!(seen.also, ["Cargo.toml"]);
    // And a changed symbol is still one whose neighbourhood was never read.
    let (v, _) = check_trees(&none, &h(&none), &was, &held(rounded())).unwrap();
    refused(&v, "ask for the contract again");
}

#[test]
fn what_a_sibling_changes_under_an_answer_is_a_crossing() {
    let (base, own) = (held(tree()), held(rounded()));
    let c = issue(&base.1, &ask(&[ROUND])).unwrap();
    let cross = |merged: Files| crossings(&c, &base, &own, &held(merged)).unwrap();
    // The merge is this submission alone, or changes what is tied to nothing.
    assert_eq!(cross(rounded()), []);
    assert_eq!(
        cross(with(rounded(), "b/src/main.rs", "\"b\"", "\"c\"")),
        []
    );
    let idle = with(rounded(), ROUND.0, "    7", "    8");
    assert_eq!(cross(idle), [], "a neighbour in the same file is no place");
    // The caller this handback left standing is another one now.
    let push = with(
        rounded(),
        PUSH.0,
        "self.sum += round(x)",
        "self.sum -= round(x)",
    );
    assert_eq!(cross(push), [Crossing::Moved { place: 2 }]);
    // Outside every symbol, the line of the site; a line beside it is not it.
    let used = with(
        rounded(),
        PUSH.0,
        "use crate::unit::round;",
        "use crate::unit::{idle, round};",
    );
    assert_eq!(cross(used), [Crossing::Moved { place: 1 }]);
    let beside = with(
        rounded(),
        PUSH.0,
        "use crate::unit::round;",
        "use crate::unit::round;\nuse std::fmt;",
    );
    assert_eq!(cross(beside), []);
    // A caller a sibling wrote, that no tree of this subagent ever held.
    let calls = "pub fn apart(v: &mut Vec<u64>) {\n    v.push(a::unit::round(5));\n}\n";
    let mut added = rounded();
    added
        .iter_mut()
        .find(|f| f.0 == "b/src/apart.rs")
        .unwrap()
        .1 = calls.into();
    assert_eq!(
        cross(added.clone()),
        [Crossing::Added {
            side: Side::Caller,
            path: "b/src/apart.rs".into(),
            within: "apart".into()
        }]
    );
    // The same caller of a function this change took away.
    let gone = with(
        tree(),
        ROUND.0,
        "pub fn round(x: u64) -> u64 {\n    x - x % 2\n}\n",
        "",
    );
    for f in &mut added {
        if f.0 == ROUND.0 {
            f.1 = read(&gone, ROUND.0)
                .map(|b| String::from_utf8(b).unwrap())
                .unwrap();
        }
    }
    let was = held(gone);
    let found = crossings(&c, &base, &was, &held(added)).unwrap();
    assert_eq!(
        found,
        [Crossing::Gone {
            path: "b/src/apart.rs".into(),
            name: "round".into()
        }]
    );
}

#[test]
fn a_whole_file_and_a_dependency_cross_too() {
    // `push` is tied to two whole files and leans on `round`.
    let own = held(with(tree(), PUSH.0, "+= round(x)", "+= round(x) + 1"));
    let (base, c) = (held(tree()), issued(&tree(), &[PUSH]));
    let merged = |path: &str, from: &str, to: &str| {
        let both = with(own.0.clone(), path, from, to);
        crossings(&c, &base, &own, &held(both)).unwrap()
    };
    let at = |n| [Crossing::Moved { place: n }];
    assert_eq!(merged("b/src/chain.rs", "p.push(4)", "p.push(6)"), at(1));
    assert_eq!(merged("b/src/user.rs", "sum: 0", "sum: 2"), at(2));
    assert_eq!(merged(ROUND.0, "x - x % 2", "x"), at(3));
    assert_eq!(merged(ROUND.0, "    7", "    9"), []);
}

/// Review of 2026-12-25, 9: a place that holds other symbols has crossed when
/// one of them changed on the line of its site, and not when one changed
/// elsewhere in it.
#[test]
fn a_change_inside_a_place_crosses_on_its_own_line_alone() {
    let user = "b/src/user.rs";
    let more = "\npub trait Extra {\n    fn zero(&self) -> u64;\n    fn far(&self) -> u64;\n}\n\nimpl Extra for Pool { fn zero(&self) -> u64 { 0 }\n    fn far(&self) -> u64 {\n        1\n    }\n}\n";
    let base = with(tree(), user, USER, &format!("{USER}{more}"));
    let own = with(
        base.clone(),
        PUSH.0,
        "pub sum: u64,",
        "pub sum: u64,\n    pub n: u64,",
    );
    let c = issued(&base, &[(PUSH.0, "Pool")]);
    let at = c
        .places
        .iter()
        .position(|p| p.path == user && p.within.starts_with("<impl"));
    let at = at.unwrap_or_else(|| panic!("{c:?}"));
    assert!(!c.places[at].within.contains("::zero"), "{c:?}");
    let crossed = |from: &str, to: &str| {
        let both = held(with(own.clone(), user, from, to));
        let found = crossings(&c, &held(base.clone()), &held(own.clone()), &both).unwrap();
        let place = u32::try_from(at + 1).unwrap();
        found.contains(&Crossing::Moved { place })
    };
    assert!(crossed("{ 0 }", "{ 2 }"));
    assert!(!crossed("        1\n", "        2\n"));
}
