//! The handback judge, on a contract and two trees written by hand.
//!
//! Provenance: written in this repository for the crate audit, 2026-12-29; a
//! part is moved from the contract tests of `om-code` (packet WHY-1). No
//! source carried.

use crate::evidence;
use crate::fixtures::measured;
use om_contract::{
    check_handback, is_a_reason, site_lines_differ, writes, Answer, Bound, Contract, Handback,
    Place, Seen, Side, Site, Taken, Verdict,
};
use om_ir::digest::Digest32;
use std::cell::RefCell;

const A: &str =
    "use crate::d::round;\n\npub fn push(x: u64) -> u64 {\n    round(x)\n}\n\npub fn idle() {}\n";
const B: &str = "use crate::a;\n\nfn through() {\n    p.push(4);\n}\n";
const C: &str = "use crate::a::push;\n\nfn fill() {\n    push(3);\n}\n";
const D: &str = "pub fn round(x: u64) -> u64 {\n    x - x % 2\n}\n";
const BASE: [(&str, &str); 4] = [("a.rs", A), ("b.rs", B), ("c.rs", C), ("d.rs", D)];
const WHY: &str = "it adds and asks nothing of parity";

type Files<'a> = &'a [(&'a str, &'a str)];

fn read(files: Files<'_>, path: &str) -> Option<Vec<u8>> {
    let f = files.iter().find(|f| f.0 == path)?;
    Some(f.1.as_bytes().to_vec())
}

/// The base tree with one file written anew.
fn with<'a>(path: &'a str, text: &'a str) -> Vec<(&'a str, &'a str)> {
    let mut files = BASE.to_vec();
    files.retain(|f| f.0 != path);
    files.push((path, text));
    files
}

/// The spot where `what` first stands in `text`.
fn site(text: &str, what: &str) -> Site {
    let start = text.find(what).unwrap();
    let line = 1 + text[..start].matches('\n').count();
    let small = |n: usize| u32::try_from(n).unwrap();
    Site {
        line: small(line),
        start: small(start),
        end: small(start + what.len()),
    }
}

fn place(side: Side, path: &str, within: &str, sites: Vec<Site>) -> Place {
    Place {
        side,
        class: "use".into(),
        path: path.into(),
        within: within.into(),
        sites,
        writes: Vec::new(),
    }
}

/// The dependency's site is the whole definition, as `text` has it.
fn leans_on(text: &str) -> Place {
    let all = site(text, text.trim_end());
    place(Side::Dependency, "d.rs", "round", vec![all])
}

/// `push` is to change: a whole file and a function call it, and it leans on
/// `round`.
pub fn contract() -> Contract {
    let mut whole = place(Side::Caller, "b.rs", "-", Vec::new());
    whole.class = "file".into();
    whole.writes = vec!["push".into()];
    Contract {
        packet: "T-1".into(),
        base: "c0".into(),
        graph: Digest32([7; 32]),
        may_leave: 0,
        unresolved: 2,
        untied: 1,
        touched: vec![("a.rs".into(), "push".into())],
        places: vec![
            whole,
            place(Side::Caller, "c.rs", "fill", vec![site(C, "push(3)")]),
            leans_on(D),
        ],
        context: vec!["R-050".into()],
    }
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
            holds("p.push(4);", WHY),
            holds("push(3);", "as 1"),
            holds("x - x % 2", "push no longer calls it"),
        ],
        context: vec![(Taken::Uses, "the measured drift is why".into())],
        also: Vec::new(),
        untouched: Vec::new(),
        bounds: Vec::new(),
    }
}

/// `push` changed, as the graphs see it.
fn pushed() -> Seen {
    Seen {
        moved: vec![("a.rs".into(), "push".into())],
        ..Seen::default()
    }
}

fn sent() -> Vec<(&'static str, &'static str)> {
    let text =
        "use crate::d::round;\n\npub fn push(x: u64) -> u64 {\n    x\n}\n\npub fn idle() {}\n";
    with("a.rs", text)
}

fn check(c: &Contract, h: &Handback, sent: Files<'_>, seen: &Seen) -> Verdict {
    check_handback(c, h, &|p| read(&BASE, p), &|p| read(sent, p), seen)
}

/// What is said of the good handback after an edit of it.
fn said(edit: impl FnOnce(&mut Handback)) -> Vec<String> {
    let c = contract();
    let mut h = good(&c);
    edit(&mut h);
    check(&c, &h, &sent(), &pushed()).wrong
}

fn one(wrong: &[String], words: &str) {
    assert!(
        wrong.len() == 1 && wrong[0].contains(words),
        "{wrong:?} is not one finding that says {words:?}"
    );
}

#[test]
fn a_good_handback_is_taken() {
    let c = contract();
    let v = check(&c, &good(&c), &sent(), &pushed());
    assert_eq!(
        v,
        Verdict {
            held: 3,
            reasons: 2,
            ..Verdict::default()
        }
    );
}

#[test]
fn each_answer_left_out_or_wrong_is_named() {
    one(
        &said(|h| h.contract = Digest32([0; 32])),
        "another contract",
    );
    one(
        &said(|h| {
            h.places.pop();
        }),
        "3 places were issued and 2 answered",
    );
    one(
        &said(|h| h.context.clear()),
        "1 context nodes were issued and 0 answered",
    );
    one(
        &said(|h| h.context[0].1 = "used".into()),
        "context 1: `used` is no reason",
    );
    one(
        &said(|h| h.places[1] = Answer::Changed),
        "place 2 (caller c.rs fill) is said to be changed and it is not",
    );
    let unread = |why: &str| {
        let because = why.to_string();
        said(|h| h.places[1] = Answer::Unread { because })
    };
    one(
        &unread("no time was left"),
        "1 places were left unread and 0 may be",
    );
    assert!(unread("time")[0].contains("`time` is no reason"));
    let mut c = contract();
    c.may_leave = 1;
    let mut h = good(&c);
    h.places[1] = Answer::Unread {
        because: "no time was left".into(),
    };
    let v = check(&c, &h, &sent(), &pushed());
    assert_eq!((v.wrong, v.unread, v.held), (vec![], 1, 2));
    for (n, answer, words) in [
        (
            0,
            holds("push(4);", WHY),
            "not a whole line of it that writes push",
        ),
        (0, holds("fn through() {", WHY), "that writes push"),
        (1, holds("push(9);", "as 1"), "not the whole of line 4"),
        (2, holds("pub fn round(x: u64) -> u64 {", WHY), "place 1's"),
        (0, holds("p.push(4);", "-"), "`-` is no reason"),
        (
            2,
            holds("x - x % 2", "as 2"),
            "place 2 is not an earlier one",
        ),
        (2, holds("x - x % 2", WHY), "say `because as 1`"),
    ] {
        let wrong = said(|h| h.places[n] = answer);
        assert!(
            wrong.iter().any(|w| w.contains(words)),
            "{wrong:?}: {words}"
        );
    }
    let two = |n: usize, say: &str| {
        said(|h| {
            h.places[n] = Answer::Holds {
                quotes: vec![say.into(); 2],
                because: "the value is only passed on".into(),
            }
        })
    };
    one(&two(1, "push(3);"), "it has 1 sites and 2 quotes");
    one(&two(2, "x - x % 2"), "one line of it is to be quoted");
    one(
        &said(|h| h.places[2] = holds("pub fn round(x: u64) -> u64 {", "it rounds as before")),
        "or only names it",
    );
}

/// Eight characters are counted without the white space between them.
#[test]
fn a_thin_line_is_thin() {
    let say = |line: &str, quote: &str| {
        let d =
            format!("pub fn round(x: u64) -> u64 {{\n    let longer_one = x;\n    {line}\n}}\n");
        let mut c = contract();
        c.places[2] = leans_on(&d);
        let mut h = good(&c);
        h.places[2] = holds(quote, "push no longer calls it");
        let base = with("d.rs", &d);
        let v = check_handback(&c, &h, &|p| read(&base, p), &|p| read(&base, p), &pushed());
        v.wrong
    };
    one(
        &say("x   - y_long", "x - y_long"),
        "is not a whole line of it",
    );
    one(
        &say("x   -   y", "x   -   y"),
        "a line of under 8 characters",
    );
    assert_eq!(say("x - 123456", "x - 123456"), [""; 0]);
    one(&say("x - 12345", "x - 12345"), "under 8 characters");
}

/// A line that holds a tab or a character nobody sees can be quoted, with or
/// without them.
#[test]
fn a_line_with_a_tab_inside_can_be_quoted() {
    let d = "pub fn round(x: u64) -> u64 {\n    x -\tx % 2 // no\u{200b}te\n}\n";
    let base = with("d.rs", d);
    let mut c = contract();
    c.places[2] = leans_on(d);
    let say = |quote: &str| {
        let mut h = good(&c);
        h.places[2] = holds(quote, "push no longer calls it");
        let h = Handback::parse(&h.render()).map_err(|e| e.to_string())?;
        let v = check_handback(&c, &h, &|p| read(&base, p), &|p| read(&base, p), &pushed());
        Ok::<_, String>(v.wrong.iter().filter(|w| w.starts_with("place 3")).count())
    };
    assert_eq!(say("x -\tx % 2 // note"), Ok(0));
    assert_eq!(say("x - x % 2 // note"), Ok(0));
    assert_eq!(say("x -x % 2 // note"), Ok(1));
    assert!(say("x -\tx % 2 // no\u{200b}te")
        .unwrap_err()
        .contains("needs plain text"));
}

#[test]
fn what_was_to_change_and_did_not_is_said() {
    let c = contract();
    let h = good(&c);
    let still = check(&c, &h, &BASE, &Seen::default());
    assert_eq!(still.wrong.len(), 2, "{:?}", still.wrong);
    assert!(still.wrong[0].contains("a.rs push was to be changed and was not"));
    assert!(still.wrong[1].contains("no bound says why"));
    assert_eq!(still.untouched, [("a.rs".to_string(), "push".to_string())]);
    let line = |why: &str| ("a.rs".to_string(), "push".to_string(), why.to_string());
    let mut h = h;
    h.untouched = vec![line("fine")];
    h.bounds = vec![Bound::parse(&measured()).unwrap()];
    let with_bound = |h: &Handback| {
        let sent = |p: &str| evidence(p).or_else(|| read(&BASE, p));
        check_handback(&c, h, &|p| read(&BASE, p), &sent, &Seen::default()).wrong
    };
    one(&with_bound(&h), "untouched a.rs push: `fine` is no reason");
    h.untouched = vec![line("it was right already"); 2];
    one(&with_bound(&h), "said twice");
    // One line, of a symbol that did change, is not one said twice.
    h.untouched = vec![line("it was right already")];
    let moved = Seen {
        moved: vec![("a.rs".to_string(), "push".to_string())],
        ..Seen::default()
    };
    let sent = |p: &str| evidence(p).or_else(|| read(&BASE, p));
    let v = check_handback(&c, &h, &|p| read(&BASE, p), &sent, &moved);
    one(&v.wrong, "it did change, or was not to be");
    h.untouched.truncate(1);
    assert_eq!(with_bound(&h), [""; 0]);
    let of_a_changed_one = said(|h| h.untouched = vec![line("it was right already")]);
    assert!(of_a_changed_one[0].contains("it did change, or was not to be"));
    // A comment alone is a change, and the verdict says it was no more.
    let noted = Seen {
        reworded: vec![("a.rs".into(), "push".into())],
        ..Seen::default()
    };
    let v = check(&c, &good(&c), &BASE, &noted);
    assert_eq!(v.wrong, [""; 0]);
    assert_eq!(v.reworded, [("a.rs".to_string(), "push".to_string())]);
}

#[test]
fn whatever_else_differs_is_said() {
    let moved = Seen {
        moved: vec![
            ("a.rs".into(), "push".into()),
            ("a.rs".into(), "idle".into()),
        ],
        ..Seen::default()
    };
    let c = contract();
    one(
        &check(&c, &good(&c), &sent(), &moved).wrong,
        "a.rs idle changed and is not in the contract",
    );
    let seen = Seen {
        also: vec!["y.toml".into(), "x.sh".into()],
        reworded: vec![("z.rs".into(), "other".into())],
        ..pushed()
    };
    let why = "it is what the change needs";
    let say = |also: &[(&str, &str)]| {
        let mut h = good(&c);
        h.also = also.iter().map(|a| (a.0.into(), a.1.into())).collect();
        check(&c, &h, &sent(), &seen).wrong
    };
    let all = [("x.sh", why), ("y.toml", why), ("z.rs", why)];
    assert_eq!(say(&all), [""; 0]);
    one(&say(&all[..2]), "z.rs differs in more than the touched");
    let more = [all[0], all[1], all[2], ("zz", why)];
    one(&say(&more), "also zz: nothing differs there");
    one(&say(&[all[1], all[0], all[2]]), "not in the order");
    one(
        &say(&[("x.sh", "small"), all[1], all[2]]),
        "also x.sh: `small` is no reason",
    );
}

/// The evidence of a bound is read from the tree that is handed back, and each
/// file of either tree once, however much rests on it.
#[test]
fn each_file_is_read_once() {
    let mut c = contract();
    c.places.extend(c.places.clone());
    let mut h = good(&c);
    h.places.extend([
        holds("p.push(4);", "as 1"),
        holds("push(3);", "as 1"),
        holds("x - x % 2", "as 3"),
    ]);
    h.bounds = vec![Bound::parse(&measured()).unwrap(); 40];
    let reads: RefCell<Vec<String>> = RefCell::default();
    let tree = |of: &str, p: &str| {
        reads.borrow_mut().push(format!("{of} {p}"));
        evidence(p)
            .filter(|_| of == "sent")
            .or_else(|| read(&sent(), p))
    };
    let v = check_handback(
        &c,
        &h,
        &|p| tree("base", p),
        &|p| tree("sent", p),
        &pushed(),
    );
    assert!(v.wrong.is_empty(), "{v:?}");
    let mut reads = reads.into_inner();
    let count = reads.len();
    reads.sort();
    reads.dedup();
    assert_eq!(reads.len(), count, "{reads:?}");
    // The evidence is there in one tree and not in the other.
    let gone = check_handback(&c, &h, &|p| evidence(p), &|p| read(&sent(), p), &pushed());
    assert!(gone
        .wrong
        .iter()
        .any(|w| w.contains("run.txt is not a file")));
}

/// The fault of a contract or a base tree that do not fit is not the
/// subagent's, and no line of its is held against a file that is not there.
#[test]
fn a_file_the_base_tree_does_not_give_is_the_orchestrators_fault() {
    let mut c = contract();
    c.places.push(c.places[1].clone());
    let mut h = good(&c);
    h.places.push(holds("push(3);", "as 1"));
    let base = |p: &str| read(&BASE, p).filter(|_| p != "c.rs");
    let v = check_handback(&c, &h, &base, &|p| read(&sent(), p), &pushed());
    one(&v.wrong, "c.rs: the base tree does not give it");
    assert_eq!(v.held, 4);
}

#[test]
fn a_name_is_written_as_a_word_of_its_own() {
    assert!(writes("p.push(4);", "push"));
    assert!(writes("push", "push"));
    for line in ["pushed(4)", "do_push()", "push_all()", "", "a.pus"] {
        assert!(!writes(line, "push"), "{line}");
    }
    assert!(!writes("p.push(4);", ""));
    assert!(!writes("", ""));
    assert!(is_a_reason("one two three"));
    assert!(!is_a_reason("one two 3 4"));
}

#[test]
fn a_site_line_differs_by_its_count() {
    let p = place(Side::Caller, "c.rs", "-", vec![site(C, "push(3)")]);
    let base = C.as_bytes();
    let twice = C.replace("    push(3);\n", "    push(3);\n    push(3);\n");
    let moved = C.replace("fn fill", "fn pour");
    assert!(!site_lines_differ(&p, base, base, moved.as_bytes()));
    assert!(site_lines_differ(&p, base, base, twice.as_bytes()));
    assert!(site_lines_differ(&p, base, b"", base));
}

/// Three words with a letter are a reason, wherever one is asked for.
#[test]
fn a_reason_of_three_words_is_taken_everywhere() {
    let mut c = contract();
    c.may_leave = 1;
    let mut h = good(&c);
    let because = "one two three".to_string();
    h.places[0] = holds("p.push(4);", &because);
    h.places[1] = Answer::Unread {
        because: because.clone(),
    };
    h.context[0].1 = because.clone();
    h.also = vec![("x.sh".into(), because.clone())];
    let seen = Seen {
        also: vec!["x.sh".into()],
        ..pushed()
    };
    assert_eq!(check(&c, &h, &sent(), &seen).wrong, [""; 0]);
    let c = contract();
    let mut h = good(&c);
    h.untouched = vec![("a.rs".into(), "push".into(), because)];
    h.bounds = vec![Bound::parse(&measured()).unwrap()];
    let sent = |p: &str| evidence(p).or_else(|| read(&BASE, p));
    let v = check_handback(&c, &h, &|p| read(&BASE, p), &sent, &Seen::default());
    assert_eq!(v.wrong, [""; 0]);
}

/// The path and the name both say which symbol is meant.
#[test]
fn a_symbol_is_known_by_its_path_and_its_name() {
    let pair = |path: &str, name: &str| (path.to_string(), name.to_string());
    let mut c = contract();
    c.touched = vec![pair("a.rs", "push"), pair("b.rs", "push")];
    let mut h = good(&c);
    let v = check(&c, &h, &sent(), &pushed());
    one(&v.wrong, "b.rs push was to be changed and was not");
    assert_eq!(v.untouched, [pair("b.rs", "push")]);
    assert_eq!(v.reworded, []);
    let line = |path: &str, name: &str| {
        let why = "it was right already".to_string();
        (path.to_string(), name.to_string(), why)
    };
    h.untouched = vec![line("b.rs", "push")];
    assert_eq!(check(&c, &h, &sent(), &pushed()).wrong, [""; 0]);
    for (path, name) in [("b.rs", "through"), ("c.rs", "push")] {
        h.untouched = vec![line(path, name)];
        let wrong = check(&c, &h, &sent(), &pushed()).wrong;
        assert_eq!(wrong.len(), 2, "{wrong:?}");
        assert!(wrong[0].contains("b.rs push was to be changed"));
        assert!(wrong[1].contains("was not to be"));
    }
    h.untouched = vec![line("b.rs", "push"), line("b.rs", "through")];
    let wrong = check(&c, &h, &sent(), &pushed()).wrong;
    one(&wrong, "untouched b.rs through");
}

/// A contract that names nothing to change is answered by any change.
#[test]
fn a_contract_with_nothing_named_is_answered_by_any_change() {
    let mut c = contract();
    c.touched.clear();
    let mut h = good(&c);
    let none = check(&c, &h, &BASE, &Seen::default()).wrong;
    one(&none, "no bound says why");
    h.also = vec![("x.sh".into(), WHY.into())];
    let seen = Seen {
        also: vec!["x.sh".into()],
        ..Seen::default()
    };
    assert_eq!(check(&c, &h, &BASE, &seen).wrong, [""; 0]);
}

/// Whether a place is as it was is seen in its file, in its own lines, or by
/// the graphs, as it is a whole file, stands outside every symbol, or in one.
#[test]
fn a_place_that_changed_is_known_by_what_it_is() {
    // The answer to place `n`, with `path` as `now` in the tree handed back.
    let judge = |c: &Contract, n: usize, a: &Answer, path: &str, now: &str, moved: &[&str]| {
        let mut h = good(c);
        h.places[n] = a.clone();
        h.also = vec![(path.into(), WHY.into())];
        let mut seen = pushed();
        seen.also = vec![path.into()];
        let names = moved.iter().map(|m| (path.to_string(), m.to_string()));
        seen.moved.extend(names);
        check(c, &h, &with(path, now), &seen)
    };
    let changed = Answer::Changed;
    // A whole file: any byte of it. It may hold still, with its quote there.
    let c = contract();
    let b = B.replace("use crate::a;", "use crate::a as b;");
    let v = judge(&c, 0, &changed, "b.rs", &b, &[]);
    one(&v.wrong, "place 1 is not an earlier one with a reason");
    assert_eq!((v.changed, v.held), (1, 2));
    let quote = holds("p.push(4);", WHY);
    assert_eq!(judge(&c, 0, &quote, "b.rs", &b, &[]).wrong, [""; 0]);
    // Outside every symbol: its own lines, by their count.
    let mut c = contract();
    c.places[1] = place(Side::Caller, "c.rs", "-", vec![site(C, "crate::a::push")]);
    let quote = holds("use crate::a::push;", "the path is the same");
    let gone = C.replace("use crate::a::push;", "use crate::a::pull;");
    let more = C.replace("fn fill", "use crate::a::push;\nfn fill");
    assert_eq!(judge(&c, 1, &changed, "c.rs", &gone, &[]).wrong, [""; 0]);
    let v = judge(&c, 1, &quote, "c.rs", &gone, &[]);
    one(&v.wrong, "said to hold as it was and it changed");
    for same in [C, &more] {
        assert_eq!(judge(&c, 1, &quote, "c.rs", same, &[]).wrong, [""; 0]);
        let v = judge(&c, 1, &changed, "c.rs", same, &[]);
        one(&v.wrong, "said to be changed and it is not");
    }
    // Moved into a module, it no longer stands for the top of the file.
    let inside = format!("{gone}mod tests {{\n    use crate::a::push;\n}}\n");
    assert_eq!(judge(&c, 1, &changed, "c.rs", &inside, &[]).wrong, [""; 0]);
    let v = judge(&c, 1, &quote, "c.rs", &inside, &[]);
    one(&v.wrong, "said to hold as it was and it changed");
    // In a symbol: the graphs, though the line of the site is still there.
    let mut c = contract();
    c.touched.push(("c.rs".into(), "fill".into()));
    let more = C.replace("push(3);", "push(3);\n    push(5);");
    let v = judge(&c, 1, &changed, "c.rs", &more, &["fill"]);
    assert_eq!((v.wrong, v.changed), (vec![], 1));
    let quote = holds("push(3);", "as 1");
    let v = judge(&c, 1, &quote, "c.rs", &more, &["fill"]);
    one(&v.wrong, "said to hold as it was and it changed");
    // In one that holds others: when one of those changed, its own lines.
    c.touched[1].1 = "fill::deep".into();
    let v = judge(&c, 1, &quote, "c.rs", &more, &["fill::deep"]);
    assert_eq!(v.wrong, [""; 0]);
    let other = C.replace("push(3);", "push(4);");
    let v = judge(&c, 1, &changed, "c.rs", &other, &["fill::deep"]);
    assert_eq!(v.wrong, [""; 0]);
}

/// The line that is quoted is one that says something of the place.
#[test]
fn a_quote_is_a_line_that_cannot_be_guessed() {
    // Place `n` of a contract whose file `path` is `text`.
    let judge = |p: Place, n: usize, text: &str, quote: &str| {
        let path = p.path.clone();
        let mut c = contract();
        c.places[n] = p;
        let mut h = good(&c);
        h.places[n] = holds(quote, WHY);
        let base = with(&path, text);
        let mut now = sent();
        now.retain(|f| f.0 != path);
        now.push((&path, text));
        let v = check_handback(&c, &h, &|p| read(&base, p), &|p| read(&now, p), &pushed());
        let about = format!("place {} ", n + 1);
        let of_it: Vec<String> = v
            .wrong
            .into_iter()
            .filter(|w| w.starts_with(&about))
            .collect();
        of_it
    };
    // A definition: code without its name, where there is some.
    let d = "#[must_use]\n// a note on parity\npub fn round(x: u64) -> u64 {\n    x - x % 2\n}\n";
    let definition = |quote: &str| judge(leans_on(d), 2, d, quote);
    let named = |of: &[String]| of.iter().any(|w| w.contains("or only names it"));
    for quote in [
        "// a note on parity",
        "#[must_use]",
        "pub fn round(x: u64) -> u64 {",
    ] {
        assert!(named(&definition(quote)), "{quote}");
    }
    assert!(!named(&definition("x - x % 2")));
    let line = "pub const round: u64 = 2;\n";
    assert!(!named(&judge(leans_on(line), 2, line, line.trim_end())));
    // A whole file: code that writes the name, else a comment that does, else
    // any line of it.
    let whole = |text: &str, quote: &str| judge(contract().places[0].clone(), 0, text, quote);
    let b = "// to push is the task\nfn through() {\n    p.push(4);\n}\n";
    one(&whole(b, "// to push is the task"), "that writes push");
    assert_eq!(whole(b, "p.push(4);"), [""; 0]);
    let b = "// to push is the task\nfn through() {}\n";
    assert_eq!(whole(b, "// to push is the task"), [""; 0]);
    one(&whole(b, "fn through() {}"), "that writes push");
    assert_eq!(whole("fn through() {}\n", "fn through() {}"), [""; 0]);
}
