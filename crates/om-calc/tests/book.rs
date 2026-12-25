//! The workbook end to end: entries in, the book file out and read back.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). The
//! cases follow the examples in the header of `crates/om-ple/bench/calc.py`
//! (PR 230); the values are our own, not taken from any task.

use om_calc::book::{Entry, Kind};
use om_calc::{call, Action, Book};

fn entries(json: &str) -> Vec<Entry> {
    let node = om_json::parse(json.as_bytes()).unwrap();
    node.as_array()
        .unwrap()
        .iter()
        .map(|n| Entry::from_json(n, json.as_bytes()).unwrap())
        .collect()
}

const POST: &str = r#"[
 {"given":"q","value":312.6,"unit":"psf","source":"slab_schedule.csv line 2"},
 {"given":"f","value":"15","unit":"psf","source":"brief section 3"},
 {"given":"s","value":"12","unit":"ft","source":"plan grid"},
 {"line":"P","formula":"(q + f) * s**2","unit":"lb","why":"load on one post"},
 {"line":"Pk","formula":"P","unit":"kip"}
]"#;

#[test]
fn a_load_is_given_computed_rechecked_and_kept() {
    let (book, report) = call("", Action::Run, &entries(POST), &[]).unwrap();
    assert_eq!(
        report,
        "q = 312.6 psf\nf = 15 psf\ns = 12 ft\nP = 47174.4 lb\nPk = 47.1744 kip\n"
    );
    let (_, open) = call(&book, Action::Open, &[], &[]).unwrap();
    assert_eq!(
        open,
        "P: no second route\nPk: no second route\n5 lines, 2 may not be used yet\n"
    );
    let recheck = entries(r#"[{"recheck":"P","formula":"q*s*s + f*s*s"}]"#);
    let (book, report) = call(&book, Action::Run, &recheck, &[]).unwrap();
    assert_eq!(report, "P = agrees\n");
    // Pk is a line of its own and needs its own second route.
    let (_, open) = call(&book, Action::Open, &[], &[]).unwrap();
    assert_eq!(
        open,
        "Pk: no second route\n5 lines, 1 may not be used yet\n"
    );
    let (_, shown) = call(&book, Action::Show, &[], &["P".to_string()]).unwrap();
    assert_eq!(
        shown,
        "P = 47174.4 lb [recomputed] (q + f) * s**2  (load on one post)\n"
    );
    // The book reads back line for line.
    assert_eq!(Book::read(&book).unwrap().names().len(), 5);
}

#[test]
fn a_book_changed_by_hand_is_refused() {
    let (book, _) = call("", Action::Run, &entries(POST), &[]).unwrap();
    let forged = book.replace("\"value\":\"312.6\"", "\"value\":\"300\"");
    assert_ne!(forged, book);
    let why = Book::read(&forged).unwrap_err().0;
    assert!(why.contains("changed by hand"), "{why}");
}

#[test]
fn what_is_refused_and_what_stays() {
    let bad = r#"[
     {"given":"a","value":"2","unit":"m","source":"x"},
     {"line":"b","formula":"a * 9.81","unit":"m"},
     {"line":"c","formula":"a","unit":"m"}
    ]"#;
    let (book, report) = call("", Action::Run, &entries(bad), &[]).unwrap();
    assert!(
        report.contains("refused: b: the bare number 9.81 needs a source"),
        "{report}"
    );
    assert!(!report.contains("c ="));
    assert_eq!(Book::read(&book).unwrap().names(), ["a"]);
    for (json, says) in [
        (r#"[{"given":"g","value":"9.8"}]"#, "has no source"),
        (
            r#"[{"given":"a","value":"1","source":"y"}]"#,
            "already in the workbook",
        ),
        (
            r#"[{"line":"d","formula":"a","unit":"s"}]"#,
            "units do not agree",
        ),
        (r#"[{"recheck":"a","formula":"a"}]"#, "no computed line a"),
    ] {
        let (_, report) = call(&book, Action::Run, &entries(json), &[]).unwrap();
        assert!(report.contains(says), "{json}: {report}");
    }
}

#[test]
fn a_recheck_must_take_another_route_and_agree() {
    let (book, _) = call("", Action::Run, &entries(POST), &[]).unwrap();
    for (json, says) in [
        (
            r#"[{"recheck":"P","formula":"(q+f)*(s**2)"}]"#,
            "same formula again",
        ),
        (r#"[{"recheck":"P","formula":"P * 1"}]"#, "uses P"),
        (
            r#"[{"recheck":"P","formula":"q*s*s"}]"#,
            "P is 47174.4 and its recheck 45014.4 lb",
        ),
        (
            r#"[{"recheck":"P","formula":"q*s*s","within":"0.05"}]"#,
            "needs a `because`",
        ),
    ] {
        let (_, report) = call(&book, Action::Run, &entries(json), &[]).unwrap();
        assert!(report.contains(says), "{json}: {report}");
    }
    let near = entries(
        r#"[{"recheck":"P","formula":"q*s*s","within":"0.05","because":"dead load f is under 5% of q"}]"#,
    );
    let (_, report) = call(&book, Action::Run, &near, &[]).unwrap();
    assert_eq!(report, "P = agrees\n");
}

#[test]
fn steel_and_functions_in_a_book() {
    let json = r#"[
     {"given":"E","value":"200","unit":"GPa","source":"material table"},
     {"given":"I","value":"8.33e-6","unit":"m^4","source":"section table"},
     {"given":"L","value":"6","unit":"m","source":"plan"},
     {"line":"EI","formula":"E*I","unit":"N*m^2"},
     {"line":"Pcr","formula":"pi**2*EI/L**2","unit":"kN","why":"Euler load, pinned ends"},
     {"line":"r","formula":"sqrt(L*L)","unit":"m"}
    ]"#;
    let (book, report) = call("", Action::Run, &entries(json), &[]).unwrap();
    let lines: Vec<&str> = report.lines().collect();
    assert_eq!(lines[3], "EI = 1666000 N*m^2");
    assert!(lines[4].starts_with("Pcr = 456.74"), "{report}");
    assert_eq!(lines[5], "r = 6 m");
    let again = entries(r#"[{"recheck":"Pcr","formula":"(pi/L)**2*E*I"}]"#);
    let (_, report) = call(&book, Action::Run, &again, &[]).unwrap();
    assert_eq!(report, "Pcr = agrees\n");
    assert_eq!(entries(json)[0].kind, Kind::Given);
}
