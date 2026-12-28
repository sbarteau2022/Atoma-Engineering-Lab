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
 {"given":"q","value":250,"unit":"psf","source":"loads.csv line 2"},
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
        "q = 250 psf\nf = 15 psf\ns = 12 ft\nP = 38160 lb\nPk = 38.16 kip\n"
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
        "P = 38160 lb [recomputed] (q + f) * s**2  (load on one post)\n"
    );
    // The book reads back line for line.
    assert_eq!(Book::read(&book).unwrap().names().len(), 5);
}

#[test]
fn a_book_changed_by_hand_is_refused() {
    let (book, _) = call("", Action::Run, &entries(POST), &[]).unwrap();
    let forged = book.replace("\"value\":\"250\"", "\"value\":\"300\"");
    assert_ne!(forged, book);
    let why = Book::read(&forged).unwrap_err().0;
    assert!(why.contains("changed by hand"), "{why}");
}

/// A call that was refused half way is sent again whole.
#[test]
fn what_is_already_entered_the_same_is_not_refused() {
    let (book, _) = call("", Action::Run, &entries(POST), &[]).unwrap();
    let (again, report) = call(&book, Action::Run, &entries(POST), &[]).unwrap();
    assert_eq!(again, book);
    assert!(
        report.starts_with("q: already entered, the same\n"),
        "{report}"
    );
    assert!(
        report.ends_with("Pk: already entered, the same\n"),
        "{report}"
    );
    let other = entries(r#"[{"given":"q","value":251,"unit":"psf","source":"loads.csv line 2"}]"#);
    let (_, report) = call(&book, Action::Run, &other, &[]).unwrap();
    assert!(report.contains("already in the workbook"), "{report}");
}

/// Every fault of a call is named in one report, and what is sound stays: one
/// fault at a time costs a model a whole reply each.
#[test]
fn what_is_refused_and_what_stays() {
    let bad = r#"[
     {"given":"a","value":"2","unit":"m","source":"x"},
     {"line":"b","formula":"a * 9.81","unit":"m"},
     {"line":"b2","formula":"b * 2","unit":"m"},
     {"line":"c","formula":"a","unit":"m"},
     {"line":"d","formula":"a^2","unit":"m^2"}
    ]"#;
    let (book, report) = call("", Action::Run, &entries(bad), &[]).unwrap();
    for says in [
        "refused: b: the bare number 9.81 needs a source",
        "refused: b2: it rests on b, which was refused",
        "c = 2 m\n",
        "refused: d: write a power as **",
        "3 of 5 were not entered; the others stand, so send only those again.\n",
    ] {
        assert!(report.contains(says), "{says}: {report}");
    }
    assert_eq!(Book::read(&book).unwrap().names(), ["a", "c"]);
    // A value that was refused is not worked with under its old value.
    let changed = r#"[
     {"given":"a","value":"3","unit":"m","source":"x"},
     {"line":"twice","formula":"a * 2","unit":"m"},
     {"line":"more","formula":"twice * 2","unit":"m"},
     {"recheck":"c","formula":"(a + a) / 2"},
     {"given":"aa","value":"1","unit":"m","source":"x"}
    ]"#;
    let (after, report) = call(&book, Action::Run, &entries(changed), &[]).unwrap();
    for says in [
        "refused: a: a is already in the workbook",
        "refused: twice: it rests on a, which was refused",
        "refused: more: it rests on twice, which was refused",
        "refused: c: it rests on a, which was refused",
    ] {
        assert!(report.contains(says), "{says}: {report}");
    }
    assert_eq!(Book::read(&after).unwrap().names(), ["a", "c", "aa"]);
    // A second route that was refused leaves its line in the book, and what
    // rests on the line is worked: `open` still names the line.
    let mistyped = r#"[
     {"line":"half","formula":"a / 2","unit":"m"},
     {"recheck":"half","formula":"a^1 / 2"},
     {"line":"whole","formula":"half * 2","unit":"m"}
    ]"#;
    let (after, report) = call(&book, Action::Run, &entries(mistyped), &[]).unwrap();
    for says in [
        "refused: half: write a power as **",
        "whole = 2 m\n",
        "1 of 3 were not entered",
    ] {
        assert!(report.contains(says), "{says}: {report}");
    }
    let open = Book::read(&after).unwrap().open();
    assert!(open.iter().any(|(name, _)| name == "half"), "{open:?}");
    for (json, says) in [
        (r#"[{"given":"g","value":"9.8"}]"#, "has no source"),
        (
            r#"[{"given":"a","value":"1","source":"y"}]"#,
            "already in the workbook",
        ),
        (
            r#"[{"line":"e","formula":"a","unit":"s"}]"#,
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
            "P is 38160 and its recheck 36000 lb",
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
        r#"[{"recheck":"P","formula":"q*s*s","within":"0.06","because":"dead load f is 6% of q"}]"#,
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

/// `entries` one after the other in one book: the last report and the book.
fn run(json: &str) -> (String, String) {
    call("", Action::Run, &entries(json), &[]).unwrap()
}

fn open(book: &str) -> String {
    call(book, Action::Open, &[], &[]).unwrap().1
}

const AB: &str = r#"{"given":"a","value":"3","unit":"m","source":"plan"},
 {"given":"b","value":"4","unit":"m","source":"plan"},
 {"given":"c","value":"5","unit":"m","source":"plan"}"#;

#[test]
fn a_reordered_formula_is_not_a_second_route() {
    for (line, unit, again) in [
        ("a*b", "m^2", "b*a"),
        ("a*b", "m^2", "a*b*1"),
        ("a*b", "m^2", "2*a*b/2"),
        ("a*b", "m^2", "-(-a*b)"),
        ("a*a", "m^2", "a**2"),
        ("a/b", "", "a*b**(-1)"),
        ("a/b/c", "m^-1", "a/(c*b)"),
        ("a + b", "m", "b + a"),
        ("a - b", "m", "-b + a + 0*c"),
        ("(a + b)*c", "m^2", "c*(b + a)"),
        ("sqrt(a*b)", "m", "(b*a)**(1/2)"),
        ("max(a, b)", "m", "max(b, a)"),
    ] {
        let (book, report) = run(&format!(
            r#"[{AB}, {{"line":"x","formula":"{line}","unit":"{unit}"}},
                {{"recheck":"x","formula":"{again}"}}]"#
        ));
        assert!(
            report.contains("same formula again"),
            "{line} by {again}: {report}"
        );
        assert!(open(&book).contains("x: no second route"), "{again}");
    }
}

#[test]
fn a_formula_worked_another_way_is_a_second_route() {
    for (line, unit, again) in [
        ("(a + b)*c", "m^2", "a*c + b*c"),
        ("a**2 - b**2", "m^2", "(a - b)*(a + b)"),
        ("sqrt(a**2 + b**2)", "m", "a/sin(atan(a/b))"),
    ] {
        let (_, report) = run(&format!(
            r#"[{AB}, {{"line":"x","formula":"{line}","unit":"{unit}"}},
                {{"recheck":"x","formula":"{again}"}}]"#
        ));
        assert!(
            report.ends_with("x = agrees\n"),
            "{line} by {again}: {report}"
        );
    }
}

#[test]
fn a_recheck_may_not_rest_on_the_line_it_checks() {
    let (_, report) = run(&format!(
        r#"[{AB}, {{"line":"x","formula":"a*b","unit":"m^2"}},
            {{"line":"half","formula":"x/2","unit":"m^2"}},
            {{"recheck":"x","formula":"half + half"}}]"#
    ));
    assert!(
        report.contains("the recheck of x uses x, through half"),
        "{report}"
    );
}

#[test]
fn a_recheck_by_an_unchecked_line_leaves_the_line_open() {
    let (book, report) = run(&format!(
        r#"[{AB}, {{"line":"x","formula":"(a + b)*c","unit":"m^2"}},
            {{"line":"w","formula":"a*c + b*c","unit":"m^2"}},
            {{"recheck":"x","formula":"w"}}]"#
    ));
    assert!(report.ends_with("x = agrees\n"), "{report}");
    assert_eq!(
        open(&book),
        "x: its recheck rests on w\nw: no second route\n5 lines, 2 may not be used yet\n"
    );
    // A circular pair of rechecks still has no grounded route.
    let circular = entries(r#"[{"recheck":"w","formula":"x"}]"#);
    let (book, report) = call(&book, Action::Run, &circular, &[]).unwrap();
    assert!(report.ends_with("w = agrees\n"), "{report}");
    assert_eq!(
        open(&book),
        "x: its recheck rests on w\nw: its recheck rests on x\n5 lines, 2 may not be used yet\n"
    );
    // Once w has a route of its own, both may be used.
    let more = entries(r#"[{"recheck":"w","formula":"c*(b + a)"}]"#);
    let (book, _) = call(&book, Action::Run, &more, &[]).unwrap();
    assert_eq!(open(&book), "5 lines, 0 may not be used yet\n");
}

#[test]
fn a_tolerance_that_lets_anything_agree_is_refused() {
    for within in ["1000", "0.11", "-0.01"] {
        let (book, report) = run(&format!(
            r#"[{AB}, {{"line":"x","formula":"a*b","unit":"m^2"}},
                {{"recheck":"x","formula":"a*a","within":"{within}","because":"ok"}}]"#
        ));
        assert!(
            report.contains("`within` is a fraction from 0 to 0.1"),
            "{report}"
        );
        assert!(open(&book).contains("x: no second route"));
    }
}

#[test]
fn angles_and_a_table_between_two_rows() {
    // References worked apart from this crate, with mpmath at 60 digits.
    let (_, report) = run(r#"[{"given":"h","value":"0.5","source":"x"},
        {"given":"k","value":"0.75","source":"x"},
        {"given":"big","value":"200","source":"x"},
        {"given":"o","value":"0.6","source":"x"},
        {"line":"t","formula":"tan(h)"},
        {"line":"at","formula":"atan(k)"},
        {"line":"ab","formula":"atan(big)"},
        {"line":"as","formula":"asin(o)"},
        {"line":"ac","formula":"acos(-o)"},
        {"line":"one","formula":"asin(1) + acos(1)"},
        {"line":"d","formula":"atan(1)","unit":"deg"}]"#);
    for says in [
        "t = 0.546302489844\n",
        "at = 0.643501108793\n",
        "ab = 1.56579636846\n",
        "as = 0.643501108793\n",
        "ac = 2.21429743559\n",
        "one = 1.57079632679\n",
        "d = 45\n",
    ] {
        assert!(report.contains(says.trim_end()), "{says}: {report}");
    }
    let table = r#"{"given":"x","value":"12","unit":"ft","source":"plan"},
        {"given":"x0","value":"10","unit":"ft","source":"table row 1"},
        {"given":"y0","value":"50","unit":"psf","source":"table row 1"},
        {"given":"x1","value":"20","unit":"ft","source":"table row 2"},
        {"given":"y1","value":"40","unit":"psf","source":"table row 2"}"#;
    let (_, report) = run(&format!(
        r#"[{table}, {{"line":"y","formula":"interp(x, x0, y0, x1, y1)","unit":"psf"}}]"#
    ));
    assert!(report.ends_with("y = 48 psf\n"), "{report}");
    for (formula, says) in [
        ("interp(x + x, x0, y0, x1, y1)", "outside the two rows"),
        ("interp(x, x0, y0, x0, y1)", "the same place"),
        ("interp(y0, x0, y0, x1, y1)", "units do not agree"),
        ("interp(x, x0, y0)", "interp takes"),
        ("asin(2)", "between -1 and 1"),
    ] {
        let (_, report) = run(&format!(
            r#"[{table}, {{"line":"y","formula":"{formula}","unit":"psf"}}]"#
        ));
        assert!(report.contains(says), "{formula}: {report}");
    }
}

#[test]
fn trade_units_convert_and_a_strange_one_is_named() {
    for (value, from, to, shows) in [
        ("1", "hp", "ft*lbf/s", "550"),
        ("1", "Btu", "J", "1055.05585262"),
        ("12000", "Btu/hr", "W", "3516.85284207"),
        ("1", "klf", "plf", "1000"),
        ("1", "t", "kg", "1000"),
        ("1", "tonne", "kg", "1000"),
        ("1", "acre", "sf", "43560"),
        ("1", "ha", "m^2", "10000"),
        ("1", "bar", "kPa", "100"),
        ("1", "atm", "Pa", "101325"),
        ("1", "ksf", "psf", "1000"),
        ("1", "MWh", "kWh", "1000"),
        ("60", "mph", "fps", "88"),
        ("60", "Hz", "1/s", "60"),
        ("1", "MJ", "kJ", "1000"),
        ("5", "mA", "A", "0.005"),
        ("1", "kvar", "kVA", "1"),
    ] {
        let to = to.replace("1/s", "s^-1");
        let (_, report) = run(&format!(
            r#"[{{"given":"v","value":"{value}","unit":"{from}","source":"x"}},
                {{"line":"w","formula":"v","unit":"{to}"}}]"#
        ));
        assert!(
            report.ends_with(&format!("w = {shows} {to}\n")),
            "{from}: {report}"
        );
    }
    // A scale with its own zero cannot be carried by a factor.
    for name in ["degC", "degF", "C", "F", "\u{b0}C"] {
        let (_, report) = run(&format!(
            r#"[{{"given":"v","value":"20","unit":"{name}","source":"x"}}]"#
        ));
        assert!(
            report.contains("give a temperature in K"),
            "{name}: {report}"
        );
    }
    // Short, long and metric tons differ, and so do force and mass.
    let (_, report) = run(r#"[{"given":"v","value":"20","unit":"ton","source":"x"}]"#);
    assert!(report.contains("which ton"), "{report}");
    let (_, report) = run(r#"[{"given":"v","value":"20","unit":"piles/day","source":"x"}]"#);
    assert_eq!(
        report,
        "v = 20 piles/day (piles is not a unit known here: a kind of its own)\n"
    );
}
