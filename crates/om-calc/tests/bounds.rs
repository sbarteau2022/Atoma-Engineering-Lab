//! What a value that is not exact may and may not say: each case here was a
//! wrong answer or a wrong refusal before every value carried its bound
//! (findings CAL-1 to CAL-9 of the crate's situation report).
//!
//! Provenance: written in this repository (2026-12-29). The values are our
//! own, not taken from any task.

use om_calc::{call, Action, Book, Entry};

fn entries(json: &str) -> Vec<Entry> {
    let node = om_json::parse(json.as_bytes()).unwrap();
    node.as_array()
        .unwrap()
        .iter()
        .map(|n| Entry::from_json(n, json.as_bytes()).unwrap())
        .collect()
}

/// `lines` entered after the givens: the report and the book.
fn run(lines: &str) -> (String, String) {
    let given = |name: &str, value: &str, unit: &str| {
        format!(r#"{{"given":"{name}","value":"{value}","unit":"{unit}","source":"x"}}"#)
    };
    let givens = [
        given("two", "2", ""),
        given("three", "3", ""),
        given("eight", "8", ""),
        given("right", "90", "deg"),
        given("half", "180", "deg"),
        given("a", "1", "m"),
        given("n", "8000", ""),
        given("big", "1e60", ""),
        given("huge", "1e100", ""),
    ]
    .join(",");
    let json = format!("[{givens},{lines}]");
    let (book, report) = call("", Action::Run, &entries(&json), &[]).unwrap();
    let after = report.split_once("huge = ").unwrap().1;
    (after.split_once('\n').unwrap().1.to_string(), book)
}

/// What one formula is shown as, or why it was refused.
fn one(formula: &str, unit: &str) -> String {
    let (report, _) = run(&format!(
        r#"{{"line":"y","formula":"{formula}","unit":"{unit}"}}"#
    ));
    report.trim_end().to_string()
}

#[test]
fn floor_and_ceil_of_a_whole_number_reached_through_a_function() {
    assert_eq!(one("floor(sqrt(eight)*sqrt(two))", ""), "y = 4");
    assert_eq!(one("ceil(exp(ln(three)))", ""), "y = 3");
    assert_eq!(one("floor(exp(ln(three)))", ""), "y = 3");
    assert_eq!(one("ceil(sqrt(eight)*sqrt(two))", ""), "y = 4");
    // No whole number in reach: the plain answer.
    assert_eq!(one("floor(sqrt(two))", ""), "y = 1");
    assert_eq!(one("ceil(-sqrt(two))", ""), "y = -1");
    // A whole number known only to within more than one has no floor.
    let why = one("floor(huge*sqrt(two))", "");
    assert!(why.contains("not known well enough"), "{why}");
}

#[test]
fn what_cancels_is_zero_and_is_not_divided_by() {
    assert_eq!(one("sqrt(three)*sqrt(three) - three", ""), "y = 0");
    for f in [
        "1/(sqrt(three)*sqrt(three) - three)",
        "(sqrt(three)*sqrt(three) - three)**(-1)",
    ] {
        let why = one(f, "");
        assert!(why.contains("division by zero"), "{f}: {why}");
    }
    assert_eq!(one("sqrt(sqrt(three)*sqrt(three) - three)", ""), "y = 0");
    let why = one("ln(sqrt(three)*sqrt(three) - three)", "");
    assert!(why.contains("not above zero"), "{why}");
    // Zero as far as known, but what is known is far too little.
    let why = one("huge*sqrt(two)*huge*sqrt(two) - two*huge*huge", "");
    assert!(why.contains("significant digits"), "{why}");
}

#[test]
fn a_right_angle_has_no_cosine() {
    assert_eq!(one("cos(right)", ""), "y = 0");
    assert_eq!(one("sin(half)", ""), "y = 0");
    assert_eq!(one("sin(pi)", ""), "y = 0");
    assert_eq!(one("sin(right)", ""), "y = 1");
    let why = one("tan(right)", "");
    assert!(why.contains("division by zero"), "{why}");
}

#[test]
fn a_value_of_which_too_few_digits_are_known_is_refused() {
    for f in [
        "huge*sqrt(two) - huge*sqrt(two) + two",
        "cos(huge*sqrt(two) - huge*sqrt(two))",
    ] {
        let why = one(f, "");
        assert!(
            why.starts_with("refused: y:") && why.contains("significant digits"),
            "{f}: {why}"
        );
    }
}

#[test]
fn a_table_end_passed_by_unknown_digits_alone_is_the_end() {
    for f in [
        "interp(exp(ln(three)), two, two, three, eight)",
        "interp(sqrt(eight)*sqrt(two), eight, two, two*two, eight)",
    ] {
        assert_eq!(one(f, ""), "y = 8", "{f}");
    }
    // sin and cos of what comes to one a hair past the edge.
    assert_eq!(one("asin(exp(ln(three))/three)", ""), one("asin(1)", ""),);
    assert_eq!(one("acos(exp(ln(three))/three)", ""), "y = 0");
}

#[test]
fn the_power_of_a_unit_never_wraps_round() {
    let five = "((((a**8000)**8000)**8000)**8000)**8000";
    for formula in [five.to_string(), format!("{five}/{five}")] {
        let why = one(&formula, "");
        assert!(
            why.contains("power of a unit is past what can be held"),
            "{formula}: {why}"
        );
    }
    for unit in [
        "m^-9223372036854775808",
        "kg/m^-9223372036854775808",
        "m^9223372036854775807",
        "s/x^9223372036854775807/x^9223372036854775807",
    ] {
        let why = one("two", unit);
        assert!(why.starts_with("refused: y:"), "{unit}: {why}");
    }
}

#[test]
fn pi_is_not_redefined_under_a_line_that_used_it() {
    let pi = r#"{"given":"pi","value":"3","source":"x"}"#;
    for first in [
        r#"{"line":"c","formula":"pi*two"}"#,
        r#"{"line":"c","formula":"two"},{"recheck":"c","formula":"pi/pi + pi/pi"}"#,
    ] {
        let (report, book) = run(&format!("{first},{pi}"));
        assert!(
            report.contains("refused: pi: an earlier line uses pi"),
            "{report}"
        );
        assert!(Book::read(&book).unwrap().open().len() == 1 || first.contains("recheck"));
    }
    // Entered before any line has used it, it is a given like any other.
    let (report, _) = run(&format!(r#"{pi},{{"line":"c","formula":"pi*two"}}"#));
    assert!(report.ends_with("c = 6\n"), "{report}");
    // A line that was refused used nothing.
    let (report, _) = run(&format!(r#"{{"line":"c","formula":"pi + a"}},{pi}"#));
    assert!(report.contains("pi = 3\n"), "{report}");
}

#[test]
fn an_entry_is_one_kind() {
    for json in [
        r#"{"given":"g","line":"g","value":"1","formula":"two","source":"x"}"#,
        r#"{"given":"g","recheck":"g","value":"1","source":"x"}"#,
        r#"{"line":"g","recheck":"g","formula":"two"}"#,
    ] {
        let node = om_json::parse(json.as_bytes()).unwrap();
        let why = Entry::from_json(&node, json.as_bytes()).unwrap_err().0;
        assert!(why.contains("one of given, line and recheck"), "{why}");
    }
    let json = br#"{"given":"g","line":null,"value":"1","source":"x"}"#;
    let node = om_json::parse(json).unwrap();
    assert_eq!(Entry::from_json(&node, json).unwrap().name, "g");
}

#[test]
fn an_entry_mended_later_in_the_call_takes_nothing_along() {
    let (report, book) = run(r#"
        {"line":"m","formula":"two^2"},
        {"line":"m","formula":"two*two"},
        {"line":"k","formula":"m*two"}"#);
    assert!(
        report.ends_with(
            "m = 4\nk = 8\n1 of 12 were not entered; the others stand, so send only those again.\n"
        ),
        "{report}"
    );
    assert!(Book::read(&book)
        .unwrap()
        .names()
        .contains(&"k".to_string()));
}

#[test]
fn a_recheck_sent_again_is_entered_once() {
    let again = r#"{"recheck":"c","formula":"two + two"}"#;
    let (report, book) = run(&format!(
        r#"{{"line":"c","formula":"two*two"}},{again},{again}"#
    ));
    assert_eq!(report, "c = 4\nc = agrees\nc: already entered, the same\n");
    assert_eq!(book.matches("\"recheck\"").count(), 1);
    let (after, report) = call(&book, Action::Run, &entries(&format!("[{again}]")), &[]).unwrap();
    assert_eq!(report, "c: already entered, the same\n");
    assert_eq!(after, book);
    // A book written before kept both lines; it is still read, once.
    let line = book.lines().find(|l| l.contains("recheck")).unwrap();
    let doubled = format!("{book}{line}\n");
    let read = Book::read(&doubled).unwrap();
    assert_eq!(read.rows().map(|r| r.rechecks.len()).sum::<usize>(), 1);
}
