//! What the independent review of the bounded calculator found, each as it
//! was shown: the sheet's size and rounding, disguised rechecks, what an
//! entry may carry, results near zero, powers, and the sheet's text.
//!
//! Provenance: written in this repository (2026-12-29, review of om-calc).
//! The values are our own, not taken from any task.

use om_calc::{call, Action, Book, Entry};

fn entry(json: &str) -> Entry {
    let node = om_json::parse(json.as_bytes()).unwrap();
    Entry::from_json(&node, json.as_bytes()).unwrap()
}

fn given(name: &str, value: &str, unit: &str) -> Entry {
    entry(&format!(
        r#"{{"given":"{name}","value":"{value}","unit":"{unit}","source":"x"}}"#
    ))
}

fn line(name: &str, formula: &str, unit: &str) -> Entry {
    entry(&format!(
        r#"{{"line":"{name}","formula":"{formula}","unit":"{unit}"}}"#
    ))
}

fn recheck(name: &str, formula: &str) -> Entry {
    entry(&format!(r#"{{"recheck":"{name}","formula":"{formula}"}}"#))
}

/// o = 1, k = 1, t = 2, q = 3, s = 2, two = 2, three = 3.
fn book() -> Book {
    let mut book = Book::new();
    for (name, value) in [
        ("o", "1"),
        ("k", "1"),
        ("t", "2"),
        ("q", "3"),
        ("s", "2"),
        ("two", "2"),
        ("three", "3"),
    ] {
        book.add(&given(name, value, "")).unwrap();
    }
    book
}

fn sheet(book: Book) -> String {
    let bytes = om_calc::xlsx(&[("one".into(), book)]).unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn longest_formula(text: &str) -> usize {
    text.split("<f>")
        .skip(1)
        .map(|f| f.split("</f>").next().unwrap().len())
        .max()
        .unwrap()
}

/// R1: a table's first row is named twice in the sheet's form, so nesting it
/// there doubles the cells each time: 31 deep is gigabytes.
#[test]
fn a_nested_table_is_written_without_being_built_whole() {
    let mut nest = "k".to_string();
    for _ in 0..31 {
        nest = format!("interp(o,{nest},o,t,t)");
    }
    assert!(nest.len() < om_calc::expr::MAX_FORMULA);
    let mut b = book();
    b.add(&line("deep", &nest, "")).unwrap();
    b.add(&line("plain", "o*k", "")).unwrap();
    b.add(&recheck("plain", &nest)).unwrap();
    let text = sheet(b);
    assert!(longest_formula(&text) <= 8_000);
}

/// R2: the argument of floor and ceil is rounded to what is known of it, not
/// to nine places.
#[test]
fn floor_and_ceil_are_rounded_to_the_argument_known() {
    let mut b = book();
    b.add(&given("under", "2.9999999999", "")).unwrap();
    b.add(&given("hair", "2.99999999999999999999", "")).unwrap();
    b.add(&line("f", "floor(under)", "")).unwrap();
    b.add(&line("p", "floor(hair)", "")).unwrap();
    let text = sheet(b);
    // under is F12, hair F13; f is row 14, p row 15.
    assert!(text.contains("<f>INT(ROUND(F12,12))</f>"), "{text}");
    // No rounding of 13 digits keeps the answer 2: the number is written.
    assert!(text.contains("<c r=\"F15\" s=\"0\"><v>2"), "{text}");
}

/// R3: a function of a constant, min or max of one thing, abs and a table of
/// one row are no second route.
#[test]
fn a_formula_in_disguise_is_the_same_formula() {
    for again in [
        "q*s*s*cos(0)",
        "q*s*s*exp(0)",
        "q*s*s + sin(q - q)",
        "q*s*s*sqrt(1)",
        "q*s*s + ln(1)",
        "abs(q*s*s)",
        "max(q*s*s, q*s*s)",
        "min(s*q*s, q*s*s, q*s**2)",
        "interp(q, q, q*s*s, 2*q, q*s*s)",
        "interp(q, o, q, q, q*s*s)",
        "interp(s, s, q*s*s, q, q)",
    ] {
        let mut b = book();
        b.add(&line("p", "q*s*s", "")).unwrap();
        let why = b.add(&recheck("p", again)).unwrap_err().0;
        assert!(why.contains("same formula"), "{again}: {why}");
    }
    // A constant that is not exact stays a call, and another route agrees.
    for again in ["q*s*s*cos(o - o + 1)/cos(k)", "max(q*s*s, q*s)"] {
        let mut b = book();
        b.add(&line("p", "q*s*s", "")).unwrap();
        assert!(b.add(&recheck("p", again)).is_ok(), "{again}");
    }
}

/// R4: another source or why is not "the same".
#[test]
fn a_corrected_source_is_said_not_to_be_taken() {
    let first = [
        entry(r#"{"given":"a","value":"1","source":"p. 1"}"#),
        entry(r#"{"line":"b","formula":"a+a","why":"old"}"#),
        entry(r#"{"recheck":"b","formula":"max(a,a+a)","why":"w"}"#),
    ];
    let (text, _) = call("", Action::Run, &first, &[]).unwrap();
    for (json, says) in [
        (
            r#"{"given":"a","value":"1","source":"p. 2"}"#,
            "a: already entered with another source",
        ),
        (
            r#"{"line":"b","formula":"a+a","why":"new"}"#,
            "b: already entered with another why",
        ),
        (
            r#"{"line":"b","formula":"a+a","why":"new","source":"s"}"#,
            "b: already entered with another source and why",
        ),
        (
            r#"{"recheck":"b","formula":"max(a,a+a)","why":"v"}"#,
            "b: already entered with another why",
        ),
    ] {
        let (after, report) = call(&text, Action::Run, &[entry(json)], &[]).unwrap();
        assert_eq!(after, text);
        assert_eq!(
            report,
            format!("{says}; the new one was not taken: a correction is a new line\n")
        );
    }
}

/// R5: a given takes no formula and a line no value; a book that has one
/// still opens, and shows each by its kind.
#[test]
fn a_given_takes_no_formula_and_a_line_no_value() {
    let mut b = book();
    let why = b
        .add(&entry(
            r#"{"given":"g","value":"1","source":"x","formula":"q"}"#,
        ))
        .unwrap_err()
        .0;
    assert!(why.contains("a given takes no formula"), "{why}");
    let why = b
        .add(&entry(r#"{"line":"g","formula":"q","value":"1"}"#))
        .unwrap_err()
        .0;
    assert!(why.contains("a line takes no value"), "{why}");
    let stored = concat!(
        r#"{"given":"g","value":"1","source":"p. 3","formula":"q","shows":"1","uses":[]}"#,
        "\n",
        r#"{"line":"h","value":"7","formula":"g","shows":"1","uses":["g"]}"#,
        "\n"
    );
    let old = Book::read(stored).unwrap();
    assert_eq!(old.show("g").unwrap(), "g = 1  [given] p. 3");
    assert_eq!(old.show("h").unwrap(), "h = 1  [computed] g");
}

/// R6: a small result is worked like any other; its bound says what is known.
#[test]
fn a_result_near_zero_is_carried_by_its_bound() {
    let mut b = Book::new();
    b.add(&given("small", "5e-9", "")).unwrap();
    b.add(&given("near", "1.00000001", "")).unwrap();
    b.add(&given("end", "0.99999999999999999999", "")).unwrap();
    for (name, formula, shows) in [
        ("a", "sin(small)", "0.00000000500000000000"),
        ("c", "ln(near)", "0.00000000999999995000"),
        ("d", "acos(end)", "0.000000000141421356237"),
    ] {
        let got = b.add(&line(name, formula, "")).map(|s| s.shows);
        assert_eq!(got, Ok(shows.to_string()), "{formula}");
    }
}

/// R7: p/q is needed only for a unit.
#[test]
fn a_fine_power_of_a_number_is_worked() {
    let mut b = book();
    b.add(&line("a", "two**(ln(two)/ln(three))", "")).unwrap();
    b.add(&line("c", "two**sqrt(two)", "")).unwrap();
    b.add(&given("m", "4", "m")).unwrap();
    let why = b.add(&line("d", "m**sqrt(two)", "m")).unwrap_err().0;
    assert!(why.contains("too fine"), "{why}");
}

/// S3: a zero as far as known, to a power near a whole one, has no known
/// value: the power's own error may make it anything.
#[test]
fn a_wide_zero_to_a_power_not_exact_is_refused() {
    let zero = "(sqrt(two)*sqrt(two) - two)";
    for power in [
        "sqrt(two)*sqrt(two)",
        "sqrt(two)*sqrt(two) - two",
        "sqrt(two)*sqrt(two) - o",
    ] {
        let why = book()
            .add(&line("y", &format!("{zero}**({power})"), ""))
            .unwrap_err()
            .0;
        assert!(why.contains("zero as far as it is known"), "{power}: {why}");
    }
    // An exact zero to such a power is zero; an exact power of the wide one too.
    for formula in [
        "(o - o)**(sqrt(two)*sqrt(two))",
        "(sqrt(two)*sqrt(two) - two)**two",
    ] {
        let got = book().add(&line("y", formula, "")).map(|s| s.shows);
        assert_eq!(got, Ok("0".to_string()), "{formula}");
    }
}

/// R8: the sheet's text is read back as it was written, and says what its
/// cells are.
#[test]
fn the_sheet_says_what_it_holds() {
    let mut b = Book::new();
    b.add(&entry(
        r#"{"given":"a","value":"1","source":"tag _x0041_ here"}"#,
    ))
    .unwrap();
    let bytes = om_calc::xlsx(&[("_x0041_".into(), b)]).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("tag _x005F_x0041_ here"), "{text}");
    assert!(!text.contains("sheet name=\"1 _x0041_"), "{text}");
    assert!(!text.contains("Every other number is a live formula"));
    assert!(text.contains("is a number written plain"));
}

#[test]
fn one_value_is_not_enough_for_min_or_max() {
    for formula in ["min(q)", "max(q)", "max()"] {
        let why = book().add(&line("y", formula, "")).unwrap_err().0;
        assert!(why.contains("takes two or more values"), "{formula}: {why}");
    }
}

/// The places are those of 13 digits of the argument, and the parts of the
/// file are counted from 1.
#[test]
fn the_rounding_places_follow_the_size_of_the_argument() {
    let mut b = Book::new();
    b.add(&given("big", "12345.5", "")).unwrap();
    b.add(&given("low", "0.5", "")).unwrap();
    b.add(&line("f", "floor(big)", "")).unwrap();
    b.add(&line("c", "ceil(low)", "")).unwrap();
    let text = sheet(b);
    assert!(text.contains("<f>INT(ROUND(F5,8))</f>"), "{text}");
    assert!(text.contains("<f>(-INT(-ROUND(F6,13)))</f>"), "{text}");
    assert!(text.contains("worksheets/sheet1.xml") && !text.contains("sheet0.xml"));
    assert!(text.contains("sheetId=\"1\"") && !text.contains("sheetId=\"0\""));
}

/// The rows of a table named in the other order are the same table.
#[test]
fn a_table_with_its_rows_swapped_is_the_same_formula() {
    for (first, again) in [
        ("interp(s, o, q*s*s, q, q)", "interp(s, q, q, o, q*s*s)"),
        ("interp(s, q, q, o, q*s*s)", "interp(s, o, q*s*s, q, q)"),
    ] {
        let mut b = book();
        b.add(&line("p", first, "")).unwrap();
        let why = b.add(&recheck("p", again)).unwrap_err().0;
        assert!(why.contains("same formula"), "{why}");
    }
}
