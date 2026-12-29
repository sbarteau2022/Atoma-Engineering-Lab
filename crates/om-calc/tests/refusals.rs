//! Every refusal of a book, a formula and a unit, each limit at it and one
//! past it, the forms two formulas are compared by, and the cells at the
//! edges of what a sheet holds.
//!
//! Provenance: written in this repository (2026-12-29, crate audit of
//! om-calc). The values are our own, not taken from any task.

use om_calc::book::{Kind, State};
use om_calc::units::{dims_text, parse_unit, strange};
use om_calc::{call, expr, Action, Book, Entry, Rat};

fn entry(json: &str) -> Result<Entry, String> {
    let node = om_json::parse(json.as_bytes()).unwrap();
    Entry::from_json(&node, json.as_bytes()).map_err(|e| e.0)
}

fn given(name: &str, value: &str, unit: &str) -> Entry {
    entry(&format!(
        r#"{{"given":"{name}","value":"{value}","unit":"{unit}","source":"x"}}"#
    ))
    .unwrap()
}

fn line(name: &str, formula: &str, unit: &str) -> Entry {
    entry(&format!(
        r#"{{"line":"{name}","formula":"{formula}","unit":"{unit}"}}"#
    ))
    .unwrap()
}

fn recheck(name: &str, formula: &str) -> Entry {
    entry(&format!(r#"{{"recheck":"{name}","formula":"{formula}"}}"#)).unwrap()
}

/// a = 3 m, b = 4 m, c = 5 m, n = 7, r = 0.5, s = 2 s.
fn book() -> Book {
    let mut book = Book::new();
    for (name, value, unit) in [
        ("a", "3", "m"),
        ("b", "4", "m"),
        ("c", "5", "m"),
        ("n", "7", ""),
        ("r", "0.5", ""),
        ("s", "2", "s"),
    ] {
        book.add(&given(name, value, unit)).unwrap();
    }
    book
}

fn why(book: &mut Book, e: &Entry) -> String {
    let before = book.names().len();
    let why = book.add(e).unwrap_err().0;
    assert_eq!(book.names().len(), before);
    why
}

#[test]
fn an_entry_that_cannot_be_read_says_why() {
    for (json, says) in [
        ("[1]", "not an object"),
        (r#"{"value":"1"}"#, "no given, line or recheck"),
        (r#"{"line":null}"#, "no given, line or recheck"),
        (r#"{"given":""}"#, "is not a name"),
        (r#"{"given":"1a"}"#, "is not a name"),
        (r#"{"given":"a b"}"#, "is not a name"),
        (
            r#"{"given":"a","value":[1]}"#,
            "value is not text or a number",
        ),
        (
            r#"{"given":"a","unit":true}"#,
            "unit is not text or a number",
        ),
    ] {
        let why = entry(json).unwrap_err();
        assert!(why.contains(says), "{json}: {why}");
    }
    let e = entry(r#"{"given":"_é1","value":1.50,"unit":null}"#).unwrap();
    assert_eq!((e.kind, e.name.as_str()), (Kind::Given, "_é1"));
    assert_eq!((e.value.as_deref(), e.unit), (Some("1.50"), None));
}

#[test]
fn a_book_that_cannot_be_read_names_the_line() {
    let (text, _) = call("", Action::Run, &[given("a", "1", "m")], &[]).unwrap();
    for (bad, says) in [
        ("{", "book line 3 is not JSON"),
        (r#"{"line":"x"}"#, "book line 3: the line x has no formula"),
        (
            r#"{"line":"x","formula":"a","unit":"m","shows":"2","uses":["a"]}"#,
            "book line 3 does not work out again",
        ),
        (
            r#"{"line":"x","formula":"a","unit":"m","shows":"1","uses":[]}"#,
            "book line 3 does not work out again",
        ),
        (
            r#"{"line":"x","formula":"a","unit":"m"}"#,
            "book line 3 does not work out again",
        ),
    ] {
        let why = Book::read(&format!("{text}\n{bad}\n")).unwrap_err().0;
        assert!(why.starts_with(says), "{bad}: {why}");
    }
    // A text that does not end a line is ended before more is written.
    let (more, _) = call(text.trim_end(), Action::Run, &[given("b", "2", "m")], &[]).unwrap();
    assert_eq!(Book::read(&more).unwrap().names(), ["a", "b"]);
}

#[test]
fn givens_lines_and_rechecks_are_refused_for_what_they_lack() {
    let mut b = book();
    for (json, says) in [
        (r#"{"given":"g","value":"1"}"#, "has no source"),
        (
            r#"{"given":"g","value":"1","source":"  "}"#,
            "has no source",
        ),
        (r#"{"given":"g","source":"x"}"#, "the given g has no value"),
        (
            r#"{"given":"g","value":"1,5","source":"x"}"#,
            "the given g:",
        ),
        (r#"{"line":"g"}"#, "the line g has no formula"),
        (r#"{"line":"a","formula":"b"}"#, "already in the workbook"),
        (r#"{"recheck":"a","formula":"b"}"#, "no computed line a"),
        (r#"{"recheck":"zz","formula":"b"}"#, "no computed line zz"),
    ] {
        let why = why(&mut b, &entry(json).unwrap());
        assert!(why.contains(says), "{json}: {why}");
    }
    b.add(&line("p", "a*b", "m^2")).unwrap();
    for (json, says) in [
        (r#"{"recheck":"p"}"#, "the recheck of p has no formula"),
        (
            r#"{"recheck":"p","formula":"a + b"}"#,
            "units do not agree in the recheck of p",
        ),
        (
            r#"{"recheck":"p","formula":"c*c - a*a","within":"x"}"#,
            "is not a number",
        ),
        (
            r#"{"recheck":"p","formula":"c*c - a*a","within":"0.1000001","because":"y"}"#,
            "from 0 to 0.1",
        ),
        (
            r#"{"recheck":"p","formula":"c*c - a*a","within":"0.1","because":" "}"#,
            "needs a `because`",
        ),
    ] {
        let why = why(&mut b, &entry(json).unwrap());
        assert!(why.contains(says), "{json}: {why}");
    }
    // p is 12 m^2; 13 is within a tenth of it and past a twelfth less.
    let near = |within: &str| {
        entry(&format!(
            r#"{{"recheck":"p","formula":"a*b + (c - b)*(b - a)","within":"{within}","because":"y"}}"#
        ))
        .unwrap()
    };
    assert!(why(&mut b, &near("0.083")).contains("p is 12 and its recheck 13 m^2"));
    assert_eq!(b.add(&near("0.084")).unwrap().shows, "agrees");
}

#[test]
fn a_book_shows_its_lines_and_their_values() {
    let mut b = book();
    b.add(&line("p", "a*b", "")).unwrap_err();
    b.add(&line("p", "a*b", "m^2")).unwrap();
    assert_eq!(b.show("p").unwrap(), "p = 12 m^2 [computed] a*b");
    assert_eq!(b.show("n").unwrap(), "n = 7  [given] x");
    assert!(b.show("q").unwrap_err().0.contains("not a line"));
    assert_eq!(b.value("p", "cm^2").unwrap(), Rat::int(120_000));
    assert!(b.value("q", "m").unwrap_err().0.contains("not a line"));
    assert!(b
        .value("p", "m")
        .unwrap_err()
        .0
        .contains("units do not agree"));
    assert_eq!(
        b.worked(&expr::parse("a*b").unwrap()).unwrap(),
        Rat::int(12)
    );
    assert_eq!(State::Given.word(), "given");
    let states: Vec<State> = b.rows().map(|r| r.state).collect();
    assert_eq!(states.last(), Some(&State::Computed));
    let shown = call("", Action::Show, &[], &["q".to_string()]).unwrap_err();
    assert!(shown.0.contains("not a line"));
    // Held: the same kind, value, unit and formula, and nothing else.
    assert!(b.holds(&line("p", "a*b", "m^2")));
    for other in [
        line("p", "b*a", "m^2"),
        line("p", "a*b", "cm^2"),
        given("a", "4", "m"),
        line("a", "b", "m"),
        recheck("p", "a*b"),
        line("q", "a*b", "m^2"),
    ] {
        assert!(!b.holds(&other), "{other:?}");
    }
}

#[test]
fn a_formula_that_cannot_be_read_says_why() {
    for (formula, says) in [
        ("a ^ b", "write a power as **"),
        ("a $ b", "cannot be read at '$'"),
        ("max(a, b", "a call is not closed"),
        ("max(a b)", "a call is not closed"),
        ("(a + b", "a bracket is not closed"),
        ("a + )", "cannot be read at Close"),
        ("a +", "ends too soon"),
        ("", "ends too soon"),
        ("a b", "cannot be read past"),
        ("3 * a", "the bare number 3"),
        ("a * 1.0", "the bare number 1.0"),
        ("a**(1.5)", "the bare number 1.5"),
    ] {
        let why = expr::parse(formula).unwrap_err().0;
        assert!(why.contains(says), "{formula}: {why}");
    }
    for formula in ["2e-3", "max()", "+a", "a**(a)", "a\t\r\n+ b"] {
        let read = expr::parse(formula);
        assert_eq!(read.is_ok(), formula != "2e-3", "{formula}: {read:?}");
    }
    let long = |n: usize| format!("a{}", " ".repeat(n - 1));
    assert!(expr::parse(&long(expr::MAX_FORMULA)).is_ok());
    assert!(expr::parse(&long(expr::MAX_FORMULA + 1)).is_err());
    // One level for the formula, one for the first term, two a bracket.
    let nested = |n: usize| format!("{}a{}", "-".repeat(n), "");
    assert!(expr::parse(&nested(expr::MAX_DEPTH - 2)).is_ok());
    assert!(expr::parse(&nested(expr::MAX_DEPTH - 1)).is_err());
    let reads = expr::parse("interp(min(-a, b**n), c, 1, pi, s)").unwrap();
    for name in ["a", "b", "n", "c", "pi", "s"] {
        assert!(reads.reads(name), "{name}");
    }
    assert!(!reads.reads("r") && !reads.reads("min"));
}

#[test]
fn a_formula_that_has_no_value_says_why() {
    let mut b = book();
    for (formula, says) in [
        ("a**s", "a power has a unit"),
        ("zz", "zz is not a line"),
        ("a + s", "units do not agree in a sum"),
        ("a - s", "units do not agree in a difference"),
        ("max(a, s)", "units do not agree in max"),
        ("min(a, b, s)", "units do not agree in min"),
        ("min(a)", "min takes two or more values"),
        ("max()", "max takes two or more values"),
        ("sin(a, b)", "sin takes one value"),
        ("nope(n)", "no function nope"),
        ("sin(a)", "sin of a quantity with a unit: m"),
        ("floor(a)", "floor of a quantity with a unit"),
        ("exp(a)", "exp of a quantity with a unit"),
        ("a**r**n", "cannot be raised"),
        ("(a - a)**(-1)", "division by zero"),
        ("a / (b - b)", "division by zero"),
        ("sqrt(-n)", "square root of a number below zero"),
        ("(-n)**r", "square root of a number below zero"),
        ("(-n)**(r*r)", "broken power of a number below zero"),
        ("n**(n**n**2)", "too large"),
        ("a**sqrt(2)", "too fine"),
        ("asin(n)", "asin of a number not between"),
        ("acos(-n)", "acos of a number not between"),
        ("interp(a, a, b, a, c)", "the same place"),
        ("interp(c + c, a, b, b, c)", "outside the two rows"),
        ("interp(a - a, a, b, b, c)", "outside the two rows"),
        ("interp(s, a, b, b, c)", "units do not agree in interp"),
        ("interp(a, s, b, b, c)", "units do not agree in interp"),
        ("interp(a, a, b, s, c)", "units do not agree in interp"),
        ("interp(a, a, b, b, s)", "units do not agree in interp"),
        ("interp(a)", "interp takes x, x0, y0, x1, y1"),
    ] {
        let why = why(&mut b, &line("y", formula, ""));
        assert!(why.contains(says), "{formula}: {why}");
    }
    // Both ends of a table, named either way round, and a power of a unit.
    for (formula, unit, shows) in [
        ("interp(a, a, b, c, c)", "m", "4"),
        ("interp(c, a, b, c, c)", "m", "5"),
        ("interp(a, c, c, a, b)", "m", "4"),
        ("interp(b, c, c, a, b)", "m", "4.5"),
        ("(a*a)**r", "m", "3"),
        ("(a*a*a*a)**(r*r)", "m", "3"),
        ("(a*a)**(r*(n - n + 2 + 1))", "m^3", "27"),
        ("abs(a - b)", "m", "1"),
        ("min(c, a, b)", "m", "3"),
        ("max(c, a, b)", "m", "5"),
        ("n**(r + r)", "", "7"),
        ("(n - n)**r", "", "0"),
        ("sqrt(a*a + b*b)", "m", "5"),
    ] {
        let got = book().add(&line("y", formula, unit)).map(|s| s.shows);
        assert_eq!(got, Ok(shows.to_string()), "{formula}");
    }
    // A power within its bound of a whole number is that number.
    let shows = |f: &str| book().add(&line("y", f, "m^2")).map(|s| s.shows);
    assert_eq!(shows("a**(sqrt(2)*sqrt(2))"), Ok("9".to_string()));
    let shows = |f: &str| book().add(&line("y", f, "")).map(|s| s.shows);
    assert_eq!(shows("(n - n)**(sqrt(2)*sqrt(2))"), Ok("0".to_string()));
}

#[test]
fn numbers_at_their_limits() {
    let long = |n: usize| format!("{}1", "0".repeat(n - 1));
    assert!(Rat::parse(&long(om_calc::num::MAX_NUMBER)).is_ok());
    assert!(Rat::parse(&long(om_calc::num::MAX_NUMBER + 1))
        .unwrap_err()
        .0
        .contains("characters"));
    for (text, read) in [
        ("1e1000", true),
        ("1e-1000", true),
        ("1e1001", false),
        ("1e-1001", false),
    ] {
        assert_eq!(Rat::parse(text).is_ok(), read, "{text}");
    }
    assert!(Rat::int(2).powi(4128).is_ok());
    assert!(Rat::int(2).powi(4129).is_err());
}

#[test]
fn units_and_their_limits() {
    for name in ["degC", "degF", "\u{b0}C", "\u{b0}F"] {
        assert!(
            parse_unit(name).unwrap_err().0.contains("its own zero"),
            "{name}"
        );
    }
    for name in ["C", "F"] {
        assert!(
            parse_unit(name).unwrap_err().0.contains("two ways"),
            "{name}"
        );
    }
    for name in ["ton", "tons"] {
        assert!(
            parse_unit(name).unwrap_err().0.contains("which ton"),
            "{name}"
        );
    }
    for text in ["m^", "m^1.5", "*m", "m*", "m//s", "^2"] {
        assert!(
            parse_unit(text).unwrap_err().0.contains("cannot be read"),
            "{text}"
        );
    }
    assert_eq!(dims_text(&parse_unit("  ").unwrap().1), "none");
    assert_eq!(dims_text(&parse_unit("m / m").unwrap().1), "none");
    assert_eq!(dims_text(&parse_unit("kg/m*s").unwrap().1), "kg m^-1 s");
    // A power of 2 to 9 may stand without its sign, of a known unit only.
    for (name, known) in [("m2", true), ("m9", true), ("m10", false), ("é2", false)] {
        assert_eq!(strange(name).unwrap().is_empty(), known, "{name}");
    }
    assert_eq!(parse_unit("ft2").unwrap(), parse_unit("ft^2").unwrap());
    // The bits of a scale bound the power of any unit, 1 m too.
    assert!(parse_unit("m^8256").is_ok());
    assert!(parse_unit("m^8257").unwrap_err().0.contains("bits"));
    // Each power is within that; their sum is checked all the same.
    let many = "m^8000*m^8000";
    assert_eq!(dims_text(&parse_unit(many).unwrap().1), "m^16000");
}

/// What a recheck says of `again` for a line `first`.
fn same(first: &str, unit: &str, again: &str) -> bool {
    let mut b = book();
    b.add(&line("x", first, unit)).unwrap();
    match b.add(&recheck("x", again)) {
        Ok(_) => false,
        Err(e) => {
            assert!(e.0.contains("same formula"), "{first} by {again}: {e}");
            true
        }
    }
}

#[test]
fn what_is_the_same_formula_and_what_is_another_route() {
    for (first, unit, again) in [
        // Zero terms and factors.
        ("a", "m", "a + 0*b"),
        ("a", "m", "a + (b - b)*0"),
        ("a", "m", "a + b - b"),
        ("a*b", "m^2", "a*b + (a - a)*(b + c)"),
        // A number times a sum is the sum's terms.
        ("a + b", "m", "2*(a + b)/2"),
        ("(a - b)*c", "m^2", "-(b - a)*c"),
        // Powers cancel and gather.
        ("a", "m", "a*b/b"),
        ("a", "m", "a*n**0"),
        ("a*a*a", "m^3", "a**2*a"),
        ("(a + b)**2", "m^2", "(a + b)*(b + a)"),
        ("a + b", "m", "(a + b)**2/(a + b)"),
        // Roots.
        ("a*sqrt(n)*sqrt(n)", "m", "n*a"),
        ("a*sqrt(2)", "m", "2**(1/2)*a"),
        ("a*sqrt(2*r)", "m", "sqrt(r*2)*a"),
        // Calls: the order in min and max, the rows of a table.
        ("min(a, b)*sin(r)", "m", "sin(r)*min(b, a)"),
        ("interp(a, a, b, c, c)", "m", "interp(a, c, c, a, b)"),
        ("a*n**r", "m", "n**r*a"),
    ] {
        assert!(same(first, unit, again), "{first} by {again}");
    }
    for (first, unit, again) in [
        ("a + b", "m", "max(a + b, a)"),
        ("a*(b + c)", "m^2", "a*b + a*c"),
        ("a*sqrt(2*2)", "m", "a + a"),
        ("a*sqrt(2)*sqrt(2)", "m", "a + a"),
        ("abs(a - b)", "m", "abs(b - a)"),
        ("max(b - a, a)", "m", "max(a, (b - a)*(c - b))"),
    ] {
        let mut b = book();
        b.add(&line("x", first, unit)).unwrap();
        let got = b.add(&recheck("x", again));
        assert!(
            !got.as_ref().is_err_and(|e| e.0.contains("same formula")),
            "{first} by {again}: {got:?}"
        );
    }
    // A line that only renames another is put back, on either side.
    let mut b = book();
    for (name, formula) in [("p", "a*b"), ("q", "p"), ("x", "q + q")] {
        b.add(&line(name, formula, "m^2")).unwrap();
    }
    for (name, again) in [("x", "2*p"), ("q", "a*b")] {
        let why = why(&mut b, &recheck(name, again));
        assert!(
            why.contains("same formula") || why.contains("uses"),
            "{why}"
        );
    }
    let why = why(&mut b, &recheck("x", "p + p"));
    assert!(why.contains("same formula"), "{why}");
}

#[test]
fn an_inexact_route_agrees_within_what_is_not_known_and_a_part_in_1e30() {
    let mut b = book();
    b.add(&line("x", "a*sqrt(2)", "m")).unwrap();
    let says = why(&mut b, &recheck("x", "b*sqrt(2)"));
    assert!(
        says.starts_with("x is 4.24264068712 and its recheck 5.65685424949 m"),
        "{says}"
    );
    assert_eq!(
        b.add(&recheck("x", "sqrt(c*c - b*b + a*a)"))
            .map(|s| s.shows),
        Ok("agrees".to_string())
    );
    // A route of which too little is known confirms nothing.
    let says = why(
        &mut b,
        &recheck("x", "a*sqrt(2)*n**n - a*sqrt(2)*n**n + a*n"),
    );
    assert!(says.contains("not the line") || !says.is_empty());
    // Exact on both sides: not a hair apart.
    b.add(&line("e", "a", "m")).unwrap();
    assert!(b.add(&recheck("e", "a + a*r**n**2")).is_err());
}

#[test]
fn cells_at_the_edges_of_a_sheet() {
    let mut b = Book::new();
    b.add(&given("big", "1e300", "")).unwrap();
    b.add(&given("past", "1e301", "")).unwrap();
    b.add(&given("small", "-1e-301", "")).unwrap();
    b.add(&entry(r#"{"given":"odd","value":"1","source":"\u0001\t\ufffe<"}"#).unwrap())
        .unwrap();
    b.add(
        &entry(&format!(
            r#"{{"given":"long","value":"1","source":"{}"}}"#,
            "s".repeat(40_000)
        ))
        .unwrap(),
    )
    .unwrap();
    // A formula longer than a cell takes is written as its value: a table's
    // first place is named more than once, so nesting it doubles the cells.
    b.add(&given("two", "2", "")).unwrap();
    let mut wide = "odd".to_string();
    for _ in 0..12 {
        wide = format!("interp(odd,{wide},odd,two,odd)");
    }
    b.add(&line("wide", &wide, "")).unwrap();
    let label = "a label of more than thirty-one characters".to_string();
    let bytes = om_calc::xlsx(&[(label, b)]).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let big = format!("1{}", "0".repeat(300));
    assert!(text.contains(&format!("<v>{big}</v>")), "1e300 is a number");
    assert!(text.contains(&format!("<t xml:space=\"preserve\">{big}0</t>")));
    assert!(text.contains("<t xml:space=\"preserve\">-0.000"));
    assert!(text.contains(" \t &lt;"));
    assert!(text.contains(&"s".repeat(32_000)) && !text.contains(&"s".repeat(32_001)));
    let longest = text
        .split("<f>")
        .skip(1)
        .map(|f| f.split("</f>").next().unwrap().len())
        .max();
    assert!(longest.is_some_and(|n| n < 8_000), "{longest:?}");
    assert!(text.contains("<sheet name=\"1 a label of more than thirty-o\""));
}

#[test]
fn a_zero_is_compared_by_its_own_size_in_a_sheet() {
    let mut b = book();
    b.add(&line("z", "sqrt(2)*sqrt(2) - 2", "")).unwrap();
    b.add(&recheck("z", "sin(pi)")).unwrap();
    let bytes = om_calc::xlsx(&[("z".into(), b)]).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("<f>IF(ABS(C11)&lt;=1E-9,&quot;yes&quot;,&quot;NO&quot;)</f>"));
    assert!(text.contains("<f>ABS(C5-D5)</f>"), "no part of zero");
}

#[test]
fn a_refused_name_is_cleared_by_the_one_that_is_held() {
    let (text, _) = call("", Action::Run, &[given("a", "3", "m")], &[]).unwrap();
    let entries = [
        given("a", "4", "m"),
        given("a", "3", "m"),
        line("y", "a", "m"),
    ];
    let (_, report) = call(&text, Action::Run, &entries, &[]).unwrap();
    assert!(report.contains("y = 3 m"), "{report}");
    // One entry refused alone needs no word on the others.
    let (_, report) = call(&text, Action::Run, &[given("a", "4", "m")], &[]).unwrap();
    assert!(!report.contains("were not entered"), "{report}");
    // A recheck of a refused line rests on it, though its formula does not.
    let entries = [line("x", "a + zz", "m"), recheck("x", "a")];
    let (_, report) = call(&text, Action::Run, &entries, &[]).unwrap();
    assert!(
        report.contains("it rests on x, which was refused"),
        "{report}"
    );
}

#[test]
fn a_line_named_pi_may_follow_lines_that_do_not_use_pi() {
    let mut b = book();
    b.add(&line("p", "a*b", "m^2")).unwrap();
    assert!(b.add(&given("pi", "3", "")).is_ok());
}

#[test]
fn where_one_route_is_not_exact_a_part_in_1e30_is_allowed() {
    let mut b = book();
    b.add(&given("hair", "1e-33", "m")).unwrap();
    b.add(&line("x", "a", "m")).unwrap();
    b.add(&line("y", "a*sqrt(n)*sqrt(n)/n", "m")).unwrap();
    assert!(b.add(&recheck("x", "a*sqrt(n)*sqrt(n)/n + hair")).is_ok());
    assert!(b.add(&recheck("y", "a + hair")).is_ok());
    assert!(b.add(&recheck("x", "a*b/b*c/c + hair*n/n")).is_err());
}

#[test]
fn what_rests_on_an_unchecked_line_is_open() {
    let mut b = book();
    b.add(&line("p", "a*b", "m^2")).unwrap();
    b.add(&line("q", "p + a*a", "m^2")).unwrap();
    b.add(&recheck("q", "a*(a + b)")).unwrap();
    let open = b.open();
    assert_eq!(open.len(), 2, "{open:?}");
    assert_eq!(open[1], ("q".to_string(), "rests on p".to_string()));
}

#[test]
fn a_number_is_no_unit_and_no_name() {
    assert_eq!(strange("%2").unwrap(), ["%2"]);
}

#[test]
fn more_formulas_that_are_not_the_same() {
    for (first, unit, again) in [
        // A root of a number is not the number.
        ("sqrt(2*a*a)", "m", "2*a"),
        ("sqrt(2*2*a*a*2)", "m", "2*2*a"),
        // Only sqrt is a root.
        ("a*sin(r)", "m", "a*sqrt(r)"),
        // Powers count inside a function too.
        ("min(r**2, r)", "1", "min(r**3, r)"),
    ] {
        let mut b = book();
        b.add(&line("x", first, unit)).unwrap();
        let got = b.add(&recheck("x", again));
        assert!(
            !got.as_ref().is_err_and(|e| e.0.contains("same formula")),
            "{first} by {again}: {got:?}"
        );
    }
    // Twice a name, or its square, is not just the name.
    for formula in ["a + a", "a*a/b"] {
        let mut b = book();
        let unit = "m";
        b.add(&line("p", formula, unit)).unwrap();
        b.add(&line("x", "p", unit)).unwrap();
        let got = b.add(&recheck("x", "a"));
        assert!(
            !got.as_ref().is_err_and(|e| e.0.contains("same formula")),
            "{formula}: {got:?}"
        );
    }
}

#[test]
fn a_sheet_has_its_headings_frozen_panes_and_styles() {
    let mut b = book();
    b.add(&line("p", "a*b", "m^2")).unwrap();
    let bytes = om_calc::xlsx(&[("one".into(), b)]).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    for part in [
        "Workbook of one",
        "<row r=\"1\">",
        "Computation workbook",
        "Second routes",
        "Id=\"rId4\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\"",
    ] {
        assert!(text.contains(part), "{part}");
    }
    // Each sheet's head row, the last frozen one, is in the head style.
    for sheet in text.split("<sheetData>").skip(1) {
        assert!(sheet.contains("<c r=\"A4\" s=\"2\""), "{}", &sheet[..600]);
    }
    // Columns and rows are counted from 1.
    assert!(!text.contains("<col min=\"0\"") && !text.contains("<row r=\"0\""));
    let frozen: Vec<(&str, &str)> = text
        .split("ySplit=\"")
        .skip(1)
        .map(|t| {
            let split = t.split('"').next().unwrap();
            let top = t.split("topLeftCell=\"A").nth(1).unwrap();
            (split, top.split('"').next().unwrap())
        })
        .collect();
    assert!(!frozen.is_empty());
    for (split, top) in frozen {
        assert_eq!(split.parse::<u32>().unwrap() + 1, top.parse().unwrap());
    }
}

#[test]
fn a_line_proved_by_way_of_a_later_one_is_not_open() {
    let mut b = book();
    b.add(&line("x", "a*(b + c)", "m^2")).unwrap();
    b.add(&line("y", "a*b + a*c", "m^2")).unwrap();
    b.add(&recheck("y", "c*(a + b) - b*(c - a)")).unwrap();
    b.add(&recheck("x", "y")).unwrap();
    b.add(&line("w", "x + a*a", "m^2")).unwrap();
    b.add(&recheck("w", "a*(a + b + c)")).unwrap();
    assert!(b.open().is_empty(), "{:?}", b.open());
}

#[test]
fn only_a_line_that_is_a_name_alone_is_put_back() {
    // p is twice a, not a itself: by way of a it is another route.
    let mut b = book();
    b.add(&line("p", "a + a", "m")).unwrap();
    b.add(&line("x", "p + b", "m")).unwrap();
    assert!(b.add(&recheck("x", "a + a + b")).is_ok());
}
