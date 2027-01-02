//! The format as text: what a block is, what a freeze line is, and what is
//! refused of each.
//!
//! Provenance: written in this repository (2027-01-02, crate audit). The test
//! of the markers came from `src/lib.rs`, and the assertions on [`block`] from
//! `om-freeze/tests/freeze.rs` (packet P7-04).

use om_prereg::{block, check_commit, check_date, check_id, parse_freeze, Entry};

const ONE: &str = "<!-- PREREG:PR-X:BEGIN -->\nalpha\n<!-- PREREG:PR-X:END -->\n";

fn hex(c: char, n: usize) -> String {
    String::from(c).repeat(n)
}

#[test]
fn the_block_is_what_stands_between_the_markers() {
    assert_eq!(block(ONE, "PR-X").unwrap(), "\nalpha\n");
    let around = format!("before\n{ONE}after <!-- PREREG:PR-Y:BEGIN -->b<!-- PREREG:PR-Y:END -->");
    assert_eq!(block(&around, "PR-X").unwrap(), "\nalpha\n");
    assert_eq!(block(&around, "PR-Y").unwrap(), "b");
}

#[test]
fn a_block_that_is_missing_unterminated_or_repeated_is_refused_by_name() {
    let why = |doc: &str| block(doc, "PR-X").unwrap_err();
    assert_eq!(why("no markers here\n"), "missing block PR-X");
    // An end with no begin before it.
    assert_eq!(why("<!-- PREREG:PR-X:END -->"), "missing block PR-X");
    let open = "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nhello\n";
    assert_eq!(why(open), "unterminated block PR-X");
    let twice = format!("{ONE}{}", ONE.replace("alpha", "beta"));
    let again = "repeated markers for block PR-X";
    assert_eq!(why(&twice), again);
    assert_eq!(why(&format!("{ONE}<!-- PREREG:PR-X:BEGIN -->")), again);
    assert_eq!(why(&format!("{ONE}<!-- PREREG:PR-X:END -->")), again);
}

#[test]
fn an_id_is_letters_digits_and_hyphens_after_a_letter() {
    for id in ["A", "PR-MLX-1", "a-"] {
        assert_eq!(check_id(id), Ok(()), "{id}");
    }
    for id in ["", "1A", "-A", "A B", "A_1", "A:BEGIN", "Å", "PRÅ"] {
        assert!(check_id(id).unwrap_err().starts_with("id "), "{id}");
        assert!(block(ONE, id).unwrap_err().starts_with("id "), "{id}");
    }
}

#[test]
fn a_commit_is_40_or_64_lowercase_hex() {
    assert_eq!(check_commit(&hex('0', 40)), Ok(()));
    assert_eq!(check_commit(&hex('f', 64)), Ok(()));
    for bad in [
        hex('a', 39),
        hex('a', 41),
        hex('a', 63),
        hex('a', 65),
        hex('A', 40),
        hex('g', 40),
    ] {
        assert!(check_commit(&bad).is_err(), "{bad}");
    }
}

#[test]
fn a_date_is_a_day_of_the_calendar() {
    for date in [
        "0000-01-01",
        "2026-12-31",
        "2026-10-09",
        "2026-01-31",
        "2026-04-30",
        "2026-02-28",
        // Leap years: every fourth, but of the hundreds only every fourth.
        "2024-02-29",
        "2000-02-29",
        "0000-02-29",
        "0004-02-29",
    ] {
        assert_eq!(check_date(date), Ok(()), "{date}");
    }
    for date in [
        "2026-00-01",
        "2026-13-01",
        "2026-01-00",
        "2026-01-32",
        "2026-02-31",
        "2026-02-29",
        "2024-02-30",
        "1900-02-29",
        "2100-02-29",
        "2026-04-31",
        "2026-06-31",
        "2026-09-31",
        "2026-11-31",
        "2026-1-01",
        "2026-01-001",
        "2026/01-01",
        "2026-01/01",
        "x026-01-01",
        "2026-x1-01",
        // `:` is the byte after `9`: read as a digit it would make month 10.
        "2026-0:-01",
        "2026-01-x1",
        "",
    ] {
        assert!(check_date(date).is_err(), "{date}");
    }
}

#[test]
fn a_freeze_file_is_one_line_an_id_and_prints_back_as_it_was() {
    assert_eq!(parse_freeze(""), Ok(Vec::new()));
    let (sum, commit) = (hex('0', 64), hex('b', 40));
    let text = format!("PR-A {sum} {commit} 2026-12-14\nPR-B {sum} {commit} 2026-12-15\n");
    let read = parse_freeze(&text).unwrap();
    assert_eq!(
        (read[0].id.as_str(), read[1].date.as_str()),
        ("PR-A", "2026-12-15")
    );
    assert_eq!((&read[0].sha256, &read[0].commit), (&sum, &commit));
    let back: String = read.iter().map(|e| e.line() + "\n").collect();
    assert_eq!(back, text);
}

#[test]
fn a_freeze_file_in_another_form_is_refused_by_line() {
    let (sum, commit) = (hex('0', 64), hex('b', 40));
    let line = format!("PR-A {sum} {commit} 2026-12-14");
    let why = |text: String| parse_freeze(&text).unwrap_err();
    let lf = why(format!("{line}\r\n"));
    assert!(lf.contains("LF line endings"), "{lf}");
    let end = why(line.clone());
    assert!(end.contains("end with a newline"), "{end}");
    let spaces = "need id, SHA-256, commit and date";
    for bad in [
        String::new(),
        line.replacen(' ', "  ", 1),
        format!("{line} more"),
        format!("{line} "),
        format!("PR-A {sum} {commit}"),
        format!("PR-A  {commit} 2026-12-14"),
    ] {
        let said = why(format!("PR-Z {sum} {commit} 2026-12-14\n{bad}\n"));
        assert!(
            said.starts_with("line 2: ") && said.contains(spaces),
            "{bad:?}: {said}"
        );
    }
    let said = why(format!("{line}\n{line}\n"));
    assert_eq!(said, "second entry for PR-A");
    for (bad, what) in [
        (line.replacen("PR-A", "1", 1), "id "),
        (line.replacen(&sum, &hex('0', 63), 1), "hash "),
        (line.replacen(&sum, &hex('G', 64), 1), "hash "),
        (line.replacen(&commit, "abc", 1), "commit "),
        (line.replacen("2026-12-14", "2026-13-14", 1), "date "),
    ] {
        let said = why(format!("{bad}\n"));
        assert!(said.starts_with(&format!("line 1: {what}")), "{said}");
    }
}

#[test]
fn an_entry_is_made_only_of_fields_that_pass() {
    let (sum, commit) = (hex('0', 64), hex('b', 64));
    let made = Entry::new("PR-A", &sum, &commit, "2026-12-14").unwrap();
    assert_eq!(made.line(), format!("PR-A {sum} {commit} 2026-12-14"));
    assert!(Entry::new("PR A", &sum, &commit, "2026-12-14").is_err());
    assert!(Entry::new("PR-A", "0", &commit, "2026-12-14").is_err());
    assert!(Entry::new("PR-A", &sum, "0", "2026-12-14").is_err());
    assert!(Entry::new("PR-A", &sum, &commit, "today").is_err());
}
