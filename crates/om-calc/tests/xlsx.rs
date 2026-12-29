//! The Excel workbook: what its cells say, and, where a spreadsheet program
//! is installed, that it works every number to the calculator's.
//!
//! Provenance: written in this repository (2026-12-28, §8.4.78). The values
//! are our own, not taken from any task.

use om_calc::{Book, Entry};
use om_json::parse;

/// One line of each kind of formula the calculator reads.
const LINES: &str = r#"
{"given":"q","value":"1,250","unit":"psf","source":"loads.csv <line 2> & \"note\""}
{"given":"s","value":"2.5","unit":"ft","source":"plan A-1"}
{"given":"k","value":"3","source":"table 4"}
{"line":"P","formula":"q * s**2","unit":"kN","why":"load on one post"}
{"line":"neg","formula":"-s**2","unit":"ft^2"}
{"line":"root","formula":"sqrt(P*P) + abs(-P)","unit":"lb"}
{"line":"third","formula":"(k*s*s*s)**(1/k)","unit":"ft"}
{"line":"count","formula":"ceil(k/2) + floor(k/2)"}
{"line":"trig","formula":"sin(k)**2 + cos(k)**2 + tan(k) + atan(k) + asin(1/k) + acos(1/k)"}
{"line":"logs","formula":"exp(1/k) + ln(k) + log10(k) + pi"}
{"line":"read","formula":"interp(k, 2, s, 2*2, 2*s)","unit":"ft"}
{"line":"most","formula":"max(P, 2*P) - min(P, 2*P)","unit":"kN"}
{"recheck":"P","formula":"max(q*s*s, q*s*s/2)"}
{"recheck":"trig","formula":"1 + sin(k)/cos(k) + atan(k) + pi/2","within":"0.01","because":"an identity"}
{"line":"nil","formula":"sqrt(k)*sqrt(k) - k"}
{"recheck":"nil","formula":"sin(pi)"}
{"given":"under","value":"2.9999999999","source":"x"}
{"given":"over","value":"3.0000000004","source":"x"}
{"given":"tenth","value":"0.1","source":"x"}
{"given":"hair","value":"2.99999999999999999999","source":"x"}
{"line":"down","formula":"floor(under)"}
{"line":"up","formula":"ceil(over)"}
{"line":"held","formula":"floor(tenth*k/tenth)"}
{"line":"plain","formula":"floor(hair)"}
"#;

fn book() -> Book {
    let mut book = Book::default();
    for line in LINES.trim().lines() {
        let node = parse(line.as_bytes()).unwrap();
        let entry = Entry::from_json(&node, line.as_bytes()).unwrap();
        book.add(&entry).unwrap_or_else(|e| panic!("{line}: {e}"));
    }
    book
}

fn file() -> Vec<u8> {
    om_calc::xlsx(&[("lead".into(), book()), ("a/b:c".into(), book())]).unwrap()
}

#[test]
fn the_cells_are_inputs_with_sources_and_live_formulas() {
    let bytes = file();
    assert_eq!(bytes, file());
    // Stored, so the parts can be read as they are.
    let text = String::from_utf8_lossy(&bytes);
    for part in [
        // An input is a typed number in blue; its source is beside it.
        "<c r=\"C5\" s=\"3\"><v>1250</v></c>",
        "loads.csv &lt;line 2&gt; &amp; &quot;note&quot;",
        "<c r=\"F5\"><f>C5*E5</f>",
        // A line is a formula over the cells it names.
        "<c r=\"F8\"><f>(F5*((F6)^(2)))</f>",
        "<c r=\"C8\"><f>F8/E8</f>",
        "(-(((F6)^(2))))",
        // P is read by others, so it is not a result; `most` is one.
        "<f>'1 lead'!C16</f>",
        "sheet name=\"2 a b c\"",
        "NOT TO BE USED: no second route",
        "fullCalcOnLoad=\"1\"",
    ] {
        assert!(text.contains(part), "{part}");
    }
    assert!(!text.contains("<f>'1 lead'!C8</f>"));
}

#[test]
fn a_printed_sheet_is_one_page_wide() {
    let text = String::from_utf8_lossy(&file()).into_owned();
    let sheets = text.matches("<sheetData>").count();
    for part in [
        "<sheetPr><pageSetUpPr fitToPage=\"1\"/></sheetPr><sheetViews>",
        "</sheetData><pageSetup orientation=\"landscape\" fitToWidth=\"1\" fitToHeight=\"0\"/></worksheet>",
    ] {
        assert_eq!(text.matches(part).count(), sheets, "{part}");
    }
}

/// Opens the file in LibreOffice, which works every formula again, and looks
/// for a line whose value there is not the calculator's.
#[test]
fn a_spreadsheet_program_works_every_line_to_the_same_value() {
    if std::process::Command::new("soffice")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("not run: soffice is not installed");
        return;
    }
    let dir = std::env::temp_dir().join(format!("om-calc-xlsx-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("book.xlsx");
    std::fs::write(&path, file()).unwrap();
    let out = std::process::Command::new("soffice")
        .arg(format!(
            "-env:UserInstallation=file://{}",
            dir.join("home").display()
        ))
        .args([
            "--headless",
            "--convert-to",
            "csv:Text - txt - csv (StarCalc):44,34,76,1,,0,false,true,false,false,false,-1",
        ])
        .arg("--outdir")
        .args([&dir, &path])
        .output()
        .unwrap();
    let read = |sheet: &str| {
        let at = dir.join(format!("book-{sheet}.csv"));
        std::fs::read_to_string(&at).unwrap_or_else(|e| panic!("{at:?}: {e}; {out:?}"))
    };
    let lead = read("1 lead");
    let rows: Vec<&str> = lead.lines().skip(4).collect();
    assert_eq!(rows.len(), 21, "{lead}");
    for row in rows {
        assert!(row.ends_with(",yes"), "{row}");
    }
    let again = read("Rechecks");
    assert_eq!(again.matches(",yes").count(), 6, "{again}");
    let found = read("Results");
    assert!(
        found.contains("most,") && !found.contains("Err:"),
        "{found}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
