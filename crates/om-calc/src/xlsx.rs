//! The workbooks as one Excel file whose cells work the numbers again.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
//! No source file is carried. The parts and their names are those of ECMA-376
//! (Office Open XML), parts 1 and 2; the archive is a plain zip of stored files.
//!
//! - `Results` lists every line that no other line reads: what the work came
//!   to, each a reference to its cell.
//! - Each book has a sheet, one row a line, in the order they were entered. A
//!   given is a typed number with its source. A line is a formula over the
//!   cells of the lines it names. Formulas work in SI base units (column F),
//!   as the calculator does, and column E turns SI into the line's own unit.
//! - `Rechecks` works every second route and compares it with the first.
//!
//! Column J holds the calculator's own value as a typed number and column K
//! compares the two, so a reader sees two engines agree: exact arithmetic
//! here, and whatever program opened the file. That program works in binary
//! floating point, so they agree to [`NEAR`], not to the last digit.
//!
//! The same books give the same bytes: nothing of the clock or the machine is
//! in the file.

use crate::book::{Book, Kind, Row};
use crate::expr::{self, Expr};
use crate::num::{refuse, written, Rat, Refused};
use crate::units::{dims_text, parse_unit};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// The part of a value two engines may differ by and still agree. A line that
/// is zero to the calculator has no part, so its cell is checked as
/// |C| <= NEAR in the line's own unit: the sheet cannot tell a value under
/// that in that unit from zero.
pub const NEAR: &str = "1E-9";
/// The digits a binary64 cell keeps of a value.
const DIGITS: u32 = 17;
/// The digits `floor` and `ceil` round their argument to: a cell's noise is
/// under them, and what the calculator knows of a value is not.
const ROUNDED: u32 = 13;
/// The longest formula and text a cell takes, less some room.
const FORMULA: usize = 8_000;
const TEXT: usize = 32_000;
/// Powers of ten past this are not numbers of a cell.
const POWER: i64 = 300;
/// Rows above the first line of a book's sheet.
const HEAD: usize = 4;

/// The looks of a cell, by their place in `cellXfs`.
#[derive(Clone, Copy)]
enum Look {
    Plain = 0,
    Title = 1,
    Head = 2,
    /// A typed number: blue, as inputs are marked by custom.
    Input = 3,
    Wrap = 4,
}

enum Cell {
    None,
    Text(String, Look),
    /// A number, and whether it was typed in as an input.
    Number(String, Look),
    /// A formula and what it comes to.
    Formula(String, Found),
}

/// What a formula's cell shows before the file is worked again.
enum Found {
    Number(String),
    Text(&'static str),
}

struct Sheet {
    name: String,
    widths: &'static [u32],
    rows: Vec<Vec<Cell>>,
    /// The rows that stay in sight.
    frozen: usize,
}

fn text(t: impl Into<String>) -> Cell {
    let t = t.into();
    if t.is_empty() {
        Cell::None
    } else {
        Cell::Text(t, Look::Plain)
    }
}

fn wrapped(t: impl Into<String>) -> Cell {
    match text(t) {
        Cell::Text(t, _) => Cell::Text(t, Look::Wrap),
        other => other,
    }
}

fn heads(names: &[&str]) -> Vec<Cell> {
    let head = |n: &&str| Cell::Text((*n).to_string(), Look::Head);
    names.iter().map(head).collect()
}

fn title(t: impl Into<String>) -> Vec<Cell> {
    vec![Cell::Text(t.into(), Look::Title)]
}

/// The value as a cell's number; `None` when a cell cannot hold it.
fn number(x: &Rat) -> Result<Option<String>, Refused> {
    if x.exponent().is_some_and(|e| e.abs() > POWER) {
        return Ok(None);
    }
    Ok(Some(written(&x.round_sig(DIGITS)?, DIGITS)))
}

fn typed(x: &Rat, look: Look) -> Result<Cell, Refused> {
    Ok(match number(x)? {
        Some(n) => Cell::Number(n, look),
        None => text(written(x, DIGITS)),
    })
}

/// A formula that comes to `x`; where there is none, `x` written plain.
fn live(formula: Option<String>, x: &Rat) -> Result<Cell, Refused> {
    Ok(match (number(x)?, formula) {
        (Some(n), Some(f)) => Cell::Formula(f, Found::Number(n)),
        (Some(n), None) => Cell::Number(n, Look::Plain),
        (None, _) => text(written(x, DIGITS)),
    })
}

/// The places `floor` (`ceil` false) or `ceil` of `arg` rounds to before it
/// cuts: those of [`ROUNDED`] digits of the value. `None` where that rounding
/// would not give the calculator's answer.
fn places(book: &Book, arg: &Expr, ceil: bool) -> Result<Option<i64>, Refused> {
    let at = book.worked(arg)?;
    let call = Expr::Call(
        if ceil { "ceil" } else { "floor" }.to_string(),
        vec![arg.clone()],
    );
    let answer = book.worked(&call)?;
    let places = i64::from(ROUNDED) - 1 - at.exponent().unwrap_or(0);
    let scale = Rat::int(10).powi(places)?;
    // As a spreadsheet's ROUND: half away from zero. A cell holds a value to
    // a part in 10^15, so both sides of that must cut to the same.
    let noise = at.abs().mul(&Rat::ratio(1, 1_000_000_000_000_000))?;
    for held in [at.sub(&noise)?, at.add(&noise)?] {
        let y = held.abs().mul(&scale)?.add(&Rat::ratio(1, 2))?.floor();
        let y = if held.is_negative() { y.neg() } else { y };
        let rounded = y.div(&scale)?;
        let cut = if ceil {
            rounded.ceil()
        } else {
            rounded.floor()
        };
        if cut != answer {
            return Ok(None);
        }
    }
    Ok(Some(places))
}

/// A formula of the calculator as one of a spreadsheet, over cells in SI.
/// Every part is in brackets: a minus binds tighter than a power there.
/// `None` where a spreadsheet cannot hold it or would not give its value. A
/// part is at most [`FORMULA`] long before it is used in another, so one that
/// is named twice cannot grow without bound.
fn formula(
    e: &Expr,
    cells: &HashMap<&str, String>,
    book: &Book,
) -> Result<Option<String>, Refused> {
    macro_rules! part {
        ($e:expr) => {
            match formula($e, cells, book)? {
                Some(part) => part,
                None => return Ok(None),
            }
        };
    }
    let whole = match e {
        Expr::Name(n) => match cells.get(n.as_str()) {
            Some(cell) => cell.clone(),
            // A book's formulas name its lines and `pi` alone.
            None => "PI()".to_string(),
        },
        Expr::Int(v) => v.to_string(),
        Expr::Neg(x) => format!("(-({}))", part!(x)),
        Expr::Bin(op, a, b) => format!("({}{op}{})", part!(a), part!(b)),
        Expr::Pow(a, b) => format!("(({})^({}))", part!(a), part!(b)),
        Expr::Call(name, args) => {
            let mut written = Vec::with_capacity(args.len());
            for a in args {
                written.push(part!(a));
            }
            match (name.as_str(), written.as_slice()) {
                ("interp", [x, x0, y0, x1, y1]) => {
                    format!("({y0}+({y1}-{y0})*({x}-{x0})/({x1}-{x0}))")
                }
                // Rounded first, so that a whole number held a hair past
                // itself does not go to the next one.
                ("floor" | "ceil", [x]) => {
                    let ceil = name == "ceil";
                    let Some(places) = places(book, &args[0], ceil)? else {
                        return Ok(None);
                    };
                    if ceil {
                        format!("(-INT(-ROUND({x},{places})))")
                    } else {
                        format!("INT(ROUND({x},{places}))")
                    }
                }
                (
                    "sqrt" | "exp" | "ln" | "log10" | "sin" | "cos" | "tan" | "atan" | "asin"
                    | "acos" | "abs" | "min" | "max",
                    _,
                ) => format!("{}({})", name.to_uppercase(), written.join(",")),
                _ => return refuse(format!("{name} has no spreadsheet form")),
            }
        }
    };
    Ok((whole.len() <= FORMULA).then_some(whole))
}

/// A sheet's name: at most 31 characters, none of those a name may not hold,
/// and no two alike because of its number.
fn sheet_name(at: usize, name: &str) -> String {
    // `_x` would be read as the start of a character's code.
    let clean: String = name
        .replace("_x", " x")
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let whole = format!("{at} {}", clean.trim());
    whole
        .chars()
        .take(31)
        .collect::<String>()
        .trim()
        .to_string()
}

fn si_cells(book: &Book, sheet: Option<&str>) -> HashMap<String, String> {
    let at = |n: usize| match sheet {
        None => format!("F{}", HEAD + 1 + n),
        Some(s) => format!("'{s}'!F{}", HEAD + 1 + n),
    };
    let names = book.names().iter().enumerate();
    names.map(|(n, name)| (name.clone(), at(n))).collect()
}

fn borrowed(cells: &HashMap<String, String>) -> HashMap<&str, String> {
    cells.iter().map(|(k, v)| (k.as_str(), v.clone())).collect()
}

fn book_sheet(name: String, label: &str, book: &Book) -> Result<Sheet, Refused> {
    let cells = si_cells(book, None);
    let cells = borrowed(&cells);
    let open: HashMap<String, String> = book.open().into_iter().collect();
    let mut rows = vec![
        title(format!("Workbook of {label}")),
        vec![text(
            "Blue numbers are inputs, each with its source. Columns C and F are live formulas, in SI base units (F) and turned into the unit asked (C); E and J are written by the calculator. Where a formula would be too long, or a floor or ceiling would not come out as the calculator's, F is a number written plain; past 1e300 a value is text.",
        )],
        vec![],
        heads(&[
            "Name", "State", "Value", "Unit", "One unit in SI", "Value in SI", "SI units",
            "Formula, or source of a given", "Why", "The calculator's value", "Same",
        ]),
    ];
    for row in book.rows() {
        let at = rows.len() + 1;
        let e = row.entry;
        let unit = e.unit.clone().unwrap_or_default();
        let (scale, _) = parse_unit(&unit)?;
        let own = row.value.si.div(&scale)?;
        let (value, si, from) = if e.kind == Kind::Given {
            (
                typed(&own, Look::Input)?,
                live(Some(format!("C{at}*E{at}")), &row.value.si)?,
                e.source.clone().unwrap_or_default(),
            )
        } else {
            let written = e.formula.clone().unwrap_or_default();
            let worked = formula(&expr::parse(&written)?, &cells, book)?;
            (
                live(Some(format!("F{at}/E{at}")), &own)?,
                live(worked, &row.value.si)?,
                written,
            )
        };
        let state = match open.get(&e.name) {
            Some(why) => format!("{}, NOT TO BE USED: {why}", row.state.word()),
            None => row.state.word().to_string(),
        };
        // A value that is zero as far as the calculator knows comes out of
        // binary floating point as a hair beside it: no part of zero.
        let same = if own.is_zero() {
            format!("IF(ABS(C{at})<={NEAR},\"yes\",\"NO\")")
        } else {
            format!("IF(ABS(C{at}-J{at})<={NEAR}*ABS(J{at}),\"yes\",\"NO\")")
        };
        rows.push(vec![
            text(e.name.clone()),
            wrapped(state),
            value,
            text(unit),
            typed(&scale, Look::Plain)?,
            si,
            text(dims_text(&row.value.dims)),
            wrapped(from),
            wrapped(e.why.clone().unwrap_or_default()),
            typed(&own, Look::Plain)?,
            Cell::Formula(same, Found::Text("yes")),
        ]);
    }
    Ok(Sheet {
        name,
        widths: &[22, 16, 18, 12, 16, 18, 18, 48, 40, 20, 8],
        rows,
        frozen: HEAD,
    })
}

/// The lines of a book that no other line reads: what it came to.
pub fn results(book: &Book) -> Vec<Row<'_>> {
    let read: HashSet<&String> = book.rows().flat_map(|r| r.uses).collect();
    book.rows()
        .filter(|r| r.entry.kind == Kind::Line && !read.contains(&r.entry.name))
        .collect()
}

fn result_sheet(books: &[(String, Book)], names: &[String]) -> Result<Sheet, Refused> {
    let mut rows = vec![
        title("Computation workbook"),
        vec![text(
            "The results: every line that no other line reads. Each is worked on the sheet of its book.",
        )],
        vec![],
        heads(&["Result", "Value", "Unit", "State", "What it is", "Sheet"]),
    ];
    for ((_, book), sheet) in books.iter().zip(names) {
        let open: HashMap<String, String> = book.open().into_iter().collect();
        for row in results(book) {
            let e = row.entry;
            let at = book.names().iter().position(|n| *n == e.name);
            let at = HEAD + 1 + at.unwrap_or_default();
            let (scale, _) = parse_unit(e.unit.as_deref().unwrap_or(""))?;
            rows.push(vec![
                text(e.name.clone()),
                live(Some(format!("'{sheet}'!C{at}")), &row.value.si.div(&scale)?)?,
                text(e.unit.clone().unwrap_or_default()),
                wrapped(match open.get(&e.name) {
                    Some(why) => format!("NOT TO BE USED: {why}"),
                    None => row.state.word().to_string(),
                }),
                wrapped(e.why.clone().unwrap_or_default()),
                text(sheet.clone()),
            ]);
        }
    }
    Ok(Sheet {
        name: "Results".to_string(),
        widths: &[26, 18, 12, 22, 60, 30],
        rows,
        frozen: HEAD,
    })
}

fn recheck_sheet(books: &[(String, Book)], names: &[String]) -> Result<Sheet, Refused> {
    let mut rows = vec![
        title("Second routes"),
        vec![text(
            "Each line reached again by another formula, in SI base units, beside the first route's value.",
        )],
        vec![],
        heads(&[
            "Line", "Second route", "Second route in SI", "First route in SI", "Differs by (part)",
            "Allowed (part)", "Agrees", "Why a difference is allowed", "Sheet",
        ]),
    ];
    for ((_, book), sheet) in books.iter().zip(names) {
        let owned = si_cells(book, Some(sheet));
        let cells = borrowed(&owned);
        for row in book.rows() {
            for (again, _) in row.rechecks {
                let at = rows.len() + 1;
                let route = again.formula.clone().unwrap_or_default();
                let tree = expr::parse(&route)?;
                let second = book.worked(&tree)?;
                let first = &row.value.si;
                let zero = first.is_zero();
                let part = if zero {
                    second.sub(first)?.abs()
                } else {
                    second.sub(first)?.div(first)?.abs()
                };
                let allowed = match &again.within {
                    Some(w) => Rat::parse(w)?,
                    None => Rat::int(0),
                };
                rows.push(vec![
                    text(row.entry.name.clone()),
                    wrapped(route),
                    live(formula(&tree, &cells, book)?, &second)?,
                    live(Some(cells[row.entry.name.as_str()].clone()), first)?,
                    live(
                        Some(if zero {
                            format!("ABS(C{at}-D{at})")
                        } else {
                            format!("IF(D{at}=0,ABS(C{at}),ABS((C{at}-D{at})/D{at}))")
                        }),
                        &part,
                    )?,
                    typed(&allowed, Look::Plain)?,
                    Cell::Formula(
                        format!("IF(E{at}<=F{at}+{NEAR},\"yes\",\"NO\")"),
                        Found::Text("yes"),
                    ),
                    wrapped(again.because.clone().unwrap_or_default()),
                    text(sheet.clone()),
                ]);
            }
        }
    }
    Ok(Sheet {
        name: "Rechecks".to_string(),
        widths: &[22, 48, 20, 20, 18, 14, 8, 40, 30],
        rows,
        frozen: HEAD,
    })
}

/// The books, each with the name it is known by, as the bytes of one `.xlsx`.
pub fn xlsx(books: &[(String, Book)]) -> Result<Vec<u8>, Refused> {
    let names: Vec<String> = books
        .iter()
        .enumerate()
        .map(|(n, (label, _))| sheet_name(n + 1, label))
        .collect();
    let mut sheets = vec![result_sheet(books, &names)?];
    for ((label, book), name) in books.iter().zip(&names) {
        sheets.push(book_sheet(name.clone(), label, book)?);
    }
    sheets.push(recheck_sheet(books, &names)?);
    zip(&parts(&sheets))
}

fn escaped(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    for c in t.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\t' | '\n' | '\r' => out.push(c),
            // Not characters of XML 1.0.
            c if c.is_control() || matches!(c, '\u{fffe}' | '\u{ffff}') => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// A column's letters, from 0.
fn column(mut n: usize) -> String {
    let mut out = String::new();
    loop {
        out.insert(0, char::from(b'A' + (n % 26) as u8));
        if n < 26 {
            return out;
        }
        n = n / 26 - 1;
    }
}

const XML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
const MAIN: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const LINKS: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const PACKAGE: &str = "http://schemas.openxmlformats.org/package/2006";
const KIND: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml";

impl Sheet {
    fn xml(&self) -> String {
        let mut out = format!("{XML}<worksheet xmlns=\"{MAIN}\"><sheetPr><pageSetUpPr fitToPage=\"1\"/></sheetPr><sheetViews><sheetView workbookViewId=\"0\"><pane ySplit=\"{0}\" topLeftCell=\"A{1}\" activePane=\"bottomLeft\" state=\"frozen\"/></sheetView></sheetViews><cols>", self.frozen, self.frozen + 1);
        for (n, width) in self.widths.iter().enumerate() {
            let n = n + 1;
            let _ = write!(
                out,
                "<col min=\"{n}\" max=\"{n}\" width=\"{width}\" customWidth=\"1\"/>"
            );
        }
        out.push_str("</cols><sheetData>");
        for (r, row) in self.rows.iter().enumerate() {
            let r = r + 1;
            let _ = write!(out, "<row r=\"{r}\">");
            for (c, cell) in row.iter().enumerate() {
                let at = format!("{}{r}", column(c));
                let _ = match cell {
                    Cell::None => Ok(()),
                    Cell::Text(t, look) => {
                        // A spreadsheet reads `_x0041_` in text as a
                        // character: the underscore before `x` is written
                        // as one of those.
                        let t: String = t.chars().take(TEXT).collect();
                        let t = t.replace("_x", "_x005F_x");
                        write!(out, "<c r=\"{at}\" s=\"{}\" t=\"inlineStr\"><is><t xml:space=\"preserve\">{}</t></is></c>", *look as u8, escaped(&t))
                    }
                    Cell::Number(n, look) => {
                        write!(out, "<c r=\"{at}\" s=\"{}\"><v>{n}</v></c>", *look as u8)
                    }
                    Cell::Formula(f, Found::Number(n)) => {
                        write!(out, "<c r=\"{at}\"><f>{}</f><v>{n}</v></c>", escaped(f))
                    }
                    Cell::Formula(f, Found::Text(t)) => write!(
                        out,
                        "<c r=\"{at}\" t=\"str\"><f>{}</f><v>{t}</v></c>",
                        escaped(f)
                    ),
                };
            }
            out.push_str("</row>");
        }
        // On paper: as wide as one page, as long as it takes.
        out.push_str("</sheetData><pageSetup orientation=\"landscape\" fitToWidth=\"1\" fitToHeight=\"0\"/></worksheet>");
        out
    }
}

/// The files of the archive, by name.
fn parts(sheets: &[Sheet]) -> Vec<(String, String)> {
    let (mut kinds, mut list, mut links) = (String::new(), String::new(), String::new());
    for (n, sheet) in sheets.iter().enumerate() {
        let n = n + 1;
        let _ = write!(kinds, "<Override PartName=\"/xl/worksheets/sheet{n}.xml\" ContentType=\"{KIND}.worksheet+xml\"/>");
        let _ = write!(
            list,
            "<sheet name=\"{}\" sheetId=\"{n}\" r:id=\"rId{n}\"/>",
            escaped(&sheet.name)
        );
        let _ = write!(links, "<Relationship Id=\"rId{n}\" Type=\"{LINKS}/worksheet\" Target=\"worksheets/sheet{n}.xml\"/>");
    }
    let last = sheets.len() + 1;
    let mut out = vec![
        ("[Content_Types].xml".to_string(), format!("{XML}<Types xmlns=\"{PACKAGE}/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/xl/workbook.xml\" ContentType=\"{KIND}.sheet.main+xml\"/><Override PartName=\"/xl/styles.xml\" ContentType=\"{KIND}.styles+xml\"/>{kinds}</Types>")),
        ("_rels/.rels".to_string(), format!("{XML}<Relationships xmlns=\"{PACKAGE}/relationships\"><Relationship Id=\"rId1\" Type=\"{LINKS}/officeDocument\" Target=\"xl/workbook.xml\"/></Relationships>")),
        // Worked again when it is opened, whatever the cells show before.
        ("xl/workbook.xml".to_string(), format!("{XML}<workbook xmlns=\"{MAIN}\" xmlns:r=\"{LINKS}\"><sheets>{list}</sheets><calcPr calcId=\"191029\" fullCalcOnLoad=\"1\"/></workbook>")),
        ("xl/_rels/workbook.xml.rels".to_string(), format!("{XML}<Relationships xmlns=\"{PACKAGE}/relationships\">{links}<Relationship Id=\"rId{last}\" Type=\"{LINKS}/styles\" Target=\"styles.xml\"/></Relationships>")),
        ("xl/styles.xml".to_string(), format!("{XML}<styleSheet xmlns=\"{MAIN}\"><fonts count=\"4\"><font><sz val=\"11\"/><name val=\"Calibri\"/></font><font><b/><sz val=\"14\"/><name val=\"Calibri\"/></font><font><b/><sz val=\"11\"/><name val=\"Calibri\"/></font><font><sz val=\"11\"/><color rgb=\"FF0000FF\"/><name val=\"Calibri\"/></font></fonts><fills count=\"3\"><fill><patternFill patternType=\"none\"/></fill><fill><patternFill patternType=\"gray125\"/></fill><fill><patternFill patternType=\"solid\"><fgColor rgb=\"FFD9E1F2\"/><bgColor indexed=\"64\"/></patternFill></fill></fills><borders count=\"1\"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count=\"1\"><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/></cellStyleXfs><cellXfs count=\"5\"><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyAlignment=\"1\"><alignment vertical=\"top\"/></xf><xf numFmtId=\"0\" fontId=\"1\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyAlignment=\"1\"><alignment vertical=\"top\"/></xf><xf numFmtId=\"0\" fontId=\"2\" fillId=\"2\" borderId=\"0\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyAlignment=\"1\"><alignment vertical=\"top\" wrapText=\"1\"/></xf><xf numFmtId=\"0\" fontId=\"3\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyAlignment=\"1\"><alignment vertical=\"top\"/></xf><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyAlignment=\"1\"><alignment vertical=\"top\" wrapText=\"1\"/></xf></cellXfs><cellStyles count=\"1\"><cellStyle name=\"Normal\" xfId=\"0\" builtinId=\"0\"/></cellStyles></styleSheet>")),
    ];
    for (n, sheet) in sheets.iter().enumerate() {
        out.push((format!("xl/worksheets/sheet{}.xml", n + 1), sheet.xml()));
    }
    out
}

/// A size as a zip writes it; refused where its field cannot hold it.
fn field<T: TryFrom<usize>>(size: usize) -> Result<T, Refused> {
    T::try_from(size).map_err(|_| {
        Refused(format!(
            "the workbook is too large for a file: {size} does not fit a field of its archive"
        ))
    })
}

/// A zip of stored files, each dated 1980-01-01, the first day a zip knows.
fn zip(files: &[(String, String)]) -> Result<Vec<u8>, Refused> {
    let (mut out, mut index) = (Vec::new(), Vec::new());
    let short = |to: &mut Vec<u8>, v: u16| to.extend(v.to_le_bytes());
    let long = |to: &mut Vec<u8>, v: u32| to.extend(v.to_le_bytes());
    let count: u16 = field(files.len())?;
    for (name, body) in files {
        let at: u32 = field(out.len())?;
        let size: u32 = field(body.len())?;
        let mut same = Vec::new();
        short(&mut same, 20); // version 2.0 reads it
        short(&mut same, 0x0800); // names are UTF-8
        short(&mut same, 0); // stored
        short(&mut same, 0); // midnight
        short(&mut same, 0x0021); // 1980-01-01
        same.extend(crc32fast::hash(body.as_bytes()).to_le_bytes());
        long(&mut same, size);
        long(&mut same, size);
        short(&mut same, field(name.len())?);
        short(&mut same, 0); // no extra field
        out.extend(b"PK\x03\x04");
        out.extend(&same);
        out.extend(name.as_bytes());
        out.extend(body.as_bytes());
        index.extend(b"PK\x01\x02");
        short(&mut index, 20);
        index.extend(&same);
        short(&mut index, 0); // no comment
        short(&mut index, 0); // first disk
        short(&mut index, 0); // no marks inside
        long(&mut index, 0); // none outside
        long(&mut index, at);
        index.extend(name.as_bytes());
    }
    let (start, size) = (field(out.len())?, field(index.len())?);
    out.extend(index);
    out.extend(b"PK\x05\x06");
    short(&mut out, 0);
    short(&mut out, 0);
    short(&mut out, count);
    short(&mut out, count);
    long(&mut out, size);
    long(&mut out, start);
    short(&mut out, 0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_past_its_field_is_refused_not_cut() {
        assert_eq!(field::<u16>(65_535), Ok(65_535));
        assert!(field::<u16>(65_536).unwrap_err().0.contains("too large"));
        let long_name = [("x".repeat(65_536), String::new())];
        assert!(zip(&long_name).is_err());
        let many = vec![(String::new(), String::new()); 65_536];
        assert!(zip(&many).is_err());
        assert!(zip(&many[1..]).is_ok());
    }

    #[test]
    fn columns_are_lettered_past_z() {
        for (n, letters) in [
            (0, "A"),
            (25, "Z"),
            (26, "AA"),
            (27, "AB"),
            (51, "AZ"),
            (52, "BA"),
            (701, "ZZ"),
            (702, "AAA"),
        ] {
            assert_eq!(column(n), letters, "{n}");
        }
    }
}
