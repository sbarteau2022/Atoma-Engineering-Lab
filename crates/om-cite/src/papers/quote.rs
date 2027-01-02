//! Where a quote stands in a text, and which numbers it gives (CITE-1).
//!
//! A quote may not begin or end inside a word or a number of the text. A word
//! is a run of letters and digits with what is not seen apart from them: the
//! marks that combine and the format characters that join (a soft hyphen, a
//! joiner), by their Unicode general category, in any script. Nothing parts a
//! quote from such a mark or joiner that follows it.
//!
//! A number is what the text writes of it:
//!
//! - a minus (`-` or U+2212) or a plus that does not follow a letter, a digit,
//!   a closing bracket, `%`, another dash or `+/`. A Chinese or Japanese
//!   letter is not counted: those scripts write no space before a number. A
//!   plus is the same as no sign.
//! - a point or a middle dot before the first digit that follows no letter,
//!   digit or point. So `..5` is no point number.
//! - digits, with groups of a comma (`,` or `{,}`) and exactly three digits
//!   dropped (`1,024` is `1024`). After a leading point commas group nothing.
//!   A list with commas and no space (`128,256`) reads as one number: it
//!   cannot be told from groups, and refusing is the safe side.
//! - any further points or middle dots with digits. So `3.5.1` is one number
//!   and `3.5` is not in it, and `3-5` is two numbers. A middle dot is kept as
//!   written, since it may be a product.
//! - a power of ten by which it is multiplied (`×`, `x`, `*`, a middle dot,
//!   `\times` or `\cdot`, then `10` and its power), read as `e` notation: so
//!   `1.5 × 10^{-3}` is `1.5e-3`. Or else, after at most one point, `e-3`, or
//!   powers: `^4`, `^{-3}`, `^(-3)`, `**-3` and superscripts, all read as
//!   `^`. A power has its points too: `10^11.5` is one number.
//!
//! Not read, so a quote may part them: a power that is not digits (`10^n`),
//! spaces about `^` or before its bracket, a superscript with a point, markup
//! other than the above (`<sup>`, `\textsuperscript`), a decimal comma and
//! thousands parted by a space or an apostrophe.
//!
//! Provenance: written in this repository (2027-01-02, the crate sweep).

use std::ops::Range;
use unicode_general_category::{get_general_category, GeneralCategory as Category};

/// One number of a line: the bytes it takes, and what it says, written one way.
struct Number {
    at: Range<usize>,
    is: String,
}

/// The most characters of a word or a number that a refusal gives back.
const SHOWN: usize = 80;

/// A mark that combines with what stands before it, or a character that joins
/// without being seen.
fn unseen(c: char) -> bool {
    matches!(
        get_general_category(c),
        Category::NonspacingMark
            | Category::SpacingMark
            | Category::EnclosingMark
            | Category::Format
    )
}

fn in_word(c: char) -> bool {
    c.is_alphanumeric() || unseen(c)
}

/// The letters of Chinese and Japanese, and the marks of the kana.
fn han_or_kana(c: char) -> bool {
    matches!(c,
        '\u{3005}' | '\u{3040}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}' | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff66}'..='\u{ff9f}'
        | '\u{20000}'..='\u{3ffff}')
}

/// Whether the `-` or `+` that ends `head` joins or subtracts and is no sign.
fn no_sign(head: &str) -> bool {
    let mut before = head.chars().rev().skip(1);
    let joins = |c: char| {
        (in_word(c) && !han_or_kana(c))
            || "%)]}+-\u{2010}\u{2011}\u{2012}\u{2013}\u{2014}\u{2212}".contains(c)
    };
    match before.next() {
        Some('/') => before.next() == Some('+'),
        c => c.is_some_and(joins),
    }
}

/// The digits of `text` from `from` on.
fn digits(text: &str, from: usize) -> &str {
    let tail = text.get(from..).unwrap_or("");
    let end = tail.find(|c: char| !c.is_ascii_digit());
    &tail[..end.unwrap_or(tail.len())]
}

/// `text` without the first of `marks` that begins it.
fn strip<'a>(text: &'a str, marks: &[&str]) -> Option<&'a str> {
    marks.iter().find_map(|m| text.strip_prefix(m))
}

/// A sign at the start of `tail`: the `-` it says, and what follows it.
fn sign(tail: &str) -> (&'static str, &str) {
    match strip(tail, &["-", "\u{2212}"]) {
        Some(rest) => ("-", rest),
        None => ("", tail.strip_prefix('+').unwrap_or(tail)),
    }
}

/// The group of exactly three digits, after its comma, at the start of `tail`,
/// and what follows it.
fn group(tail: &str) -> Option<(&str, &str)> {
    let rest = strip(tail, &[",", "{,}"])?;
    let group = digits(rest, 0);
    (group.len() == 3).then(|| (group, &rest[3..]))
}

/// The digits of a power at the start of `tail`, with their groups and points,
/// written one way, and what follows them.
fn pointed(tail: &str) -> Option<(String, &str)> {
    let point = if tail.starts_with('.') { "." } else { "" };
    let mut rest = &tail[point.len()..];
    let whole = digits(rest, 0);
    if whole.is_empty() {
        return None;
    }
    let mut out = format!("{point}{whole}");
    rest = &rest[whole.len()..];
    while let Some((three, after)) = group(rest).filter(|_| point.is_empty()) {
        out.push_str(three);
        rest = after;
    }
    while let Some(after) = strip(rest, &[".", "\u{b7}"]) {
        let part = digits(after, 0);
        if part.is_empty() {
            break;
        }
        out.push_str(&rest[..rest.len() - after.len()]);
        out.push_str(part);
        rest = &after[part.len()..];
    }
    Some((out, rest))
}

/// Superscript digits, with their sign, at the start of `tail`.
fn raised(tail: &str) -> Option<(String, &str)> {
    const DIGITS: &str =
        "\u{2070}\u{b9}\u{b2}\u{b3}\u{2074}\u{2075}\u{2076}\u{2077}\u{2078}\u{2079}";
    let (minus, body) = match tail.strip_prefix('\u{207b}') {
        Some(rest) => ("-", rest),
        None => ("", tail.strip_prefix('\u{207a}').unwrap_or(tail)),
    };
    let mut power = minus.to_string();
    let mut rest = body;
    while let Some(c) = rest.chars().next() {
        let Some(digit) = DIGITS.chars().position(|d| d == c) else {
            break;
        };
        power.push(char::from(b'0' + digit as u8));
        rest = &rest[c.len_utf8()..];
    }
    (rest.len() < body.len()).then_some((power, rest))
}

/// The power at the start of `tail`, however written, and what follows it.
fn power(tail: &str) -> Option<(String, &str)> {
    let Some(tail) = strip(tail, &["^", "**"]) else {
        return raised(tail);
    };
    let (close, body) = match tail.chars().next() {
        Some('{') => ("}", tail[1..].trim_start()),
        Some('(') => (")", tail[1..].trim_start()),
        _ => ("", tail),
    };
    let (minus, body) = sign(body);
    let (power, mut rest) = pointed(body)?;
    if !close.is_empty() {
        rest = rest.trim_start().strip_prefix(close)?;
    }
    Some((format!("{minus}{power}"), rest))
}

/// A multiplication by a power of ten at the start of `tail`: the power, and
/// what follows it.
fn times_ten(tail: &str) -> Option<(String, &str)> {
    const TIMES: [&str; 7] = [
        "\u{d7}", "\\times", "\\cdot", "x", "*", "\u{b7}", "\u{22c5}",
    ];
    let tail = strip(tail.trim_start(), &TIMES)?;
    power(tail.trim_start().strip_prefix("10")?)
}

/// What raises or scales a number at the start of `tail`, written one way, and
/// what follows it. `points` is how many the number has.
fn scale(tail: &str, points: usize) -> (String, &str) {
    if let Some((power, rest)) = times_ten(tail) {
        return (format!("e{power}"), rest);
    }
    let mut out = String::new();
    let mut tail = tail;
    if points > 1 {
        return (out, tail);
    }
    if let Some(body) = strip(tail, &["e", "E"]) {
        let (minus, body) = sign(body);
        if let Some((power, rest)) = pointed(body) {
            return (format!("e{minus}{power}"), rest);
        }
    }
    while let Some((power, rest)) = power(tail) {
        out.push('^');
        out.push_str(&power);
        tail = rest;
    }
    (out, tail)
}

/// The numbers of `text`, in its order, none over another.
fn numbers(text: &str) -> Vec<Number> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(first) = b[at..].iter().position(u8::is_ascii_digit) {
        let mut start = at + first;
        let mut end = start + digits(text, start).len();
        let whole = &text[start..end];
        let mut before = text[..start].chars().rev();
        let point = before
            .next()
            .filter(|c| matches!(c, '.' | '\u{b7}'))
            .filter(|_| !before.next().is_some_and(|c| in_word(c) || c == '.'));
        let mut is = String::new();
        if let Some(point) = point {
            start -= point.len_utf8();
            is.push(point);
        }
        let sign = text[..start]
            .chars()
            .next_back()
            .filter(|c| matches!(c, '-' | '+' | '\u{2212}'));
        if let Some(sign) = sign.filter(|_| !no_sign(&text[..start])) {
            start -= sign.len_utf8();
            if sign != '+' {
                is.insert(0, '-');
            }
        }
        is.push_str(whole);
        while let Some((three, rest)) = group(&text[end..]).filter(|_| point.is_none()) {
            is.push_str(three);
            end = text.len() - rest.len();
        }
        let mut points = usize::from(point.is_some());
        while times_ten(&text[end..]).is_none() {
            let Some(rest) = strip(&text[end..], &[".", "\u{b7}", "\u{22c5}"]) else {
                break;
            };
            let part = digits(rest, 0);
            if part.is_empty() {
                break;
            }
            is.push_str(&text[end..text.len() - rest.len()]);
            is.push_str(part);
            end = text.len() - rest.len() + part.len();
            points += 1;
        }
        let (scaled, rest) = scale(&text[end..], points);
        is.push_str(&scaled);
        end = text.len() - rest.len();
        out.push(Number { at: start..end, is });
        at = end;
    }
    out
}

/// Whether a quote may not begin or end at byte `at` of `line`, whose numbers
/// are `found`: `None` when it may, else the number it cuts, or no number when
/// it cuts a word. Asked at every place of a quote, so it builds no text.
fn cut<'a>(line: &str, found: &'a [Number], at: usize) -> Option<Option<&'a Number>> {
    if let Some(n) = found.get(found.partition_point(|n| n.at.end <= at)) {
        if n.at.start < at {
            return Some(Some(n));
        }
    }
    let (head, tail) = line.split_at(at);
    let (before, after) = (head.chars().next_back()?, tail.chars().next()?);
    (unseen(after) || (in_word(before) && in_word(after))).then_some(None)
}

/// `text` as a refusal gives it back: the start of it and how much is left
/// out, so that the reply stays under the call's grant.
fn shown(text: &str) -> String {
    match text.char_indices().nth(SHOWN) {
        None => format!("\"{text}\""),
        Some((cut, _)) => {
            let left = text[cut..].chars().count();
            format!("\"{}\" and {left} characters more", &text[..cut])
        }
    }
}

/// The refusal for a quote whose `edge` is at a cut.
fn refused(line: &str, at: usize, number: Option<&Number>, edge: &str) -> String {
    let (what, text) = match number {
        Some(n) => ("number", &line[n.at.clone()]),
        None => {
            let (head, tail) = line.split_at(at);
            let from = head.trim_end_matches(in_word).len();
            let rest = tail.len() - tail.trim_start_matches(in_word).len();
            ("word", &line[from..at + rest])
        }
    };
    format!(
        "the quote {edge} inside the {what} {}; begin and end it between words and numbers",
        shown(text)
    )
}

/// The first place of `quote` in `body` that cuts no word and no number: its
/// byte, and the numbers the text writes inside it. `Err` is why the first
/// place cuts, or `None` when the quote is nowhere. `quote` is not empty and
/// holds no line feed. One pass over `body` from the first place, whatever the
/// quote repeats (Knuth, Morris and Pratt), and one reading of each line it is
/// found on.
pub(super) fn place(body: &str, quote: &str) -> Result<(usize, Vec<String>), Option<String>> {
    let q = quote.as_bytes();
    // The usual quote is clean where it first stands, and most wrong ones are
    // nowhere: the standard search answers both before anything is built.
    let first = body.find(quote).ok_or(None)?;
    // For each length of the quote matched, the longest shorter start of the
    // quote that the match also ends with.
    let mut back = vec![0; q.len()];
    let mut k = 0;
    for i in 1..q.len() {
        while k > 0 && q[i] != q[k] {
            k = back[k - 1];
        }
        k += usize::from(q[i] == q[k]);
        back[i] = k;
    }
    let mut first_cut = None;
    let before = body[..first].rfind('\n').map_or(0, |n| n + 1);
    let mut line = before..before;
    let mut found = Vec::new();
    let mut k = 0;
    for (i, &byte) in body.as_bytes().iter().enumerate().skip(first) {
        while k > 0 && byte != q[k] {
            k = back[k - 1];
        }
        k += usize::from(byte == q[k]);
        if k < q.len() {
            continue;
        }
        k = back[k - 1];
        let start = i + 1 - q.len();
        if start >= line.end {
            let from = body[line.end..start].rfind('\n').map(|n| line.end + n + 1);
            let from = from.unwrap_or(line.end);
            let to = body[start..].find('\n').map_or(body.len(), |n| start + n);
            line = from..to + 1;
            found = numbers(&body[from..to]);
        }
        let text = &body[line.start..(line.end - 1)];
        let (s, e) = (start - line.start, i + 1 - line.start);
        let (at, number, edge) = match (cut(text, &found, s), cut(text, &found, e)) {
            (None, None) => {
                let within = found.iter().filter(|n| s <= n.at.start && n.at.end <= e);
                return Ok((start, within.map(|n| n.is.clone()).collect()));
            }
            (Some(number), _) => (s, number, "begins"),
            (None, Some(number)) => (e, number, "ends"),
        };
        if first_cut.is_none() {
            first_cut = Some(refused(text, at, number, edge));
        }
    }
    Err(first_cut)
}

/// Refuses a statement with a number that is not among the quote's.
pub(super) fn same_numbers(quoted: &[String], statement: &str) -> Result<(), String> {
    for n in numbers(statement) {
        if quoted.contains(&n.is) {
            continue;
        }
        // A statement is at most 600 bytes; the quote's number is not longer
        // than the quote.
        let said = &statement[n.at];
        return Err(match quoted.iter().find(|q| q.strip_prefix('-') == Some(&n.is)) {
            Some(minus) => format!(
                "the statement says {said}, which the quote writes as {minus}; write or word it as the quote does"
            ),
            None => format!(
                "the statement says {said}, which the quote does not; quote the words that give the number, or leave it out"
            ),
        });
    }
    Ok(())
}
