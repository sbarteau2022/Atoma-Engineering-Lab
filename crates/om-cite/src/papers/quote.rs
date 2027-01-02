//! Where a quote stands in a text, and which numbers it gives (CITE-1).
//!
//! A quote may not begin or end inside a word or a number of the text. A word
//! is a run of letters and digits, with the marks that combine with them and
//! the characters that join without being seen (a soft hyphen).
//!
//! A number is what the text writes of it: a minus (`-` or U+2212) or a plus
//! that does not follow a letter, a digit, a closing bracket, `%` or another
//! dash; a point before the first digit that follows no letter or digit;
//! digits, with groups of a comma and exactly three digits dropped (`1,024`
//! is `1024`); any further points with digits; and, after at most one point,
//! an exponent (`e-3`, `^4`, `^{-3}`). So `3.5.1` is one number and `3.5` is
//! not in it, `3-5` is two numbers, and a plus is the same as no sign.
//!
//! Provenance: written in this repository (2027-01-02, the crate sweep).

use std::ops::Range;

/// One number of a line: the bytes it takes, and what it says, written one way.
struct Number {
    at: Range<usize>,
    is: String,
}

fn in_word(c: char) -> bool {
    c.is_alphanumeric()
        || matches!(c,
            '\u{ad}' | '\u{200c}' | '\u{200d}' | '\u{2060}'
            | '\u{300}'..='\u{36f}' | '\u{1ab0}'..='\u{1aff}' | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}' | '\u{fe20}'..='\u{fe2f}')
}

/// Whether a `-` or `+` after `c` joins or subtracts and is no sign.
fn before_no_sign(c: char) -> bool {
    in_word(c) || "%)]}+-\u{2010}\u{2011}\u{2012}\u{2013}\u{2014}\u{2212}".contains(c)
}

/// The digits of `text` from `from` on.
fn digits(text: &str, from: usize) -> &str {
    let tail = text.get(from..).unwrap_or("");
    let end = tail.find(|c: char| !c.is_ascii_digit());
    &tail[..end.unwrap_or(tail.len())]
}

/// The exponent that begins at `at`, written one way, and where it ends.
fn exponent(text: &str, at: usize) -> Option<(String, usize)> {
    let mut tail = text.get(at..)?.chars();
    let mark = tail.next()?.to_ascii_lowercase();
    if mark != 'e' && mark != '^' {
        return None;
    }
    let braced = mark == '^' && tail.as_str().starts_with('{');
    if braced {
        tail.next();
    }
    let minus = tail.as_str().starts_with(['-', '\u{2212}']);
    if minus || tail.as_str().starts_with('+') {
        tail.next();
    }
    let from = text.len() - tail.as_str().len();
    let power = digits(text, from);
    let mut end = from + power.len();
    if power.is_empty() || (braced && text.as_bytes().get(end) != Some(&b'}')) {
        return None;
    }
    end += usize::from(braced);
    let sign = if minus { "-" } else { "" };
    Some((format!("{mark}{sign}{power}"), end))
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
        let point =
            before.next() == Some('.') && !before.next().is_some_and(|c| in_word(c) || c == '.');
        let mut is = String::new();
        if point {
            start -= 1;
            is.push('.');
        }
        let mut before = text[..start].chars().rev();
        let sign = before
            .next()
            .filter(|c| matches!(c, '-' | '+' | '\u{2212}'));
        if let Some(sign) = sign.filter(|_| !before.next().is_some_and(before_no_sign)) {
            start -= sign.len_utf8();
            if sign != '+' {
                is.insert(0, '-');
            }
        }
        is.push_str(whole);
        while !point && b.get(end) == Some(&b',') && digits(text, end + 1).len() == 3 {
            is.push_str(digits(text, end + 1));
            end += 4;
        }
        let mut points = usize::from(point);
        while b.get(end) == Some(&b'.') && !digits(text, end + 1).is_empty() {
            let part = digits(text, end + 1);
            is.push('.');
            is.push_str(part);
            end += 1 + part.len();
            points += 1;
        }
        if points <= 1 {
            if let Some((power, after)) = exponent(text, end) {
                is.push_str(&power);
                end = after;
            }
        }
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
    let word =
        head.chars().next_back().is_some_and(in_word) && tail.chars().next().is_some_and(in_word);
    word.then_some(None)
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
        "the quote {edge} inside the {what} \"{text}\"; begin and end it between words and numbers"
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
