//! The split rules, written out as matchers over character classes.
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6). The source repository has no tokenizer in Rust
//! (§8.4.1, packet P2-23); the parity reference is
//! `sandbox/tokenizer/reference/`, not a dependency. No source file is
//! carried.
//!
//! A rule is leftmost-first: at each position the alternatives are tried in
//! their stated order and the first that matches is taken, as a backtracking
//! regular-expression engine does. Each alternative below is the closed form
//! of what that search returns, so no engine is needed.
//!
//! Character classes come from the `unicode-general-category` tables (letters
//! `L`, marks `M`, numbers `N`) and from `char::is_whitespace` (the Unicode
//! `White_Space` property, which is what `\s` means to the reference's
//! engine). The reference's engine carries its own copy of the Unicode tables,
//! so a code point can in principle be classed differently; the parity
//! corpus, which runs every Unicode scalar through both, is the check.

use om_ir::text::SplitPattern;
use unicode_general_category::{get_general_category, GeneralCategory as Gc};

const LETTER: u8 = 1;
const MARK: u8 = 2;
const NUMBER: u8 = 4;
const SPACE: u8 = 8;
const NEWLINE: u8 = 16;

fn class(c: char) -> u8 {
    let mut k = match get_general_category(c) {
        Gc::UppercaseLetter
        | Gc::LowercaseLetter
        | Gc::TitlecaseLetter
        | Gc::ModifierLetter
        | Gc::OtherLetter => LETTER,
        Gc::NonspacingMark | Gc::SpacingMark | Gc::EnclosingMark => MARK,
        Gc::DecimalNumber | Gc::LetterNumber | Gc::OtherNumber => NUMBER,
        _ => 0,
    };
    if c.is_whitespace() {
        k |= SPACE;
    }
    if c == '\r' || c == '\n' {
        k |= NEWLINE;
    }
    k
}

/// A segment of text prepared for matching: its characters, the class of
/// each, and the byte offset at which each starts (with one more entry for
/// the end).
struct Chars {
    ch: Vec<char>,
    class: Vec<u8>,
    start: Vec<usize>,
}

impl Chars {
    fn of(text: &str) -> Self {
        let mut s = Chars {
            ch: Vec::with_capacity(text.len()),
            class: Vec::with_capacity(text.len()),
            start: Vec::with_capacity(text.len() + 1),
        };
        for (at, c) in text.char_indices() {
            s.ch.push(c);
            s.class.push(class(c));
            s.start.push(at);
        }
        s.start.push(text.len());
        s
    }

    fn is(&self, i: usize, mask: u8) -> bool {
        i < self.ch.len() && self.class[i] & mask != 0
    }

    /// The first index at or after `i` whose class has none of `mask`.
    fn run(&self, mut i: usize, mask: u8) -> usize {
        while self.is(i, mask) {
            i += 1;
        }
        i
    }

    /// The first index at or after `i` that is a letter, mark, number or
    /// white space, or the end.
    fn run_other(&self, mut i: usize) -> usize {
        while i < self.ch.len() && self.class[i] & (LETTER | MARK | NUMBER | SPACE) == 0 {
            i += 1;
        }
        i
    }
}

/// Whether `c` matches the letter `lower` without regard to case. The
/// reference's engine folds case by Unicode simple folding, under which the
/// long s (U+017F) is an `s`; none of the other letters of the rule has a
/// second form.
fn folds_to(c: char, lower: char) -> bool {
    c == lower || c == lower.to_ascii_uppercase() || (lower == 's' && c == '\u{17F}')
}

/// Alternative 1 of the rule, `(?i:'s|'t|'re|'ve|'m|'ll|'d)`: the end of the
/// match starting at `i`, if any.
fn contraction(s: &Chars, i: usize) -> Option<usize> {
    if s.ch[i] != '\'' {
        return None;
    }
    let at = |k: usize, lower: char| s.ch.get(k).is_some_and(|&c| folds_to(c, lower));
    for (a, b) in [
        ('s', None),
        ('t', None),
        ('r', Some('e')),
        ('v', Some('e')),
        ('m', None),
        ('l', Some('l')),
        ('d', None),
    ] {
        if at(i + 1, a) {
            match b {
                None => return Some(i + 2),
                Some(b) if at(i + 2, b) => return Some(i + 3),
                Some(_) => {}
            }
        }
    }
    None
}

/// The end of the match of [`SplitPattern::ContractionWordDigitPunctSpace`]
/// that starts at character `i`. Every character starts a match, so the words
/// tile the text.
fn word_end(s: &Chars, i: usize) -> usize {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(end) = contraction(s, i) {
        return end;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    //    Starting on a letter or mark, the match is that run whether or not
    //    the optional first character is used. Otherwise one character that is
    //    not a newline or number may lead a run.
    if s.is(i, LETTER | MARK) {
        return s.run(i, LETTER | MARK);
    }
    if !s.is(i, NEWLINE | NUMBER) && s.is(i + 1, LETTER | MARK) {
        return s.run(i + 1, LETTER | MARK);
    }
    // 3. \p{N}
    if s.is(i, NUMBER) {
        return i + 1;
    }
    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    let from = if s.ch[i] == ' ' { i + 1 } else { i };
    let end = s.run_other(from);
    if end > from {
        return s.run(end, NEWLINE);
    }
    // Only white space reaches here: a letter, mark or number matched above,
    // and any other character matched alternative 4.
    let end = s.run(i, SPACE);
    // 5. \s*[\r\n]+  The run up to and including its last newline.
    if let Some(last) = (i..end).rev().find(|&k| s.is(k, NEWLINE)) {
        return last + 1;
    }
    // 6. \s+(?!\S)  The whole run at the end of the text; otherwise all but
    //    its last character, which leaves that one for the word that follows.
    if end == s.ch.len() {
        return end;
    }
    if end - i >= 2 {
        return end - 1;
    }
    // 7. \s+
    end
}

/// Cuts `text` into words by `rule`, calling `word` with each word's byte
/// range, in order. The ranges tile `text` exactly.
pub fn split(rule: SplitPattern, text: &str, mut word: impl FnMut(usize, usize)) {
    match rule {
        SplitPattern::ContractionWordDigitPunctSpace => {
            let s = Chars::of(text);
            let mut i = 0;
            while i < s.ch.len() {
                let end = word_end(&s, i);
                word(s.start[i], s.start[end]);
                i = end;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        split(
            SplitPattern::ContractionWordDigitPunctSpace,
            text,
            |a, b| out.push(&text[a..b]),
        );
        assert_eq!(out.concat(), text, "the words must tile the text");
        out
    }

    #[test]
    fn a_space_leads_the_word_that_follows_it() {
        assert_eq!(words("Hello world"), ["Hello", " world"]);
    }

    #[test]
    fn a_contraction_is_cut_before_the_apostrophe_in_any_case() {
        assert_eq!(words("it's"), ["it", "'s"]);
        assert_eq!(words("WE'LL"), ["WE", "'LL"]);
        assert_eq!(words("they've"), ["they", "'ve"]);
        // An apostrophe before other letters leads them, by alternative 2.
        assert_eq!(words("'quote"), ["'quote"]);
        // The contraction is tried first, wherever it stands.
        assert_eq!(words("'said"), ["'s", "aid"]);
    }

    #[test]
    fn each_digit_is_its_own_word() {
        assert_eq!(words("in 2026"), ["in", " ", "2", "0", "2", "6"]);
    }

    #[test]
    fn punctuation_takes_one_leading_space_and_trailing_newlines() {
        assert_eq!(words("a ... b"), ["a", " ...", " b"]);
        assert_eq!(words("x;\n\ny"), ["x", ";\n\n", "y"]);
    }

    #[test]
    fn white_space_ends_at_its_last_newline() {
        assert_eq!(words("a \n  b"), ["a", " \n", " ", " b"]);
        assert_eq!(words("a\n\nb"), ["a", "\n\n", "b"]);
    }

    #[test]
    fn a_run_of_spaces_leaves_its_last_one_for_the_next_word() {
        assert_eq!(words("a   b"), ["a", "  ", " b"]);
        assert_eq!(words("a   "), ["a", "   "]);
        assert_eq!(words("a\tb"), ["a", "\tb"]);
        assert_eq!(words("a \t!"), ["a", " ", "\t", "!"]);
    }

    #[test]
    fn a_mark_continues_a_word_and_may_start_one() {
        assert_eq!(words("e\u{301}t"), ["e\u{301}t"]);
        assert_eq!(words("1\u{301}"), ["1", "\u{301}"]);
    }

    #[test]
    fn the_empty_text_has_no_words() {
        assert!(words("").is_empty());
    }
}
