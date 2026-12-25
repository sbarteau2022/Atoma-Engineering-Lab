//! The lines of a situation report as the worker reads them under a lean
//! reset ([`crate::ir::harness_loop::RunPolicy::lean_reset`], packet
//! GOV-ACT): the line without the digests and chain entries that prove it.
//! The stored facts keep both, for whoever audits the run.
//!
//! Provenance: packet GOV-ACT, from the first live pilot of PR-GOV-2
//! (ONE_MIND.md §8.4.57): over half of a 26 KB report was hex, which the
//! model read at about two bytes a token.

/// True for one 64-digit lowercase hex number.
fn is_digest(word: &str) -> bool {
    word.len() == 64
        && word
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// True when `text` holds a digest as a whole word or after `=` (quoted
/// text is never asked).
fn holds_digest(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .any(is_digest)
}

/// A piece of a line: quoted text (kept as it is), a round bracket with
/// what it holds, or anything else.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Piece {
    Quoted,
    Bracket,
    Plain,
}

/// Cuts `line` into pieces. Quotes are those of `{:?}`: a backslash takes
/// the next character with it.
fn pieces(line: &str) -> Vec<(Piece, &str)> {
    let mut out = Vec::new();
    let (mut start, mut depth, mut quoted, mut escaped) = (0, 0usize, false, false);
    for (i, c) in line.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                quoted = false;
                if depth == 0 {
                    out.push((Piece::Quoted, &line[start..=i]));
                    start = i + 1;
                }
            }
            continue;
        }
        match c {
            '"' | '(' if depth == 0 => {
                out.push((Piece::Plain, &line[start..i]));
                start = i;
                quoted = c == '"';
                depth = usize::from(c == '(');
            }
            '"' => quoted = true,
            '(' => depth += 1,
            ')' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    out.push((Piece::Bracket, &line[start..=i]));
                    start = i + 1;
                }
            }
            _ => {}
        }
    }
    out.push((Piece::Plain, &line[start..]));
    out
}

/// True for a clause that is only a digest or a chain entry under its name:
/// `args sha256=<hex>`, `result sha256=<hex> (24 bytes)`, `entry 83 <hex>`.
fn is_proof(clause: &str) -> bool {
    let clause = clause.trim();
    let clause = clause
        .strip_suffix(" bytes)")
        .and_then(|c| c.rsplit_once(" ("))
        .map_or(clause, |(head, _)| head);
    let mut words: Vec<&str> = clause.split(' ').collect();
    let last = words.pop().unwrap_or("");
    if words.len() >= 2 && words[words.len() - 2] == "entry" {
        words.pop();
    }
    is_digest(last.strip_prefix("sha256=").unwrap_or(last))
        && words
            .iter()
            .all(|w| w.bytes().all(|b| b.is_ascii_lowercase()))
}

/// `word` without a digest, `None` when nothing else is in it.
fn bare_word(word: &str) -> Option<String> {
    let Some(digest) = word
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find(|w| is_digest(w))
    else {
        return Some(word.to_string());
    };
    let kept = word.replace(digest, "").replace("sha256=", "");
    Some(kept).filter(|k| !k.is_empty())
}

/// `line` without its digests and chain entries. What a call quotes is
/// kept byte for byte, digests in it too.
pub(crate) fn lean_line(line: &str) -> String {
    let (body, end) = line
        .strip_suffix('\n')
        .map_or((line, ""), |body| (body, "\n"));
    // The clauses, each as its pieces; `; ` parts them outside quotes and
    // brackets.
    let mut clauses: Vec<Vec<(Piece, &str)>> = vec![Vec::new()];
    for (kind, text) in pieces(body) {
        if kind != Piece::Plain {
            clauses
                .last_mut()
                .into_iter()
                .for_each(|c| c.push((kind, text)));
            continue;
        }
        for (i, part) in text.split("; ").enumerate() {
            if i > 0 {
                clauses.push(Vec::new());
            }
            clauses
                .last_mut()
                .into_iter()
                .for_each(|c| c.push((kind, part)));
        }
    }
    let mut kept: Vec<String> = Vec::new();
    for clause in clauses {
        let whole: String = clause.iter().map(|(_, t)| *t).collect();
        if clause.iter().all(|(k, _)| *k != Piece::Quoted) && is_proof(&whole) {
            continue;
        }
        let mut text = String::new();
        for (kind, piece) in clause {
            match kind {
                Piece::Quoted => text.push_str(piece),
                Piece::Bracket if holds_digest(piece) => {
                    text.truncate(text.trim_end_matches(' ').len());
                }
                Piece::Bracket => text.push_str(piece),
                Piece::Plain => {
                    let words: Vec<String> = piece.split(' ').filter_map(bare_word).collect();
                    text.push_str(&words.join(" "));
                }
            }
        }
        kept.push(text);
    }
    format!("{}{end}", kept.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn a_line_keeps_what_was_done_and_loses_what_proves_it() {
        for (line, lean) in [
            (
                "  turn 1 call 0 \"shell\": failed: exited 141; result sha256=D (5549 bytes); args sha256=D; shown sha256=D; entry 19 D\n",
                "  turn 1 call 0 \"shell\": failed: exited 141\n",
            ),
            (
                "  turn 2 call 0 \"seam_walk\": refused: refused by the loop: code_refused no_such_symbol (code graph sha256=D); args sha256=D; entry 12 D\n",
                "  turn 2 call 0 \"seam_walk\": refused: refused by the loop: code_refused no_such_symbol\n",
            ),
            (
                "  turn 14 call 0 \"file_read\": ran: read \"src/log.rs\" lines 1..=63; file key sha256=D; content sha256=D; entry 76 D\n",
                "  turn 14 call 0 \"file_read\": ran: read \"src/log.rs\" lines 1..=63\n",
            ),
            (
                "  turn 1 call 0 recall \"q\": entry D, new; answer sha256=D\n",
                "  turn 1 call 0 recall \"q\": entry , new\n",
            ),
            (
                "  the run is still going; last entry 84 D\n",
                "  the run is still going\n",
            ),
            (
                "  attempt 1 (turn 3 call 0): fail; findings sha256=D (12 bytes); entry 9 D\n",
                "  attempt 1 (turn 3 call 0): fail\n",
            ),
            (
                "  turn 1 call 0 recall \"q\": 1 hits [D \"the text\"]; memory answer sha256=D; entry 3 D\n",
                "  turn 1 call 0 recall \"q\": 1 hits [ \"the text\"]\n",
            ),
        ] {
            assert_eq!(lean_line(&line.replace('D', D)), lean);
        }
    }

    /// What the model wrote itself is not touched, whatever it looks like.
    #[test]
    fn quoted_text_is_kept_byte_for_byte() {
        let words = format!("echo \"a (b; entry 3 {D}\" ; sha256={D} \\ é (");
        let quoted = format!("{words:?}");
        let line = format!("  turn 1 call 0: process {quoted}; args sha256={D}\n");
        let lean = format!("  turn 1 call 0: process {quoted}\n");
        assert_eq!(lean_line(&line), lean);
        assert_eq!(lean_line(&lean), lean);
        for odd in ["", "\n", "(", ")", "\"", "a; ", "(\"", "; ;"] {
            assert_eq!(lean_line(odd), odd);
        }
    }
}
