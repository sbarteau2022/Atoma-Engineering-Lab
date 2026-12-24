//! The file `om-loop --turns FILE` reads (packet HAR-TURN): the user turns
//! of a session after the task, known before the run, in a stated text
//! format. No JSON.
//!
//! Provenance: written in this repository (packet HAR-TURN, 2026-12-19). No
//! code from other repositories.
//!
//! ```text
//! file  = "om-loop turns v1" LF turn+
//! turn  = "turn " n " " len LF text LF
//! ```
//!
//! - `n` is the turn's index in decimal, with no sign and no leading zero.
//!   The task file is turn 1, so the first turn here is 2 and each next one
//!   is one more.
//! - `len` is the text's length in bytes, in decimal, with no sign and no
//!   leading zero, at least 1 and at most
//!   [`om_harness::ir::harness_loop::MAX_USER_TURN_BYTES`].
//! - `text` is exactly `len` bytes of UTF-8. It may hold any byte a UTF-8
//!   text may hold, line feeds included; the length, not a delimiter, ends
//!   it. The line feed after it is required.
//! - Nothing may follow the last turn's line feed. At least one turn, and at
//!   most [`om_harness::ir::harness_loop::MAX_USER_TURNS`] minus one (the task is
//!   one of them).
//!
//! Every refusal names the byte offset and the turn it found the fault at.
//! The parser does not trim, guess or skip: a carriage return, a trailing
//! blank line or a missing final line feed is refused.

use om_harness::ir::harness_loop::{MAX_USER_TURNS, MAX_USER_TURN_BYTES};

/// The first line of a turns file.
pub const TURNS_HEADER: &[u8] = b"om-loop turns v1\n";

fn refuse(what: &str, at: usize, turn: u32) -> String {
    format!("--turns: {what} (offset={at}, turn={turn})")
}

/// A decimal with no sign and no leading zero.
fn decimal(field: &[u8], name: &str, at: usize, turn: u32) -> Result<u64, String> {
    let ok = !field.is_empty()
        && field.iter().all(u8::is_ascii_digit)
        && (field == b"0" || field[0] != b'0')
        && field.len() <= 19;
    if !ok {
        return Err(refuse(
            &format!("{name} is not a decimal with no sign and no leading zero"),
            at,
            turn,
        ));
    }
    let mut v = 0u64;
    for d in field {
        v = v * 10 + u64::from(d - b'0');
    }
    Ok(v)
}

/// The turns of a turns file, in order: turn 2 first.
pub fn parse_turns(bytes: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    if !bytes.starts_with(TURNS_HEADER) {
        return Err(refuse(
            "the file does not begin with the line \"om-loop turns v1\"",
            0,
            0,
        ));
    }
    let mut at = TURNS_HEADER.len();
    let mut turns: Vec<Vec<u8>> = Vec::new();
    while at < bytes.len() {
        let want = turns.len() as u32 + 2;
        if want > MAX_USER_TURNS {
            return Err(refuse(
                &format!(
                    "more turns than a session may hold ({} after the task)",
                    MAX_USER_TURNS - 1
                ),
                at,
                want,
            ));
        }
        let Some(nl) = bytes[at..].iter().position(|b| *b == b'\n') else {
            return Err(refuse("a turn line has no line feed", at, want));
        };
        let line = &bytes[at..at + nl];
        let Some(rest) = line.strip_prefix(b"turn ") else {
            return Err(refuse(
                "a turn line does not begin with \"turn \"",
                at,
                want,
            ));
        };
        let mut fields = rest.split(|b| *b == b' ');
        let (Some(n), Some(len), None) = (fields.next(), fields.next(), fields.next()) else {
            return Err(refuse(
                "a turn line is not \"turn <n> <len>\" with single spaces",
                at,
                want,
            ));
        };
        let n = decimal(n, "the turn number", at, want)?;
        if n != u64::from(want) {
            return Err(refuse(
                &format!("the turn number is {n}; the next turn is {want}"),
                at,
                want,
            ));
        }
        let len = decimal(len, "the length", at, want)?;
        if len == 0 || len > MAX_USER_TURN_BYTES as u64 {
            return Err(refuse(
                &format!("the length is {len}; a turn holds 1 ..= {MAX_USER_TURN_BYTES} bytes"),
                at,
                want,
            ));
        }
        let start = at + nl + 1;
        let len = len as usize;
        let Some(end) = start.checked_add(len).filter(|e| *e < bytes.len()) else {
            return Err(refuse(
                &format!("the file ends before the turn's {len} bytes and their line feed"),
                start,
                want,
            ));
        };
        let text = &bytes[start..end];
        if std::str::from_utf8(text).is_err() {
            return Err(refuse("the turn's text is not UTF-8", start, want));
        }
        if bytes[end] != b'\n' {
            return Err(refuse(
                "the turn's text is not followed by a line feed (is the length right?)",
                end,
                want,
            ));
        }
        turns.push(text.to_vec());
        at = end + 1;
    }
    if turns.is_empty() {
        return Err(refuse("the file holds no turn", at, 2));
    }
    Ok(turns)
}

/// The bytes of a turns file holding `turns` (turn 2 first): what
/// [`parse_turns`] reads back to the same list.
pub fn write_turns(turns: &[Vec<u8>]) -> Vec<u8> {
    let mut out = TURNS_HEADER.to_vec();
    for (i, t) in turns.iter().enumerate() {
        out.extend_from_slice(format!("turn {} {}\n", i + 2, t.len()).as_bytes());
        out.extend_from_slice(t);
        out.push(b'\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h_turn_9_the_file_round_trips_and_keeps_line_feeds_inside_a_turn() {
        let turns = vec![
            b"second\nwith a line".to_vec(),
            "third \u{e9}".as_bytes().to_vec(),
        ];
        let bytes = write_turns(&turns);
        assert_eq!(parse_turns(&bytes).unwrap(), turns);
    }

    #[test]
    fn h_turn_9_the_file_refuses_each_fault_naming_its_place() {
        let cases: &[(&[u8], &str)] = &[
            (b"", "does not begin"),
            (b"om-loop turns v2\nturn 2 1\na\n", "does not begin"),
            (b"om-loop turns v1\n", "holds no turn"),
            (b"om-loop turns v1\nturn 3 1\na\n", "the next turn is 2"),
            (b"om-loop turns v1\nturn 2 0\n\n", "1 ..="),
            (b"om-loop turns v1\nturn 2 01\na\n", "leading zero"),
            (b"om-loop turns v1\nturn 2 +1\na\n", "no sign"),
            (b"om-loop turns v1\nturn 2  1\na\n", "single spaces"),
            (b"om-loop turns v1\nturn 2 1 x\na\n", "single spaces"),
            (b"om-loop turns v1\nturn 2 1\r\na\n", "decimal"),
            (b"om-loop turns v1\nturn 2 1\na", "ends before"),
            (
                b"om-loop turns v1\nturn 2 1\nab\n",
                "not followed by a line feed",
            ),
            (
                b"om-loop turns v1\nturn 2 1\na\n\n",
                "does not begin with \"turn \"",
            ),
            (b"om-loop turns v1\nturn 2 2\n\xff\xfe\n", "not UTF-8"),
            (b"om-loop turns v1\nturn 2 5\na\n", "ends before"),
            (b"om-loop turns v1\nturn 2", "no line feed"),
        ];
        for (bytes, want) in cases {
            let e = parse_turns(bytes).unwrap_err();
            assert!(
                e.contains(want),
                "{:?}: {e}",
                String::from_utf8_lossy(bytes)
            );
            assert!(e.contains("offset=") && e.contains("turn="), "{e}");
        }
    }

    #[test]
    fn h_turn_9_the_file_refuses_a_turn_over_the_limit_and_too_many_turns() {
        let long = format!("om-loop turns v1\nturn 2 {}\n", MAX_USER_TURN_BYTES + 1);
        assert!(parse_turns(long.as_bytes()).unwrap_err().contains("1 ..="));
        let many: Vec<Vec<u8>> = (0..MAX_USER_TURNS).map(|_| b"x".to_vec()).collect();
        let e = parse_turns(&write_turns(&many)).unwrap_err();
        assert!(e.contains("more turns than a session may hold"), "{e}");
        let most: Vec<Vec<u8>> = (0..MAX_USER_TURNS - 1).map(|_| b"x".to_vec()).collect();
        assert_eq!(parse_turns(&write_turns(&most)).unwrap().len(), most.len());
    }
}
