//! Where a minted atom is placed: a well of the root tile, and the octave,
//! cell and place in the cell that the span it was read from gives it.
//!
//! Provenance: written in this repository (packet CITE-1, 2026-12-30; design
//! ONE_MIND.md §3.7.25 Part 4, on the owner's word of 2026-12-29: "Use the
//! white head address and the tile lookups done in the tit experiment
//! system"). The address is the TIT experiments' (crate `om-tile`); the rule
//! that fills it is written here, in integers. No source file is carried.
//!
//! The rule, `om-place 1`. An atom is placed by what it was read from, and
//! nothing is fitted:
//!
//! - *The tile.* The walk is empty: every atom is in the root tile, as every
//!   memory of the TIT experiments is. The codec leaves the face gluings to
//!   its caller and a walk is not a canonical name of a tile, so no rule of
//!   this build writes one.
//! - *The well.* A statement that rests on a quote of a text of the paper
//!   library is in well [`READING`]; an atom of a run's own work is in well
//!   [`WORK`]. The other four wells are empty.
//! - *The point.* A well's chart is the upper half space over a sheet, with
//!   the well's corner at infinity: sheet coordinates x and y, and a height
//!   h. What an atom was read from is a span of a line: the bytes of its
//!   quote among the bytes of the text, or the turn it was first read from
//!   among the turns up to the finish. With the line laid along x over one
//!   unit, a span from `a` to `b` is the point over its middle at the height
//!   of its half length: x = (a + b) / 2, h = (b - a) / 2. A span of the
//!   whole line is at height 1/2; a short quote is low over its own words.
//! - *The line.* Where a line lies in the sheet is bits of a hash and says
//!   nothing: the first [`ALONG_BITS`] bits give `px` and the next
//!   [`ACROSS_BITS`] give `py` (for a paper, of the SHA-256 of
//!   `om-place 1 paper`, a line feed and the paper's id; for a run, of the
//!   run's digest). The abstract of a paper lies from x = 2 px to 2 px + 1
//!   and its full text from 2 px + 1 to 2 px + 2, both at y = 2 py + 1/2; a
//!   run lies from x = 2 px to 2 px + 1 at the same y.
//!
//! So, in the codec's cells (octave `o` has cells of width 2^o): a paper is
//! the cell of octave 1 at (px, py), its two texts are the two cells of
//! octave 0 under it, a run is one cell of octave 0, and every atom is in a
//! finer cell under the cell of its text or run ([`paper_cell`],
//! [`text_cell`], [`run_cell`]; `MindView::atoms_under`).
//!
//! What nearness says and does not say. In one chart the distance `d` of
//! two points is given by cosh d = 1 + (dx² + dy² + dh²) / (2 h₁ h₂). For
//! two spans of one line that is 1 + ((m₁ - m₂)² + (r₁ - r₂)²) / (2 r₁ r₂)
//! with middles m and half lengths r: it does not change when the line is
//! shifted or stretched, it is 0 only for the same span, and it grows as the
//! spans move apart or differ in size. So the nearest atoms to a statement
//! are the statements whose quotes cover nearly the same words, which is
//! what the well lookup of the TIT experiments ranks by
//! (`om-reuse well-probe`). Between two lines the distance says nothing, a
//! lookup never compares two wells, and the points are in one chart a well
//! with no face gluing, as in those experiments. The rule reads the atom's
//! own run and source, so a second enrolment of a run gives the same
//! addresses, and an atom that was minted unplaced is placed by enrolling
//! its run again: its id does not change, and its address version goes from
//! 0 to 1.
//!
//! The arithmetic is exact. With `of` the line's length and `k` the least
//! k ≥ 1 with (b - a) 2^k ≥ 2 of, the octave is -k and the cell and the
//! fractions are floors of integer quotients, so no rounding is in an
//! address and every machine gives the same bytes.

use crate::canon::sha256;
use crate::record::Address;
use om_ir::digest::Digest32;
use om_tile::Well;

/// The version an address placed by this rule carries.
pub const VERSION: u32 = 1;

/// The well of statements that rest on a quote of a library text.
pub const READING: u8 = 0;
/// The well of atoms of a run's own work.
pub const WORK: u8 = 1;

/// The bits of a name's hash that say where its line starts along x.
pub const ALONG_BITS: u32 = 18;
/// The bits after them that say where it lies across, in y.
pub const ACROSS_BITS: u32 = 36;
/// The longest line the rule places a span of: bytes of a text, or turns.
pub const MAX_LINE: u64 = 1 << 24;

/// A cell of a well: the corner, the octave, and the cell's two indices at
/// that octave, as `om_tile::Well::key` gives them.
pub type Cell = (u8, i32, [i64; 2]);

/// What an atom was read from, and where in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// A quote of a text of the paper library: the text's id, the bytes of
    /// the quote in the text (`start .. end`), and the text's length in
    /// bytes.
    Text {
        id: String,
        start: u64,
        end: u64,
        of: u64,
    },
    /// The run's own work: the first turn the atom was read from, and the
    /// number of turns up to and with the finish.
    Run { turn: u64, of: u64 },
}

/// `(px, py)` of a name's hash.
fn line_of(name: &Digest32) -> (u64, u64) {
    let mut b = [0u8; 8];
    b.copy_from_slice(&name.0[..8]);
    let bits = u64::from_be_bytes(b);
    (
        bits >> (64 - ALONG_BITS),
        (bits >> (64 - ALONG_BITS - ACROSS_BITS)) & ((1 << ACROSS_BITS) - 1),
    )
}

/// A text's id is `PAPER/PART`; the part is the unit of the paper's cell
/// its line lies in.
fn paper_and_part(text: &str) -> Result<(&str, u64), String> {
    let (paper, part) = text
        .rsplit_once('/')
        .ok_or_else(|| format!("om-place: a text's id is PAPER/PART (text={text})"))?;
    let part = match part {
        "abstract" => 0,
        "full" => 1,
        other => {
            return Err(format!(
                "om-place: rule 1 places the parts abstract and full of a paper \
                 (paper={paper}, part={other})"
            ))
        }
    };
    Ok((paper, part))
}

fn paper_line(paper: &str) -> Result<(u64, u64), String> {
    if paper.is_empty() {
        return Err("om-place: a text's id names no paper (paper=)".to_string());
    }
    let mut named = b"om-place 1 paper\n".to_vec();
    named.extend_from_slice(paper.as_bytes());
    Ok(line_of(&sha256(&named)))
}

/// The cell of a paper: every statement read from either of its texts is in
/// a cell under it.
pub fn paper_cell(paper: &str) -> Result<Cell, String> {
    let (px, py) = paper_line(paper)?;
    Ok((READING, 1, [px as i64, py as i64]))
}

/// The cell of one text of a paper.
pub fn text_cell(text: &str) -> Result<Cell, String> {
    let (paper, part) = paper_and_part(text)?;
    let (px, py) = paper_line(paper)?;
    Ok((READING, 0, [(2 * px + part) as i64, (2 * py) as i64]))
}

/// The cell of a run's own work.
pub fn run_cell(run: &Digest32) -> Cell {
    let (px, py) = line_of(run);
    (WORK, 0, [(2 * px) as i64, (2 * py) as i64])
}

/// The point over the span `start .. end` of a line of `of` units that lies
/// in the unit cell `(x, y)` of octave 0.
fn over_span(corner: u8, [x, y]: [i64; 2], start: u64, end: u64, of: u64) -> Result<Well, String> {
    if start >= end || end > of || of > MAX_LINE {
        return Err(format!(
            "om-place: a span is start < end <= of, on a line of at most {MAX_LINE} \
             (start={start}, end={end}, of={of})"
        ));
    }
    let (len, two_of) = (end - start, 2 * of);
    // The half length is len / (2 of), at most 1/2: its octave is -k.
    let mut k = 1u32;
    while (len << k) < two_of {
        k += 1;
    }
    // The middle (start + end) / (2 of) in cells of width 2^-k.
    let along = (start + end) << k;
    let cell = [
        (x << k) + (along / two_of) as i64,
        (y << k) + (1 << (k - 1)),
    ];
    let residual = [
        ((along % two_of) << 32) / two_of,
        0,
        (((len << k) - two_of) << 32) / two_of,
    ];
    Well::from_parts(corner, -(k as i32), cell, residual.map(|r| r as u32)).ok_or_else(|| {
        format!("om-place: the codec does not hold this cell (octave=-{k}, cell={cell:?})")
    })
}

/// The address of an atom of `run` read from `place`.
pub fn address(run: &Digest32, place: &Place) -> Result<Address, String> {
    let well = match place {
        Place::Text { id, start, end, of } => {
            let (corner, _, cell) = text_cell(id)?;
            over_span(corner, cell, *start, *end, *of)
        }
        Place::Run { turn, of } => {
            let (corner, _, cell) = run_cell(run);
            over_span(corner, cell, *turn, turn.saturating_add(1), *of)
        }
    }
    .map_err(|e| format!("{e} (place={place:?})"))?;
    Ok(Address {
        well: Some(well),
        version: VERSION,
        ..Address::UNPLACED
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAPER: &str = "arxiv:1802.08802v1";

    fn text(part: &str, start: u64, end: u64, of: u64) -> Place {
        Place::Text {
            id: format!("{PAPER}/{part}"),
            start,
            end,
            of,
        }
    }

    fn well(run: &Digest32, place: &Place) -> Well {
        let a = address(run, place).unwrap();
        a.check().unwrap();
        assert_eq!((a.version, a.phase), (VERSION, [0, 0]));
        assert_eq!(a.point, crate::record::HyperPoint::ORIGIN);
        a.well.unwrap()
    }

    /// Whether the cell `under` holds the well's cell.
    fn is_under(w: &Well, (corner, octave, cell): Cell) -> bool {
        let (c, o, at) = w.key();
        c == corner && o <= octave && at.map(|v| v >> (octave - o)) == cell
    }

    #[test]
    fn a_paper_its_two_texts_and_a_run_each_have_their_own_cell() {
        let run = Digest32([7; 32]);
        let paper = paper_cell(PAPER).unwrap();
        let (abs, full) = (
            text_cell(&format!("{PAPER}/abstract")).unwrap(),
            text_cell(&format!("{PAPER}/full")).unwrap(),
        );
        // The cell is the first 18 and the next 36 bits of the named hash.
        let hash = sha256(b"om-place 1 paper\narxiv:1802.08802v1");
        let bits: String = hash.0[..8].iter().map(|b| format!("{b:08b}")).collect();
        let (px, py) = (
            i64::from_str_radix(&bits[..18], 2).unwrap(),
            i64::from_str_radix(&bits[18..54], 2).unwrap(),
        );
        assert_eq!(paper, (READING, 1, [px, py]));
        assert_eq!(abs, (READING, 0, [2 * px, 2 * py]));
        assert_eq!(full, (READING, 0, [2 * px + 1, 2 * py]));

        // Every quote of a text is under the text's cell and the paper's,
        // and not under the other text's.
        for (start, end) in [(0, 1), (0, 100), (40, 60), (99, 100), (3, 7)] {
            let a = well(&run, &text("abstract", start, end, 100));
            let f = well(&run, &text("full", start, end, 100));
            for w in [&a, &f] {
                assert!(is_under(w, paper), "{start}..{end}");
            }
            assert!(is_under(&a, abs) && !is_under(&a, full));
            assert!(is_under(&f, full) && !is_under(&f, abs));
            // A statement is where its quote is, whichever run cited it.
            assert_eq!(
                address(&Digest32([8; 32]), &text("full", start, end, 100)).unwrap(),
                address(&run, &text("full", start, end, 100)).unwrap()
            );
        }

        // Another paper, and another version of the same paper, are elsewhere.
        for other in ["arxiv:1806.11532v2", "arxiv:1802.08802v2"] {
            assert_ne!(paper_cell(other).unwrap(), paper, "{other}");
        }

        // A run's work is in the other well, under the run's cell.
        let cell = run_cell(&run);
        assert_eq!(cell, (WORK, 0, [2 * 0b00_0001_1100_0001_1100, cell.2[1]]));
        for (turn, of) in [(0, 1), (3, 9), (8, 9)] {
            let w = well(&run, &Place::Run { turn, of });
            assert!(is_under(&w, cell), "turn {turn} of {of}");
            assert!(!is_under(&w, run_cell(&Digest32([8; 32]))));
        }
    }

    #[test]
    fn a_span_is_the_point_over_its_middle_at_its_half_length() {
        let run = Digest32([7; 32]);
        let (_, _, [x0, y0]) = text_cell(&format!("{PAPER}/full")).unwrap();
        // Spans whose middle and half length are binary fractions: the
        // chart's own encoding of that point is the same coordinate.
        for (start, end, of) in [
            (0u64, 1024u64, 1024u64),
            (0, 512, 1024),
            (512, 1024, 1024),
            (256, 320, 1024),
            (1023, 1024, 1024),
            (5, 6, 8),
            (0, 3, 4),
        ] {
            let w = well(&run, &text("full", start, end, of));
            let (m, r) = (
                (start + end) as f64 / (2 * of) as f64,
                (end - start) as f64 / (2 * of) as f64,
            );
            // Relative to the text's cell, so that an f64 holds it exactly.
            let local = Well::encode(READING, [m, 0.5, r]).unwrap();
            let (_, octave, cell) = w.key();
            let (_, o, c) = local.key();
            assert_eq!(octave, o, "{start}..{end} of {of}");
            assert_eq!(
                cell,
                [c[0] + (x0 << -o), c[1] + (y0 << -o)],
                "{start}..{end} of {of}"
            );
            assert_eq!(w.residual(), local.residual(), "{start}..{end} of {of}");
        }
        // A span of the whole line is at height 1/2, octave -1; a byte of
        // 2^24 is 25 octaves down.
        assert_eq!(well(&run, &text("full", 0, 77, 77)).key().1, -1);
        assert_eq!(well(&run, &text("full", 0, 77, 77)).residual(), [0; 3]);
        let low = well(&run, &text("full", 5, 6, MAX_LINE));
        assert_eq!((low.key().1, low.residual()[2]), (-25, 0));

        // A middle that is no binary fraction: the floor of the exact
        // quotient. Span 1..2 of 3 has middle 1/2 and half length 1/6.
        let w = well(&run, &text("full", 1, 2, 3));
        let (_, octave, cell) = w.key();
        assert_eq!(octave, -3);
        assert_eq!(cell, [(x0 << 3) + 4, (y0 << 3) + 4]);
        // 1/6 is 4/3 of 2^-3: the height's fraction is a third of 2^32.
        assert_eq!(w.residual(), [0, 0, ((1u64 << 32) / 3) as u32]);

        // Distinct spans are distinct points, in the order of their middles.
        let mut seen = std::collections::BTreeSet::new();
        for start in 0..40 {
            for end in start + 1..=40 {
                let w = well(&run, &text("abstract", start, end, 40));
                assert!(seen.insert((w.key(), w.residual())), "{start}..{end}");
            }
        }
    }

    #[test]
    fn a_place_the_rule_does_not_know_is_refused_by_name() {
        let run = Digest32([7; 32]);
        let bad = |id: &str, start, end, of| Place::Text {
            id: id.to_string(),
            start,
            end,
            of,
        };
        for (place, word) in [
            (bad(PAPER, 0, 1, 10), "PAPER/PART"),
            (bad("arxiv:1802.08802v1/figure", 0, 1, 10), "part=figure"),
            (bad("/abstract", 0, 1, 10), "names no paper"),
            (text("full", 4, 4, 10), "start=4, end=4"),
            (text("full", 4, 11, 10), "end=11, of=10"),
            (text("full", 0, 1, MAX_LINE + 1), "at most 16777216"),
            (Place::Run { turn: 4, of: 4 }, "start=4, end=5, of=4"),
            (Place::Run { turn: 0, of: 0 }, "of=0"),
        ] {
            let e = address(&run, &place).unwrap_err();
            assert!(e.contains(word), "{e}");
        }
        assert!(paper_cell("").is_err());
        assert!(text_cell("arxiv:1802.08802v1").is_err());
    }
}
