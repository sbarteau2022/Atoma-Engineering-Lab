//! Provenance: written in this repository (packet CITE-1, 2026-12-30; ONE_MIND.md §3.7.25 Part 4).
//! The store's placed atoms, found by this well lookup: statements placed by
//! the rule `om-place 1` (`om_mind::place`) are read from the served view by
//! the cell of their text, and the ten nearest to a quote are the statements
//! whose quotes cover nearly the same words. `recall` refuses unless its
//! index gives what a scan of every point gives.
use super::*;
use om_ir::digest::Digest32;
use om_mind::place::{self, Place};
use om_mind::{Atom, AtomClass, MindView, Record};

const PAPER: &str = "arxiv:1802.08802v1";
const BYTES: u64 = 4000;

/// A statement over the bytes `start .. end` of the text `id`.
fn statement(seed: u16, id: &str, start: u64, end: u64) -> Atom {
    let mut payload = [0u8; 32];
    payload[..2].copy_from_slice(&seed.to_be_bytes());
    let run = Digest32([9; 32]);
    let place = Place::Text {
        id: id.to_string(),
        start,
        end,
        of: BYTES,
    };
    Atom {
        class: AtomClass::Text,
        payload: Digest32(payload),
        payload_len: end - start,
        run,
        receipt: Digest32([8; 32]),
        address: place::address(&run, &place).unwrap(),
    }
}

#[test]
fn the_nearest_statements_to_a_quote_are_those_over_nearly_the_same_words() {
    let full = format!("{PAPER}/full");
    // Forty sentences of 100 bytes, the first half of every fourth, and the
    // whole text; the same spans in the paper's abstract and in another
    // paper, which a lookup by this text's cell must not bring.
    let mut atoms = Vec::new();
    let mut spans = Vec::new();
    for i in 0..40u64 {
        spans.push((100 * i, 100 * i + 100));
        if i % 4 == 0 {
            spans.push((100 * i, 100 * i + 50));
        }
    }
    spans.push((0, BYTES));
    for (n, &(start, end)) in spans.iter().enumerate() {
        let n = n as u16;
        atoms.push(statement(n, &full, start, end));
        atoms.push(statement(
            1000 + n,
            &format!("{PAPER}/abstract"),
            start,
            end,
        ));
        atoms.push(statement(2000 + n, "arxiv:1806.11532v2/full", start, end));
    }
    let view = MindView::build(atoms.iter().copied().map(Record::Atom));
    assert_eq!(view.placed_count(), 3 * spans.len());

    // The bank: every statement under the text's cell, as the store gives it.
    let under = view.atoms_under(place::text_cell(&full).unwrap());
    assert_eq!(under.len(), spans.len());
    let span_of = |id: &Digest32| {
        let at = atoms.iter().position(|a| a.id() == *id).unwrap();
        assert_eq!(
            at % 3,
            0,
            "an atom of another text is under this text's cell"
        );
        spans[at / 3]
    };
    let bank: Vec<Point> = under
        .iter()
        .map(|id| view.well_of(id).unwrap().decode())
        .collect();

    // A quote inside sentence 12: bytes 1210 to 1290.
    let asked = statement(9999, &full, 1210, 1290).address.well.unwrap();
    let rows = recall(&bank, &[asked.decode()]).unwrap();
    let (hits, checked, changed) = &rows[0];
    assert!(!changed, "the codec's rounding changed the ten nearest");
    assert!(*checked < bank.len(), "the index looked at every statement");
    let found: Vec<(u64, u64)> = hits.iter().map(|&i| span_of(&under[i])).collect();
    // Its own sentence, the half sentence that overlaps it, then the two
    // sentences beside it at one distance, in the bank's order.
    assert_eq!(found[..2], [(1200, 1300), (1200, 1250)]);
    let mut beside = found[2..4].to_vec();
    beside.sort_unstable();
    assert_eq!(beside, [(1100, 1200), (1300, 1400)]);
    // What it ranks by is the distance of the two spans: with middles m and
    // half lengths r, cosh d - 1 = ((m1 - m2)^2 + (r1 - r2)^2) / (2 r1 r2).
    let gap = |(start, end): (u64, u64)| {
        let (m, r) = ((start + end) as f64 / 2., (end - start) as f64 / 2.);
        ((m - 1250.).powi(2) + (r - 40.).powi(2)) / (2. * r * 40.)
    };
    assert!(
        found.windows(2).all(|w| gap(w[0]) <= gap(w[1])),
        "{found:?}"
    );
    let mut all: Vec<f64> = spans.iter().map(|&s| gap(s)).collect();
    all.sort_by(f64::total_cmp);
    assert_eq!(gap(found[K - 1]), all[K - 1]);
}
