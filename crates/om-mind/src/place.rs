//! Where a minted atom is placed: its tile and its point in the tile.
//!
//! Provenance: written in this repository (packet CITE-1, 2026-12-30; design
//! ONE_MIND.md §3.7.25 Part 4, on the owner's word of 2026-12-29: "Use the
//! white head address and the tile lookups"). No source file is carried.
//!
//! The rule, `om-place 1`. An atom is placed by what it was read from, its
//! context, and nothing is fitted:
//!
//! - a statement that rests on a quote of a text of the paper library goes
//!   to the tile of that text: crossing 0, then 64 crossings that name the
//!   paper (the first 64 bits of the SHA-256 of `om-place 1 paper`, a line
//!   feed and the paper's id), then one crossing for the part of the paper
//!   (0 its abstract, 1 its full text). So the two texts of one paper are in
//!   the two tiles a crossing further from the paper's tile, and every atom
//!   of a paper is under the paper's word;
//! - an atom of a run's own work goes to the tile of the run: crossing 1,
//!   then the first 64 bits of the run's digest.
//!
//! Inside the tile an atom is at the place its context gives it on one line
//! through the middle ([`crate::tile::middle_point`]): for a statement, the
//! byte its quote starts at among the bytes of the text; for an atom of work,
//! the first turn it was read from among the turns to the finish. Atoms read
//! from neighbouring places are neighbours on the line.
//!
//! What the tile says and does not say. The crossings that name a paper or a
//! run are bits of a hash: two papers whose words share some of them share
//! them by chance, and nothing is to be read from that. A lookup is by a
//! whole part of the path: every placed atom from a text of the library
//! (word `0`), a paper, a text, every atom of work (word `1`), a run. Two
//! papers get one word only if 64 bits of their hashes agree. The rule reads
//! the atom's own run and source, so a second enrolment of a run gives the
//! same addresses, and an atom that was minted unplaced is placed by
//! enrolling its run again: its id does not change, and its address version
//! goes from 0 to 1.

use crate::canon::sha256;
use crate::record::Address;
use crate::tile::{middle_point, TileWord};
use om_ir::digest::Digest32;

/// The version an address placed by this rule carries.
pub const VERSION: u32 = 1;

/// The crossings that name one paper or one run.
pub const NAME_BITS: u8 = 64;

/// What an atom was read from, and where in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// A quote of a text of the paper library: the text's id, the byte the
    /// quote starts at, and the text's length in bytes.
    Text { id: String, at: u64, of: u64 },
    /// The run's own work: the first turn the atom was read from, and the
    /// number of turns up to and with the finish.
    Run { turn: u64, of: u64 },
}

fn first_64(d: &Digest32) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d.0[..8]);
    u64::from_be_bytes(b)
}

/// The tile of a paper, and with `part` the tile of one of its texts.
pub fn paper_tile(paper: &str, part: Option<&str>) -> Result<TileWord, String> {
    if paper.is_empty() {
        return Err("om-place: a text's id names no paper (paper=)".to_string());
    }
    let mut named = b"om-place 1 paper\n".to_vec();
    named.extend_from_slice(paper.as_bytes());
    let tile = TileWord::ROOT
        .child(false)
        .and_then(|t| t.extend(first_64(&sha256(&named)), NAME_BITS))
        .map_err(|e| e.to_string())?;
    let bit = match part {
        None => return Ok(tile),
        Some("abstract") => false,
        Some("full") => true,
        Some(other) => {
            return Err(format!(
                "om-place: rule 1 places the parts abstract and full of a paper \
                 (paper={paper}, part={other})"
            ))
        }
    };
    tile.child(bit).map_err(|e| e.to_string())
}

/// The tile of a run's own work.
pub fn run_tile(run: &Digest32) -> Result<TileWord, String> {
    TileWord::ROOT
        .child(true)
        .and_then(|t| t.extend(first_64(run), NAME_BITS))
        .map_err(|e| e.to_string())
}

/// The address of an atom of `run` read from `place`.
pub fn address(run: &Digest32, place: &Place) -> Result<Address, String> {
    let (tile, pos, of) = match place {
        Place::Text { id, at, of } => {
            let (paper, part) = id
                .rsplit_once('/')
                .ok_or_else(|| format!("om-place: a text's id is PAPER/PART (text={id})"))?;
            (paper_tile(paper, Some(part))?, *at, *of)
        }
        Place::Run { turn, of } => (run_tile(run)?, *turn, *of),
    };
    let point = middle_point(pos, of).map_err(|e| format!("{e} (place={place:?})"))?;
    Ok(Address {
        tile,
        point,
        version: VERSION,
        ..Address::UNPLACED
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(id: &str, at: u64, of: u64) -> Place {
        Place::Text {
            id: id.to_string(),
            at,
            of,
        }
    }

    #[test]
    fn a_paper_its_two_texts_and_a_run_each_have_their_own_tile() {
        let run = Digest32([7; 32]);
        let paper = paper_tile("arxiv:1802.08802v1", None).unwrap();
        let abs = address(&run, &text("arxiv:1802.08802v1/abstract", 0, 100)).unwrap();
        let full = address(&run, &text("arxiv:1802.08802v1/full", 0, 100)).unwrap();
        assert_eq!(paper.len(), 65);
        assert_eq!(paper.bit(0), Some(false));
        assert_eq!((abs.tile.len(), full.tile.len()), (66, 66));
        assert_eq!(abs.tile.parent(), Some(paper));
        assert_eq!(full.tile.parent(), Some(paper));
        assert_eq!(
            (abs.tile.bit(65), full.tile.bit(65)),
            (Some(false), Some(true))
        );
        assert_eq!(abs.tile.tree_distance(&full.tile), 2);

        // The 64 crossings are the first 64 bits of the named hash.
        let hash = sha256(b"om-place 1 paper\narxiv:1802.08802v1");
        let bits: String = hash.0[..8].iter().map(|b| format!("{b:08b}")).collect();
        assert_eq!(paper.to_string(), format!("0{bits}"));

        // Another paper, and another version of the same paper, are elsewhere.
        for other in ["arxiv:1806.11532v2", "arxiv:1802.08802v2"] {
            let t = paper_tile(other, None).unwrap();
            assert!(!t.starts_with(&paper) && !paper.starts_with(&t), "{other}");
        }

        let work = address(&run, &Place::Run { turn: 3, of: 9 }).unwrap();
        assert_eq!(work.tile, run_tile(&run).unwrap());
        assert_eq!(work.tile.to_string(), format!("1{}", "00000111".repeat(8)));
        assert_ne!(run_tile(&Digest32([8; 32])).unwrap(), work.tile);
        // A statement is in its paper's tile whichever run cited it.
        let again = address(
            &Digest32([8; 32]),
            &text("arxiv:1802.08802v1/abstract", 0, 100),
        );
        assert_eq!(again.unwrap(), abs);
    }

    #[test]
    fn an_address_is_stored_and_read_back_and_keeps_the_order_of_its_context() {
        let run = Digest32([7; 32]);
        let mut last = i64::MIN;
        for at in [0, 40, 41, 5000, 9999] {
            let a = address(&run, &text("arxiv:1802.08802v1/full", at, 10_000)).unwrap();
            a.check().unwrap();
            assert_eq!(a.version, VERSION);
            assert_eq!(a.phase, [0, 0]);
            assert!(a.point.0[1].0 > last, "byte {at}");
            last = a.point.0[1].0;
            assert_eq!(
                a,
                address(&run, &text("arxiv:1802.08802v1/full", at, 10_000)).unwrap()
            );
        }
        // One turn of one: the hub.
        let one = address(&run, &Place::Run { turn: 0, of: 1 }).unwrap();
        assert_eq!(one.point, crate::record::HyperPoint::ORIGIN);
        one.check().unwrap();
    }

    #[test]
    fn a_place_the_rule_does_not_know_is_refused_by_name() {
        let run = Digest32([7; 32]);
        for (place, word) in [
            (text("arxiv:1802.08802v1", 0, 10), "PAPER/PART"),
            (text("arxiv:1802.08802v1/figure", 0, 10), "part=figure"),
            (text("/abstract", 0, 10), "names no paper"),
            (text("arxiv:1802.08802v1/full", 10, 10), "place=10"),
            (text("arxiv:1802.08802v1/full", 0, 0), "count=0"),
            (Place::Run { turn: 4, of: 4 }, "place=4"),
        ] {
            let e = address(&run, &place).unwrap_err();
            assert!(e.contains(word), "{e}");
        }
    }
}
