//! The tile word of an address, and a point in the middle of a tile.
//!
//! Provenance: written in this repository (packet CITE-1, 2026-12-30; design
//! ONE_MIND.md §3.7.25, parts 3 and 4, checked by
//! `scripts/verify/whitehead_paths.py`). No source file is carried.
//!
//! The space of §3.7.25 is tiled by copies of one cell with eight faces. A
//! tile is named by the faces crossed on the way to it from the root tile. A
//! [`TileWord`] holds such a path over two faces only, 1 and 2, crossed one
//! way: one bit a crossing. Faces 1 and 2 belong to a set the script proves
//! free (its section 2), and a one-way path over them never steps straight
//! back, so two different words are two different tiles at any length. Among
//! such tiles the only ones found to touch are a tile and the tile one
//! crossing further (the script's section 7, counted to 9 crossings). So the
//! words form a binary tree, and a word that starts with another names a
//! tile further out on the same branch.
//!
//! An atom's point is a Lorentz point in its tile's own frame, the tile's hub
//! at the origin. [`middle_point`] gives the points this crate's callers
//! place atoms at, and [`in_middle`] is the bound a placed atom's point must
//! keep: the middle of the tile, within 0.881374 of the hub (§3.7.25 part
//! 3), which on the hyperboloid is `x0² <= 2`. A point down a well (body W
//! of part 3) has no stored form yet.

use crate::record::HyperPoint;
use om_ir::q32::Q32_31;
use om_ir::OmError;

/// The longest tile word, in crossings.
pub const MAX_CROSSINGS: u8 = 128;

/// The faces of the cell a word's bits cross: a 0 bit crosses face 1, a 1
/// bit face 2 (the numbering of `whitehead_cell.json`).
pub const FACES: [u8; 2] = [1, 2];

/// The most places [`middle_point`] cuts a tile's middle into.
pub const MAX_PLACES: u64 = 1 << 32;

/// A tile, named by the crossings that lead to it from the root tile.
///
/// Words sort so that every word that starts with `p` stands in one unbroken
/// run that begins at `p`: by their bits with the first crossing highest,
/// then by length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileWord {
    /// The crossings, the first at the top bit. Every bit past `len` is 0.
    bits: u128,
    len: u8,
}

/// The top `len` bits.
fn keep(len: u8) -> u128 {
    match len {
        0 => 0,
        l if l >= MAX_CROSSINGS => u128::MAX,
        l => u128::MAX << (MAX_CROSSINGS - l),
    }
}

impl TileWord {
    /// The root tile: no crossing. An atom that is not placed is here.
    pub const ROOT: TileWord = TileWord { bits: 0, len: 0 };

    /// The number of crossings.
    pub fn len(&self) -> u8 {
        self.len
    }

    /// True for the root tile.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The crossing at `i`, counted from 0.
    pub fn bit(&self, i: u8) -> Option<bool> {
        (i < self.len).then(|| self.bits >> (MAX_CROSSINGS - 1 - i) & 1 == 1)
    }

    /// The face crossed at `i`.
    pub fn face(&self, i: u8) -> Option<u8> {
        self.bit(i).map(|b| FACES[usize::from(b)])
    }

    /// The tile one crossing further.
    pub fn child(&self, bit: bool) -> Result<TileWord, OmError> {
        if self.len >= MAX_CROSSINGS {
            return Err(OmError::Refused(format!(
                "om-mind tile: a tile word holds at most {MAX_CROSSINGS} crossings \
                 (crossings={}, limit={MAX_CROSSINGS})",
                self.len
            )));
        }
        Ok(TileWord {
            bits: self.bits | u128::from(bit) << (MAX_CROSSINGS - 1 - self.len),
            len: self.len + 1,
        })
    }

    /// This word followed by the low `n` bits of `value`, highest first.
    pub fn extend(&self, value: u64, n: u8) -> Result<TileWord, OmError> {
        if n > 64 {
            return Err(OmError::Invalid(format!(
                "om-mind tile: at most 64 bits are added at once (bits={n}, limit=64)"
            )));
        }
        let mut w = *self;
        for i in (0..n).rev() {
            w = w.child(value >> i & 1 == 1)?;
        }
        Ok(w)
    }

    /// The tile one crossing back; the root tile has none.
    pub fn parent(&self) -> Option<TileWord> {
        let len = self.len.checked_sub(1)?;
        Some(TileWord {
            bits: self.bits & keep(len),
            len,
        })
    }

    /// True when this word is `prefix` or goes on from it.
    pub fn starts_with(&self, prefix: &TileWord) -> bool {
        prefix.len <= self.len && self.bits & keep(prefix.len) == prefix.bits
    }

    /// The number of crossings two words share from the start.
    pub fn shared(&self, other: &TileWord) -> u8 {
        let same = (self.bits ^ other.bits).leading_zeros();
        let short = u32::from(self.len.min(other.len));
        same.min(short) as u8
    }

    /// The crossings between two tiles along the tree: back from one to
    /// where the words part, and out to the other.
    pub fn tree_distance(&self, other: &TileWord) -> u16 {
        let shared = u16::from(self.shared(other));
        u16::from(self.len) + u16::from(other.len) - 2 * shared
    }

    /// The last word, in the order words sort in, that starts with this one.
    pub(crate) fn last_under(&self) -> TileWord {
        TileWord {
            bits: self.bits | !keep(self.len),
            len: MAX_CROSSINGS,
        }
    }

    /// The stored form: the number of crossings, then the bits as two
    /// 64-bit halves, the first crossing at the top of the first.
    pub fn raw(&self) -> (u8, u64, u64) {
        (self.len, (self.bits >> 64) as u64, self.bits as u64)
    }

    /// Reads [`TileWord::raw`]'s form and refuses a count past the limit or
    /// a set bit past the count, so a word has one stored form.
    pub fn from_raw(len: u8, hi: u64, lo: u64) -> Result<TileWord, OmError> {
        let bits = u128::from(hi) << 64 | u128::from(lo);
        if len > MAX_CROSSINGS {
            return Err(OmError::Refused(format!(
                "om-mind decode: a tile word of {len} crossings is past the limit \
                 (crossings={len}, limit={MAX_CROSSINGS})"
            )));
        }
        if bits & !keep(len) != 0 {
            return Err(OmError::Refused(format!(
                "om-mind decode: a tile word has a bit set past its {len} crossings \
                 (crossings={len}, hi={hi:#018x}, lo={lo:#018x})"
            )));
        }
        Ok(TileWord { bits, len })
    }

    /// Reads the text form: `-` for the root tile, otherwise one `0` or `1`
    /// a crossing.
    pub fn parse(s: &str) -> Result<TileWord, String> {
        if s == "-" {
            return Ok(TileWord::ROOT);
        }
        if s.is_empty() || s.len() > usize::from(MAX_CROSSINGS) {
            return Err(format!(
                "a tile word is - or 1 to {MAX_CROSSINGS} characters 0 and 1 (got {} characters)",
                s.len()
            ));
        }
        let mut w = TileWord::ROOT;
        for c in s.chars() {
            let bit = match c {
                '0' => false,
                '1' => true,
                other => return Err(format!("a tile word holds only 0 and 1 (got {other:?})")),
            };
            w = w.child(bit).map_err(|e| e.to_string())?;
        }
        Ok(w)
    }
}

impl std::fmt::Display for TileWord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("-");
        }
        for i in 0..self.len {
            f.write_str(if self.bit(i) == Some(true) { "1" } else { "0" })?;
        }
        Ok(())
    }
}

/// True when a point, read in its tile's own frame, is in the middle of the
/// tile: within 0.881374 of the hub, which is `x0 <= √2`, tested as
/// `x0² <= 2` in whole numbers.
pub fn in_middle(p: &HyperPoint) -> bool {
    let x0 = i128::from(p.0[0].0);
    x0 >= 0 && x0 * x0 <= 2i128 << 62
}

/// Place `pos` of `of` along one line through the middle of a tile.
///
/// The line is the first space axis through the hub. The places are evenly
/// spaced in the ball model about the hub and centred on it: place `pos`
/// is at `u = (2·pos + 1 − of) / (6·of)`, so `|u| < 1/6`. The middle of a
/// tile holds the whole ball `|u| <= 1/6` whichever way the cell is turned
/// (`whitehead_paths.py`, section 9), so the direction chosen costs
/// nothing. The Lorentz point is `x0 = (1 + u²)/(1 − u²)`,
/// `x1 = 2u/(1 − u²)`, worked in whole numbers and rounded to the nearest
/// Q32.31.
pub fn middle_point(pos: u64, of: u64) -> Result<HyperPoint, OmError> {
    if of == 0 || pos >= of || of > MAX_PLACES {
        return Err(OmError::Invalid(format!(
            "om-mind tile: a place is counted from 0 below a count of 1 to {MAX_PLACES} \
             (place={pos}, count={of}, limit={MAX_PLACES})"
        )));
    }
    let n = 2 * i128::from(pos) + 1 - i128::from(of);
    let m = 6 * i128::from(of);
    let den = m * m - n * n;
    let q = |num: i128| Q32_31((2 * (num << 31) + den).div_euclid(2 * den) as i64);
    Ok(HyperPoint([
        q(m * m + n * n),
        q(2 * n * m),
        Q32_31::ZERO,
        Q32_31::ZERO,
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every word of up to `depth` crossings.
    fn all(depth: u8) -> Vec<TileWord> {
        let mut out = vec![TileWord::ROOT];
        let mut at = 0;
        while at < out.len() {
            let w = out[at];
            at += 1;
            if w.len() < depth {
                out.push(w.child(false).unwrap());
                out.push(w.child(true).unwrap());
            }
        }
        out
    }

    #[test]
    fn the_words_under_a_word_are_one_run_of_the_sorted_order() {
        let mut words = all(6);
        assert_eq!(words.len(), 127);
        words.sort();
        for p in &words {
            let from = words.partition_point(|w| w < p);
            let to = words.partition_point(|w| *w <= p.last_under());
            let run: Vec<_> = words[from..to].to_vec();
            let want: Vec<_> = words.iter().copied().filter(|w| w.starts_with(p)).collect();
            assert_eq!(run, want, "under {p}");
            assert_eq!(run.first(), Some(p));
        }
    }

    #[test]
    fn a_word_knows_its_parent_its_children_and_how_far_another_is() {
        let w = TileWord::parse("0110").unwrap();
        assert_eq!(w.len(), 4);
        assert_eq!(w.parent().unwrap().to_string(), "011");
        assert_eq!(w.child(true).unwrap().to_string(), "01101");
        assert_eq!(TileWord::ROOT.parent(), None);
        assert_eq!(
            (w.bit(0), w.bit(1), w.bit(4)),
            (Some(false), Some(true), None)
        );
        assert_eq!((w.face(0), w.face(1), w.face(4)), (Some(1), Some(2), None));

        let other = TileWord::parse("0101").unwrap();
        assert_eq!(w.shared(&other), 2);
        assert_eq!(w.tree_distance(&other), 4);
        assert_eq!(w.tree_distance(&w), 0);
        assert_eq!(w.tree_distance(&w.parent().unwrap()), 1);
        assert_eq!(w.tree_distance(&TileWord::ROOT), 4);
        // A word and one that only goes on from it share the whole of the
        // shorter, whatever bits follow.
        let on = TileWord::parse("011000").unwrap();
        assert_eq!(w.shared(&on), 4);
        assert!(on.starts_with(&w) && !w.starts_with(&on));
        assert!(w.starts_with(&TileWord::ROOT));

        assert_eq!(
            TileWord::ROOT.extend(0b1011, 4).unwrap().to_string(),
            "1011"
        );
        assert_eq!(w.extend(0xff, 3).unwrap().to_string(), "0110111");
        assert!(w.extend(0, 65).is_err());
    }

    #[test]
    fn a_word_has_one_stored_form_and_one_text_form() {
        for w in all(5) {
            let (len, hi, lo) = w.raw();
            assert_eq!(TileWord::from_raw(len, hi, lo).unwrap(), w);
            assert_eq!(TileWord::parse(&w.to_string()).unwrap(), w);
        }
        assert_eq!(TileWord::ROOT.to_string(), "-");
        // A set bit past the count, and a count past the limit.
        assert!(TileWord::from_raw(1, 1 << 62, 0).is_err());
        assert!(TileWord::from_raw(64, u64::MAX, 1).is_err());
        assert!(TileWord::from_raw(129, 0, 0).is_err());
        assert!(TileWord::from_raw(64, u64::MAX, 0).is_ok());

        let longest = TileWord::from_raw(128, u64::MAX, u64::MAX).unwrap();
        assert_eq!(longest.to_string(), "1".repeat(128));
        assert!(longest.child(false).is_err());
        assert_eq!(TileWord::parse(&"1".repeat(128)).unwrap(), longest);
        assert_eq!(longest.last_under(), longest);
        for bad in ["", "2", "01x", &"0".repeat(129)] {
            assert!(TileWord::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_places_of_a_tile_are_in_its_middle_in_order_and_centred() {
        assert_eq!(middle_point(0, 1).unwrap(), HyperPoint::ORIGIN);
        for of in [2u64, 3, 10, 1000, 1 << 20, MAX_PLACES] {
            let mut places = vec![0, 1, of / 2, of - 2, of - 1];
            places.sort_unstable();
            places.dedup();
            let mut last = None;
            for pos in places {
                let p = middle_point(pos, of).unwrap();
                p.check().unwrap();
                assert!(in_middle(&p));
                // Inside |u| < 1/6, where x0 < 37/35 (one unit for the rounding).
                assert!((i128::from(p.0[0].0) - 1) * 35 < 37 << 31, "{pos} of {of}");
                let mirror = middle_point(of - 1 - pos, of).unwrap();
                assert_eq!(mirror.0[0], p.0[0]);
                assert_eq!(mirror.0[1].0, -p.0[1].0);
                if let Some(before) = last {
                    assert!(p.0[1].0 >= before, "{pos} of {of}");
                }
                last = Some(p.0[1].0);
            }
        }
        // Neighbouring places of a text of 64 MiB are still two points.
        let of = 64 << 20;
        assert_ne!(middle_point(0, of).unwrap(), middle_point(1, of).unwrap());
        for (pos, of) in [(0, 0), (1, 1), (5, 5), (0, MAX_PLACES + 1)] {
            assert!(middle_point(pos, of).is_err(), "{pos} of {of}");
        }
    }

    #[test]
    fn the_middle_ends_where_x0_squared_is_two() {
        // √2 in Q32.31 lies between these two whole numbers.
        let at = |x0: i64| HyperPoint([Q32_31(x0), Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO]);
        assert!(in_middle(&at(3_037_000_499)));
        assert!(!in_middle(&at(3_037_000_500)));
        assert!(in_middle(&HyperPoint::ORIGIN));
    }
}
