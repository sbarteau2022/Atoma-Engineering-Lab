//! Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
//! Local coordinates for memory tiles. The caller supplies the face path and
//! chart. Face words identify walks, not canonical equivalence classes.
//!
//! Moved here from `om-reuse` (`memory_tile.rs`) on 2026-12-30, packet CITE-1
//! (ONE_MIND.md §3.7.25 Part 4), so that the store (`om-mind`) places a
//! minted atom at one of these addresses and the well probe of `om-reuse`
//! reads the same codec: one address format in the repository. It is a crate
//! of its own because the store's math is certified integer only and the
//! chart functions here take and give `f64`. [`Well::from_parts`] builds a
//! well coordinate from its integers, for the store's placement rule, which
//! computes in integers. It and [`Address::from_bytes`] do use floats here,
//! to refuse a coordinate that is not finite: only the yes or no is taken, and
//! it is the same on every machine. The stored bytes are integers; `floor`,
//! `round` and the four operations are exact by IEEE 754, and no other
//! function of a platform's library is called.
const UNIT: f64 = 4294967296.0;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TileWord {
    bytes: Vec<u8>,
    steps: usize,
}

impl TileWord {
    /// Eight possible faces per crossing, least significant bits first.
    pub fn push(&mut self, face: u8) -> Option<()> {
        if face >= 8 {
            return None;
        }
        let bit = self.steps.checked_mul(3)?;
        let end = bit.checked_add(3)?;
        self.bytes.resize(end.div_ceil(8), 0);
        let v = (face as u16) << (bit % 8);
        self.bytes[bit / 8] |= v as u8;
        if bit % 8 > 5 {
            self.bytes[bit / 8 + 1] = (v >> 8) as u8;
        }
        self.steps += 1;
        Some(())
    }

    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn packed(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Address {
    pub tile: TileWord,
    pub local: Local,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Local {
    Middle([i32; 3]),
    Well(Well),
}

impl Local {
    /// Signed Q1.31. Selection of the bounded middle is the chart's job.
    pub fn middle(p: [f64; 3]) -> Option<Self> {
        let q = p.map(|x| (x * (UNIT / 2.)).round());
        if q.iter()
            .any(|&x| !(i32::MIN as f64..=i32::MAX as f64).contains(&x))
        {
            return None;
        }
        Some(Self::Middle(q.map(|x| x as i32)))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Well {
    corner: u8,
    octave: i32,
    cell: [i64; 2],
    residual: [u32; 3],
}

impl Well {
    /// A dyadic cell is one octave unit wide. Floor division also assigns
    /// negative sheet coordinates to the correct half-open interval. `None`
    /// also for a point whose cell or stored coordinate no float holds.
    ///
    /// The cell and the fraction are floors of what 64-bit floats give for the
    /// quotient and for its distance from the cell. So for a negative
    /// coordinate the fraction can be one unit of 2^-32 above the floor of the
    /// exact value, and a negative coordinate whose quotient is below the
    /// smallest float lands in cell 0, across zero.
    pub fn encode(corner: u8, [x, y, h]: [f64; 3]) -> Option<Self> {
        if corner >= 6 || !h.is_normal() || h < 0. {
            return None;
        }
        let octave = ((h.to_bits() >> 52) as i32) - 1023;
        let unit = f64::from_bits(h.to_bits() & 0x7ff0000000000000);
        let sheet = [x / unit, y / unit];
        if sheet
            .iter()
            .any(|&v| !(-9223372036854775808.0..9223372036854775808.0).contains(&v))
        {
            return None;
        }
        let cell = sheet.map(|x| x.floor() as i64);
        let residual = [
            sheet[0] - cell[0] as f64,
            sheet[1] - cell[1] as f64,
            h / unit - 1.,
        ]
        .map(|f| (f * UNIT).floor() as u32);
        Self::from_parts(corner, octave, cell, residual)
    }
    /// The same coordinate from its integers: the corner, the octave, the
    /// two cells and the three fractions in units of 2^-32, as [`Well::key`]
    /// and [`Well::residual`] give them. `None` for what
    /// [`Address::from_bytes`] does not read: a corner past the sixth, an
    /// octave no normal height has, a cell so far out that its coordinate is
    /// not finite.
    pub fn from_parts(corner: u8, octave: i32, cell: [i64; 2], residual: [u32; 3]) -> Option<Self> {
        if corner >= 6 || !(-1022..=1023).contains(&octave) {
            return None;
        }
        let well = Self {
            corner,
            octave,
            cell,
            residual,
        };
        well.decode().iter().all(|x| x.is_finite()).then_some(well)
    }
    pub fn decode(&self) -> [f64; 3] {
        let unit = f64::from_bits(((self.octave + 1023) as u64) << 52);
        let [x, y, h] = self.residual.map(|v| v as f64 / UNIT);
        [
            (self.cell[0] as f64 + x) * unit,
            (self.cell[1] as f64 + y) * unit,
            (1. + h) * unit,
        ]
    }
    pub fn key(&self) -> (u8, i32, [i64; 2]) {
        (self.corner, self.octave, self.cell)
    }
    pub fn residual(&self) -> [u32; 3] {
        self.residual
    }
    /// Common dyadic sheet ancestor within one corner and tile. Opposite
    /// sides of zero never share a finite cell on this unshifted grid.
    pub fn shared_level(&self, other: &Self) -> Option<i32> {
        if self.corner != other.corner {
            return None;
        }
        let level = self.octave.max(other.octave);
        let aligned = |w: &Self| w.cell.map(|v| v >> (level - w.octave).min(63));
        let [a, b] = aligned(self);
        let [c, d] = aligned(other);
        let diff = (a ^ c) | (b ^ d);
        if diff < 0 {
            return None;
        }
        Some(level + 64 - diff.leading_zeros() as i32)
    }
}

impl Address {
    /// Version 1. The path length is in faces, so trailing zero faces survive.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let mut out = vec![1];
        out.extend(u32::try_from(self.tile.steps).ok()?.to_le_bytes());
        out.extend(self.tile.packed());
        match &self.local {
            Local::Middle(q) => {
                out.push(0);
                for x in q {
                    out.extend(x.to_le_bytes());
                }
            }
            Local::Well(w) => {
                out.push(1 + w.corner);
                out.extend(w.octave.to_le_bytes());
                for x in w.cell {
                    out.extend(x.to_le_bytes());
                }
                for x in w.residual {
                    out.extend(x.to_le_bytes());
                }
            }
        }
        Some(out)
    }

    pub fn from_bytes(mut bytes: &[u8]) -> Option<Self> {
        fn take<const N: usize>(b: &mut &[u8]) -> Option<[u8; N]> {
            let (first, rest) = b.split_at_checked(N)?;
            *b = rest;
            first.try_into().ok()
        }
        if take::<1>(&mut bytes)? != [1] {
            return None;
        }
        let steps = u32::from_le_bytes(take(&mut bytes)?) as usize;
        let bits = steps.checked_mul(3)?;
        let (path, rest) = bytes.split_at_checked(bits.div_ceil(8))?;
        if !bits.is_multiple_of(8) && path.last()? >> (bits % 8) != 0 {
            return None;
        }
        bytes = rest;
        let local = match take::<1>(&mut bytes)?[0] {
            0 => {
                let mut q = [0; 3];
                for v in &mut q {
                    *v = i32::from_le_bytes(take(&mut bytes)?);
                }
                Local::Middle(q)
            }
            id @ 1..=6 => {
                let octave = i32::from_le_bytes(take(&mut bytes)?);
                if !(-1022..=1023).contains(&octave) {
                    return None;
                }
                let mut cell = [0; 2];
                let mut residual = [0; 3];
                for v in &mut cell {
                    *v = i64::from_le_bytes(take(&mut bytes)?);
                }
                for v in &mut residual {
                    *v = u32::from_le_bytes(take(&mut bytes)?);
                }
                let well = Well {
                    corner: id - 1,
                    octave,
                    cell,
                    residual,
                };
                if !well.decode().iter().all(|x| x.is_finite()) {
                    return None;
                }
                Local::Well(well)
            }
            _ => return None,
        };
        if !bytes.is_empty() {
            return None;
        }
        Some(Self {
            tile: TileWord {
                bytes: path.to_vec(),
                steps,
            },
            local,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_well_from_its_integers_is_the_well_the_chart_encodes() {
        // Added with `Well::from_parts` (2026-12-30).
        for (corner, p) in [
            (0, [3.25, -0.5, 0.5]),
            (5, [-4.2, 2.1, 0.125]),
            (2, [1e6, 7.75, 3.]),
        ] {
            let w = Well::encode(corner, p).unwrap();
            let (c, octave, cell) = w.key();
            assert_eq!(Well::from_parts(c, octave, cell, w.residual()), Some(w));
        }
        assert!(Well::from_parts(6, 0, [0, 0], [0; 3]).is_none());
        assert!(Well::from_parts(0, 1024, [0, 0], [0; 3]).is_none());
        assert!(Well::from_parts(0, -1023, [0, 0], [0; 3]).is_none());
        // What the bytes keep is what the integers gave.
        let w = Well::from_parts(1, -3, [-9, 40], [1, 2, u32::MAX]).unwrap();
        let a = Address {
            tile: TileWord::default(),
            local: Local::Well(w),
        };
        assert_eq!(Address::from_bytes(&a.to_bytes().unwrap()), Some(a));
    }

    #[test]
    fn persisted_addresses_reject_truncation_and_aliases() {
        let mut tile = TileWord::default();
        for face in [7, 0, 2, 0, 0] {
            tile.push(face).unwrap();
        }
        for local in [
            Local::middle([0.4, -0.125, 0.]).unwrap(),
            Local::Well(Well::encode(5, [-4.2, 2.1, 0.125]).unwrap()),
        ] {
            let a = Address {
                tile: tile.clone(),
                local,
            };
            let mut b = a.to_bytes().unwrap();
            assert_eq!(Address::from_bytes(&b).as_ref(), Some(&a));
            for end in 0..b.len() {
                assert!(Address::from_bytes(&b[..end]).is_none());
            }
            b[6] |= 128;
            assert!(Address::from_bytes(&b).is_none());
            b[6] &= 127;
            b.push(0);
            assert!(Address::from_bytes(&b).is_none());
        }
    }

    #[test]
    fn crossings_pack_without_aliases() {
        let mut t = TileWord::default();
        for i in 0..257 {
            t.push((i % 8) as u8).unwrap();
        }
        assert_eq!(t.packed().len(), 97);
        assert!(t.push(8).is_none());
        let faces: Vec<u8> = (0..257).map(|i| (i % 8) as u8).collect();
        assert_eq!((t.steps(), t.packed()), (257, &packed(&faces)[..]));
        assert_ne!(TileWord::default(), t);
    }

    #[test]
    fn sheet_boundaries_and_invalid_inputs() {
        let a = Well::encode(0, [-0.5, 0., 1.]).unwrap();
        let b = Well::encode(0, [-2., 0., 1.]).unwrap();
        assert_eq!(a.key(), (0, 0, [-1, 0]));
        assert_eq!(a.shared_level(&b), Some(1));
        assert_eq!(
            a.shared_level(&Well::encode(0, [-1., 0., 2.]).unwrap()),
            Some(1)
        );
        assert_eq!(
            a.shared_level(&Well::encode(0, [0., 0., 1.]).unwrap()),
            None
        );
        assert_eq!(
            a.shared_level(&Well::encode(1, [-0.5, 0., 1.]).unwrap()),
            None
        );
        assert!(Well::encode(6, [0., 0., 1.]).is_none());
        for bad in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
            assert!(Well::encode(1, [0., 0., bad]).is_none());
        }
        assert!(Well::encode(1, [1e40, 0., 1.]).is_none());
        assert!(Local::middle([f64::NAN; 3]).is_none());
        assert_eq!(
            Local::middle([-0.25, 0., 0.125]),
            Some(Local::Middle([-(1 << 29), 0, 1 << 28]))
        );
    }

    #[test]
    fn local_resolution_and_neighbour_order_across_octaves() {
        for c in 0..6 {
            for level in -40..=40 {
                let scale = 2f64.powi(level);
                let at = |x| {
                    Well::encode(c, [x * scale, -0.7 * scale, 1.01 * scale])
                        .unwrap()
                        .decode()
                };
                let q = at(3.9);
                assert!((q[0] / scale - 3.9).abs() <= 1. / UNIT);
                assert!((q[0] - at(3.901)[0]).abs() < (q[0] - at(3.89899)[0]).abs());
            }
        }
    }

    /// The faces' bits, three to a face, the lowest first.
    fn packed(faces: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; (faces.len() * 3).div_ceil(8)];
        for bit in 0..faces.len() * 3 {
            out[bit / 8] |= (faces[bit / 3] >> (bit % 3) & 1) << (bit % 8);
        }
        out
    }

    /// Faces that do not repeat with the byte or the word they are packed in.
    #[test]
    fn a_word_holds_the_faces_it_was_given() {
        let faces = [7, 7, 7, 7, 7, 1, 2, 3, 0, 5, 6, 4, 1, 1, 3, 7, 2];
        let mut t = TileWord::default();
        for &f in &faces {
            t.push(f).unwrap();
        }
        assert_eq!(t.steps(), faces.len());
        assert_eq!(t.packed(), packed(&faces));
        let mut five = TileWord::default();
        for _ in 0..5 {
            five.push(7).unwrap();
        }
        let a = Address {
            tile: five,
            local: Local::Middle([1, 2, 3]),
        };
        assert_eq!(Address::from_bytes(&a.to_bytes().unwrap()), Some(a));
    }

    /// 0.375 is 1.5 of the octave 1/4, and -4.3125 and 2.0625 are -17.25 and
    /// 8.25 of it.
    #[test]
    fn a_well_holds_the_cell_and_the_fraction_by_hand() {
        let p = [-4.3125, 2.0625, 0.375];
        let w = Well::encode(2, p).unwrap();
        assert_eq!(w.key(), (2, -2, [-18, 8]));
        assert_eq!(w.residual(), [3 << 30, 1 << 30, 1 << 31]);
        assert_eq!(w.decode(), p);
    }

    #[test]
    fn the_shared_level_is_the_highest_bit_the_cells_differ_in() {
        let at = |x: f64, y: f64| Well::encode(0, [x, y, 1.]).unwrap();
        assert_eq!(at(5., 6.).shared_level(&at(5., 6.)), Some(0));
        assert_eq!(at(2., 2.).shared_level(&at(0., 0.)), Some(2));
        assert_eq!(at(3., 0.).shared_level(&at(1., 0.)), Some(2));
        assert_eq!(at(0., 3.).shared_level(&at(0., 1.)), Some(2));
        // Of two octaves, each cell is brought up to the higher.
        let high = Well::encode(0, [4., 0., 4.]).unwrap();
        assert_eq!(high.shared_level(&at(1., 0.)), Some(3));
    }
}
