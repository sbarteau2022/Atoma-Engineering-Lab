//! The records of the mind: atoms, links, trajectories, withdrawals, and the
//! address an atom is placed at.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4). The atom classes W, H and X are the distillation
//! carry's (`evidence/intake/distillation/CARRY.txt`); the H³×T² address is
//! the owner's (MetaHackathon `hypermind-nested-kv`, read as reference only);
//! the well coordinate of an address is the TIT experiments' (crate `om-tile`,
//! ONE_MIND.md §3.7.25 Part 4, packet CITE-1, 2026-12-30). No source file is
//! carried.
//!
//! Identity and placement are kept apart (§3.5.1 rule 4, "coordinates name,
//! hashes authorize"): an atom's id is the SHA-256 of what it IS (class,
//! payload digest and length, the run that minted it, the receipt that
//! admitted it). Its address is where it is PLACED and can be re-fitted, with
//! a new address version, without changing the id.

use crate::canon::{sha256, Reader, Writer};
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::OmError;
use om_tile::{self as tile, Local, TileWord, Well};

/// The four tables of the mind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Table {
    Atom,
    Link,
    Trajectory,
    Withdrawal,
}

impl Table {
    /// Every table, in the order a sync and a load walk them. Withdrawals come
    /// last; what they name is removed after the whole merge, not by this
    /// order.
    pub const ALL: [Table; 4] = [
        Table::Atom,
        Table::Link,
        Table::Trajectory,
        Table::Withdrawal,
    ];

    /// The table's name in the store.
    pub fn name(self) -> &'static str {
        match self {
            Table::Atom => "atom",
            Table::Link => "link",
            Table::Trajectory => "trajectory",
            Table::Withdrawal => "withdrawal",
        }
    }

    /// The table's number in a bucket summary's bytes and in its row.
    pub fn code(self) -> u8 {
        match self {
            Table::Atom => 0,
            Table::Link => 1,
            Table::Trajectory => 2,
            Table::Withdrawal => 3,
        }
    }
}

/// What kind of knowledge an atom holds (distillation carry, CARRY.txt).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AtomClass {
    /// W: a weight-mode atom distilled from a teacher's weights.
    Weight,
    /// H: a hidden-state trajectory of a teacher's forward pass.
    Hidden,
    /// X: a text trajectory taken through an API model.
    Text,
}

impl AtomClass {
    fn code(self) -> u8 {
        match self {
            AtomClass::Weight => 1,
            AtomClass::Hidden => 2,
            AtomClass::Text => 3,
        }
    }

    fn from_code(c: u8) -> Result<Self, OmError> {
        match c {
            1 => Ok(AtomClass::Weight),
            2 => Ok(AtomClass::Hidden),
            3 => Ok(AtomClass::Text),
            other => Err(OmError::Refused(format!(
                "om-mind decode: atom class {other} is not W(1), H(2) or X(3) (class={other})"
            ))),
        }
    }
}

/// A point of the Lorentz model of H³: `(x0, x1, x2, x3)` in Q32.31 with
/// `-x0² + x1² + x2² + x3² = -1` and `x0 >= 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HyperPoint(pub [Q32_31; 4]);

impl HyperPoint {
    /// The origin of H³, `(1, 0, 0, 0)`.
    pub const ORIGIN: HyperPoint =
        HyperPoint([Q32_31::ONE, Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO]);

    /// Checks the point is on the hyperboloid within the rounding of Q32.31.
    ///
    /// The Lorentz form is computed exactly in `i128` (each square is Q62).
    /// Rounding each coordinate to Q32.31 moves `xi²` by at most about
    /// `2·|xi|·2^-31`, so the tolerance, in Q62 units, is `4·Σ|xi_raw|` plus
    /// `2^22` (that is `2^-40`). A point whose squares overflow `i128` is
    /// refused: it is beyond any radius this store places atoms at.
    pub fn check(&self) -> Result<(), OmError> {
        let x = self.0.map(|q| i128::from(q.0));
        if x[0] < i128::from(Q32_31::ONE.0) {
            return Err(OmError::Invalid(format!(
                "om-mind address: x0 must be >= 1 on the upper sheet (x0_raw={})",
                x[0]
            )));
        }
        let sq = |v: i128| v.checked_mul(v);
        let overflow = || {
            OmError::Invalid(format!(
                "om-mind address: the Lorentz form overflows i128 (x_raw={:?})",
                self.0.map(|q| q.0)
            ))
        };
        let mut form = sq(x[1]).ok_or_else(overflow)?;
        for v in [x[2], x[3]] {
            form = form
                .checked_add(sq(v).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
        }
        form = form
            .checked_sub(sq(x[0]).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        let minus_one: i128 = -(1i128 << 62);
        let err = (form - minus_one).abs();
        let tol: i128 = 4 * x.iter().map(|v| v.abs()).sum::<i128>() + (1i128 << 22);
        if err > tol {
            return Err(OmError::Invalid(format!(
                "om-mind address: the point is off the hyperboloid \
                 (form_minus_neg_one_q62={err}, tolerance_q62={tol}, x_raw={:?})",
                self.0.map(|q| q.0)
            )));
        }
        Ok(())
    }
}

/// Where an atom is placed: a well coordinate of the root tile of §3.7.25's
/// space ([`om_tile::Well`]) for an atom a placement rule has placed, a
/// Lorentz point of H³, and a phase on T² (two angles, each in units of a
/// whole turn as in `om-torus`). Rule `om-place 1` ([`crate::place`]) sets the
/// well coordinate and leaves the point and the phase where they were.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Address {
    /// The corner, octave, cell and place in the cell. `None` for an atom
    /// that is not placed.
    pub well: Option<Well>,
    pub point: HyperPoint,
    pub phase: [u32; 2],
    /// For whoever places or re-places the atom to raise: where two minds
    /// hold one atom at two addresses, the higher version is kept.
    pub version: u32,
}

impl Address {
    /// No well, the origin at phase zero, version 0: where an atom sits
    /// before it is placed.
    pub const UNPLACED: Address = Address {
        well: None,
        point: HyperPoint::ORIGIN,
        phase: [0, 0],
        version: 0,
    };

    /// Checks the point is on the hyperboloid and, for an atom in a well,
    /// that the address has a version above 0, so it replaces the unplaced
    /// copy another mind may hold.
    pub fn check(&self) -> Result<(), OmError> {
        self.point.check()?;
        match self.well {
            Some(w) if self.version == 0 => Err(OmError::Invalid(format!(
                "om-mind address: an atom placed in a well needs an address version above 0 \
                 (well={:?}, version=0)",
                w.key()
            ))),
            _ => Ok(()),
        }
    }

    /// The well coordinate as the bytes of the TIT address codec
    /// ([`tile::Address::to_bytes`]): the root tile's empty walk and the well.
    fn well_bytes(w: Well) -> Vec<u8> {
        let a = tile::Address {
            tile: TileWord::default(),
            local: Local::Well(w),
        };
        let bytes = a.to_bytes().expect("an empty walk has a length");
        debug_assert_eq!(bytes.len(), WELL_BYTES);
        bytes
    }
}

/// The length of a well coordinate of the root tile in the TIT address codec:
/// its version, a walk of no crossings, the corner tag, the octave, two cells
/// and three fractions.
const WELL_BYTES: usize = 1 + 4 + 1 + 4 + 16 + 12;

/// An atom of knowledge. Its payload bytes live in a content-addressed file
/// ([`crate::blob`]), never in the database.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Atom {
    pub class: AtomClass,
    /// SHA-256 of the payload bytes.
    pub payload: Digest32,
    /// Length of the payload, in bytes.
    pub payload_len: u64,
    /// The run that minted it (the digest that names the run).
    pub run: Digest32,
    /// The receipt that admitted it. Never zero.
    pub receipt: Digest32,
    pub address: Address,
}

const ATOM_MAGIC: &[u8; 4] = b"OMAT";
const LINK_MAGIC: &[u8; 4] = b"OMLK";
const TRAJ_MAGIC: &[u8; 4] = b"OMTR";
const WDRAW_MAGIC: &[u8; 4] = b"OMWD";
const V1: u8 = 1;
/// An atom with a well coordinate (packet CITE-1). Only an atom is written
/// as it.
const V2: u8 = 2;

/// The most atoms one trajectory may list.
pub const MAX_TRAJECTORY: usize = 1 << 20;

fn need_receipt(what: &str, receipt: &Digest32) -> Result<(), OmError> {
    if *receipt == Digest32::ZERO {
        return Err(OmError::Invalid(format!(
            "om-mind {what}: a record without a receipt is refused (receipt=0)"
        )));
    }
    Ok(())
}

impl Atom {
    /// The atom's identity: SHA-256 over a domain tag and the fields that say
    /// what it is. The address is not part of it.
    pub fn id(&self) -> Digest32 {
        let mut w = Writer::new(b"OMAI", V1);
        w.u8(self.class.code());
        w.digest(&self.payload);
        w.u64(self.payload_len);
        w.digest(&self.run);
        w.digest(&self.receipt);
        sha256(&w.finish())
    }

    /// Checks the rules every stored atom keeps: a receipt, and an address
    /// that passes [`Address::check`].
    pub fn check(&self) -> Result<(), OmError> {
        need_receipt("atom", &self.receipt)?;
        self.address.check()
    }

    /// The stored bytes. An atom with no well is written as version 1, byte
    /// for byte what this crate wrote before an address had one; an atom in a
    /// well is version 2, the same fields and then the well coordinate as the
    /// TIT address codec writes it ([`tile::Address::to_bytes`]).
    pub fn encode(&self) -> Vec<u8> {
        let well = self.address.well;
        let mut w = Writer::new(ATOM_MAGIC, if well.is_some() { V2 } else { V1 });
        w.u8(self.class.code());
        w.digest(&self.payload);
        w.u64(self.payload_len);
        w.digest(&self.run);
        w.digest(&self.receipt);
        for q in self.address.point.0 {
            w.q(q);
        }
        w.u32(self.address.phase[0]);
        w.u32(self.address.phase[1]);
        w.u32(self.address.version);
        if let Some(well) = well {
            for b in Address::well_bytes(well) {
                w.u8(b);
            }
        }
        w.finish()
    }

    /// Reads [`Atom::encode`]'s bytes and runs [`Atom::check`] on the result.
    /// A version 2 atom holds a well coordinate of the root tile: a walk of
    /// one crossing or more, or a point in the middle of a tile, is an
    /// address no placement rule of this build writes, and is refused.
    pub fn decode(bytes: &[u8]) -> Result<Self, OmError> {
        let (mut r, written) = Reader::open_one_of("atom", bytes, ATOM_MAGIC, &[V1, V2])?;
        let class = AtomClass::from_code(r.u8()?)?;
        let payload = r.digest()?;
        let payload_len = r.u64()?;
        let run = r.digest()?;
        let receipt = r.digest()?;
        let point = HyperPoint([r.q()?, r.q()?, r.q()?, r.q()?]);
        let phase = [r.u32()?, r.u32()?];
        let version = r.u32()?;
        let well = if written == V2 {
            let mut blob = [0u8; WELL_BYTES];
            for b in &mut blob {
                *b = r.u8()?;
            }
            match tile::Address::from_bytes(&blob) {
                Some(tile::Address {
                    tile,
                    local: Local::Well(w),
                }) if tile.steps() == 0 => Some(w),
                Some(a) => {
                    return Err(OmError::Refused(format!(
                        "om-mind decode: an atom's address is a well coordinate of the root \
                         tile and this one is not (crossings={}, well={})",
                        a.tile.steps(),
                        matches!(a.local, Local::Well(_))
                    )))
                }
                None => {
                    return Err(OmError::Refused(format!(
                        "om-mind decode: the {WELL_BYTES} bytes after an atom's address version \
                         are not a tile address (bytes={blob:02x?})"
                    )))
                }
            }
        } else {
            None
        };
        r.end()?;
        let a = Atom {
            class,
            payload,
            payload_len,
            run,
            receipt,
            address: Address {
                well,
                point,
                phase,
                version,
            },
        };
        a.check()?;
        Ok(a)
    }
}

/// What a link says about its two atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LinkKind {
    /// `to` came after `from` in a trajectory.
    Follows,
    /// `to` was derived from `from`.
    Derives,
    /// `from` supports `to`.
    Supports,
    /// `from` contradicts `to`.
    Contradicts,
    /// A proposed link not yet confirmed by waking evidence (the dream state's
    /// links, PR-DREAM-1: it acts only as a verified draft).
    Proposed,
}

impl LinkKind {
    fn code(self) -> u8 {
        match self {
            LinkKind::Follows => 1,
            LinkKind::Derives => 2,
            LinkKind::Supports => 3,
            LinkKind::Contradicts => 4,
            LinkKind::Proposed => 5,
        }
    }

    fn from_code(c: u8) -> Result<Self, OmError> {
        match c {
            1 => Ok(LinkKind::Follows),
            2 => Ok(LinkKind::Derives),
            3 => Ok(LinkKind::Supports),
            4 => Ok(LinkKind::Contradicts),
            5 => Ok(LinkKind::Proposed),
            other => Err(OmError::Refused(format!(
                "om-mind decode: link kind {other} is not 1 to 5 (kind={other})"
            ))),
        }
    }
}

/// A link's confidence as the two counts of a Beta belief in Q32.31: the
/// representation of `om_regulator::belief::AcceptanceBelief` (PR 160), whose
/// prior is Beta(1, 1). Both counts are positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BetaCounts {
    pub alpha: Q32_31,
    pub beta: Q32_31,
}

impl BetaCounts {
    /// Beta(1, 1).
    pub const PRIOR: BetaCounts = BetaCounts {
        alpha: Q32_31::ONE,
        beta: Q32_31::ONE,
    };
}

/// A typed edge between two atoms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Link {
    /// Atom id the edge leaves.
    pub from: Digest32,
    /// Atom id the edge reaches.
    pub to: Digest32,
    pub kind: LinkKind,
    /// The run and receipt that made (or last changed) the link.
    pub run: Digest32,
    pub receipt: Digest32,
    pub belief: BetaCounts,
    /// The writer bumps it on every change (nothing checks that it did). Two copies with the same id merge to the higher
    /// version; equal versions with different bytes are a conflict.
    pub version: u64,
}

impl Link {
    /// The link's identity: its two ends and its kind.
    pub fn id(&self) -> Digest32 {
        let mut w = Writer::new(b"OMLI", V1);
        w.digest(&self.from);
        w.digest(&self.to);
        w.u8(self.kind.code());
        sha256(&w.finish())
    }

    /// A receipt, two different ends and positive Beta counts.
    pub fn check(&self) -> Result<(), OmError> {
        need_receipt("link", &self.receipt)?;
        if self.from == self.to {
            return Err(OmError::Invalid(format!(
                "om-mind link: a link from an atom to itself is refused (atom={})",
                self.from
            )));
        }
        if self.belief.alpha.0 <= 0 || self.belief.beta.0 <= 0 {
            return Err(OmError::Invalid(format!(
                "om-mind link: Beta counts must be positive (alpha_raw={}, beta_raw={})",
                self.belief.alpha.0, self.belief.beta.0
            )));
        }
        Ok(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::new(LINK_MAGIC, V1);
        w.digest(&self.from);
        w.digest(&self.to);
        w.u8(self.kind.code());
        w.digest(&self.run);
        w.digest(&self.receipt);
        w.q(self.belief.alpha);
        w.q(self.belief.beta);
        w.u64(self.version);
        w.finish()
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, OmError> {
        let mut r = Reader::open("link", bytes, LINK_MAGIC, V1)?;
        let from = r.digest()?;
        let to = r.digest()?;
        let kind = LinkKind::from_code(r.u8()?)?;
        let run = r.digest()?;
        let receipt = r.digest()?;
        let belief = BetaCounts {
            alpha: r.q()?,
            beta: r.q()?,
        };
        let version = r.u64()?;
        r.end()?;
        let l = Link {
            from,
            to,
            kind,
            run,
            receipt,
            belief,
            version,
        };
        l.check()?;
        Ok(l)
    }
}

/// An ordered walk through atoms that one run took. Every field is identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Trajectory {
    pub run: Digest32,
    pub receipt: Digest32,
    /// Atom ids in the order the run took them.
    pub atoms: Vec<Digest32>,
}

impl Trajectory {
    /// SHA-256 over the whole encoding.
    pub fn id(&self) -> Digest32 {
        sha256(&self.encode())
    }

    /// A receipt and 1 to [`MAX_TRAJECTORY`] atoms.
    pub fn check(&self) -> Result<(), OmError> {
        need_receipt("trajectory", &self.receipt)?;
        if self.atoms.is_empty() || self.atoms.len() > MAX_TRAJECTORY {
            return Err(OmError::Invalid(format!(
                "om-mind trajectory: it must list 1 to {MAX_TRAJECTORY} atoms (len={})",
                self.atoms.len()
            )));
        }
        Ok(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::new(TRAJ_MAGIC, V1);
        w.digest(&self.run);
        w.digest(&self.receipt);
        // The length is checked by `check` before any store write, and a
        // decoded length is bounded below, so it fits a u32.
        w.u32(u32::try_from(self.atoms.len()).unwrap_or(u32::MAX));
        for a in &self.atoms {
            w.digest(a);
        }
        w.finish()
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, OmError> {
        let mut r = Reader::open("trajectory", bytes, TRAJ_MAGIC, V1)?;
        let run = r.digest()?;
        let receipt = r.digest()?;
        let n = r.u32()? as usize;
        if n == 0 || n > MAX_TRAJECTORY {
            return Err(OmError::Refused(format!(
                "om-mind decode: trajectory lists {n} atoms (bound=1..={MAX_TRAJECTORY})"
            )));
        }
        let mut atoms = Vec::with_capacity(n);
        for _ in 0..n {
            atoms.push(r.digest()?);
        }
        r.end()?;
        let t = Trajectory {
            run,
            receipt,
            atoms,
        };
        t.check()?;
        Ok(t)
    }
}

/// The order that withdraws everything one run put in the mind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Withdrawal {
    pub run: Digest32,
    pub receipt: Digest32,
}

impl Withdrawal {
    pub fn id(&self) -> Digest32 {
        sha256(&self.encode())
    }

    pub fn check(&self) -> Result<(), OmError> {
        need_receipt("withdrawal", &self.receipt)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::new(WDRAW_MAGIC, V1);
        w.digest(&self.run);
        w.digest(&self.receipt);
        w.finish()
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, OmError> {
        let mut r = Reader::open("withdrawal", bytes, WDRAW_MAGIC, V1)?;
        let run = r.digest()?;
        let receipt = r.digest()?;
        r.end()?;
        let w = Withdrawal { run, receipt };
        w.check()?;
        Ok(w)
    }
}

/// Any record, as it is stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Record {
    Atom(Atom),
    Link(Link),
    Trajectory(Trajectory),
    Withdrawal(Withdrawal),
}

impl Record {
    pub fn table(&self) -> Table {
        match self {
            Record::Atom(_) => Table::Atom,
            Record::Link(_) => Table::Link,
            Record::Trajectory(_) => Table::Trajectory,
            Record::Withdrawal(_) => Table::Withdrawal,
        }
    }

    pub fn id(&self) -> Digest32 {
        match self {
            Record::Atom(a) => a.id(),
            Record::Link(l) => l.id(),
            Record::Trajectory(t) => t.id(),
            Record::Withdrawal(w) => w.id(),
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        match self {
            Record::Atom(a) => a.encode(),
            Record::Link(l) => l.encode(),
            Record::Trajectory(t) => t.encode(),
            Record::Withdrawal(w) => w.encode(),
        }
    }

    pub fn check(&self) -> Result<(), OmError> {
        match self {
            Record::Atom(a) => a.check(),
            Record::Link(l) => l.check(),
            Record::Trajectory(t) => t.check(),
            Record::Withdrawal(w) => w.check(),
        }
    }

    /// Decodes a stored row and checks it is what its key says: the bytes
    /// decode as `table`'s record, and the id recomputed from them is `id`.
    pub fn from_row(table: Table, id: &Digest32, bytes: &[u8]) -> Result<Self, OmError> {
        let rec = match table {
            Table::Atom => Record::Atom(Atom::decode(bytes)?),
            Table::Link => Record::Link(Link::decode(bytes)?),
            Table::Trajectory => Record::Trajectory(Trajectory::decode(bytes)?),
            Table::Withdrawal => Record::Withdrawal(Withdrawal::decode(bytes)?),
        };
        let got = rec.id();
        if got != *id {
            return Err(OmError::Refused(format!(
                "om-mind row: the bytes stored under {} {id} decode to id {got}",
                table.name()
            )));
        }
        Ok(rec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(b: u8) -> Digest32 {
        Digest32([b; 32])
    }

    pub(crate) fn atom(seed: u8) -> Atom {
        Atom {
            class: AtomClass::Text,
            payload: d(seed),
            payload_len: 10,
            run: d(200),
            receipt: d(201),
            address: Address::UNPLACED,
        }
    }

    #[test]
    fn records_round_trip_and_their_ids_ignore_the_address() {
        let a = atom(1);
        let b = Atom::decode(&a.encode()).unwrap();
        assert_eq!(a, b);
        let mut moved = a;
        moved.address.phase = [5, 6];
        moved.address.version = 1;
        assert_eq!(a.id(), moved.id());
        assert_ne!(a.encode(), moved.encode());

        let l = Link {
            from: a.id(),
            to: atom(2).id(),
            kind: LinkKind::Follows,
            run: d(200),
            receipt: d(201),
            belief: BetaCounts::PRIOR,
            version: 0,
        };
        assert_eq!(Link::decode(&l.encode()).unwrap(), l);

        let t = Trajectory {
            run: d(200),
            receipt: d(201),
            atoms: vec![a.id(), atom(2).id()],
        };
        assert_eq!(Trajectory::decode(&t.encode()).unwrap(), t);
        let w = Withdrawal {
            run: d(200),
            receipt: d(202),
        };
        assert_eq!(Withdrawal::decode(&w.encode()).unwrap(), w);
    }

    #[test]
    fn an_unplaced_atom_keeps_its_version_1_bytes_and_a_placed_one_is_version_2() {
        // Version 1, field by field, as it was before an address had a well.
        let a = atom(1);
        let mut v1 = b"OMAT\x01\x03".to_vec();
        v1.extend([1u8; 32]);
        v1.extend(10u64.to_le_bytes());
        v1.extend([200u8; 32]);
        v1.extend([201u8; 32]);
        v1.extend((1i64 << 31).to_le_bytes());
        v1.extend([0u8; 24]);
        v1.extend([0u8; 12]);
        assert_eq!(a.encode(), v1);
        assert_eq!(v1.len(), 154);

        // Corner 1, height 1/2: octave -1, cells of width 1/2, so x = 3.25
        // is half way through cell 6 and y = -0.5 is the start of cell -1.
        let well = Well::encode(1, [3.25, -0.5, 0.5]).unwrap();
        let mut placed = a;
        placed.address = Address {
            well: Some(well),
            version: 1,
            ..Address::UNPLACED
        };
        let v2 = placed.encode();
        assert_eq!((v2[4], v2.len()), (2, 154 + 38));
        assert_eq!(
            v2[5..154 - 4],
            v1[5..154 - 4],
            "the fields before the address version"
        );
        // The TIT codec's bytes: version 1, no crossings, tag 1 + corner,
        // octave, two cells, three fractions.
        let mut tit = vec![1, 0, 0, 0, 0, 2, 0xff, 0xff, 0xff, 0xff];
        tit.extend(6i64.to_le_bytes());
        tit.extend((-1i64).to_le_bytes());
        tit.extend((1u32 << 31).to_le_bytes());
        tit.extend([0u8; 8]);
        assert_eq!(v2[154..], tit);
        assert_eq!(Atom::decode(&v2).unwrap(), placed);
        assert_eq!(placed.id(), a.id());

        let refused = |bytes: &[u8], word: &str| {
            let e = Atom::decode(bytes).unwrap_err().to_string();
            assert!(e.contains(word), "{e}");
        };
        // A corner tag the codec does not know, a short and a long record,
        // and a version this build does not read.
        let mut tag = v2.clone();
        tag[154 + 5] = 9;
        refused(&tag, "not a tile address");
        refused(&v2[..v2.len() - 1], "atom");
        let mut long = v2.clone();
        long.push(0);
        refused(&long, "trailing");
        let mut v3 = v1.clone();
        v3[4] = 3;
        refused(&v3, "reads only [1, 2]");
        // Version 1 holds no well: the same bytes after it are trailing.
        let mut old = v1.clone();
        old.extend(&v2[154..]);
        refused(&old, "trailing");
        // The codec also writes a walk and a point in the middle of a tile.
        // 52 crossings and a middle point are 38 bytes as well, and no rule
        // of this build places an atom there.
        let mut walk = TileWord::default();
        for _ in 0..52 {
            walk.push(1).unwrap();
        }
        let middle = tile::Address {
            tile: walk,
            local: Local::middle([0.25, 0., 0.]).unwrap(),
        }
        .to_bytes()
        .unwrap();
        assert_eq!(middle.len(), 38);
        let mut walked = v2[..154].to_vec();
        walked.extend(middle);
        refused(&walked, "crossings=52");

        // A placed atom needs a version above 0.
        let mut v0 = placed;
        v0.address.version = 0;
        assert!(v0.check().is_err());
        refused(&v0.encode(), "version above 0");
    }

    #[test]
    fn records_without_receipts_or_off_the_hyperboloid_are_refused() {
        let mut a = atom(1);
        a.receipt = Digest32::ZERO;
        assert!(a.check().is_err());

        let mut a = atom(1);
        a.address.point.0[1] = Q32_31::ONE;
        let e = a.check().unwrap_err().to_string();
        assert!(e.contains("off the hyperboloid"), "{e}");
        assert!(Atom::decode(&a.encode()).is_err());
    }

    #[test]
    fn a_point_rounded_to_q32_31_is_on_the_hyperboloid() {
        // (cosh r, sinh r, 0, 0) for r = 3, rounded to Q32.31.
        let r: f64 = 3.0;
        let q = |v: f64| Q32_31((v * 2_147_483_648.0).round() as i64);
        let p = HyperPoint([q(r.cosh()), q(r.sinh()), Q32_31::ZERO, Q32_31::ZERO]);
        p.check().unwrap();
        // A point on the lower sheet is refused.
        let lower = HyperPoint([q(-r.cosh()), q(r.sinh()), Q32_31::ZERO, Q32_31::ZERO]);
        assert!(lower.check().is_err());
    }

    /// Night review 2026-12-22 (PR 166, merged by day): each bound a record
    /// check states is held at its edge, from both sides. Six mutants that
    /// moved or removed one of these checks passed every test before.
    #[test]
    fn each_record_bound_is_held_at_its_edge() {
        let link = |from: Digest32, alpha: i64, beta: i64| Link {
            from,
            to: atom(2).id(),
            kind: LinkKind::Supports,
            run: d(200),
            receipt: d(201),
            belief: BetaCounts {
                alpha: Q32_31(alpha),
                beta: Q32_31(beta),
            },
            version: 0,
        };
        link(atom(1).id(), 1, 1).check().unwrap();
        let e = link(atom(2).id(), 1, 1).check().unwrap_err().to_string();
        assert!(e.contains("to itself"), "{e}");
        for (a, b) in [(0, 1), (1, 0), (-1, 1)] {
            let e = link(atom(1).id(), a, b).check().unwrap_err().to_string();
            assert!(e.contains("Beta counts must be positive"), "{e}");
        }

        let traj = |n: usize| Trajectory {
            run: d(200),
            receipt: d(201),
            atoms: vec![d(7); n],
        };
        traj(1).check().unwrap();
        traj(MAX_TRAJECTORY).check().unwrap();
        for n in [0, MAX_TRAJECTORY + 1] {
            let e = traj(n).check().unwrap_err().to_string();
            assert!(e.contains("it must list 1 to"), "{n}: {e}");
        }
        // A decoded count of 0 is refused: magic 4, version 1, run and
        // receipt 32 each, then the u32 count, then the digests.
        let mut bytes = traj(1).encode();
        assert_eq!(bytes[69..73], 1u32.to_le_bytes());
        bytes[69..73].copy_from_slice(&0u32.to_le_bytes());
        bytes.truncate(73);
        let e = Trajectory::decode(&bytes).unwrap_err().to_string();
        assert!(e.contains("lists 0 atoms"), "{e}");

        // x0 one ulp below 1 is inside the rounding tolerance of the form,
        // so only the upper-sheet bound refuses it.
        let one = Q32_31::ONE.0;
        HyperPoint([Q32_31(one), Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO])
            .check()
            .unwrap();
        let e = HyperPoint([Q32_31(one - 1), Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO])
            .check()
            .unwrap_err()
            .to_string();
        assert!(e.contains("x0 must be >= 1"), "{e}");

        // The tolerance is the rounding of Q32.31: one ulp off along x1 at
        // r = 3 is accepted, a thousand ulps (about 5e-7) is refused.
        let r: f64 = 3.0;
        let q = |v: f64| Q32_31((v * 2_147_483_648.0).round() as i64);
        let off = |ulps: i64| {
            HyperPoint([
                q(r.cosh()),
                Q32_31(q(r.sinh()).0 + ulps),
                Q32_31::ZERO,
                Q32_31::ZERO,
            ])
        };
        off(1).check().unwrap();
        let e = off(1000).check().unwrap_err().to_string();
        assert!(e.contains("off the hyperboloid"), "{e}");
    }

    #[test]
    fn a_row_whose_bytes_name_another_id_is_refused() {
        let a = atom(1);
        let e = Record::from_row(Table::Atom, &atom(2).id(), &a.encode())
            .unwrap_err()
            .to_string();
        assert!(e.contains("decode to id"), "{e}");
        let e = Record::from_row(Table::Link, &a.id(), &a.encode())
            .unwrap_err()
            .to_string();
        assert!(e.contains("wrong magic"), "{e}");
    }

    /// The tolerance of [`HyperPoint::check`] decides which stored atoms
    /// decode. At x = (1, v, 0, 0) the error is v² and the bound is
    /// 4 (2^31 + v) + 2^22: the last v inside it is 92,706.
    #[test]
    fn a_point_is_accepted_up_to_the_tolerance_and_refused_past_it() {
        let at = |v| HyperPoint([Q32_31::ONE, Q32_31(v), Q32_31::ZERO, Q32_31::ZERO]).check();
        assert!(at(92_706).is_ok());
        assert!(at(92_707).is_err());
        // On the bound is inside: at (1, 64,000, 67,072, 0) the two are equal.
        let on = [Q32_31::ONE, Q32_31(64_000), Q32_31(67_072), Q32_31::ZERO];
        assert!(HyperPoint(on).check().is_ok());
    }

    #[test]
    fn each_kind_of_link_has_its_own_id_and_reads_back() {
        let kinds = [
            LinkKind::Follows,
            LinkKind::Derives,
            LinkKind::Supports,
            LinkKind::Contradicts,
            LinkKind::Proposed,
        ];
        let mut ids = std::collections::BTreeSet::new();
        for kind in kinds {
            let l = Link {
                from: d(1),
                to: d(2),
                kind,
                run: d(3),
                receipt: d(4),
                belief: BetaCounts::PRIOR,
                version: 0,
            };
            assert_eq!(Link::decode(&l.encode()).unwrap(), l);
            ids.insert(l.id().0);
        }
        assert_eq!(ids.len(), kinds.len());
    }

    #[test]
    fn the_longest_trajectory_reads_back() {
        let t = Trajectory {
            run: d(1),
            receipt: d(2),
            atoms: vec![d(3); MAX_TRAJECTORY],
        };
        assert_eq!(Trajectory::decode(&t.encode()).unwrap(), t);
    }
}
