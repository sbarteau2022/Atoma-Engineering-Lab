//! The served view of the mind: everything loaded once, held in memory, read
//! with no store call (§3.5.1 rule 1).
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4). No source file is carried.
//!
//! [`MindView`] holds no database handle, so no read of it can reach the
//! store: that is how rule 1 holds by construction, and a test counts the
//! store's calls across view reads to show it. Atoms are sorted by id (a read
//! is a binary search); links are adjacency arrays (CSR) indexed by an atom's
//! position; trajectories are sorted by id. Placed atoms are also sorted by
//! the well, octave and cell of their address (crate `om-tile`, packet
//! CITE-1), so the atoms of a well, of one cell, and of a cell with every
//! finer cell under it are each read without a scan of the atoms. Ranking
//! over addresses (rule 5) is not here: it is the DAG-4 address lookup
//! (R-050), which reads this view, and the ten nearest in a well are the
//! well probe's (`om-reuse well-probe`), which reads the points this view
//! gives.

use crate::canon::sha256;
use crate::record::{Atom, Link, Record, Trajectory, Withdrawal};
use om_ir::digest::Digest32;
use om_tile::Well;
use std::collections::BTreeSet;

/// What a load found that it did not serve, by name (never silent).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Loose {
    /// Links whose `from` or `to` is not an atom in the view.
    pub dangling_links: Vec<Digest32>,
    /// Trajectories that list an atom not in the view.
    pub broken_trajectories: Vec<Digest32>,
    /// Records of a withdrawn run that were still present and were left out.
    pub withdrawn_left_out: usize,
}

/// The in-memory mind.
#[derive(Clone, Debug)]
pub struct MindView {
    atom_ids: Vec<Digest32>,
    atoms: Vec<Atom>,
    /// `out[i]..out[i+1]` indexes `links` for the atom at position `i`.
    out: Vec<u32>,
    links: Vec<Link>,
    /// `(to position, link index)`, sorted, for inbound reads.
    inbound: Vec<(u32, u32)>,
    trajectories: Vec<(Digest32, Trajectory)>,
    withdrawn: BTreeSet<Digest32>,
    withdrawals: Vec<Withdrawal>,
    /// `(run, atom position)`, sorted.
    by_run: Vec<(Digest32, u32)>,
    /// `(corner, octave, cell x, cell y, atom position)` of every atom in a
    /// well, sorted.
    by_well: Vec<(u8, i32, i64, i64, u32)>,
    loose: Loose,
    digest: Digest32,
}

impl MindView {
    /// Builds the view from every stored record. Records of a withdrawn run
    /// are left out (and counted); links and trajectories that point at an
    /// atom the view does not hold are left out and named.
    pub fn build(records: impl IntoIterator<Item = Record>) -> Self {
        let mut atoms: Vec<(Digest32, Atom)> = Vec::new();
        let mut links: Vec<Link> = Vec::new();
        let mut trajs: Vec<(Digest32, Trajectory)> = Vec::new();
        let mut wds: Vec<Withdrawal> = Vec::new();
        for r in records {
            match r {
                Record::Atom(a) => atoms.push((a.id(), a)),
                Record::Link(l) => links.push(l),
                Record::Trajectory(t) => trajs.push((t.id(), t)),
                Record::Withdrawal(w) => wds.push(w),
            }
        }
        let withdrawn: BTreeSet<Digest32> = wds.iter().map(|w| w.run).collect();
        let mut loose = Loose::default();

        let before = atoms.len() + links.len() + trajs.len();
        atoms.retain(|(_, a)| !withdrawn.contains(&a.run));
        atoms.sort_by_key(|a| a.0 .0);
        atoms.dedup_by(|a, b| a.0 == b.0);
        let atom_ids: Vec<Digest32> = atoms.iter().map(|(id, _)| *id).collect();
        let pos = |id: &Digest32| atom_ids.binary_search_by(|p| p.0.cmp(&id.0)).ok();

        links.retain(|l| !withdrawn.contains(&l.run));
        trajs.retain(|(_, t)| !withdrawn.contains(&t.run));
        let after_runs = atoms.len() + links.len() + trajs.len();

        let mut kept: Vec<(u32, u32, Link)> = Vec::new();
        for l in links {
            match (pos(&l.from), pos(&l.to)) {
                (Some(f), Some(t)) => kept.push((f as u32, t as u32, l)),
                _ => loose.dangling_links.push(l.id()),
            }
        }
        // A link held twice is one link, at its highest version.
        kept.sort_by_key(|a| (a.0, a.1, a.2.id().0, std::cmp::Reverse(a.2.version)));
        kept.dedup_by_key(|a| a.2.id().0);
        let mut out = vec![0u32; atom_ids.len() + 1];
        for (f, _, _) in &kept {
            out[*f as usize + 1] += 1;
        }
        for i in 0..atom_ids.len() {
            out[i + 1] += out[i];
        }
        let mut inbound: Vec<(u32, u32)> = kept
            .iter()
            .enumerate()
            .map(|(i, (_, t, _))| (*t, i as u32))
            .collect();
        inbound.sort_unstable();
        let links: Vec<Link> = kept.into_iter().map(|(_, _, l)| l).collect();

        trajs.retain(|(id, t)| {
            let ok = t.atoms.iter().all(|a| pos(a).is_some());
            if !ok {
                loose.broken_trajectories.push(*id);
            }
            ok
        });
        trajs.sort_by_key(|a| a.0 .0);
        trajs.dedup_by(|a, b| a.0 == b.0);

        loose.withdrawn_left_out = before - after_runs;
        loose.dangling_links.sort_by_key(|a| a.0);
        loose.broken_trajectories.sort_by_key(|a| a.0);

        let mut by_run: Vec<(Digest32, u32)> = atoms
            .iter()
            .enumerate()
            .map(|(i, (_, a))| (a.run, i as u32))
            .collect();
        by_run.sort_by_key(|a| (a.0 .0, a.1));
        let mut by_well: Vec<(u8, i32, i64, i64, u32)> = atoms
            .iter()
            .enumerate()
            .filter_map(|(i, (_, a))| {
                let (corner, octave, [x, y]) = a.address.well?.key();
                Some((corner, octave, x, y, i as u32))
            })
            .collect();
        by_well.sort_unstable();

        // The view digest: SHA-256 over every served record's encoding, in a
        // fixed order (atoms by id, links by position, trajectories by id,
        // withdrawals by id). Two views serving the same mind have one digest.
        let mut all = Vec::new();
        for (_, a) in &atoms {
            all.extend_from_slice(&sha256(&a.encode()).0);
        }
        for l in &links {
            all.extend_from_slice(&sha256(&l.encode()).0);
        }
        for (id, _) in &trajs {
            all.extend_from_slice(&id.0);
        }
        wds.sort_by_key(|a| a.id().0);
        wds.dedup();
        for w in &wds {
            all.extend_from_slice(&w.id().0);
        }
        let digest = sha256(&all);

        MindView {
            atoms: atoms.into_iter().map(|(_, a)| a).collect(),
            atom_ids,
            out,
            links,
            inbound,
            trajectories: trajs,
            withdrawn,
            withdrawals: wds,
            by_run,
            by_well,
            loose,
            digest,
        }
    }

    fn pos(&self, id: &Digest32) -> Option<usize> {
        self.atom_ids.binary_search_by(|p| p.0.cmp(&id.0)).ok()
    }

    /// The atom named `id`.
    pub fn atom(&self, id: &Digest32) -> Option<&Atom> {
        self.pos(id).map(|i| &self.atoms[i])
    }

    /// Every atom, sorted by id, with its id.
    pub fn atoms(&self) -> impl Iterator<Item = (&Digest32, &Atom)> {
        self.atom_ids.iter().zip(self.atoms.iter())
    }

    /// The links leaving `id`, in a fixed order.
    pub fn out_links(&self, id: &Digest32) -> &[Link] {
        match self.pos(id) {
            Some(i) => &self.links[self.out[i] as usize..self.out[i + 1] as usize],
            None => &[],
        }
    }

    /// The links arriving at `id`, in a fixed order.
    pub fn in_links(&self, id: &Digest32) -> Vec<&Link> {
        let Some(i) = self.pos(id) else {
            return Vec::new();
        };
        let i = i as u32;
        let start = self.inbound.partition_point(|(t, _)| *t < i);
        self.inbound[start..]
            .iter()
            .take_while(|(t, _)| *t == i)
            .map(|(_, l)| &self.links[*l as usize])
            .collect()
    }

    /// The atoms one run minted, sorted by id.
    pub fn atoms_of_run(&self, run: &Digest32) -> Vec<Digest32> {
        let start = self.by_run.partition_point(|(r, _)| r.0 < run.0);
        self.by_run[start..]
            .iter()
            .take_while(|(r, _)| r == run)
            .map(|(_, p)| self.atom_ids[*p as usize])
            .collect()
    }

    /// The atoms in the cell `(corner, octave, cell)` of a well and in every
    /// finer cell under it: octave by octave from the finest, cell by cell,
    /// by id inside one. A cell of octave `o` is under the cell of octave
    /// `octave` that holds it, the one at its indices shifted right by
    /// `octave - o`. An atom that is not placed is under none.
    pub fn atoms_under(&self, (corner, octave, cell): (u8, i32, [i64; 2])) -> Vec<Digest32> {
        let start = self.by_well.partition_point(|e| e.0 < corner);
        let mut rest = &self.by_well[start..];
        let mut out = Vec::new();
        while let Some(&(c, o, ..)) = rest.first() {
            if c != corner || o > octave {
                break;
            }
            let (same, later) = rest.split_at(rest.partition_point(|e| (e.0, e.1) == (c, o)));
            // Past 63 a shift gives 0 or -1, which is the floor all the same.
            let shift = (i64::from(octave) - i64::from(o)).min(63);
            let from = same.partition_point(|e| (e.2 >> shift) < cell[0]);
            out.extend(
                same[from..]
                    .iter()
                    .take_while(|e| (e.2 >> shift) == cell[0])
                    .filter(|e| (e.3 >> shift) == cell[1])
                    .map(|e| self.atom_ids[e.4 as usize]),
            );
            rest = later;
        }
        out
    }

    /// The atoms in exactly the cell `(corner, octave, cell)`, by id.
    pub fn atoms_in_cell(&self, (corner, octave, cell): (u8, i32, [i64; 2])) -> Vec<Digest32> {
        let key = (corner, octave, cell[0], cell[1]);
        let start = self.by_well.partition_point(|e| (e.0, e.1, e.2, e.3) < key);
        self.by_well[start..]
            .iter()
            .take_while(|e| (e.0, e.1, e.2, e.3) == key)
            .map(|e| self.atom_ids[e.4 as usize])
            .collect()
    }

    /// Every atom in the well of `corner`, octave by octave from the
    /// finest, cell by cell, by id inside one.
    pub fn atoms_in_well(&self, corner: u8) -> Vec<Digest32> {
        let start = self.by_well.partition_point(|e| e.0 < corner);
        self.by_well[start..]
            .iter()
            .take_while(|e| e.0 == corner)
            .map(|e| self.atom_ids[e.4 as usize])
            .collect()
    }

    /// The well coordinate of an atom, if it is placed.
    pub fn well_of(&self, id: &Digest32) -> Option<Well> {
        self.atom(id)?.address.well
    }

    /// How many atoms are in a well.
    pub fn placed_count(&self) -> usize {
        self.by_well.len()
    }

    /// Every record the view serves, plus its withdrawals: what a rebuild
    /// with more records starts from (no store call).
    pub fn records(&self) -> Vec<Record> {
        let mut out: Vec<Record> = Vec::with_capacity(
            self.atoms.len() + self.links.len() + self.trajectories.len() + self.withdrawals.len(),
        );
        out.extend(self.atoms.iter().map(|a| Record::Atom(*a)));
        out.extend(self.links.iter().map(|l| Record::Link(*l)));
        out.extend(
            self.trajectories
                .iter()
                .map(|(_, t)| Record::Trajectory(t.clone())),
        );
        out.extend(self.withdrawals.iter().map(|w| Record::Withdrawal(*w)));
        out
    }

    /// Whether `run` has been withdrawn.
    pub fn is_withdrawn(&self, run: &Digest32) -> bool {
        self.withdrawn.contains(run)
    }

    pub fn atom_count(&self) -> usize {
        self.atoms.len()
    }

    /// Served links only; a dangling one is not counted ([`MindView::loose`]).
    pub fn link_count(&self) -> usize {
        self.links.len()
    }

    pub fn trajectory_count(&self) -> usize {
        self.trajectories.len()
    }

    /// What the load left out, by name.
    pub fn loose(&self) -> &Loose {
        &self.loose
    }

    /// SHA-256 over every served record, in a fixed order.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{Address, AtomClass, BetaCounts, LinkKind};

    fn d(b: u8) -> Digest32 {
        Digest32([b; 32])
    }

    fn atom(seed: u8, run: u8) -> Atom {
        Atom {
            class: AtomClass::Text,
            payload: d(seed),
            payload_len: 1,
            run: d(run),
            receipt: d(99),
            address: Address::UNPLACED,
        }
    }

    fn link(from: &Atom, to: &Atom, run: u8) -> Link {
        Link {
            from: from.id(),
            to: to.id(),
            kind: LinkKind::Follows,
            run: d(run),
            receipt: d(99),
            belief: BetaCounts::PRIOR,
            version: 0,
        }
    }

    #[test]
    fn the_view_reads_atoms_links_runs_and_names_what_it_left_out() {
        let (a, b, c) = (atom(1, 10), atom(2, 10), atom(3, 11));
        let ghost = atom(4, 10);
        let recs = vec![
            Record::Atom(a),
            Record::Atom(b),
            Record::Atom(c),
            Record::Link(link(&a, &b, 10)),
            Record::Link(link(&a, &c, 11)),
            Record::Link(link(&a, &ghost, 10)),
            Record::Trajectory(Trajectory {
                run: d(10),
                receipt: d(99),
                atoms: vec![a.id(), b.id()],
            }),
            Record::Trajectory(Trajectory {
                run: d(10),
                receipt: d(99),
                atoms: vec![a.id(), ghost.id()],
            }),
        ];
        let v = MindView::build(recs.clone());
        assert_eq!(v.atom_count(), 3);
        assert_eq!(v.out_links(&a.id()).len(), 2);
        assert_eq!(v.in_links(&c.id()).len(), 1);
        assert_eq!(v.link_count(), 2);
        assert_eq!(v.atoms_of_run(&d(10)).len(), 2);
        assert_eq!(v.atoms_of_run(&d(11)), [c.id()]);
        assert_eq!(v.loose().dangling_links.len(), 1);
        let broken = Trajectory {
            run: d(10),
            receipt: d(99),
            atoms: vec![a.id(), ghost.id()],
        };
        assert_eq!(v.loose().broken_trajectories, [broken.id()]);
        assert_eq!(v.trajectory_count(), 1);

        // A trajectory held twice is one; others beside it are kept.
        let walk = |atoms| {
            Record::Trajectory(Trajectory {
                run: d(10),
                receipt: d(99),
                atoms,
            })
        };
        let mut twice = recs.clone();
        twice.push(walk(vec![a.id(), b.id()]));
        twice.push(walk(vec![b.id(), a.id()]));
        twice.push(walk(vec![a.id()]));
        assert_eq!(MindView::build(twice).trajectory_count(), 3);

        // The same records in another order give the same digest.
        let mut rev = recs.clone();
        rev.reverse();
        assert_eq!(MindView::build(rev).digest(), v.digest());

        // A withdrawal of run 11 removes its atom and its link.
        let mut w = recs;
        w.push(Record::Withdrawal(Withdrawal {
            run: d(11),
            receipt: d(98),
        }));
        let v2 = MindView::build(w);
        assert!(v2.atom(&c.id()).is_none());
        assert_eq!(v2.out_links(&a.id()).len(), 1);
        assert!(v2.is_withdrawn(&d(11)));
        assert_eq!(v2.loose().withdrawn_left_out, 2);
    }

    #[test]
    fn placed_atoms_are_read_by_well_by_cell_and_under_a_cell() {
        // Corner, height, x and y: octave -1 has cells of width 1/2.
        let place = |seed: u8, corner: u8, p: [f64; 3]| {
            let mut a = atom(seed, 10);
            a.address = Address {
                well: Some(Well::encode(corner, p).unwrap()),
                version: 1,
                ..Address::UNPLACED
            };
            a
        };
        let unplaced = atom(1, 10);
        // p and q share the cell (0, -1, [6, 2]); r is in a finer cell under
        // it; s is in the next cell of that octave; t is in a coarser cell
        // that holds them all; u is in another well at p's very place.
        let p = place(2, 0, [3.25, 1.0, 0.5]);
        let q = place(3, 0, [3.4, 1.25, 0.75]);
        let r = place(4, 0, [3.3, 1.1, 0.125]);
        let s = place(5, 0, [3.5, 1.0, 0.5]);
        let t = place(6, 0, [2.5, 0.5, 4.0]);
        let u = place(7, 1, [3.25, 1.0, 0.5]);
        let v = MindView::build([unplaced, p, q, r, s, t, u].map(Record::Atom));
        assert_eq!((v.atom_count(), v.placed_count()), (7, 6));
        let ids = |atoms: &[Atom]| {
            let mut ids: Vec<Digest32> = atoms.iter().map(Atom::id).collect();
            ids.sort_by_key(|d| d.0);
            ids
        };
        assert_eq!(v.well_of(&p.id()).unwrap().key(), (0, -1, [6, 2]));
        assert_eq!(v.well_of(&r.id()).unwrap().key(), (0, -3, [26, 8]));
        assert_eq!(v.well_of(&unplaced.id()), None);

        // One cell, by id.
        assert_eq!(v.atoms_in_cell((0, -1, [6, 2])), ids(&[p, q]));
        assert_eq!(v.atoms_in_cell((0, -1, [7, 2])), vec![s.id()]);
        assert_eq!(v.atoms_in_cell((1, -1, [6, 2])), vec![u.id()]);
        assert!(v.atoms_in_cell((0, -1, [6, 3])).is_empty());
        assert!(v.atoms_in_cell((0, 0, [3, 1])).is_empty());

        // A cell and the finer cells under it, the finest octave first.
        let mut under = vec![r.id()];
        under.extend(ids(&[p, q]));
        assert_eq!(v.atoms_under((0, -1, [6, 2])), under);
        assert_eq!(v.atoms_under((0, -3, [26, 8])), vec![r.id()]);
        assert!(v.atoms_under((0, -2, [12, 4])).is_empty());
        under.push(s.id());
        assert_eq!(v.atoms_under((0, 0, [3, 1])), under);
        assert_eq!(v.atoms_under((0, 1, [1, 0])), under);
        under.push(t.id());
        assert_eq!(v.atoms_under((0, 2, [0, 0])), under);
        assert_eq!(v.atoms_under((0, 200, [0, 0])), under);
        assert!(v.atoms_under((0, 200, [-1, 0])).is_empty());
        assert!(v.atoms_under((0, 0, [3, 0])).is_empty());
        assert_eq!(v.atoms_under((1, 5, [0, 0])), vec![u.id()]);
        assert!(v.atoms_under((2, 5, [0, 0])).is_empty());

        // A whole well.
        assert_eq!(v.atoms_in_well(0), under);
        assert_eq!(v.atoms_in_well(1), vec![u.id()]);
        assert!(v.atoms_in_well(5).is_empty());

        // Where an atom is placed is in the view's digest and not in its id.
        let mut moved = p;
        moved.address.well = Some(Well::encode(3, [0.0, 0.0, 1.0]).unwrap());
        assert_eq!(moved.id(), p.id());
        let w = MindView::build([unplaced, moved, q, r, s, t, u].map(Record::Atom));
        assert_ne!(w.digest(), v.digest());
        assert_eq!(w.atoms_in_well(3), vec![p.id()]);
        assert_eq!(w.atoms_in_cell((0, -1, [6, 2])), vec![q.id()]);
    }
}
