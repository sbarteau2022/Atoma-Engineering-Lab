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
//! their tile ([`crate::tile`], packet CITE-1), so the atoms of a tile, of
//! every tile under a word, and of the tiles that touch a tile are each read
//! without a scan. Ranking over addresses (rule 5) is not here: it is the
//! DAG-4 address lookup (R-050), which reads this view.

use crate::canon::sha256;
use crate::record::{Atom, Link, Record, Trajectory, Withdrawal};
use crate::tile::TileWord;
use om_ir::digest::Digest32;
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
    /// `(tile, atom position)` of every atom in a tile other than the root,
    /// sorted.
    by_tile: Vec<(TileWord, u32)>,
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
        let mut by_tile: Vec<(TileWord, u32)> = atoms
            .iter()
            .enumerate()
            .filter(|(_, (_, a))| !a.address.tile.is_empty())
            .map(|(i, (_, a))| (a.address.tile, i as u32))
            .collect();
        by_tile.sort_unstable();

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
            by_tile,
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

    /// The placed atoms in `tile` and in every tile whose word goes on from
    /// it, in the order of the tiles and by id inside one. The root tile
    /// gives every placed atom; an atom that is not placed is in none.
    pub fn atoms_under(&self, tile: &TileWord) -> Vec<Digest32> {
        let last = tile.last_under();
        let start = self.by_tile.partition_point(|(t, _)| t < tile);
        self.by_tile[start..]
            .iter()
            .take_while(|(t, _)| *t <= last)
            .map(|(_, p)| self.atom_ids[*p as usize])
            .collect()
    }

    /// The placed atoms in exactly `tile`, by id.
    pub fn atoms_in(&self, tile: &TileWord) -> Vec<Digest32> {
        let start = self.by_tile.partition_point(|(t, _)| t < tile);
        self.by_tile[start..]
            .iter()
            .take_while(|(t, _)| t == tile)
            .map(|(_, p)| self.atom_ids[*p as usize])
            .collect()
    }

    /// The placed atoms in `tile` and in the tiles that touch it among the
    /// tiles a word names: the one a crossing back and the two a crossing
    /// further ([`crate::tile`]). The tile's own atoms come first.
    pub fn atoms_touching(&self, tile: &TileWord) -> Vec<Digest32> {
        let mut out = self.atoms_in(tile);
        let near = [
            tile.parent().filter(|t| !t.is_empty()),
            tile.child(false).ok(),
            tile.child(true).ok(),
        ];
        for t in near.into_iter().flatten() {
            out.extend(self.atoms_in(&t));
        }
        out
    }

    /// How many atoms are in a tile other than the root.
    pub fn placed_count(&self) -> usize {
        self.by_tile.len()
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
    fn placed_atoms_are_read_by_tile_under_a_word_and_from_touching_tiles() {
        let word = |s: &str| TileWord::parse(s).unwrap();
        let place = |seed: u8, tile: &str, pos: u64| {
            let mut a = atom(seed, 10);
            a.address = Address {
                tile: word(tile),
                point: crate::tile::middle_point(pos, 4).unwrap(),
                version: 1,
                ..Address::UNPLACED
            };
            a
        };
        let unplaced = atom(1, 10);
        let (p, q) = (place(2, "01", 0), place(3, "01", 1));
        let (r, s, t) = (place(4, "010", 0), place(5, "0110", 3), place(6, "1", 2));
        let v = MindView::build([unplaced, p, q, r, s, t].map(Record::Atom));
        assert_eq!((v.atom_count(), v.placed_count()), (6, 5));
        let ids = |atoms: &[Atom]| {
            let mut ids: Vec<Digest32> = atoms.iter().map(Atom::id).collect();
            ids.sort_by_key(|d| d.0);
            ids
        };

        // One tile, by id.
        assert_eq!(v.atoms_in(&word("01")), ids(&[p, q]));
        assert!(v.atoms_in(&word("0")).is_empty());
        assert!(v.atoms_in(&TileWord::ROOT).is_empty());

        // A word and all that goes on from it: tile after tile.
        let mut want = ids(&[p, q]);
        want.extend([r.id(), s.id()]);
        assert_eq!(v.atoms_under(&word("01")), want);
        assert_eq!(v.atoms_under(&word("0")), want);
        want.push(t.id());
        assert_eq!(v.atoms_under(&TileWord::ROOT), want);
        assert_eq!(v.atoms_under(&word("011")), vec![s.id()]);
        assert!(v.atoms_under(&word("00")).is_empty());

        // The tile, the one a crossing back and the two a crossing on:
        // "0110" is two crossings from "01" and is not read.
        let mut near = ids(&[p, q]);
        near.push(r.id());
        assert_eq!(v.atoms_touching(&word("01")), near);
        let mut near = ids(&[p, q]);
        near.push(s.id());
        assert_eq!(v.atoms_touching(&word("011")), near);
        assert_eq!(v.atoms_touching(&TileWord::ROOT), vec![t.id()]);

        // Where an atom is placed is in the view's digest and not in its id.
        let mut moved = p;
        moved.address.tile = word("11");
        assert_eq!(moved.id(), p.id());
        let w = MindView::build([unplaced, moved, q, r, s, t].map(Record::Atom));
        assert_ne!(w.digest(), v.digest());
        assert_eq!(w.atoms_in(&word("11")), vec![p.id()]);
    }
}
