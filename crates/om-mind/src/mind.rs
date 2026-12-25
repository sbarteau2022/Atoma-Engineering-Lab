//! The persistent embedded mind: a local SurrealKV copy, cloned from a home at
//! start-up, served from memory, written behind to the home.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4). No source file is carried. Built only with the
//! `surreal` feature.
//!
//! [`Mind::open`] does, in order:
//! 1. opens the local copy at `DIR/store` (created empty the first time);
//! 2. if a home is configured, connects and syncs home → local (the clone).
//!    An unreachable home is REPORTED ([`HomeState::Unreachable`]) and the
//!    mind starts from the local copy alone (§3.5.1 rule 3);
//! 3. loads every bucket of the local copy, checks each row and each bucket
//!    summary, and REFUSES a bad bucket by name instead of serving it;
//! 4. builds the in-memory [`MindView`], which every read goes to (rule 1).
//!
//! Writes ([`Mind::mint`], [`Mind::link`], [`Mind::withdraw`]) go to the
//! local copy and then to the view; [`Mind::write_behind`] syncs local →
//! home. Payload bytes go to content-addressed files under `DIR/blobs`.

use crate::blob::Blobs;
use crate::bucket::BUCKETS;
use crate::record::{Address, Atom, AtomClass, Link, Record, Table, Trajectory, Withdrawal};
use crate::store::Store;
use crate::sync::{read_checked, sync, Refused, SyncReport};
use crate::view::MindView;
use crate::withdraw;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::path::{Path, PathBuf};

/// Where a mind lives and where its home is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MindConfig {
    /// The local directory: `store/` (SurrealKV) and `blobs/` (payloads).
    pub dir: PathBuf,
    /// The canonical home, as a SurrealDB endpoint (`ws://HOST:PORT` with the
    /// feature `surreal-ws`, or `surrealkv://DIR`), or none.
    pub home: Option<String>,
}

/// What became of the home at start-up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HomeState {
    /// No home is configured: the local copy is the mind.
    NotConfigured,
    /// A home is configured and could not be reached; the mind serves the
    /// local copy alone (rule 3). The text is the connection error.
    Unreachable(String),
    /// The home was reached and cloned into the local copy.
    Cloned(SyncReport),
}

/// What [`Mind::open`] did, for the run's record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenReport {
    pub home: HomeState,
    /// Local buckets that failed their checks at load and are not served.
    pub refused: Vec<Refused>,
    /// Buckets read at load (non-empty ones).
    pub buckets_read: usize,
    pub atoms: usize,
    pub links: usize,
    pub trajectories: usize,
    /// The view's digest: one mind, one digest.
    pub digest: Digest32,
}

/// One atom to mint: its class, its payload bytes and where it is placed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MintAtom {
    pub class: AtomClass,
    pub payload: Vec<u8>,
    pub address: Address,
}

/// The persistent embedded mind.
#[derive(Debug)]
pub struct Mind {
    local: Store,
    home: Option<String>,
    blobs: Blobs,
    view: MindView,
}

fn load(store: &Store) -> Result<(Vec<Record>, Vec<Refused>, usize), OmError> {
    let mut recs = Vec::new();
    let mut refused = Vec::new();
    let mut read = 0usize;
    for table in Table::ALL {
        let sums = store.summaries(table)?;
        for (b, sum) in sums.iter().enumerate().take(BUCKETS) {
            let bucket = b as u8;
            if sum.count == 0 {
                // An empty summary over rows that exist is a corruption the
                // summary cannot see from here; the sync's check and the
                // bucket read below catch the converse. Empty means skipped.
                continue;
            }
            read += 1;
            match read_checked(store, table, bucket, sum)? {
                Ok(r) => recs.extend(r),
                Err(reason) => refused.push(Refused {
                    table,
                    bucket,
                    reason: format!("local {}: {reason}", store.url()),
                }),
            }
        }
    }
    Ok((recs, refused, read))
}

impl Mind {
    /// Opens the mind. See the module docs for the order of steps.
    pub fn open(cfg: &MindConfig) -> Result<(Mind, OpenReport), OmError> {
        let store_dir = cfg.dir.join("store");
        // The mind holds what past runs said: only this account may enter it.
        om_private::keep(&cfg.dir).map_err(|e| OmError::Refused(format!("om-mind open: {e}")))?;
        let local = Store::open(&format!("surrealkv://{}", store_dir.display()))?;
        let blobs = Blobs::open(&cfg.dir.join("blobs"))?;
        let home = match &cfg.home {
            None => HomeState::NotConfigured,
            Some(url) => match Store::open(url) {
                Err(e) => HomeState::Unreachable(e.to_string()),
                Ok(h) => HomeState::Cloned(sync(&h, &local)?),
            },
        };
        let (recs, refused, buckets_read) = load(&local)?;
        let view = MindView::build(recs);
        let report = OpenReport {
            home,
            refused,
            buckets_read,
            atoms: view.atom_count(),
            links: view.link_count(),
            trajectories: view.trajectory_count(),
            digest: view.digest(),
        };
        Ok((
            Mind {
                local,
                home: cfg.home.clone(),
                blobs,
                view,
            },
            report,
        ))
    }

    /// The served view. Every read of the mind goes here; none reaches the
    /// store.
    pub fn view(&self) -> &MindView {
        &self.view
    }

    /// Calls the local store has served since open (rule 1's counter).
    pub fn store_calls(&self) -> u64 {
        self.local.calls()
    }

    /// The view with `extra` in it. A record replaces the copy with its table
    /// and id, as the store's insert or replace does: an atom minted again at
    /// a new address keeps its id.
    fn rebuild(&mut self, extra: Vec<Record>) {
        let replaced: std::collections::BTreeSet<(Table, [u8; 32])> =
            extra.iter().map(|r| (r.table(), r.id().0)).collect();
        let mut all: Vec<Record> = self
            .view
            .records()
            .into_iter()
            .filter(|r| !replaced.contains(&(r.table(), r.id().0)))
            .collect();
        all.extend(extra);
        self.view = MindView::build(all);
    }

    /// Mints `atoms` for `run` under `receipt`: payloads to files first, then
    /// the atoms (and, when `trajectory` is set, the trajectory through them
    /// in order) in one transaction. Returns the atom ids in order.
    pub fn mint(
        &mut self,
        run: Digest32,
        receipt: Digest32,
        atoms: &[MintAtom],
        trajectory: bool,
    ) -> Result<Vec<Digest32>, OmError> {
        if self.view.is_withdrawn(&run) {
            return Err(OmError::Invalid(format!(
                "om-mind mint: run {run} is withdrawn; a withdrawn run mints nothing"
            )));
        }
        let mut recs = Vec::with_capacity(atoms.len() + 1);
        let mut ids = Vec::with_capacity(atoms.len());
        for m in atoms {
            let payload = self.blobs.put(&m.payload)?;
            let a = Atom {
                class: m.class,
                payload,
                payload_len: m.payload.len() as u64,
                run,
                receipt,
                address: m.address,
            };
            a.check()?;
            ids.push(a.id());
            recs.push(Record::Atom(a));
        }
        if trajectory && !ids.is_empty() {
            let t = Trajectory {
                run,
                receipt,
                atoms: ids.clone(),
            };
            t.check()?;
            recs.push(Record::Trajectory(t));
        }
        self.local.apply(&recs, &[])?;
        self.rebuild(recs);
        Ok(ids)
    }

    /// Writes a link (new, or a new version of one).
    pub fn link(&mut self, link: Link) -> Result<Digest32, OmError> {
        Ok(self.link_all(&[link])?[0])
    }

    /// Writes links (new, or new versions) in one transaction and rebuilds the
    /// view once. Each link's two atoms must be in the mind and its run not
    /// withdrawn; nothing is written when one fails.
    pub fn link_all(&mut self, links: &[Link]) -> Result<Vec<Digest32>, OmError> {
        let mut ids = Vec::with_capacity(links.len());
        for link in links {
            link.check()?;
            for end in [&link.from, &link.to] {
                if self.view.atom(end).is_none() {
                    return Err(OmError::Invalid(format!(
                        "om-mind link: atom {end} is not in the mind"
                    )));
                }
            }
            if self.view.is_withdrawn(&link.run) {
                return Err(OmError::Invalid(format!(
                    "om-mind link: run {} is withdrawn",
                    link.run
                )));
            }
            ids.push(link.id());
        }
        let replaced: std::collections::BTreeSet<[u8; 32]> = ids.iter().map(|d| d.0).collect();
        let recs: Vec<Record> = links.iter().map(|l| Record::Link(*l)).collect();
        self.local.apply(&recs, &[])?;
        // A link replaces the copy with its id: drop the old ones from the view.
        let mut all: Vec<Record> = self
            .view
            .records()
            .into_iter()
            .filter(|r| !matches!(r, Record::Link(l) if replaced.contains(&l.id().0)))
            .collect();
        all.extend(recs);
        self.view = MindView::build(all);
        Ok(ids)
    }

    /// Withdraws everything `w.run` put in the mind. Returns how many records
    /// were removed from the local copy.
    pub fn withdraw(&mut self, w: Withdrawal) -> Result<usize, OmError> {
        let n = withdraw::withdraw(&self.local, &w)?;
        // Links of other runs that touched the run's atoms are gone from the
        // store; the rebuild drops them as dangling, so drop them here first.
        let gone: std::collections::BTreeSet<[u8; 32]> =
            self.view.atoms_of_run(&w.run).iter().map(|d| d.0).collect();
        let all: Vec<Record> = self
            .view
            .records()
            .into_iter()
            .filter(|r| match r {
                Record::Link(l) => !gone.contains(&l.from.0) && !gone.contains(&l.to.0),
                _ => true,
            })
            .chain(std::iter::once(Record::Withdrawal(w)))
            .collect();
        self.view = MindView::build(all);
        Ok(n)
    }

    /// The payload bytes of `atom`, read from its file and checked against
    /// its digest (rule 4: hashes authorize).
    pub fn payload(&self, atom: &Atom) -> Result<Vec<u8>, OmError> {
        self.blobs.get(&atom.payload, atom.payload_len)
    }

    /// Syncs the local copy to the home. Errors when no home is configured or
    /// it cannot be reached; a refused bucket is in the report.
    pub fn write_behind(&self) -> Result<SyncReport, OmError> {
        let Some(url) = &self.home else {
            return Err(OmError::Refused(
                "om-mind write-behind: no home is configured (home=none)".to_string(),
            ));
        };
        let home = Store::open(url)?;
        sync(&self.local, &home)
    }

    /// The local directory's store path.
    pub fn store_dir(dir: &Path) -> PathBuf {
        dir.join("store")
    }
}
