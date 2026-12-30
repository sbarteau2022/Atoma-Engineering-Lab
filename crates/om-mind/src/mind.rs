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
//!    summary, and REFUSES a bad bucket by name instead of serving it; a
//!    refused bucket the sync skipped is read from the home after all;
//! 4. builds the in-memory [`MindView`], which every read goes to (rule 1);
//! 5. finishes any erasure a withdrawal left (`withdraw`), unless an atom
//!    bucket is refused, and counts the served atoms whose payload this copy
//!    lacks.
//!
//! Writes ([`Mind::mint`], [`Mind::link`], [`Mind::withdraw`]) go to the
//! local copy and then to the view; [`Mind::write_behind`] syncs local →
//! home. Payload bytes go to content-addressed files under `DIR/blobs`. A
//! home holds rows only: a mind cloned from it has no payload but those
//! minted into the copy itself, and says how many it lacks.
//!
//! A write into a refused bucket is refused. While a withdrawal bucket is
//! refused, which runs are withdrawn is not known, so nothing is minted or
//! linked. Withdrawing is always possible.

use crate::blob::Blobs;
use crate::bucket::{bucket_of, BUCKETS};
use crate::record::{Address, Atom, AtomClass, Link, Record, Table, Trajectory, Withdrawal};
use crate::store::Store;
use crate::sync::{check, sync, sync_into, Refused, SyncReport};
use crate::view::MindView;
use crate::withdraw;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::path::PathBuf;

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
    /// Buckets read at load: the non-empty and the refused.
    pub buckets_read: usize,
    pub atoms: usize,
    pub links: usize,
    pub trajectories: usize,
    /// The view's digest: one mind, one digest.
    pub digest: Digest32,
    /// Served atoms whose payload file this copy lacks.
    pub payloads_missing: usize,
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
    dir: PathBuf,
    /// The buckets the load refused: nothing is written into them.
    refused: BTreeSet<(Table, u8)>,
    local: Store,
    home: Option<String>,
    blobs: Blobs,
    view: MindView,
}

/// What the local copy holds.
struct Loaded {
    records: Vec<Record>,
    refused: Vec<Refused>,
    /// Buckets read: the non-empty and the refused.
    read: usize,
}

impl Loaded {
    fn refused_set(&self) -> BTreeSet<(Table, u8)> {
        self.refused.iter().map(|r| (r.table, r.bucket)).collect()
    }
}

fn load(store: &Store) -> Result<Loaded, OmError> {
    let mut out = Loaded {
        records: Vec::new(),
        refused: Vec::new(),
        read: 0,
    };
    for table in Table::ALL {
        let sums = store.stored_summaries(table)?;
        let rows = store.table_rows(table)?;
        for (b, (stored, rows)) in sums.iter().zip(&rows).enumerate().take(BUCKETS) {
            let bucket = b as u8;
            // Rows under no summary are a fault, so both are asked.
            if rows.is_empty() && stored.is_none() {
                continue;
            }
            let c = check(table, bucket, rows, stored.as_deref());
            out.read += usize::from(!rows.is_empty() || c.fault.is_some());
            let Some(reason) = c.fault else {
                out.records.extend(c.good);
                continue;
            };
            // A whole withdrawal holds wherever it lies.
            out.records.extend(
                c.good
                    .into_iter()
                    .filter(|r| matches!(r, Record::Withdrawal(_))),
            );
            out.refused.push(Refused {
                table,
                bucket,
                reason: format!("local {}: {reason}", store.url()),
            });
        }
    }
    Ok(out)
}

impl Mind {
    /// Opens the mind. See the module docs for the order of steps.
    pub fn open(cfg: &MindConfig) -> Result<(Mind, OpenReport), OmError> {
        // A link to the directory is followed here: `keep` refuses one.
        let dir = cfg.dir.canonicalize().unwrap_or_else(|_| cfg.dir.clone());
        let store_dir = dir.join("store");
        // The mind holds what past runs said: only this account may enter it.
        om_private::keep(&dir).map_err(|e| OmError::Refused(format!("om-mind open: {e}")))?;
        let local = Store::open(&format!("surrealkv://{}", store_dir.display()))?;
        let blobs = Blobs::open(&dir.join("blobs"))?;
        let (home, held) = match &cfg.home {
            None => (HomeState::NotConfigured, load(&local)?),
            Some(url) => match Store::open(url) {
                Err(e) => (HomeState::Unreachable(e.to_string()), load(&local)?),
                Ok(h) => {
                    let mut rep = SyncReport::default();
                    sync_into(&h, &local, None, Some(&dir), &mut rep)?;
                    let mut held = load(&local)?;
                    // Rows damaged under a summary both sides hold were skipped.
                    let mut skipped = held.refused_set();
                    for r in &rep.refused {
                        skipped.remove(&(r.table, r.bucket));
                    }
                    if !skipped.is_empty() {
                        rep.equal = rep.equal.saturating_sub(skipped.len());
                        sync_into(&h, &local, Some(&skipped), Some(&dir), &mut rep)?;
                        held = load(&local)?;
                    }
                    (HomeState::Cloned(rep), held)
                }
            },
        };
        let refused = held.refused_set();
        let view = MindView::build(held.records);
        withdraw::finish_erasures(&dir, &blobs, &refused, &view)?;
        let report = OpenReport {
            home,
            refused: held.refused,
            buckets_read: held.read,
            atoms: view.atom_count(),
            links: view.link_count(),
            trajectories: view.trajectory_count(),
            digest: view.digest(),
            payloads_missing: view
                .atoms()
                .filter(|(_, a)| !blobs.holds(&a.payload))
                .count(),
        };
        Ok((
            Mind {
                dir,
                refused,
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
        let replaced: BTreeSet<(Table, [u8; 32])> =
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
    /// in order) in one transaction. Returns the atom ids in order. An atom
    /// the mind holds is written again at the address given, which is how an
    /// unplaced atom gets its place; an address version lower than the one
    /// held is refused.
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
            let a = Atom {
                class: m.class,
                payload: crate::canon::sha256(&m.payload),
                payload_len: m.payload.len() as u64,
                run,
                receipt,
                address: m.address,
            };
            a.check()?;
            let id = a.id();
            // An address is not part of the id, so a mint can move an atom;
            // it must not put back an older address, as `sync` would not.
            let held = self.view.atom(&id).map(|h| h.address.version);
            if let Some(held) = held.filter(|v| *v > a.address.version) {
                return Err(OmError::Invalid(format!(
                    "om-mind mint: the mind holds a higher address version of this atom \
                     (atom={id}, held={held}, asked={})",
                    a.address.version
                )));
            }
            ids.push(id);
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
        self.may_write("mint", &recs)?;
        for m in atoms {
            self.blobs.put(&m.payload)?;
        }
        self.local.apply(&recs, &[])?;
        self.rebuild(recs);
        Ok(ids)
    }

    /// Refuses a write into a bucket the load refused, and every write while
    /// a withdrawal bucket is refused.
    fn may_write(&self, what: &str, recs: &[Record]) -> Result<(), OmError> {
        if let Some((_, b)) = self.refused.iter().find(|(t, _)| *t == Table::Withdrawal) {
            return Err(OmError::Refused(format!(
                "om-mind {what}: withdrawal bucket {b} is refused, so which runs are withdrawn is \
                 not known; withdraw that run again under the same receipt, or open with a home \
                 that holds its withdrawal"
            )));
        }
        for r in recs {
            let at = (r.table(), bucket_of(&r.id()));
            if self.refused.contains(&at) {
                return Err(OmError::Refused(format!(
                    "om-mind {what}: {} bucket {} is refused; nothing is written into it. Open \
                     with a home that holds its rows, or withdraw the run of its damaged row \
                     (record={})",
                    at.0.name(),
                    at.1,
                    r.id()
                )));
            }
        }
        Ok(())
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
            let id = link.id();
            let held = self
                .view
                .out_links(&link.from)
                .iter()
                .find(|l| l.id() == id);
            if let Some(held) = held.filter(|h| h.version > link.version) {
                return Err(OmError::Invalid(format!(
                    "om-mind link: the mind holds a higher version of this link (link={id}, \
                     held={}, asked={})",
                    held.version, link.version
                )));
            }
            ids.push(id);
        }
        let recs: Vec<Record> = links.iter().map(|l| Record::Link(*l)).collect();
        self.may_write("link", &recs)?;
        self.local.apply(&recs, &[])?;
        self.rebuild(recs);
        Ok(ids)
    }

    /// Withdraws everything `w.run` put in the mind, and erases the payload
    /// files no other served atom names (none while an atom bucket is
    /// refused: a damaged row no longer says which payload is its own). A
    /// refused bucket whose damage the withdrawal took away is served again.
    /// Returns how many records were removed from the local copy.
    pub fn withdraw(&mut self, w: Withdrawal) -> Result<usize, OmError> {
        let n = withdraw::withdraw(&self.local, &w, &self.dir)?;
        let held = load(&self.local)?;
        self.refused = held.refused_set();
        self.view = MindView::build(held.records);
        withdraw::finish_erasures(&self.dir, &self.blobs, &self.refused, &self.view)?;
        Ok(n)
    }

    /// The payload bytes of `atom`, read from its file and checked against
    /// its digest (rule 4: hashes authorize).
    pub fn payload(&self, atom: &Atom) -> Result<Vec<u8>, OmError> {
        if !self.blobs.holds(&atom.payload) {
            return Err(OmError::Refused(format!(
                "om-mind payload: atom {} has no payload file in this copy; a home holds rows \
                 only (path={})",
                atom.id(),
                self.blobs.path(&atom.payload).display()
            )));
        }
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
}
