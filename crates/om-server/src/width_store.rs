//! The file that carries measured width costs from one run to the next
//! (packet INT-4, `--width-costs FILE`): an `om_intel::CalibrationStore`,
//! read when the backend starts and merged into when its run is written.
//!
//! Provenance: written in this repository (2026-12-22, packet INT-4).
//!
//! The file is replaced whole: a temporary file beside it, synced, renamed
//! over it, the directory synced. A killed process loses its own
//! measurements and leaves the file as it was. Two servers on one file do
//! not corrupt it, but the one that writes last may drop what the other
//! merged in between its read and its rename: there is no lock.

use om_drive::width::{width_candidates, WidthSeeds};
use om_drive::{RunRecord, SchedPolicy};
use om_engine_ir::substrate::{AcceleratorArch, Substrate};
use om_intel::kernels::Registry;
use om_intel::{CalibrationStore, DeviceFingerprint, EngineDigest, WeightsDigest, WidthRecord};
use om_ir::OmError;
use om_sched::policy::WidthCost;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// The most steps a stored cost counts for when a run is merged into it. A
/// run of this many measured steps or more at a width therefore makes up at
/// least half of what is stored, however long the history.
const WIDTH_HISTORY: u32 = 64;

/// The accelerator arch probe's answer (`om_engine_sys::describe_accelerator_arch`).
pub type ArchAnswer = Result<Option<AcceleratorArch>, OmError>;

/// A width-cost file and what it must be filed under.
#[derive(Clone, Debug)]
pub struct WidthFile {
    path: PathBuf,
    fingerprint: DeviceFingerprint,
    engine: EngineDigest,
    model: WeightsDigest,
    registry: Registry<'static>,
}

fn refuse(what: &str, path: &Path, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "server.width_costs: {what} (path={}, {detail})",
        path.display()
    ))
}

impl WidthFile {
    /// The key of this machine, engine build, model and kernel registry.
    /// `arch` is `None` on the CPU reference executor and the probe's answer
    /// on a device, which must name an architecture. Refused by name: a
    /// scheduler policy without widths, and a path whose directory does not
    /// exist (the run's measurements would be lost at its end).
    pub fn new(
        path: &Path,
        sched_policy: SchedPolicy,
        substrate: &Substrate,
        arch: Option<&ArchAnswer>,
        weights_digest: [u8; 32],
    ) -> Result<WidthFile, OmError> {
        if sched_policy != SchedPolicy::FcfsLaneWidth {
            return Err(refuse(
                "width costs are read and written by the width policy only",
                path,
                format!(
                    "sched_policy={}, need={}",
                    sched_policy.name(),
                    SchedPolicy::FcfsLaneWidth.name()
                ),
            ));
        }
        let arch = match arch {
            None => None,
            Some(Ok(Some(a))) => Some(a),
            Some(Ok(None)) => {
                return Err(refuse(
                    "the arch probe reports no device to file the costs under",
                    path,
                    "arch=none",
                ))
            }
            Some(Err(e)) => {
                return Err(refuse(
                    "the arch probe did not answer",
                    path,
                    format!("cause=\"{e}\""),
                ))
            }
        };
        let dir = parent(path);
        if !dir.is_dir() {
            return Err(refuse(
                "the file's directory does not exist",
                path,
                format!("directory={}", dir.display()),
            ));
        }
        Ok(WidthFile {
            path: path.to_path_buf(),
            fingerprint: DeviceFingerprint::of(substrate, arch)?,
            engine: EngineDigest::of(om_engine_sys::ENGINE_BUILD)?,
            model: WeightsDigest(weights_digest),
            registry: Registry::shipped()?,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The store in the file; an empty one when there is no file. Refused by
    /// name: a file that cannot be read, one longer than the largest store of
    /// this registry (`CalibrationStore::max_len`, read one byte past it and no
    /// further), or one that is not a store under this key
    /// (`CalibrationStore::decode_for`).
    fn load(&self) -> Result<CalibrationStore, OmError> {
        let max = CalibrationStore::max_len(&self.registry);
        let bytes = match File::open(&self.path).and_then(|f| read_at_most(f, max as u64)) {
            Ok(Some(b)) => b,
            Ok(None) => {
                return Err(refuse(
                    "the file is longer than the largest store; it is left as it is",
                    &self.path,
                    format!("max_bytes={max}"),
                ))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(CalibrationStore::new(
                    self.fingerprint,
                    self.engine,
                    self.model,
                    &self.registry,
                ))
            }
            Err(e) => {
                return Err(refuse(
                    "cannot read the file",
                    &self.path,
                    format!("error=\"{e}\""),
                ))
            }
        };
        CalibrationStore::decode_for(
            &bytes,
            self.fingerprint,
            self.engine,
            self.model,
            &self.registry,
        )
        .map_err(|e| {
            refuse(
                "the file is not a store of this run; it is left as it is",
                &self.path,
                format!("cause=\"{e}\""),
            )
        })
    }

    /// What a run at `max_running` starts from: the stored widths that are
    /// among its candidates. `None` when none is.
    pub fn seeds(&self, max_running: u32) -> Result<Option<WidthSeeds>, OmError> {
        let store = self.load()?;
        let candidates = width_candidates(max_running);
        let costs: std::collections::BTreeMap<u32, u64> = store
            .widths()
            .filter(|w| candidates.contains(&w.width))
            .map(|w| (w.width, w.ns_per_row))
            .collect();
        Ok((!costs.is_empty()).then(|| WidthSeeds {
            source: store.key().digest(),
            costs,
        }))
    }

    /// Merges what a written run measured (`om_drive::run::width_costs`,
    /// from its logged step results) into the file, read again so that what
    /// was written since the start is kept. Returns the widths measured; a
    /// run that measured none leaves the file alone.
    pub fn merge_run(&self, record: &RunRecord) -> Result<usize, OmError> {
        let measured = om_drive::run::width_costs(&record.dir, &record.manifest)?;
        if measured.is_empty() {
            return Ok(0);
        }
        let mut store = self.load()?;
        for cost in &measured {
            let old = store.widths().find(|w| w.width == cost.rows).copied();
            store.insert_width(merged(old, cost))?;
        }
        replace(&self.path, &store.encode())?;
        Ok(measured.len())
    }
}

/// The mean over the stored steps, at most [`WIDTH_HISTORY`] of them, and
/// the run's, rounded down. `run.count` is at least 1.
fn merged(old: Option<WidthRecord>, run: &WidthCost) -> WidthRecord {
    let (old_ns, old_n) = old.map_or((0, 0), |o| (o.ns_per_row, o.samples.min(WIDTH_HISTORY)));
    let run_n = u32::try_from(run.count).unwrap_or(u32::MAX);
    // Below 2^64 * 2^33: no overflow in u128.
    let total = u128::from(old_n) + u128::from(run_n);
    let sum = u128::from(old_ns) * u128::from(old_n)
        + u128::from(run.mean_ns_per_row) * u128::from(run_n);
    WidthRecord {
        width: run.rows,
        // A mean of two u64 values is one.
        ns_per_row: (sum / total) as u64,
        samples: old_n.saturating_add(run_n).min(WIDTH_HISTORY),
    }
}

/// The bytes of `from`, or `None` when it holds more than `max`: read up to
/// one byte past `max`, never to the end.
fn read_at_most(from: impl Read, max: u64) -> std::io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    from.take(max + 1).read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= max).then_some(bytes))
}

fn parent(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Replaces the file atomically.
fn replace(path: &Path, bytes: &[u8]) -> Result<(), OmError> {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".tmp-{}", std::process::id()));
    let tmp = PathBuf::from(name);
    let write = || -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, path)?;
        File::open(parent(path))?.sync_all()
    };
    write().map_err(|e| refuse("cannot replace the file", path, format!("error=\"{e}\"")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_intel::{CalibrationRecord, MAX_WIDTH};

    /// A directory of its own, removed on drop.
    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("om-width-{name}-{}", std::process::id()));
            fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn open(
        path: &Path,
        policy: SchedPolicy,
        arch: Option<&ArchAnswer>,
        weights: u8,
    ) -> Result<WidthFile, OmError> {
        let substrate = om_engine_sys::describe().unwrap();
        WidthFile::new(path, policy, &substrate, arch, [weights; 32])
    }

    fn file(path: &Path, weights: u8) -> WidthFile {
        open(path, SchedPolicy::FcfsLaneWidth, None, weights).unwrap()
    }

    fn says<T: std::fmt::Debug>(r: Result<T, OmError>, what: &str) {
        let e = r.unwrap_err().to_string();
        assert!(
            e.starts_with("server.width_costs") || e.contains("server.width_costs"),
            "{e}"
        );
        assert!(e.contains(what), "{e}");
    }

    /// The flag without the width policy, a device the probe cannot name and
    /// a missing directory are each refused by name.
    #[test]
    fn what_cannot_be_filed_is_refused() {
        let d = Dir::new("refused");
        let p = d.0.join("w");
        says(
            open(&p, SchedPolicy::FcfsLane, None, 1),
            "by the width policy only",
        );
        says(
            open(&p, SchedPolicy::FcfsLaneWidth, Some(&Ok(None)), 1),
            "reports no device",
        );
        let failed: ArchAnswer = Err(OmError::Refused("probe-said-no".into()));
        says(
            open(&p, SchedPolicy::FcfsLaneWidth, Some(&failed), 1),
            "probe-said-no",
        );
        let gone = d.0.join("no-such").join("w");
        says(
            open(&gone, SchedPolicy::FcfsLaneWidth, None, 1),
            "directory does not exist",
        );
    }

    /// No file is an empty store. A file under another key, or one that is
    /// not a store, is refused and left as it is, at the start and at the
    /// merge.
    #[test]
    fn another_or_corrupt_file_is_refused_and_left_alone() {
        let d = Dir::new("corrupt");
        let p = d.0.join("w");
        let ours = file(&p, 1);
        assert_eq!(ours.seeds(4).unwrap(), None);
        assert!(!p.exists());
        // Only "no such file" is an empty store; a bare name is in this folder.
        says(file(&d.0, 1).seeds(4), "cannot read the file");
        file(Path::new("bare-name"), 1);

        let mut other = file(&p, 2).load().unwrap();
        other.insert_width(merged(None, &run(1, 10, 1))).unwrap();
        let mut broken = ours.load().unwrap().encode();
        broken[0] ^= 1;
        for bytes in [other.encode(), broken, Vec::new(), b"{}".to_vec()] {
            fs::write(&p, &bytes).unwrap();
            says(ours.seeds(4), "it is left as it is");
            says(ours.load(), "it is left as it is");
            assert_eq!(fs::read(&p).unwrap(), bytes);
        }
    }

    /// The largest store there is loads. One byte more is refused by name at
    /// the start and at the merge, and so is a terabyte, which no machine here
    /// could hold: the file is not read to its end.
    #[test]
    fn a_file_longer_than_the_largest_store_is_refused_unread() {
        let d = Dir::new("long");
        let p = d.0.join("w");
        let ours = file(&p, 1);
        let max = CalibrationStore::max_len(&ours.registry);

        let mut full = ours.load().unwrap();
        for (operation, band, variant) in CalibrationStore::sites(&ours.registry) {
            let record = CalibrationRecord {
                operation,
                band,
                variant,
                ns_per_row: 1,
                samples: 1,
                at_step: 0,
            };
            full.insert(&ours.registry, record).unwrap();
        }
        for width in 1..=MAX_WIDTH {
            full.insert_width(merged(None, &run(width, 1, 1))).unwrap();
        }
        let bytes = full.encode();
        assert_eq!(bytes.len(), max);
        fs::write(&p, &bytes).unwrap();
        assert_eq!(ours.load().unwrap(), full);

        for len in [max as u64 + 1, 1 << 40] {
            // Holes past the store's bytes: no disk is taken.
            let f = fs::OpenOptions::new().write(true).open(&p).unwrap();
            f.set_len(len).unwrap();
            let e = ours.load().unwrap_err().to_string();
            assert!(e.contains("longer than the largest store"), "{e}");
            assert!(e.contains(&format!("path={}, max_bytes={max}", p.display())));
            says(ours.seeds(4), "longer than the largest store");
            assert_eq!(fs::metadata(&p).unwrap().len(), len);
        }
    }

    /// The reader takes one byte past the limit and no more.
    #[test]
    fn the_reader_stops_one_byte_past_the_limit() {
        for (held, want) in [(9u64, Some(9)), (10, Some(10)), (11, None), (99, None)] {
            let mut left = std::io::repeat(7).take(held);
            let got = read_at_most(&mut left, 10).unwrap();
            assert_eq!(got.map(|b| b.len()), want, "{held}");
            assert_eq!(left.limit(), held.saturating_sub(11), "{held}");
        }
    }

    /// Seeds are the stored widths among the run's candidates; none matching
    /// is an unseeded run.
    #[test]
    fn seeds_are_the_candidates_the_file_holds() {
        let d = Dir::new("seeds");
        let p = d.0.join("w");
        let ours = file(&p, 1);
        let mut store = ours.load().unwrap();
        for (w, ns) in [(1, 11), (3, 33), (8, 88)] {
            store.insert_width(merged(None, &run(w, ns, 1))).unwrap();
        }
        replace(&p, &store.encode()).unwrap();
        let seeds = ours.seeds(4).unwrap().unwrap();
        assert_eq!(seeds.costs.into_iter().collect::<Vec<_>>(), [(1, 11)]);
        assert_eq!(seeds.source, store.key().digest());
        let seeds = ours.seeds(8).unwrap().unwrap();
        assert_eq!(
            seeds.costs.into_iter().collect::<Vec<_>>(),
            [(1, 11), (8, 88)]
        );

        let mut only_three = file(&d.0.join("x"), 1).load().unwrap();
        only_three
            .insert_width(merged(None, &run(3, 33, 1)))
            .unwrap();
        replace(&p, &only_three.encode()).unwrap();
        assert_eq!(ours.seeds(8).unwrap(), None);
        // Nothing but the file is left beside it.
        assert_eq!(fs::read_dir(&d.0).unwrap().count(), 1);
    }

    fn run(width: u32, mean: u64, count: u64) -> WidthCost {
        WidthCost {
            rows: width,
            count,
            mean_ns_per_row: mean,
        }
    }

    fn old(ns: u64, samples: u32) -> Option<WidthRecord> {
        Some(WidthRecord {
            width: 2,
            ns_per_row: ns,
            samples,
        })
    }

    /// The merge: a mean by steps, the stored side capped at the history, so
    /// a long history cannot hold a changed machine back; no overflow at the
    /// largest values.
    #[test]
    fn merge_weighs_the_history_at_most_its_bound() {
        let m = merged(None, &run(2, 700, 3));
        assert_eq!((m.width, m.ns_per_row, m.samples), (2, 700, 3));
        let m = merged(old(100, 3), &run(2, 500, 1));
        assert_eq!((m.ns_per_row, m.samples), (200, 4));
        // A million stored steps count as 64: 64 new steps are half.
        let m = merged(old(100, 1_000_000), &run(2, 300, 64));
        assert_eq!((m.ns_per_row, m.samples), (200, WIDTH_HISTORY));
        let m = merged(old(u64::MAX, u32::MAX), &run(2, u64::MAX, u64::MAX));
        assert_eq!((m.ns_per_row, m.samples), (u64::MAX, WIDTH_HISTORY));
        // Rounded down.
        assert_eq!(merged(old(1, 1), &run(2, 2, 1)).ns_per_row, 1);
    }
}
