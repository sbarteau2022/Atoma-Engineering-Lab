//! Owner-only HyperCore timing history. No input to dispatch or replay.
//! Provenance: written in this repository for HyperCore, 2027-01-02.

use om_drive::hypercore::{Snapshot, Watch};
use om_engine_ir::{
    ids::{BandId, Phase},
    kernel::Band,
};
use om_ir::digest::Digest32;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{mpsc, Arc},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const TTL: u64 = 7 * 86400;
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct Row {
    width: u32,
    band: u16,
    samples: usize,
    observations: u64,
    mean_ns_per_token: u64,
    p99_gap_ns: Option<u64>,
    saved_unix_s: u64,
}
type Rows = BTreeMap<(u32, u16), Row>;

#[derive(Clone, Default)]
pub(crate) struct Prior(Arc<Rows>);
impl Prior {
    pub fn matching(&self, s: Snapshot) -> Option<Row> {
        self.0
            .get(&(s.width, s.band.id().0))
            .copied()
            .filter(|r| r.fresh(now()))
    }
}
impl Row {
    fn fresh(self, time: u64) -> bool {
        time.checked_sub(self.saved_unix_s)
            .is_some_and(|age| age < TTL)
    }
}

// A short session cannot replace a complete baseline. Preserve the original
// timestamp so a route that never fills again still expires.
fn retain_window(rows: &mut Rows, row: Row) -> bool {
    let key = (row.width, row.band);
    if rows
        .get(&key)
        .is_some_and(|old| old.fresh(row.saved_unix_s) && old.samples > row.samples)
    {
        return false;
    }
    rows.insert(key, row) != Some(row)
}

fn decode(bytes: &[u8], key: Digest32, time: u64) -> Option<Rows> {
    let (digest, data) = bytes.split_at_checked(32)?;
    if digest
        != Sha256::new()
            .chain_update(key.0)
            .chain_update(data)
            .finalize()
            .as_slice()
    {
        return None;
    }
    let rows: Vec<Row> = serde_json::from_slice(data).ok()?;
    let mut out = Rows::new();
    if rows.len() > 264 {
        return None;
    }
    for r in rows {
        let band = Band::from_id(BandId(r.band)).ok()?;
        if !(1..=8).contains(&r.width)
            || band.phase() != Phase::Decode
            || r.samples == 0
            || r.samples as u64 != r.observations.min(128)
            || r.p99_gap_ns.is_some() != (r.samples == 128)
            || r.p99_gap_ns == Some(0)
            || out.insert((r.width, r.band), r).is_some()
        {
            return None;
        }
    }
    out.retain(|_, r| r.fresh(time));
    Some(out)
}

fn save(file: &Path, key: Digest32, rows: &Rows) -> std::io::Result<()> {
    let data = serde_json::to_vec(&rows.values().collect::<Vec<_>>())?;
    let mut bytes = Sha256::new()
        .chain_update(key.0)
        .chain_update(&data)
        .finalize()
        .to_vec();
    bytes.extend(data);
    let tmp = file.with_extension(format!(
        "{}.tmp",
        Digest32(om_private::random_32().map_err(std::io::Error::other)?)
    ));
    om_private::write_new_own(&tmp, &bytes)?;
    fs::rename(&tmp, file).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    om_private::sync_parent(file)
}

pub(crate) struct Writer(mpsc::Sender<()>, thread::JoinHandle<()>);
impl Writer {
    pub fn start(
        watch: Watch,
        identity: Digest32,
        activation: Digest32,
        prior: &mut Prior,
    ) -> Option<Self> {
        let dir = PathBuf::from(std::env::var_os("OM_HYPERCORE_DIR")?);
        let key = Digest32(
            Sha256::new()
                .chain_update(b"hypercore-v1")
                .chain_update(identity.0)
                .chain_update(activation.0)
                .finalize()
                .into(),
        );
        match Self::open(&dir, key, watch) {
            Ok((writer, history)) => {
                *prior = history;
                Some(writer)
            }
            Err(e) => {
                eprintln!("HyperCore history disabled: {e}");
                None
            }
        }
    }
    fn open(dir: &Path, key: Digest32, watch: Watch) -> Result<(Self, Prior), String> {
        if om_private::would_keep(dir)? != om_private::Kept::Stood {
            return Err("need a private existing directory".into());
        }
        let file = dir.join(format!("{key}.hc"));
        let (lock, _) = om_private::append_own(&file.with_extension("lock"))?;
        lock.try_lock().map_err(|e| e.to_string())?;
        let mut rows = match file.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Rows::new(),
            _ => decode(&om_private::read_own(&file, 65536)?, key, now()).ok_or("invalid cache")?,
        };
        let prior = Prior(Arc::new(rows.clone()));
        watch.track_routes();
        let (send, recv) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("hypercore".into())
            .spawn(move || {
                let _lock = lock;
                let mut last = Vec::new();
                // Retry the same dirty data on failure. Never renew its TTL
                // just because the filesystem became writable again.
                let mut dirty = false;
                loop {
                    let stop = !matches!(
                        recv.recv_timeout(Duration::from_secs(5)),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    );
                    let live = watch.history();
                    if live != last {
                        let time = now();
                        for s in &live {
                            if last.contains(s) {
                                continue;
                            }
                            let row = Row {
                                width: s.width,
                                band: s.band.id().0,
                                samples: s.samples,
                                observations: s.observations,
                                mean_ns_per_token: s.mean_token_ns,
                                p99_gap_ns: (s.p99_gap_ns > 0).then_some(s.p99_gap_ns),
                                saved_unix_s: time,
                            };
                            dirty |= retain_window(&mut rows, row);
                        }
                        last = live;
                    }
                    if dirty {
                        let time = now();
                        rows.retain(|_, r| r.fresh(time));
                        match save(&file, key, &rows) {
                            Ok(()) => dirty = false,
                            Err(e) => eprintln!("HyperCore checkpoint failed: {e}"),
                        }
                    }
                    if stop {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok((Self(send, worker), prior))
    }
    pub fn finish(self) {
        let _ = self.0.send(());
        if self.1.join().is_err() {
            eprintln!("HyperCore writer stopped unexpectedly")
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/history.rs"]
mod tests;
