//! The energy log: what the machine's own energy counters read while a run
//! went on, beside the record of the run.
//!
//! Provenance: written in this repository (2026-12-28, packet ENERGY-1,
//! ONE_MIND.md §8.4.80). The chained frame is the one of `om-times`. No
//! source file is carried.
//!
//! # What is read
//!
//! Only counters the hardware keeps itself, never a power reading multiplied
//! by a time (that would be an estimate):
//!
//! | Source | Where | Unit | Wraps |
//! |---|---|---|---|
//! | `rapl` | `/sys/class/powercap/intel-rapl:N/energy_uj`, one for each CPU package (the zones `intel-rapl:N:M` inside a package are not read, so nothing is counted twice) | µJ | at `max_energy_range_uj` |
//! | `nvidia` | `nvidia-smi --query-gpu=index,name,total_energy_consumption`, one for each GPU | mJ, kept as µJ | no (a reload of the driver sets it back, which is refused) |
//!
//! What cannot be read is named in the log's header with the reason: no
//! counter on this kernel, a counter only root may read, no `nvidia-smi`, a
//! GPU that does not support the count, and macOS, which keeps no counter a
//! user may read. A run on such a machine has a log with no source, and its
//! energy is absent with those reasons, never zero.
//!
//! # What the numbers cover, and what they do not
//!
//! - **The whole package or GPU**, not the run alone: whatever else the
//!   machine did in the window is in the reading. No idle window is taken
//!   away (PR-RECALL-1's "less an idle window" is a measurement of its own).
//! - **This machine only.** A model served by a provider over the network
//!   uses energy on the provider's machines; no provider reports it, and the
//!   report says so.
//! - **A RAPL package counter is the package's**: on most CPUs it does not
//!   hold DRAM, and it never holds the disk, the fans or the power supply.
//!
//! # The clock and the sampling
//!
//! [`Recorder`] reads every counter when it starts, every `period` after
//! that on a thread of its own, and when it stops. `at` is nanoseconds since
//! the log was opened, on the process's monotonic clock. A RAPL counter is
//! read often enough that it cannot wrap twice between two readings: the
//! smallest range seen is 65,532 J (Intel's `max_energy_range_uj` on client
//! parts), which at the default period of five seconds would need 13 kW.
//!
//! # Encoding
//!
//! Integers are little endian.
//!
//! ```text
//! log     = header frame*
//! header  = "om-energy-log" (13 bytes) version:u16 (=1) beside:32 unix_ms:u64
//!           n:u16 source*  m:u16 missing*
//! source  = kind:u8 (1 rapl, 2 nvidia) range:u64 (µJ, 0 = no wrap) len:u16 name
//! missing = len:u16 text
//! frame   = len:u32 body digest:32
//! body    = seq:u64 (1, 2, ...) prev:32 at:u64 kind:u8 fields
//! digest  = SHA-256( "om-energy-frame-v1" 0x00 || body )
//! prev    = the digest of the frame before; of the first, SHA-256(header)
//! kinds   = 1 reading  value*n      value = 0x01 len:u16 why | 0x02 µJ:u64
//!           2 closed
//! ```
//!
//! `beside` is the digest of what the log stands beside: the plan of the
//! harness's run.
//!
//! # Stated limits
//!
//! - **No key.** The chain shows an edit only against a head kept elsewhere.
//! - **Written, not synced, frame by frame**; [`Recorder::stop`] syncs.
//! - **No text of a run.** A source's name is the hardware's (`package-0`,
//!   `Tesla T4`); a reason is the machine's error.

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The file's name in a run folder.
pub const FILE_ENERGY: &str = "energy.log";
const MAGIC: &[u8; 13] = b"om-energy-log";
const VERSION: u16 = 1;
const FRAME_DOMAIN: &[u8] = b"om-energy-frame-v1";
/// `seq`, `prev`, `at` and the kind.
const BODY_MIN: usize = 8 + 32 + 8 + 1;
/// The most sources one log names.
pub const MAX_SOURCES: usize = 256;
const MAX_TEXT: usize = 512;
const MAX_BODY: usize = BODY_MIN + MAX_SOURCES * (3 + MAX_TEXT);
/// How often [`Recorder`] reads the counters between its first and last
/// reading.
pub const PERIOD: Duration = Duration::from_secs(5);
/// The `nvidia-smi` field that holds a GPU's own energy count, in mJ since
/// the driver was loaded (NVML's `nvmlDeviceGetTotalEnergyConsumption`).
pub const NVIDIA_FIELD: &str = "total_energy_consumption";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("energy: {what} ({detail})"))
}

fn sha(parts: &[&[u8]]) -> Digest32 {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    Digest32(h.finalize().into())
}

fn clip(text: &str) -> String {
    let mut end = text.len().min(MAX_TEXT);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// Where a counter is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A CPU package's RAPL counter in the kernel's powercap tree.
    Rapl,
    /// An NVIDIA GPU's own count, read through `nvidia-smi`.
    Nvidia,
}

impl Kind {
    pub fn word(self) -> &'static str {
        match self {
            Kind::Rapl => "rapl",
            Kind::Nvidia => "nvidia",
        }
    }
    fn tag(self) -> u8 {
        match self {
            Kind::Rapl => 1,
            Kind::Nvidia => 2,
        }
    }
}

/// One counter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub kind: Kind,
    /// The hardware's own name, with where it is: `intel-rapl:0 package-0`,
    /// `gpu 0 Tesla T4`.
    pub name: String,
    /// The value after which the counter starts again from 0, in µJ; 0 for a
    /// counter that does not wrap.
    pub range: u64,
    /// The RAPL zone's directory or the GPU's index.
    at: Place,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    Zone(PathBuf),
    Gpu(String),
    Read,
}

/// What one reading of one counter gave.
pub type Value = Result<u64, String>;

/// Where the counters are looked for. [`Probe::machine`] is this machine;
/// tests point it at a tree of their own.
#[derive(Clone, Debug)]
pub struct Probe {
    /// The directory that stands for `/`: the powercap tree is under
    /// `sys/class/powercap`.
    pub root: PathBuf,
    /// The `nvidia-smi` to run, or `None` to look for no GPU.
    pub nvidia_smi: Option<PathBuf>,
}

impl Probe {
    /// This machine: `/` and the `nvidia-smi` on `PATH`.
    pub fn machine() -> Probe {
        Probe {
            root: PathBuf::from("/"),
            nvidia_smi: Some(PathBuf::from("nvidia-smi")),
        }
    }

    /// The counters this machine has, and the reasons for those it lacks.
    pub fn discover(&self) -> (Vec<Source>, Vec<String>) {
        let (mut sources, mut missing) = (Vec::new(), Vec::new());
        if cfg!(target_os = "macos") {
            missing.push(
                "macOS keeps no energy counter a user may read (powermetrics needs root)".into(),
            );
        }
        self.rapl(&mut sources, &mut missing);
        self.nvidia(&mut sources, &mut missing);
        (sources, missing)
    }

    fn rapl(&self, sources: &mut Vec<Source>, missing: &mut Vec<String>) {
        let tree = self.root.join("sys/class/powercap");
        let entries = match std::fs::read_dir(&tree) {
            Ok(e) => e,
            Err(e) => {
                missing.push(clip(&format!(
                    "rapl: no powercap tree at {} ({e})",
                    tree.display()
                )));
                return;
            }
        };
        let mut zones: Vec<(u64, PathBuf, String)> = Vec::new();
        for entry in entries.flatten() {
            let file = entry.file_name().to_string_lossy().into_owned();
            // A package zone: `intel-rapl:N`. Its sub-zones (`intel-rapl:N:M`)
            // are parts of it and are not read.
            let Some(n) = file.strip_prefix("intel-rapl:") else {
                continue;
            };
            if let Ok(n) = n.parse::<u64>() {
                zones.push((n, entry.path(), file));
            }
        }
        if zones.is_empty() {
            missing.push(clip(&format!(
                "rapl: no package zone (intel-rapl:N) under {}",
                tree.display()
            )));
        }
        zones.sort();
        for (_, dir, file) in zones {
            let text = |f: &str| std::fs::read_to_string(dir.join(f)).map(|s| s.trim().to_string());
            let first = match text("energy_uj") {
                Ok(t) => t
                    .parse::<u64>()
                    .map_err(|e| format!("energy_uj is {t:?} ({e})")),
                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => Err(format!(
                    "energy_uj may be read by root only on this kernel ({e})"
                )),
                Err(e) => Err(format!("energy_uj cannot be read ({e})")),
            };
            let range = text("max_energy_range_uj")
                .map_err(|e| format!("max_energy_range_uj cannot be read ({e})"))
                .and_then(|t| {
                    t.parse::<u64>()
                        .map_err(|e| format!("max_energy_range_uj is {t:?} ({e})"))
                });
            match (first, range) {
                (Ok(_), Ok(range)) if range > 0 => sources.push(Source {
                    kind: Kind::Rapl,
                    name: clip(&format!(
                        "{file} {}",
                        text("name").unwrap_or_else(|_| "package".into())
                    )),
                    range,
                    at: Place::Zone(dir),
                }),
                (Ok(_), Ok(_)) => missing.push(format!("rapl: {file}: max_energy_range_uj is 0")),
                (Err(why), _) | (_, Err(why)) => {
                    missing.push(clip(&format!("rapl: {file}: {why}")))
                }
            }
        }
    }

    fn nvidia(&self, sources: &mut Vec<Source>, missing: &mut Vec<String>) {
        let Some(program) = &self.nvidia_smi else {
            return;
        };
        match query_nvidia(program) {
            Err(why) => missing.push(clip(&format!("nvidia: {why}"))),
            Ok(gpus) => {
                for (index, name, value) in gpus {
                    match value {
                        Ok(_) => sources.push(Source {
                            kind: Kind::Nvidia,
                            name: clip(&format!("gpu {index} {name}")),
                            range: 0,
                            at: Place::Gpu(index),
                        }),
                        Err(why) => {
                            missing.push(clip(&format!("nvidia: gpu {index} {name}: {why}")))
                        }
                    }
                }
            }
        }
    }

    /// One reading of each source, in their order.
    pub fn read(&self, sources: &[Source]) -> Vec<Value> {
        let gpus = sources
            .iter()
            .any(|s| s.kind == Kind::Nvidia)
            .then(|| match &self.nvidia_smi {
                Some(p) => query_nvidia(p),
                None => Err("no nvidia-smi was given".into()),
            });
        sources
            .iter()
            .map(|s| match &s.at {
                Place::Zone(dir) => {
                    let path = dir.join("energy_uj");
                    std::fs::read_to_string(&path)
                        .map_err(|e| clip(&format!("energy_uj cannot be read ({e})")))
                        .and_then(|t| {
                            let t = t.trim();
                            t.parse::<u64>()
                                .map_err(|e| clip(&format!("energy_uj is {t:?} ({e})")))
                        })
                }
                Place::Gpu(index) => match &gpus {
                    Some(Ok(all)) => all
                        .iter()
                        .find(|(i, _, _)| i == index)
                        .map(|(_, _, v)| v.clone())
                        .unwrap_or_else(|| Err(format!("gpu {index} is no longer listed"))),
                    Some(Err(why)) => Err(why.clone()),
                    None => Err("no gpu reading was taken".into()),
                },
                Place::Read => Err("a source read back from a log is not read again".into()),
            })
            .collect()
    }
}

/// Runs `nvidia-smi` once: each GPU's index, name and count in µJ.
fn query_nvidia(program: &Path) -> Result<Vec<(String, String, Value)>, String> {
    let out = Command::new(program)
        .arg(format!("--query-gpu=index,name,{NVIDIA_FIELD}"))
        .arg("--format=csv,noheader,nounits")
        .output()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => format!("no {} on this machine", program.display()),
            _ => format!("{} cannot be run ({e})", program.display()),
        })?;
    let said = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let first = err
            .lines()
            .chain(said.lines())
            .find(|l| !l.trim().is_empty());
        return Err(format!(
            "{} refused the query ({}): {}",
            program.display(),
            out.status,
            first.unwrap_or("no message").trim()
        ));
    }
    parse_nvidia(&said)
}

/// Reads `nvidia-smi`'s lines `index, name, mJ`. A GPU that does not keep
/// the count says `[N/A]` or `[Not Supported]`: its value is that reason.
pub fn parse_nvidia(text: &str) -> Result<Vec<(String, String, Value)>, String> {
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut parts = line.split(',').map(str::trim);
        let (Some(index), Some(value)) = (parts.next(), parts.next_back()) else {
            return Err(format!("a line of nvidia-smi has no fields: {line:?}"));
        };
        let name: Vec<&str> = parts.collect();
        if name.is_empty() || index.parse::<u32>().is_err() {
            return Err(format!(
                "a line of nvidia-smi is not index, name, count: {line:?}"
            ));
        }
        let value = match value.parse::<u64>() {
            Ok(mj) => mj
                .checked_mul(1000)
                .ok_or_else(|| format!("the count {mj} mJ is too large")),
            Err(_) => Err(format!("the GPU gives no count: {value}")),
        };
        out.push((index.to_string(), name.join(","), value));
    }
    if out.is_empty() {
        return Err("nvidia-smi listed no GPU".into());
    }
    Ok(out)
}

/// One frame as read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum What {
    Reading(Vec<Value>),
    Closed,
}

/// An energy log as read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Energy {
    pub beside: Digest32,
    pub unix_ms: u64,
    pub sources: Vec<Source>,
    /// The counters this machine lacked, each with the reason.
    pub missing: Vec<String>,
    /// `(at, the reading of each source)` in order.
    pub readings: Vec<(u64, Vec<Value>)>,
    pub head: Digest32,
    pub closed: bool,
    /// Bytes of a last frame cut short (what a kill leaves), dropped.
    pub torn: usize,
}

impl Energy {
    /// The µJ source `i` used from the first reading to the last. Absent,
    /// with the reason, when one reading of it is missing, when a counter that
    /// does not wrap goes back, when there are fewer than two readings, or
    /// when the log did not close (the run's last stretch was not read).
    pub fn used(&self, i: usize) -> Result<u64, String> {
        let s = self
            .sources
            .get(i)
            .ok_or_else(|| format!("the log has no source {i}"))?;
        if !self.closed {
            return Err("the energy log did not close: the run's last stretch was not read".into());
        }
        if self.readings.len() < 2 {
            return Err("fewer than two readings were taken".into());
        }
        let mut total = 0u64;
        let mut prev: Option<u64> = None;
        for (at, values) in &self.readings {
            let now = match &values[i] {
                Ok(v) => *v,
                Err(why) => {
                    return Err(format!(
                        "{}: the reading at {at} ns was not had ({why})",
                        s.name
                    ))
                }
            };
            if let Some(p) = prev {
                let step = if now >= p {
                    now - p
                } else if s.range > 0 && p <= s.range {
                    // Wrapped once: from p up to the range, then from 0 to now.
                    (s.range - p) + now
                } else {
                    return Err(format!(
                        "{}: the counter went back at {at} ns ({p} to {now} µJ): the driver was reloaded",
                        s.name
                    ));
                };
                total = total
                    .checked_add(step)
                    .ok_or_else(|| format!("{}: the sum is too large", s.name))?;
            }
            prev = Some(now);
        }
        Ok(total)
    }

    /// The µJ every source used, summed; absent if one of them is, or if the
    /// machine had none (with the reasons it had none).
    pub fn total(&self) -> Result<u64, String> {
        if self.sources.is_empty() {
            return Err(if self.missing.is_empty() {
                "this machine has no energy counter".into()
            } else {
                format!(
                    "this machine has no energy counter it can read: {}",
                    self.missing.join("; ")
                )
            });
        }
        let mut sum = 0u64;
        for i in 0..self.sources.len() {
            sum = sum
                .checked_add(self.used(i)?)
                .ok_or("the sum is too large")?;
        }
        Ok(sum)
    }

    /// Nanoseconds from the first reading to the last.
    pub fn window(&self) -> Option<u64> {
        Some(self.readings.last()?.0 - self.readings.first()?.0)
    }
}

struct Log {
    file: File,
    path: PathBuf,
    opened: Instant,
    seq: u64,
    prev: Digest32,
    last_at: u64,
    closed: bool,
}

impl Log {
    fn create(
        dir: &Path,
        beside: Digest32,
        sources: &[Source],
        missing: &[String],
    ) -> Result<Log, OmError> {
        let path = dir.join(FILE_ENERGY);
        if sources.len() > MAX_SOURCES || missing.len() > MAX_SOURCES {
            return Err(refuse("too many sources", sources.len() + missing.len()));
        }
        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .ok_or_else(|| refuse("the wall clock stands before 1970", path.display()))?;
        let mut header = Vec::new();
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.extend_from_slice(&beside.0);
        header.extend_from_slice(&unix_ms.to_le_bytes());
        header.extend_from_slice(&(sources.len() as u16).to_le_bytes());
        for s in sources {
            header.push(s.kind.tag());
            header.extend_from_slice(&s.range.to_le_bytes());
            text(&mut header, &s.name);
        }
        header.extend_from_slice(&(missing.len() as u16).to_le_bytes());
        for m in missing {
            text(&mut header, m);
        }
        let failed = |e: std::io::Error| {
            refuse(
                "the log cannot be made",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        };
        let mut file = om_private::new_own(&path).map_err(failed)?;
        file.write_all(&header).map_err(failed)?;
        Ok(Log {
            file,
            opened: Instant::now(),
            seq: 0,
            prev: sha(&[&header]),
            last_at: 0,
            closed: false,
            path,
        })
    }

    fn append(&mut self, what: &What) -> Result<Digest32, OmError> {
        if self.closed {
            return Err(refuse("the log is closed", self.path.display()));
        }
        let at = u64::try_from(self.opened.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .max(self.last_at);
        let mut body = Vec::with_capacity(BODY_MIN + 64);
        body.extend_from_slice(&(self.seq + 1).to_le_bytes());
        body.extend_from_slice(&self.prev.0);
        body.extend_from_slice(&at.to_le_bytes());
        match what {
            What::Reading(values) => {
                body.push(1);
                for v in values {
                    match v {
                        Ok(uj) => {
                            body.push(2);
                            body.extend_from_slice(&uj.to_le_bytes());
                        }
                        Err(why) => {
                            body.push(1);
                            text(&mut body, why);
                        }
                    }
                }
            }
            What::Closed => body.push(2),
        }
        let digest = sha(&[FRAME_DOMAIN, &[0], &body]);
        let mut frame = Vec::with_capacity(body.len() + 36);
        frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
        frame.extend_from_slice(&body);
        frame.extend_from_slice(&digest.0);
        self.file.write_all(&frame).map_err(|e| {
            refuse(
                "a frame cannot be written, so the run's energy is no longer read",
                format!(
                    "path={}, frame={}, error=\"{e}\"",
                    self.path.display(),
                    self.seq + 1
                ),
            )
        })?;
        self.seq += 1;
        self.prev = digest;
        self.last_at = at;
        if matches!(what, What::Closed) {
            self.closed = true;
            self.file.sync_all().map_err(|e| {
                refuse(
                    "the log cannot be synced",
                    format!("path={}, error=\"{e}\"", self.path.display()),
                )
            })?;
        }
        Ok(digest)
    }
}

fn text(out: &mut Vec<u8>, s: &str) {
    let s = clip(s);
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Shared {
    log: Log,
    /// The first failure: nothing more is written after it.
    broken: Option<OmError>,
}

impl Shared {
    fn append(&mut self, what: &What) -> Result<Digest32, OmError> {
        if let Some(e) = &self.broken {
            return Err(e.clone());
        }
        let done = self.log.append(what);
        if let Err(e) = &done {
            self.broken = Some(e.clone());
        }
        done
    }
}

/// Reads the counters beside a run until it is stopped.
pub struct Recorder {
    shared: Arc<Mutex<Shared>>,
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
    probe: Probe,
    sources: Vec<Source>,
}

impl Recorder {
    /// Makes `energy.log` in `dir` (which must not hold one), takes the
    /// first reading and reads again every `period` until [`Recorder::stop`].
    pub fn start(
        dir: &Path,
        beside: Digest32,
        probe: Probe,
        period: Duration,
    ) -> Result<Recorder, OmError> {
        let (sources, missing) = probe.discover();
        let mut log = Log::create(dir, beside, &sources, &missing)?;
        log.append(&What::Reading(probe.read(&sources)))?;
        let shared = Arc::new(Mutex::new(Shared { log, broken: None }));
        let (tx, rx) = mpsc::channel::<()>();
        let thread = {
            let (shared, probe, sources) = (Arc::clone(&shared), probe.clone(), sources.clone());
            std::thread::Builder::new()
                .name("om-energy".into())
                .spawn(move || loop {
                    match rx.recv_timeout(period) {
                        Err(RecvTimeoutError::Timeout) => {
                            let values = probe.read(&sources);
                            let mut s = match shared.lock() {
                                Ok(s) => s,
                                Err(_) => return,
                            };
                            if s.append(&What::Reading(values)).is_err() {
                                return;
                            }
                        }
                        _ => return,
                    }
                })
                .map_err(|e| refuse("the reading thread cannot be started", e))?
        };
        Ok(Recorder {
            shared,
            stop: Some(tx),
            thread: Some(thread),
            probe,
            sources,
        })
    }

    /// The counters this recorder reads.
    pub fn sources(&self) -> &[Source] {
        &self.sources
    }

    /// Whether the log still takes frames: the failure that ended it, if one
    /// did.
    pub fn check(&self) -> Result<(), OmError> {
        let s = self
            .shared
            .lock()
            .map_err(|_| refuse("the reading thread panicked", "lock poisoned"))?;
        s.broken.clone().map_or(Ok(()), Err)
    }

    /// Takes the last reading, closes the log and syncs it. Returns the head,
    /// or the first failure of the log.
    pub fn stop(mut self) -> Result<Digest32, OmError> {
        self.halt();
        let values = self.probe.read(&self.sources);
        let mut s = self
            .shared
            .lock()
            .map_err(|_| refuse("the reading thread panicked", "lock poisoned"))?;
        s.append(&What::Reading(values))?;
        s.append(&What::Closed)
    }

    fn halt(&mut self) {
        drop(self.stop.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.halt();
    }
}

struct Cut<'a> {
    bytes: &'a [u8],
    at: usize,
    frame: u64,
}

impl<'a> Cut<'a> {
    fn bad(&self, what: &str) -> OmError {
        refuse(what, format!("frame={}, offset={}", self.frame, self.at))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.bytes.len());
        let end = end.ok_or_else(|| self.bad("the bytes end inside a field"))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, OmError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, OmError> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().unwrap_or_default(),
        ))
    }
    fn u32(&mut self) -> Result<u32, OmError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().unwrap_or_default(),
        ))
    }
    fn u64(&mut self) -> Result<u64, OmError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().unwrap_or_default(),
        ))
    }
    fn digest(&mut self) -> Result<Digest32, OmError> {
        Ok(Digest32(self.take(32)?.try_into().unwrap_or_default()))
    }
    fn text(&mut self) -> Result<String, OmError> {
        let n = usize::from(self.u16()?);
        if n > MAX_TEXT {
            return Err(self.bad("a text is too long"));
        }
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|_| self.bad("a text is not UTF-8"))
    }
}

/// Reads a log: its header, its chain and its order. A last frame cut short
/// is what a kill leaves: it is dropped and counted. Anything else wrong is
/// refused with the frame's number.
pub fn decode(bytes: &[u8]) -> Result<Energy, OmError> {
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err(refuse(
            "the file does not start with an energy log's header",
            "offset=0",
        ));
    }
    let mut c = Cut {
        bytes,
        at: MAGIC.len(),
        frame: 0,
    };
    let version = c.u16()?;
    if version != VERSION {
        return Err(refuse(
            "a version this build does not read",
            format!("version={version}, known={VERSION}"),
        ));
    }
    let beside = c.digest()?;
    let unix_ms = c.u64()?;
    let n = usize::from(c.u16()?);
    if n > MAX_SOURCES {
        return Err(c.bad("too many sources"));
    }
    let mut sources = Vec::with_capacity(n);
    for _ in 0..n {
        let kind = match c.u8()? {
            1 => Kind::Rapl,
            2 => Kind::Nvidia,
            _ => return Err(c.bad("an unknown kind of source")),
        };
        let range = c.u64()?;
        let name = c.text()?;
        sources.push(Source {
            kind,
            name,
            range,
            at: Place::Read,
        });
    }
    let m = usize::from(c.u16()?);
    if m > MAX_SOURCES {
        return Err(c.bad("too many missing sources"));
    }
    let missing = (0..m).map(|_| c.text()).collect::<Result<Vec<_>, _>>()?;
    let mut head = sha(&[&bytes[..c.at]]);
    let (mut readings, mut last_at, mut closed, mut torn) = (Vec::new(), 0u64, false, 0);
    while c.at < bytes.len() {
        c.frame += 1;
        if closed {
            return Err(c.bad("bytes after the frame that closes the log"));
        }
        let left = bytes.len() - c.at;
        if left < 4 {
            torn = left;
            break;
        }
        let len = c.u32()? as usize;
        if !(BODY_MIN..=MAX_BODY).contains(&len) {
            return Err(c.bad("a frame's length is out of range"));
        }
        if left < 4 + len + 32 {
            torn = left;
            break;
        }
        let body = c.take(len)?;
        let digest = c.digest()?;
        if sha(&[FRAME_DOMAIN, &[0], body]) != digest {
            return Err(c.bad("a frame does not match its digest"));
        }
        let mut b = Cut {
            bytes: body,
            at: 0,
            frame: c.frame,
        };
        if b.u64()? != c.frame {
            return Err(b.bad("a frame is out of its place"));
        }
        if b.digest()? != head {
            return Err(b.bad("a frame does not follow the one before it"));
        }
        let at = b.u64()?;
        if at < last_at {
            return Err(b.bad("a reading goes back"));
        }
        match b.u8()? {
            1 => {
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    values.push(match b.u8()? {
                        1 => Err(b.text()?),
                        2 => Ok(b.u64()?),
                        _ => return Err(b.bad("an unknown value tag")),
                    });
                }
                readings.push((at, values));
            }
            2 => closed = true,
            _ => return Err(b.bad("an unknown kind of frame")),
        }
        if b.at != body.len() {
            return Err(b.bad("bytes after a frame's last field"));
        }
        last_at = at;
        head = digest;
    }
    Ok(Energy {
        beside,
        unix_ms,
        sources,
        missing,
        readings,
        head,
        closed,
        torn,
    })
}

/// Reads `energy.log` of a directory; `None` when it has none.
pub fn read(dir: &Path) -> Result<Option<Energy>, OmError> {
    let path = dir.join(FILE_ENERGY);
    match std::fs::read(&path) {
        Ok(bytes) => decode(&bytes).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(refuse(
            "the log cannot be read",
            format!("path={}, error=\"{e}\"", path.display()),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-energy-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A powercap tree as the kernel lays it out: one package with a
    /// sub-zone, which must not be counted again.
    fn tree(root: &Path, uj: u64, range: u64) -> PathBuf {
        let pkg = root.join("sys/class/powercap/intel-rapl:0");
        let sub = root.join("sys/class/powercap/intel-rapl:0:0");
        std::fs::create_dir_all(&pkg).unwrap();
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(pkg.join("name"), "package-0\n").unwrap();
        std::fs::write(pkg.join("energy_uj"), format!("{uj}\n")).unwrap();
        std::fs::write(pkg.join("max_energy_range_uj"), format!("{range}\n")).unwrap();
        std::fs::write(sub.join("name"), "core\n").unwrap();
        std::fs::write(sub.join("energy_uj"), "5\n").unwrap();
        std::fs::write(sub.join("max_energy_range_uj"), "100\n").unwrap();
        pkg
    }

    fn probe(root: &Path) -> Probe {
        Probe {
            root: root.to_path_buf(),
            nvidia_smi: None,
        }
    }

    #[test]
    fn a_package_zone_is_read_and_its_sub_zones_are_not() {
        let d = dir("discover");
        tree(&d, 1_000, 262_143_328_850);
        let (sources, missing) = probe(&d).discover();
        assert_eq!(sources.len(), 1, "{sources:?}");
        assert_eq!(sources[0].name, "intel-rapl:0 package-0");
        assert_eq!(sources[0].range, 262_143_328_850);
        assert!(
            missing.is_empty() || cfg!(target_os = "macos"),
            "{missing:?}"
        );
        assert_eq!(probe(&d).read(&sources), vec![Ok(1_000)]);
    }

    #[test]
    fn a_machine_without_counters_says_why() {
        let d = dir("none");
        let (sources, missing) = probe(&d).discover();
        assert!(sources.is_empty());
        assert!(
            missing
                .iter()
                .any(|m| m.starts_with("rapl: no powercap tree")),
            "{missing:?}"
        );
        let gone = Probe {
            root: d.clone(),
            nvidia_smi: Some(d.join("no-such-nvidia-smi")),
        };
        let (_, missing) = gone.discover();
        assert!(
            missing
                .iter()
                .any(|m| m.contains("no ") && m.starts_with("nvidia:")),
            "{missing:?}"
        );
    }

    #[test]
    fn a_log_records_each_reading_and_gives_the_joules_between() {
        let d = dir("record");
        let pkg = tree(&d, 1_000, 10_000);
        let r =
            Recorder::start(&d, Digest32([3; 32]), probe(&d), Duration::from_secs(3600)).unwrap();
        // The counter wraps once before the last reading: 1000 -> 10000 -> 0 -> 500.
        std::fs::write(pkg.join("energy_uj"), "500\n").unwrap();
        let head = r.stop().unwrap();
        let e = read(&d).unwrap().unwrap();
        assert_eq!(e.head, head);
        assert!(e.closed);
        assert_eq!(e.beside, Digest32([3; 32]));
        assert_eq!(e.readings.len(), 2);
        assert_eq!(e.used(0), Ok(9_500));
        assert_eq!(e.total(), Ok(9_500));
    }

    #[test]
    fn what_cannot_be_summed_is_absent_with_the_reason() {
        let d = dir("absent");
        let pkg = tree(&d, 1_000, 10_000);
        let r =
            Recorder::start(&d, Digest32([1; 32]), probe(&d), Duration::from_secs(3600)).unwrap();
        std::fs::remove_file(pkg.join("energy_uj")).unwrap();
        r.stop().unwrap();
        let e = read(&d).unwrap().unwrap();
        let why = e.total().unwrap_err();
        assert!(why.contains("was not had"), "{why}");

        let d = dir("empty");
        Recorder::start(&d, Digest32([1; 32]), probe(&d), Duration::from_secs(3600))
            .unwrap()
            .stop()
            .unwrap();
        let why = read(&d).unwrap().unwrap().total().unwrap_err();
        assert!(why.contains("no powercap tree"), "{why}");
    }

    #[test]
    fn a_counter_that_does_not_wrap_and_goes_back_is_refused() {
        let e = Energy {
            beside: Digest32([0; 32]),
            unix_ms: 0,
            sources: vec![Source {
                kind: Kind::Nvidia,
                name: "gpu 0 Tesla T4".into(),
                range: 0,
                at: Place::Read,
            }],
            missing: vec![],
            readings: vec![(0, vec![Ok(9_000)]), (5, vec![Ok(10)])],
            head: Digest32([0; 32]),
            closed: true,
            torn: 0,
        };
        assert!(e.used(0).unwrap_err().contains("went back"));
        let open = Energy { closed: false, ..e };
        assert!(open.used(0).unwrap_err().contains("did not close"));
    }

    #[test]
    fn the_periodic_thread_reads_between_start_and_stop() {
        let d = dir("period");
        tree(&d, 7, 10_000);
        let r =
            Recorder::start(&d, Digest32([1; 32]), probe(&d), Duration::from_millis(5)).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        r.check().unwrap();
        r.stop().unwrap();
        let e = read(&d).unwrap().unwrap();
        assert!(e.readings.len() > 2, "{}", e.readings.len());
        assert_eq!(e.total(), Ok(0));
    }

    #[test]
    fn an_edited_or_cut_log_is_refused_or_counted() {
        let d = dir("edit");
        tree(&d, 1, 10_000);
        Recorder::start(&d, Digest32([1; 32]), probe(&d), Duration::from_secs(3600))
            .unwrap()
            .stop()
            .unwrap();
        let bytes = std::fs::read(d.join(FILE_ENERGY)).unwrap();
        let mut edited = bytes.clone();
        let last = edited.len() - 40;
        edited[last] ^= 1;
        assert!(decode(&edited).is_err());
        let cut = decode(&bytes[..bytes.len() - 3]).unwrap();
        assert!(!cut.closed);
        assert!(cut.torn > 0);
    }

    #[test]
    fn nvidia_smi_lines_are_read_and_a_gpu_without_a_count_says_so() {
        let got = parse_nvidia("0, Tesla T4, 1234\n1, NVIDIA L4, [Not Supported]\n").unwrap();
        assert_eq!(got[0], ("0".into(), "Tesla T4".into(), Ok(1_234_000)));
        assert!(got[1].2.as_ref().unwrap_err().contains("Not Supported"));
        assert!(parse_nvidia("").is_err());
        assert!(parse_nvidia("x, y, 3").is_err());
    }
}
