//! The energy log: what the machine's own energy counters read while a run
//! went on, beside the record of the run.
//!
//! Provenance: written in this repository (2026-12-28, packet ENERGY-1,
//! ONE_MIND.md §8.4.83). The chained frame is `om_times::chain`'s. No source
//! file is carried.
//!
//! # What is read
//!
//! Only counters the hardware keeps itself, never a power reading multiplied
//! by a time (that would be an estimate):
//!
//! | Source | Where | Unit | Wraps |
//! |---|---|---|---|
//! | `rapl` | `/sys/class/powercap/intel-rapl:N/energy_uj`, one for each CPU package (only zones named `package-…`: the zones inside a package and the platform zone `psys`, which covers the packages and more, are not added, so nothing is counted twice) | µJ | at `max_energy_range_uj` |
//! | `nvidia` | NVML's `nvmlDeviceGetTotalEnergyConsumption` (`libnvidia-ml.so.1`, loaded when asked), one for each GPU | mJ, kept as µJ | no (a reload of the driver sets it back, which is refused) |
//!
//! What cannot be read is named in the log's header with the reason: no
//! counter on this kernel, a counter only root may read, no NVML, a
//! GPU that does not support the count, and macOS, where no source is built
//! (`evidence/energy/macos-github.txt`). A run on such a machine has a log with no source, and its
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
//! log     = header frame*            (the frame is `om_times::chain`'s)
//! header  = "om-energy-log" (13 bytes) version:u16 (=1) beside:32 unix_ms:u64
//!           n:u16 source*  m:u16 missing*
//! source  = kind:u8 (1 rapl, 2 nvidia) range:u64 (µJ, 0 = no wrap) len:u16 name
//! missing = len:u16 text
//! domain  = "om-energy-frame-v1"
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
//! - **A counter that falls is one wrap.** A machine that was suspended, or
//!   a zone that was set back, reads as a wrap, and up to a whole range is
//!   then counted that was not used. The clock of the readings does not run
//!   during a suspend, so the log does not show it.
//! - **NVML is waited for, not stopped.** A call into it that does not
//!   return within five seconds leaves the GPUs absent for the rest of the
//!   process. A library that blocks while it is being loaded is more than
//!   that: it holds the loader's lock, so every other thread that loads a
//!   library or looks up a name stops behind it, and so does the end of the
//!   process. That cannot be bounded inside the process.
//! - **A cut is not told from some damage**, as in `om_times`: a caller of a
//!   run that ended must require [`Energy::closed`] and no [`Energy::torn`].
//! - **At most `om_times::chain::LARGEST_LOG` bytes** are written, and read.
//! - **No text of a run.** A source's name is the hardware's (`package-0`,
//!   `Tesla T4`); a reason is the machine's error.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

mod nvml;

use om_ir::digest::Digest32;
use om_ir::OmError;
use om_times::chain::{self, Appender, Cut, Form};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// The file's name in a run folder.
pub const FILE_ENERGY: &str = "energy.log";
const MAGIC: &[u8; 13] = b"om-energy-log";
const VERSION: u16 = 1;
/// The most sources one log names.
const MAX_SOURCES: usize = 256;
const MAX_TEXT: usize = 512;
const FORM: Form = Form {
    name: "energy",
    domain: b"om-energy-frame-v1",
    lost: "the run's energy is no longer read",
    max_body: 49 + MAX_SOURCES * (3 + MAX_TEXT),
};
/// How often [`Recorder`] reads the counters between its first and last
/// reading.
pub const PERIOD: Duration = Duration::from_secs(5);
/// The NVML library [`Probe::machine`] loads for a GPU's own energy count.
const NVML: &str = "libnvidia-ml.so.1";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    FORM.refuse(what, detail)
}

fn clip(text: &str) -> String {
    let mut end = text.len().min(MAX_TEXT);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// Why a zone's counter gave nothing at discovery.
fn unread(e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::PermissionDenied {
        format!("energy_uj may be read by root only on this kernel ({e})")
    } else {
        format!("energy_uj cannot be read ({e})")
    }
}

/// Where a counter is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A CPU package's RAPL counter in the kernel's powercap tree.
    Rapl,
    /// An NVIDIA GPU's own count, read through NVML.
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
    /// The NVML library to load, or `None` to look for no GPU.
    pub nvml: Option<String>,
}

impl Probe {
    /// This machine: `/` and the NVML the loader finds.
    pub fn machine() -> Probe {
        Probe {
            root: PathBuf::from("/"),
            nvml: cfg!(target_os = "linux").then(|| NVML.to_string()),
        }
    }

    /// The counters this machine has, and the reasons for those it lacks.
    pub fn discover(&self) -> (Vec<Source>, Vec<String>) {
        let (mut sources, mut missing) = (Vec::new(), Vec::new());
        if cfg!(target_os = "macos") {
            missing.push(
                "macos: no source is built: on GitHub's hosted Apple silicon (a virtual Mac) IOReport has no Energy Model group and proc_pid_rusage gives 0 nJ, and powermetrics needs root; a physical Mac is not measured".into(),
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
        zones.sort();
        let mut package = false;
        for (_, dir, file) in zones {
            let text = |f: &str| std::fs::read_to_string(dir.join(f)).map(|s| s.trim().to_string());
            // Only a CPU package is added. `psys` is the platform's own zone:
            // it covers the packages and more, and stands for none of them.
            let name = match text("name") {
                Ok(name) if name.starts_with("package-") => name,
                Ok(name) => {
                    missing.push(clip(&format!(
                        "rapl: {file} {name}: not a package zone, so not added (psys covers the packages and more)"
                    )));
                    continue;
                }
                Err(e) => {
                    package = true;
                    missing.push(clip(&format!("rapl: {file}: name cannot be read ({e})")));
                    continue;
                }
            };
            package = true;
            let first = match text("energy_uj") {
                Ok(t) => t
                    .parse::<u64>()
                    .map_err(|e| format!("energy_uj is {t:?} ({e})")),
                Err(e) => Err(unread(&e)),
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
                    name: clip(&format!("{file} {name}")),
                    range,
                    at: Place::Zone(dir),
                }),
                (Ok(_), Ok(_)) => missing.push(format!("rapl: {file}: max_energy_range_uj is 0")),
                (Err(why), _) | (_, Err(why)) => {
                    missing.push(clip(&format!("rapl: {file}: {why}")))
                }
            }
        }
        if !package {
            missing.push(clip(&format!(
                "rapl: no package zone (intel-rapl:N) under {}",
                tree.display()
            )));
        }
    }

    fn nvidia(&self, sources: &mut Vec<Source>, missing: &mut Vec<String>) {
        let Some(lib) = &self.nvml else {
            return;
        };
        match nvml::query(lib) {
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
            .then(|| match &self.nvml {
                Some(lib) => nvml::query(lib),
                None => Err("no NVML was given".into()),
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

/// Makes the log and writes its header.
fn create(
    dir: &Path,
    beside: Digest32,
    sources: &[Source],
    missing: &[String],
) -> Result<Appender, OmError> {
    let path = dir.join(FILE_ENERGY);
    if sources.len() > MAX_SOURCES || missing.len() > MAX_SOURCES {
        return Err(refuse("too many sources", sources.len() + missing.len()));
    }
    let unix_ms = chain::unix_ms(FORM, &path)?;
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
    Appender::create(FORM, path, &header)
}

/// A frame's kind and fields.
fn encode(what: &What, body: &mut Vec<u8>) {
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
                        text(body, why);
                    }
                }
            }
        }
        What::Closed => body.push(2),
    }
}

fn append(log: &mut Appender, what: &What) -> Result<Digest32, OmError> {
    let put = |body: &mut Vec<u8>| {
        encode(what, body);
        Ok(())
    };
    match what {
        What::Reading(_) => log.append(put),
        What::Closed => log.close(put),
    }
}

fn text(out: &mut Vec<u8>, s: &str) {
    let s = clip(s);
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Reads the counters beside a run until it is stopped.
pub struct Recorder {
    log: Arc<Mutex<Appender>>,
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
        let mut log = create(dir, beside, &sources, &missing)?;
        append(&mut log, &What::Reading(probe.read(&sources)))?;
        let log = Arc::new(Mutex::new(log));
        let (tx, rx) = mpsc::channel::<()>();
        let thread = {
            let (log, probe, sources) = (Arc::clone(&log), probe.clone(), sources.clone());
            std::thread::Builder::new()
                .name("om-energy".into())
                .spawn(move || loop {
                    match rx.recv_timeout(period) {
                        Err(RecvTimeoutError::Timeout) => {
                            let values = probe.read(&sources);
                            let Ok(mut log) = log.lock() else { return };
                            if append(&mut log, &What::Reading(values)).is_err() {
                                return;
                            }
                        }
                        _ => return,
                    }
                })
                .map_err(|e| refuse("the reading thread cannot be started", e))?
        };
        Ok(Recorder {
            log,
            stop: Some(tx),
            thread: Some(thread),
            probe,
            sources,
        })
    }

    /// Takes the last reading, closes the log and syncs it. Returns the head,
    /// or the first failure of the log.
    pub fn stop(mut self) -> Result<Digest32, OmError> {
        self.halt();
        let values = self.probe.read(&self.sources);
        let mut log = self
            .log
            .lock()
            .map_err(|_| refuse("the reading thread panicked", "lock poisoned"))?;
        append(&mut log, &What::Reading(values))?;
        append(&mut log, &What::Closed)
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

fn read_text(c: &mut Cut<'_>) -> Result<String, OmError> {
    let n = usize::from(c.u16()?);
    if n > MAX_TEXT {
        return Err(c.bad("a text is too long"));
    }
    let b = c.take(n)?;
    String::from_utf8(b.to_vec()).map_err(|_| c.bad("a text is not UTF-8"))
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
    let mut c = Cut::new(FORM, bytes, MAGIC.len());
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
        let name = read_text(&mut c)?;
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
    let missing = (0..m)
        .map(|_| read_text(&mut c))
        .collect::<Result<Vec<_>, _>>()?;
    let mut readings = Vec::new();
    let end = c.frames(|_, at, _, b| match b.u8()? {
        1 => {
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(match b.u8()? {
                    1 => Err(read_text(b)?),
                    2 => Ok(b.u64()?),
                    _ => return Err(b.bad("an unknown value tag")),
                });
            }
            readings.push((at, values));
            Ok(false)
        }
        2 => Ok(true),
        _ => Err(b.bad("an unknown kind of frame")),
    })?;
    Ok(Energy {
        beside,
        unix_ms,
        sources,
        missing,
        readings,
        head: end.head,
        closed: end.closed,
        torn: end.torn,
    })
}

/// Reads `energy.log` of a directory; `None` when it has none.
pub fn read(dir: &Path) -> Result<Option<Energy>, OmError> {
    chain::read_log(FORM, &dir.join(FILE_ENERGY))?
        .map(|bytes| decode(&bytes))
        .transpose()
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
            nvml: None,
        }
    }

    /// A log as the writer of f79a6b8e made it, before the chain form was
    /// shared with `om-times`.
    const PINNED: &str = "\
        6f6d2d656e657267792d6c6f6701000303030303030303030303030303030303030303030303030303030303030303e3\
        e7c9d3a201000001000110270000000000001600696e74656c2d7261706c3a30207061636b6167652d3001006d006e76\
        696469613a206e6f204e564d4c206f6e2074686973206d616368696e6520282f6e6f2f6c69623a202f6e6f2f6c69623a\
        2063616e6e6f74206f70656e20736861726564206f626a6563742066696c653a204e6f20737563682066696c65206f72\
        206469726563746f7279293a0000000100000000000000ce21054f295d2f1bb0eb41a61b70b3c3890b46e5680bec0ef5\
        5180f9e8484256c1830000000000000102e80300000000000061a9268e30ef4f3cf652cc594928fbf6b05375d3e9e6f2\
        990ba1287eb93163c364000000020000000000000061a9268e30ef4f3cf652cc594928fbf6b05375d3e9e6f2990ba128\
        7eb93163c3f1f533000000000001013000656e657267795f756a206973202278222028696e76616c6964206469676974\
        20666f756e6420696e20737472696e672916af03e42b48ee6a8561ed09995ee56f4adde55b0ecc89a5befec3d81d2981\
        7231000000030000000000000016af03e42b48ee6a8561ed09995ee56f4adde55b0ecc89a5befec3d81d298172392f34\
        000000000002d1f6e237a16aab290e7449f6397b11f5452f58f43e1da32e8df4ed1ef81857ed";

    /// The header and every frame made again give the same bytes.
    #[test]
    fn the_bytes_of_a_log_are_the_ones_written_before() {
        let pinned: Vec<u8> = (0..PINNED.len() / 2)
            .map(|i| u8::from_str_radix(&PINNED[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let e = decode(&pinned).unwrap();
        assert!(e.closed && e.torn == 0 && e.readings.len() == 2);
        assert_eq!(e.readings[0].1, [Ok(1000)]);
        let d = dir("pinned");
        let log = create(&d, e.beside, &e.sources, &e.missing).unwrap();
        drop(log);
        let mut again = std::fs::read(d.join(FILE_ENERGY)).unwrap();
        let header = again.len();
        // The header's wall clock is the day it was written.
        let clock = MAGIC.len() + 2 + 32;
        again[clock..clock + 8].copy_from_slice(&e.unix_ms.to_le_bytes());
        assert_eq!(again, pinned[..header]);
        // Each frame's payload made again is the one that was written; the
        // frame around it is `om_times::chain`'s, which reading checked.
        let said: Vec<What> = e
            .readings
            .iter()
            .map(|(_, v)| What::Reading(v.clone()))
            .chain([What::Closed])
            .collect();
        let mut at = header;
        for what in &said {
            let len = u32::from_le_bytes(pinned[at..at + 4].try_into().unwrap()) as usize;
            let mut payload = Vec::new();
            encode(what, &mut payload);
            // The number, the frame before and the time come first.
            assert_eq!(payload, pinned[at + 52..at + 4 + len]);
            at += 4 + len + 32;
        }
        assert_eq!(at, pinned.len());
        assert_eq!(e.head.0, pinned[at - 32..]);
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
            nvml: Some(d.join("no-such-libnvidia-ml.so").display().to_string()),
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
    fn a_text_is_cut_at_a_character_and_a_counter_kept_from_us_says_so() {
        let long = format!("{}é", "a".repeat(511));
        assert_eq!(clip(&long), "a".repeat(511));
        use std::io::{Error, ErrorKind};
        assert!(unread(&Error::from(ErrorKind::PermissionDenied)).contains("by root only"));
        assert!(unread(&Error::from(ErrorKind::InvalidData)).contains("cannot be read"));
        assert_eq!([Kind::Rapl.word(), Kind::Nvidia.word()], ["rapl", "nvidia"]);
    }

    #[test]
    fn a_zone_of_no_range_or_of_no_name_is_not_a_source() {
        let d = dir("range");
        let pkg = tree(&d, 1, 0);
        let (sources, missing) = probe(&d).discover();
        assert!(sources.is_empty());
        assert!(
            missing
                .iter()
                .any(|m| m.contains("max_energy_range_uj is 0")),
            "{missing:?}"
        );
        // A package whose name cannot be read is still a package zone.
        std::fs::remove_file(pkg.join("name")).unwrap();
        let (_, missing) = probe(&d).discover();
        assert!(missing.iter().any(|m| m.contains("name cannot be read")));
        assert!(!missing.iter().any(|m| m.contains("no package zone")));
    }

    fn held(range: u64, readings: &[(u64, u64)]) -> Energy {
        Energy {
            beside: Digest32([0; 32]),
            unix_ms: 0,
            sources: vec![Source {
                kind: Kind::Rapl,
                name: "zone".into(),
                range,
                at: Place::Read,
            }],
            missing: vec![],
            readings: readings.iter().map(|(at, v)| (*at, vec![Ok(*v)])).collect(),
            head: Digest32([0; 32]),
            closed: true,
            torn: 0,
        }
    }

    #[test]
    fn the_window_is_from_the_first_reading_and_a_count_over_the_range_is_no_wrap() {
        assert_eq!(held(100, &[(3, 1), (10, 2)]).window(), Some(7));
        assert_eq!(held(100, &[]).window(), None);
        let over = held(100, &[(1, 200), (2, 10)]);
        assert!(over.used(0).unwrap_err().contains("went back"));
    }

    #[test]
    fn the_header_holds_as_many_sources_and_as_long_texts_as_are_read() {
        let source = Source {
            kind: Kind::Nvidia,
            name: "n".repeat(MAX_TEXT),
            range: 0,
            at: Place::Read,
        };
        let sources = vec![source; MAX_SOURCES];
        let missing = vec!["m".repeat(MAX_TEXT); MAX_SOURCES];
        let d = dir("full-header");
        drop(create(&d, Digest32([1; 32]), &sources, &missing).unwrap());
        let bytes = std::fs::read(d.join(FILE_ENERGY)).unwrap();
        let e = decode(&bytes).unwrap();
        assert_eq!((e.sources, e.missing), (sources.clone(), missing.clone()));

        let one_more = |s: usize, m: usize| {
            let d = dir("over");
            let mut sources = sources.clone();
            sources.resize(s, sources[0].clone());
            let mut missing = missing.clone();
            missing.resize(m, String::new());
            create(&d, Digest32([1; 32]), &sources, &missing)
                .map(|_| ())
                .unwrap_err()
                .to_string()
        };
        assert!(one_more(MAX_SOURCES + 1, 1).contains("(258)"));
        assert!(one_more(1, MAX_SOURCES + 1).contains("(258)"));

        // A header made by hand: the counts and a text one over.
        let start = &bytes[..MAGIC.len() + 2 + 32 + 8];
        let said = |tail: &[u8]| decode(&[start, tail].concat()).unwrap_err().to_string();
        let over = (MAX_SOURCES as u16 + 1).to_le_bytes();
        assert!(said(&over).contains("too many sources"));
        assert!(said(&[[0, 0], over].concat()).contains("too many missing sources"));
        let long = (MAX_TEXT as u16 + 1).to_le_bytes();
        let text = [&[0, 0, 1, 0][..], &long, &[b'x'; MAX_TEXT + 1]].concat();
        assert!(said(&text).contains("a text is too long"));
    }

    #[test]
    fn a_frame_is_as_long_as_its_kinds_allow_and_the_file_starts_with_its_word() {
        const LONGEST: u32 = 49 + 256 * (3 + 512);
        let d = dir("lengths");
        drop(create(&d, Digest32([1; 32]), &[], &[]).unwrap());
        let header = std::fs::read(d.join(FILE_ENERGY)).unwrap();
        let with = |len: u32| decode(&[&header[..], &len.to_le_bytes()].concat());
        let e = with(LONGEST + 1).unwrap_err().to_string();
        assert!(e.contains("out of range"), "{e}");
        assert_eq!(with(LONGEST).unwrap().torn, 4);

        let why = |bytes: &[u8]| decode(bytes).unwrap_err().to_string();
        let mut other = header.clone();
        other[0] ^= 1;
        assert!(why(&other).contains("does not start"));
        assert!(why(&MAGIC[..12]).contains("does not start"));
        assert!(!why(MAGIC).contains("does not start"));
    }
}
