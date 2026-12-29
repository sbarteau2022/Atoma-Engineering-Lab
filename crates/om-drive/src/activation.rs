//! What a served run ran under (gate G-AI-5): one list of named values, each
//! with where it came from, written beside the run's logs as
//! [`crate::run::FILE_ACTIVATION`] and bound by the run manifest.
//!
//! Provenance: written in this repository (2026-12-22, packet INT-5).
//!
//! The list has two parts. `attached` is what the engine was attached as; a
//! verifier computes it again and every entry must be equal
//! ([`crate::run::verify_run`]). `planned` is what the server's
//! flags chose; a verifier cannot compute it, so it checks the entries a log
//! of the run also states ([`logged_entries`], and `pipeline_depth` when the
//! logs show a step planned ahead) and holds the rest by digest.
//! Nothing that differs between two starts of one server on one machine
//! belongs in either (no time, path, process id or free memory), but for two
//! things measured at the start that the run's policy reads, and that a
//! replay must therefore be told: the width seeds, and the prices of the
//! counted draft lane (packet DRAFT-ON).
//!
//! # Encoding
//!
//! Integers are little endian; a text is its length (`u32`) and its UTF-8
//! bytes.
//!
//! ```text
//! activation = "om-drive-activation"  version:u16 (=1)
//!              count:u32  entry*      (attached)
//!              count:u32  entry*      (planned)
//!              digest:32
//! entry      = name:text  value:text  source:text
//! digest     = SHA-256( "om-drive-activation-digest-v1" 0x00 || every byte before it )
//! ```
//!
//! Each part is in strictly increasing order of (name, value). A name is
//! stated once over both parts, `note` alone excepted. One set of entries
//! has one byte string; every other byte string is refused.

use crate::config::SchedPolicy;
use crate::policy::refuse;
use crate::width::WidthSeeds;
use om_ir::digest::Digest32;
use om_ir::OmError;
use om_regulator::ir::regulator::Mode;
use om_sched::types::{PrefixIndex, SchedulerConfig};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

const MAGIC: &[u8] = b"om-drive-activation";
const VERSION: u16 = 1;
const DIGEST_DOMAIN: &[u8] = b"om-drive-activation-digest-v1";
/// The one name that may be stated more than once.
const NOTE: &str = "note";
const SITE: &str = "drive.activation";

/// One value of an activation and the rule or reading that gave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationEntry {
    pub name: String,
    pub value: String,
    pub source: String,
}

impl ActivationEntry {
    pub fn new(
        name: impl Into<String>,
        value: impl Into<String>,
        source: impl Into<String>,
    ) -> ActivationEntry {
        ActivationEntry {
            name: name.into(),
            value: value.into(),
            source: source.into(),
        }
    }

    fn order(&self) -> (&str, &str) {
        (&self.name, &self.value)
    }
}

/// An activation in its canonical order. [`Activation::new`] and
/// [`Activation::decode`] are the only ways to one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Activation {
    attached: Vec<ActivationEntry>,
    planned: Vec<ActivationEntry>,
}

fn sorted(mut entries: Vec<ActivationEntry>) -> Vec<ActivationEntry> {
    entries.sort_by(|a, b| a.order().cmp(&b.order()));
    entries
}

impl Activation {
    /// Puts each part in order. Refuses a name stated twice.
    pub fn new(
        attached: Vec<ActivationEntry>,
        planned: Vec<ActivationEntry>,
    ) -> Result<Activation, OmError> {
        let a = Activation {
            attached: sorted(attached),
            planned: sorted(planned),
        };
        a.check()?;
        Ok(a)
    }

    /// The same with one more planned entry: a value only the opened driver
    /// knows (packet DRAFT-ON).
    pub(crate) fn with(self, entry: ActivationEntry) -> Result<Activation, OmError> {
        let mut planned = self.planned;
        planned.push(entry);
        Activation::new(self.attached, planned)
    }

    /// The entry of this name in either part (the first, for a note).
    pub fn get(&self, name: &str) -> Option<&ActivationEntry> {
        self.attached
            .iter()
            .chain(&self.planned)
            .find(|e| e.name == name)
    }

    fn check(&self) -> Result<(), OmError> {
        let mut names = BTreeSet::new();
        for (part, entries) in [("attached", &self.attached), ("planned", &self.planned)] {
            if let Some(w) = entries.windows(2).find(|w| w[0].order() >= w[1].order()) {
                return Err(refuse(
                    SITE,
                    "the entries are not in strictly increasing order",
                    format!(
                        "part={part}, entry={}={}, after={}={}",
                        w[1].name, w[1].value, w[0].name, w[0].value
                    ),
                ));
            }
            if let Some(e) = entries
                .iter()
                .find(|e| e.name != NOTE && !names.insert(e.name.as_str()))
            {
                return Err(refuse(
                    SITE,
                    "a name is stated twice",
                    format!("part={part}, entry={}, value={}", e.name, e.value),
                ));
            }
        }
        Ok(())
    }

    fn body(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&VERSION.to_le_bytes());
        for entries in [&self.attached, &self.planned] {
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for e in entries {
                for text in [&e.name, &e.value, &e.source] {
                    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
                    out.extend_from_slice(text.as_bytes());
                }
            }
        }
        out
    }

    /// The canonical encoding, the digest last.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.body();
        let digest = digest_of(&out);
        out.extend_from_slice(&digest.0);
        out
    }

    /// What the run manifest binds.
    pub fn digest(&self) -> Digest32 {
        digest_of(&self.body())
    }

    /// Reads an activation, refusing every byte string that is not the
    /// encoding of one. Each refusal names the offset it was made at.
    pub fn decode(bytes: &[u8]) -> Result<Activation, OmError> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(MAGIC.len(), "magic")? != MAGIC {
            return Err(refuse(SITE, "the file is not an activation", "offset=0"));
        }
        let version = u16::from_le_bytes(r.array("version")?);
        if version != VERSION {
            return Err(refuse(
                SITE,
                "the activation is another version",
                format!(
                    "offset={}, version={version}, expected={VERSION}",
                    MAGIC.len()
                ),
            ));
        }
        let mut parts = [Vec::new(), Vec::new()];
        for part in &mut parts {
            // Not trusted for a capacity: each entry is read or refused.
            for _ in 0..u32::from_le_bytes(r.array("count")?) {
                part.push(ActivationEntry {
                    name: r.text("name")?,
                    value: r.text("value")?,
                    source: r.text("source")?,
                });
            }
        }
        let body_len = r.at;
        let stored: [u8; 32] = r.array("digest")?;
        if r.at != bytes.len() {
            return Err(refuse(
                SITE,
                "bytes follow the digest",
                format!("offset={}, length={}", r.at, bytes.len()),
            ));
        }
        let computed = digest_of(&bytes[..body_len]);
        if stored != computed.0 {
            return Err(refuse(
                SITE,
                "the activation's digest does not match its bytes",
                format!(
                    "offset={body_len}, stored={}, computed={computed}",
                    Digest32(stored)
                ),
            ));
        }
        let [attached, planned] = parts;
        let a = Activation { attached, planned };
        a.check()?;
        Ok(a)
    }

    /// The first entry, by (name, value), in which the recorded `attached`
    /// part and `now` differ, with both sides; `None` when they are equal.
    pub fn attached_difference(&self, now: &[ActivationEntry]) -> Option<String> {
        let now = sorted(now.to_vec());
        let show = |e: Option<&ActivationEntry>| {
            e.map_or("absent".to_string(), |e| {
                format!("\"{}\" (source: {})", e.value, e.source)
            })
        };
        let at = (0..self.attached.len().max(now.len()))
            .find(|&i| self.attached.get(i) != now.get(i))?;
        let (a, b) = (self.attached.get(at), now.get(at));
        // Where one side lacks a name the other holds, name that one.
        let name = match (a, b) {
            (Some(a), Some(b)) => a.name.as_str().min(&b.name),
            (a, b) => &a.or(b)?.name,
        };
        Some(format!(
            "entry={name}, recorded={}, computed={}",
            show(a.filter(|e| e.name == name)),
            show(b.filter(|e| e.name == name))
        ))
    }
}

fn digest_of(body: &[u8]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(DIGEST_DOMAIN);
    h.update([0u8]);
    h.update(body);
    Digest32(h.finalize().into())
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len());
        let Some(end) = end else {
            return Err(refuse(
                SITE,
                "the activation ends inside a field",
                format!(
                    "field={field}, offset={}, need={n}, length={}",
                    self.at,
                    self.bytes.len()
                ),
            ));
        };
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn array<const N: usize>(&mut self, field: &str) -> Result<[u8; N], OmError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N, field)?);
        Ok(out)
    }

    fn text(&mut self, field: &str) -> Result<String, OmError> {
        let n = u32::from_le_bytes(self.array(field)?);
        let at = self.at;
        String::from_utf8(self.take(n as usize, field)?.to_vec()).map_err(|_| {
            refuse(
                SITE,
                "a text is not UTF-8",
                format!("field={field}, offset={at}"),
            )
        })
    }
}

/// The digest of the width seeds a run started from, as its activation
/// states it.
fn seeds_digest(seeds: &WidthSeeds) -> String {
    Digest32(Sha256::digest(seeds.encode()).into()).to_string()
}

/// What `GET /v1/engine` and an activation call the scheduler's prefix reuse.
pub fn prefix_name(s: &SchedulerConfig) -> &'static str {
    match (s.prefix_cache, s.prefix_index) {
        (false, _) => "off",
        (true, PrefixIndex::Pages) => "pages",
        (true, PrefixIndex::Dag) => "dag",
        (true, PrefixIndex::DagDecoded) => "dag-decoded",
    }
}

/// The entries of an activation that the run's own record also states, by
/// name: the scheduler configuration of the input log's `Open`, the
/// manifest's regulator mode, the policy its scheduler digest names and the
/// width seeds file. The writer of an activation states them with these
/// values and [`crate::run::verify_run`] holds it to them. `None`:
/// the run has no width seeds, reads its prompts a page a piece or gives
/// states up as every run before packet MEM-8 did, so the activation must
/// not state the entry.
pub fn logged_entries(
    sched: &SchedulerConfig,
    mode: Mode,
    policy: SchedPolicy,
    seeds: Option<&WidthSeeds>,
) -> [(&'static str, Option<String>); 16] {
    let mode = match mode {
        Mode::Off => "off",
        Mode::Shadow => "shadow",
        Mode::Acting => "acting",
    };
    let n = |v: u32| Some(v.to_string());
    [
        ("page_tokens", n(sched.page_tokens)),
        ("page_count", n(sched.page_count)),
        ("snapshot_count", n(sched.snapshot_count)),
        ("max_running", n(sched.max_running)),
        ("max_seqs_per_step", n(sched.max_seqs_per_step)),
        ("token_budget", n(sched.token_budget)),
        ("prefill_chunk", n(sched.prefill_chunk)),
        ("max_waiting", n(sched.max_waiting)),
        ("prefix", Some(prefix_name(sched).to_string())),
        (
            "checkpoint_stride",
            Some(
                sched
                    .checkpoint_stride
                    .map_or("none".to_string(), |s| s.to_string()),
            ),
        ),
        ("spill_snapshots", Some(sched.spill_snapshots.to_string())),
        ("regulator", Some(mode.to_string())),
        ("sched_policy", Some(policy.name().to_string())),
        ("width_seeds", seeds.map(seeds_digest)),
        ("piece_tokens", sched.piece_tokens.and_then(n)),
        (
            "resume_value",
            sched.resume_value.then(|| "true".to_string()),
        ),
    ]
}
