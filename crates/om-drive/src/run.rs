//! One run, five logs, one manifest; and the check that they agree.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! A run directory holds six files, and a server's run a seventh:
//!
//! | File | Content | Head |
//! |---|---|---|
//! | `inputs.log` | the scheduler's input log (`om_sched::InputLog`) | [`RunHeads::input`] |
//! | `decisions.log` | the scheduler's decision log (`om_sched::DecisionLog`) | [`RunHeads::decision`] |
//! | `core.log` | the persistent core's step and request receipts (`om_core::CoreLog`) | [`RunHeads::core`] |
//! | `regulator.log` | the regulator's receipts (`om_regulator::RegulatorLog`) | [`RunHeads::regulator`] |
//! | `forward.log` | the forward-pass option set, its count, and both answers ([`crate::record::ForwardLog`]) | [`RunHeads::forward`] |
//! | `manifest.bin` | [`RunManifest`], below | its own digest |
//! | `activation.bin` | what the run ran under ([`crate::activation::Activation`]), only in a run that was given one | [`RunManifest::activation`] |
//!
//! One more, `width-seeds.bin` ([`crate::width::WidthSeeds`]), is in a run
//! whose width controller was seeded. The manifest binds it through
//! `sched_policy_digest`: the seeds are part of that policy's rules.
//!
//! # The manifest's encoding
//!
//! Integers are little endian. Version 2 added the forward log and
//! version 3 the activation. A manifest of version 2, from a run made before
//! activations were recorded, is still read: it states none, so nothing is
//! compared with the one the caller states. Version 1 is refused by name.
//!
//! ```text
//! manifest = "om-drive-run-manifest" (21 bytes)  version:u16 (=3)
//!            input_head:32  decision_head:32  core_head:32  regulator_head:32
//!            forward_head:32
//!            identity_digest:32
//!            sched_policy_digest:32  regulator_policy_digest:32
//!            regulator_mode:u8 (1 off, 2 shadow, 3 acting)
//!            ms_per_tick:u32
//!            inputs:u64  decisions:u64  core_entries:u64  regulator_receipts:u64
//!            forward_records:u64
//!            activation_tag:u8 (0 none, 1 recorded)  activation:32 (zero when none)
//!            digest:32
//! digest   = SHA-256( "om-drive-run-manifest-digest-v1" 0x00 || every byte before it )
//! ```
//!
//! The digest is the manifest's own hash: it is what the caller keeps and
//! hands to [`verify_run`]. Swapping two heads, or changing any byte, changes
//! the digest. A manifest has no per-record positions: a refusal about it
//! names the check that failed and the offset at which the check was made
//! (the trailing digest), not the byte that was changed.
//!
//! # Verification
//!
//! [`verify_run`] trusts nothing the directory says about itself. It checks
//! the manifest against the digest the caller holds, then reads each log
//! against the head the manifest binds, then does the work again:
//!
//! 1. the scheduler's input log is replayed through the same
//!    `Pipeline` that ran it, on a fresh engine and a regulator replaying
//!    the logged tape; every input must reproduce its logged receipt, every
//!    plan the scheduler builds is run again on the fresh engine and its
//!    tokens, per-sequence statuses and engine receipt must equal the logged
//!    result's (the measured `encode_ns` and `gpu_ns` are inputs and are fed
//!    back as logged);
//! 2. the decision log the replay produced must equal the one on disk, byte
//!    for byte;
//! 3. every regulator event the replay makes must reproduce the logged
//!    receipt at the same place, every logged receipt must be consumed, and
//!    `om_regulator::replay` of the log alone must succeed;
//! 4. the activation file is the one the manifest binds, or both are absent;
//!    the caller states the same attached part entry for entry
//!    ([`verify_run`]'s `attached`, `None` for a run that must record none);
//!    and every entry a log also states agrees with it
//!    ([`crate::activation::logged_entries`], and `pipeline_depth` 2 where
//!    the logs hold a step planned ahead);
//! 5. the core log the replay wrote must equal the one on disk under
//!    `om_core::replay::compare` (measured parts are ignored by it).
//!
//! A whole step the engine refused is not re-run: its failure came from the
//! engine's state at the time (a test breaks it on purpose), the replay's
//! fresh engine would not fail the same way, and the logged `StepFailed`
//! input is applied as logged.

use crate::activation::{logged_entries, Activation, ActivationEntry};
use crate::config::{DriveConfig, EngineSpec, LengthHistory, SchedPolicy};
use crate::journal::{
    read_journal, read_regular, Checkpoint, FILE_CHECKPOINTS, FILE_FAULT, LOG_FILES,
};
use crate::lane::{DraftLane, NO_LANE, STATED};
// `ForwardEnv` lets a caller inject a substrate, an accelerator, a kernel
// registry or model needs. It is reachable from outside the crate only
// under the `test-seam` feature (off by default; see Cargo.toml).
#[cfg(feature = "test-seam")]
pub use crate::pipeline::ForwardEnv;
#[cfg(not(feature = "test-seam"))]
use crate::pipeline::ForwardEnv;
#[cfg(feature = "test-seam")]
use crate::pipeline::Ran;
use crate::pipeline::{build_engine, Executed, Logs, Pipeline, ServedDepth};
use crate::policy::{refuse, RegSide};
use crate::record::mode_of;
use crate::record::mode_tag;
use crate::record::ForwardLog;
use crate::record::StepKernels;
#[cfg(feature = "test-seam")]
use crate::record::MAX_REQUEST_ID;
use crate::width::WidthSeeds;
use om_core::replay::compare;
#[cfg(feature = "test-seam")]
use om_core::Identity;
use om_core::{CoreLog, Entry};
use om_ir::digest::Digest32;
use om_ir::OmError;
use om_regulator::ir::regulator::Mode;
use om_regulator::RegulatorLog;
use om_sched::abi::StepResult;
use om_sched::policy::{RowCost, RowKind, WidthCost};
use om_sched::record::Decision;
use om_sched::record::InputEvent;
#[cfg(feature = "test-seam")]
use om_sched::record::NoPlanReason;
#[cfg(feature = "test-seam")]
use om_sched::types::Request;
#[cfg(feature = "test-seam")]
use om_sched::Completion;
use om_sched::{DecisionLog, InputLog, Output};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const MANIFEST_MAGIC: &[u8; 21] = b"om-drive-run-manifest";
pub const MANIFEST_VERSION: u16 = 3;
/// The version before the activation; still read.
pub const MANIFEST_VERSION_2: u16 = 2;
const MANIFEST_DIGEST_DOMAIN: &[u8] = b"om-drive-run-manifest-digest-v1";

pub const FILE_INPUTS: &str = "inputs.log";
pub const FILE_DECISIONS: &str = "decisions.log";
pub const FILE_CORE: &str = "core.log";
pub const FILE_REGULATOR: &str = "regulator.log";
pub const FILE_FORWARD: &str = "forward.log";
pub const FILE_MANIFEST: &str = "manifest.bin";
/// Packet INT-5. Only in a run that was given an activation.
pub const FILE_ACTIVATION: &str = "activation.bin";
/// Packet INT-4. Only in a run with seeded widths.
pub const FILE_WIDTH_SEEDS: &str = "width-seeds.bin";

/// The head of each of the run's logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunHeads {
    pub input: Digest32,
    pub decision: Digest32,
    pub core: Digest32,
    pub regulator: Digest32,
    pub forward: Digest32,
}

/// How many records each log holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunCounts {
    pub inputs: u64,
    pub decisions: u64,
    pub core_entries: u64,
    pub regulator_receipts: u64,
    pub forward_records: u64,
}

/// What binds the five logs of a run together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunManifest {
    /// [`MANIFEST_VERSION`] in a run this build writes; [`MANIFEST_VERSION_2`]
    /// in an older one, which has no `activation` field.
    pub version: u16,
    pub heads: RunHeads,
    /// The digest of the identity the core log was written under.
    pub identity: Digest32,
    /// The scheduler policy digest in every scheduler receipt.
    pub sched_policy: Digest32,
    /// The regulator policy digest in every regulator receipt.
    pub regulator_policy: Digest32,
    pub regulator_mode: Mode,
    /// Milliseconds per scheduler tick used to convert deadlines for the
    /// core log's `time_budget_ms`.
    pub ms_per_tick: u32,
    pub counts: RunCounts,
    /// The digest of the run's activation file (packet INT-5); `None` when
    /// the run recorded none.
    pub activation: Option<Digest32>,
}

fn manifest_digest(body: &[u8]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(MANIFEST_DIGEST_DOMAIN);
    h.update([0u8]);
    h.update(body);
    Digest32(h.finalize().into())
}

/// Bytes before the digest.
const BODY_LEN: usize = 21 + 2 + 8 * 32 + 1 + 4 + 5 * 8 + 1 + 32;
/// The whole encoding.
pub const MANIFEST_LEN: usize = BODY_LEN + 32;

/// Bytes before the digest in a manifest of `version`.
const fn body_len(version: u16) -> usize {
    if version == MANIFEST_VERSION_2 {
        BODY_LEN - 33
    } else {
        BODY_LEN
    }
}

impl RunManifest {
    /// The canonical encoding, the digest last.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MANIFEST_LEN);
        out.extend_from_slice(MANIFEST_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        for d in [
            self.heads.input,
            self.heads.decision,
            self.heads.core,
            self.heads.regulator,
            self.heads.forward,
            self.identity,
            self.sched_policy,
            self.regulator_policy,
        ] {
            out.extend_from_slice(&d.0);
        }
        out.push(mode_tag(self.regulator_mode));
        out.extend_from_slice(&self.ms_per_tick.to_le_bytes());
        for n in [
            self.counts.inputs,
            self.counts.decisions,
            self.counts.core_entries,
            self.counts.regulator_receipts,
            self.counts.forward_records,
        ] {
            out.extend_from_slice(&n.to_le_bytes());
        }
        if self.version != MANIFEST_VERSION_2 {
            out.push(u8::from(self.activation.is_some()));
            out.extend_from_slice(&self.activation.map_or([0u8; 32], |d| d.0));
        }
        let digest = manifest_digest(&out);
        out.extend_from_slice(&digest.0);
        out
    }

    /// The manifest's own digest: what the caller keeps.
    pub fn digest(&self) -> Digest32 {
        let bytes = self.encode();
        let mut d = [0u8; 32];
        d.copy_from_slice(&bytes[body_len(self.version)..]);
        Digest32(d)
    }

    /// Reads a manifest and checks its own digest. Returns the manifest.
    pub fn decode(bytes: &[u8]) -> Result<RunManifest, OmError> {
        let site = "drive.manifest";
        let not_the_length = |expected: usize| {
            refuse(
                site,
                "the manifest is not the length of the encoding",
                format!(
                    "file={FILE_MANIFEST}, offset=0, length={}, expected={expected}",
                    bytes.len()
                ),
            )
        };
        // The magic and the version come first: an older manifest is shorter,
        // and is refused as what it is.
        if bytes.len() < 23 {
            return Err(not_the_length(MANIFEST_LEN));
        }
        if &bytes[..21] != MANIFEST_MAGIC {
            return Err(refuse(
                site,
                "the file is not a run manifest",
                format!("file={FILE_MANIFEST}, offset=0"),
            ));
        }
        let version = u16::from_le_bytes([bytes[21], bytes[22]]);
        if version != MANIFEST_VERSION && version != MANIFEST_VERSION_2 {
            return Err(refuse(
                site,
                "the manifest is another version",
                format!("file={FILE_MANIFEST}, offset=21, version={version}, expected={MANIFEST_VERSION}"),
            ));
        }
        let body = body_len(version);
        if bytes.len() != body + 32 {
            return Err(not_the_length(body + 32));
        }
        let stored = &bytes[body..];
        let computed = manifest_digest(&bytes[..body]);
        if stored != computed.0 {
            return Err(refuse(
                site,
                "the manifest's own digest does not match its bytes",
                format!(
                    "file={FILE_MANIFEST}, offset={body}, stored={}, computed={computed}",
                    Digest32(
                        stored
                            .try_into()
                            .map_err(|_| refuse(site, "digest length", ""))?
                    )
                ),
            ));
        }
        let digest_at = |i: usize| -> Digest32 {
            let at = 23 + 32 * i;
            let mut d = [0u8; 32];
            d.copy_from_slice(&bytes[at..at + 32]);
            Digest32(d)
        };
        let mut at = 23 + 8 * 32;
        let mode = mode_of(bytes[at]).ok_or_else(|| {
            refuse(
                site,
                "the regulator mode is not a mode",
                format!("file={FILE_MANIFEST}, offset={at}, tag={}", bytes[at]),
            )
        })?;
        at += 1;
        let ms_per_tick = u32::from_le_bytes(
            bytes[at..at + 4]
                .try_into()
                .map_err(|_| refuse(site, "ms_per_tick", ""))?,
        );
        at += 4;
        let mut n = [0u64; 5];
        for slot in &mut n {
            *slot = u64::from_le_bytes(
                bytes[at..at + 8]
                    .try_into()
                    .map_err(|_| refuse(site, "count", ""))?,
            );
            at += 8;
        }
        let mut activation = [0u8; 32];
        let tag = if version == MANIFEST_VERSION_2 {
            0
        } else {
            activation.copy_from_slice(&bytes[at + 1..at + 33]);
            bytes[at]
        };
        let activation = match tag {
            0 if activation == [0; 32] => None,
            1 => Some(Digest32(activation)),
            tag => {
                return Err(refuse(
                    site,
                    "the activation is neither recorded nor absent",
                    format!("file={FILE_MANIFEST}, offset={at}, tag={tag}"),
                ))
            }
        };
        Ok(RunManifest {
            version,
            heads: RunHeads {
                input: digest_at(0),
                decision: digest_at(1),
                core: digest_at(2),
                regulator: digest_at(3),
                forward: digest_at(4),
            },
            identity: digest_at(5),
            sched_policy: digest_at(6),
            regulator_policy: digest_at(7),
            regulator_mode: mode,
            ms_per_tick,
            counts: RunCounts {
                inputs: n[0],
                decisions: n[1],
                core_entries: n[2],
                regulator_receipts: n[3],
                forward_records: n[4],
            },
            activation,
        })
    }
}

/// A written run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunRecord {
    pub dir: PathBuf,
    pub manifest: RunManifest,
    /// The manifest's digest, which [`verify_run`] wants.
    pub digest: Digest32,
    /// Bytes of each file: inputs, decisions, core, regulator, forward, manifest.
    pub bytes: [u64; 6],
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), OmError> {
    om_private::write_new_own(path, bytes).map_err(|e| {
        refuse(
            "drive.run",
            "cannot write the file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })
}

/// Writes `bytes` to the new file `path` so that the name holds all of them or
/// does not exist: under another name, synced, then renamed to `path` without
/// replacing anything, and the directory synced.
fn publish(path: &Path, bytes: &[u8]) -> Result<(), OmError> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    write_new(&part, bytes)?;
    rustix::fs::renameat_with(
        rustix::fs::CWD,
        &part,
        rustix::fs::CWD,
        path,
        rustix::fs::RenameFlags::NOREPLACE,
    )
    .map_err(std::io::Error::from)
    .and_then(|()| om_private::sync_parent(path))
    .map_err(|e| {
        refuse(
            "drive.run",
            "cannot give the file its name",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })
}

/// The manifest of a run's logs as they stand.
pub(crate) fn manifest_of(logs: &Logs, ms_per_tick: u32) -> RunManifest {
    RunManifest {
        version: MANIFEST_VERSION,
        heads: RunHeads {
            input: logs.inputs.head(),
            decision: logs.decisions.head(),
            core: logs.core.head(),
            regulator: logs.regulator.head(),
            forward: logs.forward.head(),
        },
        identity: logs.core.identity().digest(),
        sched_policy: logs.sched_policy,
        regulator_policy: om_regulator::policy_digest(logs.regulator.policy()),
        regulator_mode: logs.regulator.policy().mode(),
        ms_per_tick,
        counts: RunCounts {
            inputs: logs.inputs.len() as u64,
            decisions: logs.decisions.len() as u64,
            core_entries: logs.core.entry_count() as u64,
            regulator_receipts: logs.regulator.len() as u64,
            forward_records: logs.forward.len() as u64,
        },
        activation: logs.activation.as_ref().map(Activation::digest),
    }
}

/// Writes a run that had no journal, from its logs, which are whole. (A
/// journaled run's files come from its journal, `Journal::write_logs`.)
pub(crate) fn write_run(logs: Logs, ms_per_tick: u32, dir: &Path) -> Result<RunRecord, OmError> {
    fs::create_dir_all(dir).map_err(|e| {
        refuse(
            "drive.run",
            "cannot create the run directory",
            format!("path={}, error=\"{e}\"", dir.display()),
        )
    })?;
    let inputs = logs.inputs.whole()?.encode();
    let decisions = logs.decisions.whole()?.encode();
    let regulator = logs.regulator.whole()?.encode();
    let forward = logs.forward.encode();
    let manifest = manifest_of(&logs, ms_per_tick);
    write_new(&dir.join(FILE_INPUTS), &inputs)?;
    write_new(&dir.join(FILE_DECISIONS), &decisions)?;
    let head = logs.core.write_new(&dir.join(FILE_CORE))?;
    if head != manifest.heads.core {
        return Err(refuse(
            "drive.run",
            "the core log's head changed between sealing and writing",
            format!("sealed={}, written={head}", manifest.heads.core),
        ));
    }
    write_new(&dir.join(FILE_REGULATOR), &regulator)?;
    write_new(&dir.join(FILE_FORWARD), &forward)?;
    if let Some(seeds) = &logs.width_seeds {
        write_new(&dir.join(FILE_WIDTH_SEEDS), &seeds.encode())?;
    }
    if let Some(activation) = &logs.activation {
        write_new(&dir.join(FILE_ACTIVATION), &activation.encode())?;
    }
    let core_len = fs::metadata(dir.join(FILE_CORE))
        .map(|m| m.len())
        .map_err(|e| {
            refuse(
                "drive.run",
                "cannot stat the core log",
                format!("error=\"{e}\""),
            )
        })?;
    let logs = [
        inputs.len() as u64,
        decisions.len() as u64,
        core_len,
        regulator.len() as u64,
        forward.len() as u64,
    ];
    write_manifest(manifest, logs, dir)
}

/// Writes `manifest.bin` beside the five logs, of `logs` bytes each: the run
/// is closed from here on.
pub(crate) fn write_manifest(
    manifest: RunManifest,
    logs: [u64; 5],
    dir: &Path,
) -> Result<RunRecord, OmError> {
    let encoded = manifest.encode();
    publish(&dir.join(FILE_MANIFEST), &encoded)?;
    let [inputs, decisions, core, regulator, forward] = logs;
    Ok(RunRecord {
        dir: dir.to_path_buf(),
        digest: manifest.digest(),
        manifest,
        bytes: [
            inputs,
            decisions,
            core,
            regulator,
            forward,
            encoded.len() as u64,
        ],
    })
}

/// The activation a run directory records, `None` when it has no such file.
pub fn recorded_activation(dir: &Path) -> Result<Option<Activation>, OmError> {
    match read_regular(&dir.join(FILE_ACTIVATION)) {
        Ok(bytes) => Activation::decode(&bytes)
            .map(Some)
            .map_err(|e| named(FILE_ACTIVATION, e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(refuse(
            "drive.verify",
            "cannot read the file",
            format!("file={FILE_ACTIVATION}, error=\"{e}\""),
        )),
    }
}

/// The activation the manifest binds, once it is the one the caller states:
/// `now` is the attached part the caller computed, `None` for a caller that
/// states no activation.
fn check_activation(
    dir: &Path,
    manifest: &RunManifest,
    now: Option<&[ActivationEntry]>,
) -> Result<Option<Activation>, OmError> {
    let at = |what: &str, detail: String| {
        Err(refuse(
            "drive.verify",
            what,
            format!("file={FILE_ACTIVATION}, {detail}"),
        ))
    };
    let recorded = recorded_activation(dir)?;
    let found = recorded.as_ref().map(Activation::digest);
    if found != manifest.activation {
        let show = |d: Option<Digest32>| d.map_or("none".to_string(), |d| d.to_string());
        return at(
            "the activation file is not the one the manifest binds",
            format!(
                "offset=0, file_digest={}, manifest={}",
                show(found),
                show(manifest.activation)
            ),
        );
    }
    match (&recorded, now) {
        (None, None) => Ok(None),
        // The run was made before activations were recorded.
        (None, Some(_)) if manifest.version == MANIFEST_VERSION_2 => Ok(None),
        (Some(a), None) => at(
            "the run records an activation and the caller states none",
            format!("offset=0, recorded={}", a.digest()),
        ),
        (None, Some(_)) => at(
            "the caller states an activation and the run records none",
            "offset=0".to_string(),
        ),
        (Some(a), Some(now)) => match a.attached_difference(now) {
            Some(difference) => at(
                "the run was made under another activation than this verifier attaches",
                format!("offset=0, {difference}"),
            ),
            None => Ok(recorded),
        },
    }
}

/// Packet INT-7. What the steps of a written run cost, by kind and rows:
/// the steps with a measurement and the mean of `encode_ns` over rows, from
/// the logged step results and the logged plans, which is what the core
/// itself holds ([`om_sched::SchedulerCore::row_costs`]). A step's kind is
/// read from its plan: the query tokens of its `Planned` decision and the
/// drafts of the `Drafted` decision before it.
///
/// A log written before INT-7 holds no `Drafted` decision (tag 26), so a
/// verify pass of a draft-lane run recorded then reads as a decode step of
/// one row here. Such a run is not read by the width store (its policy is
/// version 2, refused by digest); any other caller re-makes the run first.
pub fn row_costs(dir: &Path, manifest: &RunManifest) -> Result<Vec<RowCost>, OmError> {
    let decisions =
        DecisionLog::decode_verified(&read(dir, FILE_DECISIONS)?, manifest.heads.decision)
            .map_err(|e| named(FILE_DECISIONS, e))?;
    // By plan id: the kind and the rows the plan is filed under.
    let mut plans: BTreeMap<u64, (RowKind, u32)> = BTreeMap::new();
    let mut drafts = 0;
    for r in decisions.receipts() {
        match &r.body().decision {
            Decision::Drafted { drafts: n, .. } => drafts += n,
            Decision::Planned {
                plan_id, entries, ..
            } => {
                let kind = RowKind::of(entries.iter().map(|e| e.query_len), drafts);
                let rows = kind.rows(entries.len() as u32, drafts);
                if rows == 0 {
                    return Err(named(
                        FILE_DECISIONS,
                        OmError::Refused(format!(
                            "drive.row_costs: a plan of no rows (plan_id={plan_id})"
                        )),
                    ));
                }
                plans.insert(*plan_id, (kind, rows));
                drafts = 0;
            }
            Decision::NoPlan { .. } => drafts = 0,
            _ => {}
        }
    }
    let inputs = InputLog::decode_verified(&read(dir, FILE_INPUTS)?, manifest.heads.input)
        .map_err(|e| named(FILE_INPUTS, e))?;
    let mut by_key: BTreeMap<(RowKind, u32), (u64, u128)> = BTreeMap::new();
    for r in inputs.receipts() {
        let InputEvent::StepResult(res) = &r.body().event else {
            continue;
        };
        if res.seqs.is_empty() || res.encode_ns == 0 {
            continue;
        }
        let Some(&(kind, rows)) = plans.get(&res.plan_id) else {
            return Err(named(
                FILE_INPUTS,
                OmError::Refused(format!(
                    "drive.row_costs: a step result names a plan the decisions do not hold (plan_id={})",
                    res.plan_id
                )),
            ));
        };
        let e = by_key.entry((kind, rows)).or_default();
        e.0 += 1;
        e.1 += u128::from((res.encode_ns / u64::from(rows)).max(1));
    }
    Ok(by_key
        .into_iter()
        .map(|((kind, rows), (count, sum))| RowCost {
            kind,
            rows,
            count,
            // A mean of u64 values is one.
            mean_ns_per_row: (sum / u128::from(count)) as u64,
        })
        .collect())
}

/// Packet INT-7. The one read of a measured step cost: nanoseconds per row
/// and the steps behind it, for `kind` at exactly `rows`. Nothing is
/// interpolated: a kind and row count no step was measured at is refused by
/// name with what was measured.
pub fn row_cost(costs: &[RowCost], kind: RowKind, rows: u32) -> Result<(u64, u64), OmError> {
    costs
        .iter()
        .find(|c| c.kind == kind && c.rows == rows)
        .map(|c| (c.mean_ns_per_row, c.count))
        .ok_or_else(|| {
            let held: Vec<String> = costs
                .iter()
                .map(|c| format!("{:?}:{}", c.kind, c.rows))
                .collect();
            OmError::Refused(format!(
                "drive.row_cost: no step of this kind and row count was measured (kind={kind:?}, rows={rows}, measured=[{}])",
                held.join(" ")
            ))
        })
}

/// Packet INT-4. What the decode steps of a written run cost, by the rows
/// they held ([`row_costs`], kind [`RowKind::Decode`]): the core's own
/// width observation rule. A step of `n` rows is what a step at width `n`
/// costs when the load fills it; the width in force is not read, because a
/// wider cap changes nothing about a step the load did not fill.
pub fn width_costs(dir: &Path, manifest: &RunManifest) -> Result<Vec<WidthCost>, OmError> {
    Ok(row_costs(dir, manifest)?
        .into_iter()
        .filter(|c| c.kind == RowKind::Decode)
        .map(|c| WidthCost {
            rows: c.rows,
            count: c.count,
            mean_ns_per_row: c.mean_ns_per_row,
        })
        .collect())
}

/// The seeds a run directory records, `None` when it has no such file.
fn recorded_seeds(dir: &Path) -> Result<Option<WidthSeeds>, OmError> {
    match read_regular(&dir.join(FILE_WIDTH_SEEDS)) {
        Ok(bytes) => WidthSeeds::decode(&bytes)
            .map(Some)
            .map_err(|e| named(FILE_WIDTH_SEEDS, e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(refuse(
            "drive.verify",
            "cannot read the file",
            format!("file={FILE_WIDTH_SEEDS}, error=\"{e}\""),
        )),
    }
}

/// What a verification checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub manifest: RunManifest,
    /// Inputs replayed.
    pub inputs: usize,
    /// Plans run again on the fresh engine.
    pub plans_rerun: usize,
    /// Whole steps the engine refused in the run, applied as logged.
    pub plans_failed_as_logged: usize,
    pub decisions: usize,
    pub core_entries: usize,
    pub regulator_receipts: usize,
    pub forward_records: usize,
    /// Packet F3-CAPTURE. The depth the replay ran at: `asked` is the depth
    /// the log shows (2 when it holds a request for a step ahead), `depth`
    /// the depth served, and `no_ahead` why the run's configuration (its
    /// Open and its draft lane) can never plan a step ahead.
    pub served: ServedDepth,
}

fn named(file: &str, e: OmError) -> OmError {
    match e {
        OmError::Refused(m) => OmError::Refused(format!("drive.verify: file={file}: {m}")),
        other => OmError::Refused(format!("drive.verify: file={file}: {other}")),
    }
}

fn read(dir: &Path, file: &str) -> Result<Vec<u8>, OmError> {
    read_regular(&dir.join(file)).map_err(|e| {
        refuse(
            "drive.verify",
            "cannot read the file",
            format!("file={file}, error=\"{e}\""),
        )
    })
}

fn same_result(a: &StepResult, b: &StepResult) -> bool {
    a.plan_id == b.plan_id
        && a.status == b.status
        && a.seqs == b.seqs
        && a.tokens == b.tokens
        && a.receipt_sha256 == b.receipt_sha256
}

/// Result of [`run_with_env`]: the written run record, the encoded bytes
/// of every `StepPlan` executed (in step order), and the completions.
/// Only under the `test-seam` feature.
#[cfg(feature = "test-seam")]
#[derive(Clone, Debug)]
pub struct EnvRun {
    pub record: RunRecord,
    pub executed_plans: Vec<Vec<u8>>,
    pub completions: Vec<Completion>,
}

/// Runs `requests` through the driver [`Pipeline`] with the supplied
/// [`ForwardEnv`] and writes the run directory `dir`, using the same
/// submit-step-conclude loop as [`crate::Driver`]. Only under the
/// `test-seam` feature: a normal caller cannot inject a substrate or an
/// accelerator.
#[cfg(feature = "test-seam")]
pub fn run_with_env(
    cfg: DriveConfig,
    spec: &EngineSpec,
    identity: Identity,
    requests: Vec<Request>,
    env: &ForwardEnv,
    dir: &Path,
) -> Result<EnvRun, OmError> {
    let ms = cfg.ms_per_tick;
    let kernels = StepKernels::of(spec)?;
    let engine = build_engine(&cfg, spec, &identity)?;
    let mut pipe = Pipeline::open_with(
        &cfg,
        engine,
        identity,
        RegSide::live(cfg.regulator),
        spec.executor.backend(),
        env,
        kernels,
        spec.draft.clone(),
    )?;
    let mut completions = Vec::new();
    for req in requests {
        if req.id > MAX_REQUEST_ID {
            return Err(refuse(
                "drive.submit",
                "the request id is not below 2^48",
                format!("id={}, max={MAX_REQUEST_ID}", req.id),
            ));
        }
        match pipe.apply(InputEvent::Submit(req))? {
            Output::Queued => {}
            Output::Refused(r) => {
                return Err(refuse(
                    "drive.submit",
                    "the scheduler refused a request",
                    format!("refusal=\"{r}\""),
                ));
            }
            other => {
                return Err(refuse(
                    "drive.submit",
                    "the scheduler answered a submit with another output",
                    format!("output={other:?}"),
                ));
            }
        }
        completions.append(&mut pipe.completions);
    }
    let mut executed_plans = Vec::new();
    loop {
        if pipe.core.is_idle() {
            break;
        }
        let out = pipe.apply(InputEvent::RequestStep)?;
        completions.append(&mut pipe.completions);
        let plan = match out {
            Output::Plan { plan, .. } => plan,
            Output::NoPlan {
                reason: NoPlanReason::Idle,
                ..
            } => break,
            Output::NoPlan { reason, .. } => {
                return Err(refuse(
                    "drive.run",
                    "work exists and the scheduler planned nothing",
                    format!("reason={reason:?}"),
                ));
            }
            other => {
                return Err(refuse(
                    "drive.step",
                    "the scheduler answered a step request with another output",
                    format!("output={other:?}"),
                ));
            }
        };
        let plan_id = plan.plan_id();
        executed_plans.push(plan.encode());
        let executed = pipe.execute(&plan)?;
        let ran = pipe.conclude(&plan, executed)?;
        match ran {
            Ran::Result { result, .. } => match pipe.apply(InputEvent::StepResult(result))? {
                Output::Stepped { .. } => {}
                other => {
                    return Err(refuse(
                        "drive.step",
                        "the scheduler did not take the engine's result",
                        format!("plan_id={plan_id}, output={other:?}"),
                    ));
                }
            },
            Ran::Failed { status } => {
                match pipe.apply(InputEvent::StepFailed { plan_id, status })? {
                    Output::StepFailed { .. } => {}
                    other => {
                        return Err(refuse(
                            "drive.step",
                            "the scheduler did not take the engine's failure",
                            format!("plan_id={plan_id}, output={other:?}"),
                        ));
                    }
                }
            }
        }
        completions.append(&mut pipe.completions);
        pipe.conserved()?;
    }
    let logs = pipe.into_logs()?;
    let record = write_run(logs, ms, dir)?;
    Ok(EnvRun {
        record,
        executed_plans,
        completions,
    })
}

/// Verifies a run directory against the digest of its manifest, which the
/// caller holds. See the module documentation for what it checks. `spec`
/// is the engine the run used: the model description is not in any log (the
/// identity binds its geometry digest, not the description), so the caller
/// states it, and the fresh engine's refusal or its different receipts say
/// when it was not the one. `attached` is the attached part of the run's
/// activation as the caller computes it now, from the engine it attached:
/// any entry that differs is refused, and so is `None` for a run that
/// records an activation. A run of manifest version 2 predates activations:
/// it verifies whatever the caller states, and records none.
///
/// The answer depends on the build and the machine that verify. The forward
/// log records what the kernel enumeration saw of them (the substrate, the
/// accelerator probe, the registry this build ships), and the replay
/// enumerates again with its own: a record made where one of these differs is
/// refused at the forward log, though nothing in it is damaged. A difference
/// of holes is refused as "recorded by another build or machine", with both.
pub fn verify_run(
    dir: &Path,
    expected_manifest_digest: Digest32,
    spec: &EngineSpec,
    attached: Option<&[ActivationEntry]>,
) -> Result<Verified, OmError> {
    verify_run_inner(dir, expected_manifest_digest, spec, attached, None, None)
}

/// As [`verify_run`], using `env` for the forward-pass enumerator (machine
/// probes, kernel registry and model needs). Only under the `test-seam`
/// feature.
#[cfg(feature = "test-seam")]
pub fn verify_run_with(
    dir: &Path,
    expected_manifest_digest: Digest32,
    spec: &EngineSpec,
    env: &ForwardEnv,
) -> Result<Verified, OmError> {
    verify_run_inner(dir, expected_manifest_digest, spec, None, Some(env), None)
}

/// What [`verify_unclosed`] found and checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedUnclosed {
    /// The replay up to the last whole checkpoint, as [`verify_run`] reports
    /// it; its manifest is the checkpoint's.
    pub verified: Verified,
    /// The last whole checkpoint, and its digest.
    pub checkpoint: Checkpoint,
    pub checkpoint_digest: Digest32,
    /// Whole checkpoints in the file.
    pub checkpoints: usize,
    /// Bytes of the last record (frames and checkpoint) when the run was
    /// writing it as it stopped, or it is damaged (dropped).
    pub torn_checkpoint_bytes: usize,
    /// The text of `fault.txt` when the run stopped on a fault; `None` when
    /// it ended with no word (a kill, a power loss).
    pub fault: Option<String>,
}

/// Packet WAL-1. Verifies a run that did not close (no `manifest.bin`): one
/// that stopped on a fault, or was killed. Reads `checkpoints.log` (see
/// [`crate::journal`]), takes the last whole checkpoint, rebuilds each log
/// from the journal's frames up to it, and checks the record as [`verify_run`] does against
/// that checkpoint's manifest, with two differences an unclosed run needs: a
/// request may have steps and no request receipt yet, and plans may be in
/// flight at the end (each is handed to the replay's engine where the run
/// handed it over, and not finished).
///
/// There is no digest the caller holds: this proves the record consistent
/// and its replay equal, not that it is the record the server wrote. The
/// caller can compare [`VerifiedUnclosed::checkpoint_digest`] with one it
/// kept. A closed run is refused: verify it with its manifest digest.
pub fn verify_unclosed(
    dir: &Path,
    spec: &EngineSpec,
    attached: Option<&[ActivationEntry]>,
) -> Result<VerifiedUnclosed, OmError> {
    // A manifest that does not decode, beside the journal, was left in part by
    // a kill: the run did not close.
    let in_part = || {
        dir.join(FILE_CHECKPOINTS).exists()
            && read_regular(&dir.join(FILE_MANIFEST))
                .is_ok_and(|bytes| RunManifest::decode(&bytes).is_err())
    };
    if dir.join(FILE_MANIFEST).exists() && !in_part() {
        return Err(refuse(
            "drive.verify",
            "the run closed: verify it with the manifest digest it was given",
            format!("file={FILE_MANIFEST}"),
        ));
    }
    let journal = read_journal(dir)?;
    let found = &journal.checkpoints;
    let Some(last) = found.all.last().copied() else {
        return Err(refuse(
            "drive.verify",
            "the run has no whole checkpoint",
            format!("file={FILE_CHECKPOINTS}, torn_bytes={}", found.torn_bytes),
        ));
    };
    let text = read_regular(&dir.join(FILE_FAULT))
        .and_then(|b| String::from_utf8(b).map_err(std::io::Error::other));
    let fault = match text {
        Ok(t) => Some(t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(refuse(
                "drive.verify",
                "cannot read the file",
                format!("file={FILE_FAULT}, error=\"{e}\""),
            ))
        }
    };
    let digest = last.manifest.digest();
    let verified = verify_run_inner(
        dir,
        digest,
        spec,
        attached,
        None,
        Some((&last, &journal.logs)),
    )?;
    Ok(VerifiedUnclosed {
        verified,
        checkpoint_digest: last.digest(),
        checkpoint: last,
        checkpoints: found.all.len(),
        torn_checkpoint_bytes: found.torn_bytes,
        fault,
    })
}

/// `unclosed`: the checkpoint an unclosed run is verified up to (packet
/// WAL-1) and the logs rebuilt from its journal up to it; its manifest
/// stands for `manifest.bin` and the logs for the log files.
fn verify_run_inner(
    dir: &Path,
    expected_manifest_digest: Digest32,
    spec: &EngineSpec,
    attached: Option<&[ActivationEntry]>,
    env: Option<&ForwardEnv>,
    unclosed: Option<(&Checkpoint, &[Vec<u8>; 5])>,
) -> Result<Verified, OmError> {
    let manifest = match unclosed {
        None => RunManifest::decode(&read(dir, FILE_MANIFEST)?)?,
        Some((c, _)) => c.manifest,
    };
    // A closed run's logs are its files; an unclosed one's are rebuilt from
    // its journal.
    let read = |dir: &Path, file: &str| -> Result<Vec<u8>, OmError> {
        match unclosed {
            None => read(dir, file),
            Some((_, logs)) => LOG_FILES
                .iter()
                .position(|f| *f == file)
                .map(|k| logs[k].clone())
                .ok_or_else(|| {
                    refuse(
                        "drive.verify",
                        "an unclosed run's journal holds no such log",
                        format!("file={file}"),
                    )
                }),
        }
    };
    if manifest.digest() != expected_manifest_digest {
        return Err(refuse(
            "drive.verify",
            "the manifest is not the one the caller holds",
            format!(
                "file={FILE_MANIFEST}, offset={}, held={expected_manifest_digest}, found={}",
                body_len(manifest.version),
                manifest.digest()
            ),
        ));
    }
    let activation = check_activation(dir, &manifest, attached)?;
    // Packet DRAFT-ON. A lane whose prices the run measured is replayed at
    // the prices the run states; its scheduler policy's digest, compared
    // below, hashes them.
    let recorded_lane;
    let spec = match &spec.draft {
        Some(l) if l.is_measured_at_open() => {
            let said = activation.as_ref().and_then(|a| a.get(STATED));
            recorded_lane = EngineSpec {
                draft: DraftLane::from_stated(said.map_or(NO_LANE, |e| &e.value))
                    .map_err(|e| named(FILE_ACTIVATION, e))?,
                ..spec.clone()
            };
            &recorded_lane
        }
        _ => spec,
    };
    let inputs = InputLog::decode_verified(&read(dir, FILE_INPUTS)?, manifest.heads.input)
        .map_err(|e| named(FILE_INPUTS, e))?;
    let decisions =
        DecisionLog::decode_verified(&read(dir, FILE_DECISIONS)?, manifest.heads.decision)
            .map_err(|e| named(FILE_DECISIONS, e))?;
    let core_bytes = read(dir, FILE_CORE)?;
    let recorded = match unclosed {
        None => CoreLog::decode_verified(&core_bytes, manifest.heads.core),
        Some(_) => CoreLog::decode_verified_unclosed(&core_bytes, manifest.heads.core),
    }
    .map_err(|e| named(FILE_CORE, e))?;
    let reg_log =
        RegulatorLog::decode_verified(&read(dir, FILE_REGULATOR)?, manifest.heads.regulator)
            .map_err(|e| named(FILE_REGULATOR, e))?;
    let forward = ForwardLog::decode_verified(&read(dir, FILE_FORWARD)?, manifest.heads.forward)
        .map_err(|e| named(FILE_FORWARD, e))?;
    if forward.mode() != manifest.regulator_mode {
        return Err(refuse(
            "drive.verify",
            "the forward log's mode is not the manifest's",
            format!(
                "file={FILE_FORWARD}, offset=18, log={:?}, manifest={:?}",
                forward.mode(),
                manifest.regulator_mode
            ),
        ));
    }

    for (file, what, found, held) in [
        (
            FILE_CORE,
            "identity",
            recorded.identity().digest(),
            manifest.identity,
        ),
        (
            FILE_REGULATOR,
            "regulator policy",
            om_regulator::policy_digest(reg_log.policy()),
            manifest.regulator_policy,
        ),
    ] {
        if found != held {
            return Err(refuse(
                "drive.verify",
                "a log's own header disagrees with the manifest",
                format!("file={file}, field={what}, log={found}, manifest={held}"),
            ));
        }
    }
    if reg_log.policy().mode() != manifest.regulator_mode {
        return Err(refuse(
            "drive.verify",
            "the regulator log's mode is not the manifest's",
            format!(
                "file={FILE_REGULATOR}, log={:?}, manifest={:?}",
                reg_log.policy().mode(),
                manifest.regulator_mode
            ),
        ));
    }
    let counts = RunCounts {
        inputs: inputs.len() as u64,
        decisions: decisions.len() as u64,
        core_entries: recorded.entries().len() as u64,
        regulator_receipts: reg_log.receipts().len() as u64,
        forward_records: forward.len() as u64,
    };
    if counts != manifest.counts {
        return Err(refuse(
            "drive.verify",
            "the logs hold other counts than the manifest states",
            format!("logs={counts:?}, manifest={:?}", manifest.counts),
        ));
    }
    let Some(first) = inputs.receipts().first() else {
        return Err(refuse(
            "drive.verify",
            "the input log is empty",
            format!("file={FILE_INPUTS}"),
        ));
    };
    if first.body().policy != manifest.sched_policy {
        return Err(refuse(
            "drive.verify",
            "the input log was made under another scheduler policy than the manifest names",
            format!(
                "file={FILE_INPUTS}, receipt=0, log={}, manifest={}",
                first.body().policy,
                manifest.sched_policy
            ),
        ));
    }
    let InputEvent::Open { config, .. } = &first.body().event else {
        return Err(refuse(
            "drive.verify",
            "the first input is not an Open",
            format!("file={FILE_INPUTS}, receipt=0"),
        ));
    };

    // The replay: the same pipeline, fed the logged inputs, at the depth
    // the live run had (a run that asked for steps ahead ran at depth 2;
    // the pipeline serves 1 to a configuration that can never plan one,
    // packet F3-CAPTURE).
    let verify_depth = if inputs
        .receipts()
        .iter()
        .any(|r| matches!(r.body().event, InputEvent::RequestStepAhead))
    {
        2
    } else {
        1
    };
    // Packet LENGTH-HISTORY: reading the run's measured lengths is another
    // scheduler policy, so the record's policy digest says whether the run
    // did. Any other digest replays withheld and is compared below.
    let drafts = spec.draft.as_ref().map(|l| l.rules());
    let history_digest = om_sched::policy::policy_digest_of(
        crate::policy::HISTORY_POLICY_NAME,
        crate::policy::HISTORY_POLICY_VERSION,
        crate::policy::HISTORY_RULES,
        drafts.as_deref(),
    );
    let length_history = if manifest.sched_policy == history_digest {
        LengthHistory::InRun
    } else {
        LengthHistory::Withheld
    };
    // Packet SC-1: the reuse policy, plain (off, shadow) or regulated
    // (acting), is named by its own digests; any other replays over
    // fcfs-lazy-lru and is compared below.
    let reuse_digests = [
        om_sched::policy::policy_digest_of(
            om_sched::policy::REUSE_POLICY_NAME,
            om_sched::policy::REUSE_POLICY_VERSION,
            om_sched::policy::REUSE_RULES,
            drafts.as_deref(),
        ),
        om_sched::policy::policy_digest_of(
            crate::policy::REUSE_ACTING_POLICY_NAME,
            crate::policy::REUSE_ACTING_POLICY_VERSION,
            crate::policy::REUSE_ACTING_RULES,
            drafts.as_deref(),
        ),
    ];
    // Packet SC-2: the lane policy, by its own two digests.
    let lane_digests = [
        om_sched::policy::policy_digest_of(
            om_sched::policy::LANE_POLICY_NAME,
            om_sched::policy::LANE_POLICY_VERSION,
            om_sched::Policy::rules(&om_sched::FcfsLane),
            drafts.as_deref(),
        ),
        om_sched::policy::policy_digest_of(
            crate::policy::LANE_ACTING_POLICY_NAME,
            crate::policy::LANE_ACTING_POLICY_VERSION,
            crate::policy::lane_acting_rules(),
            drafts.as_deref(),
        ),
    ];
    // Packet SC-4: the width policy over the lane policy, by its own two
    // digests. Its answers read only logged step costs and the run's
    // recorded seeds (packet INT-4), so it replays with the reported costs
    // whatever the run was fed.
    let width_seeds = recorded_seeds(dir)?;
    let width_digests_of = |rule: crate::width::WidthRule| {
        [
            om_sched::Policy::rules(&om_sched::FcfsLane),
            crate::policy::lane_acting_rules(),
        ]
        .map(|inner| {
            om_sched::policy::policy_digest_of(
                crate::width::WIDTH_POLICY_NAME,
                rule.version(),
                &crate::width::width_rules_of(rule, inner, width_seeds.as_ref()),
                drafts.as_deref(),
            )
        })
    };
    // Packet WIDTH-ROWS: a record made under version 3 replays under it.
    let width_now = width_digests_of(crate::width::WidthRule::RowsRun);
    let width_v3 = width_digests_of(crate::width::WidthRule::PlannedWidth);
    let width_digests = [width_now[0], width_now[1], width_v3[0], width_v3[1]];
    if width_seeds.is_some() && !width_digests.contains(&manifest.sched_policy) {
        return Err(refuse(
            "drive.verify",
            "the recorded width seeds are not the ones the run's scheduler policy binds",
            format!(
                "file={FILE_WIDTH_SEEDS}, manifest={}",
                manifest.sched_policy
            ),
        ));
    }
    // Only the width policy logs a width: a run that did, under none of its
    // unseeded digests and with no record of seeds, has lost the record.
    if width_seeds.is_none()
        && !width_digests.contains(&manifest.sched_policy)
        && decisions
            .receipts()
            .iter()
            .any(|r| matches!(r.body().decision, Decision::Width { .. }))
    {
        return Err(refuse(
            "drive.verify",
            "the run set widths under a seeded policy and the record of its width seeds is missing (or the run is under another width policy version)",
            format!(
                "file={FILE_WIDTH_SEEDS}, manifest={}",
                manifest.sched_policy
            ),
        ));
    }
    let sched_policy = if reuse_digests.contains(&manifest.sched_policy) {
        SchedPolicy::FcfsReuse
    } else if lane_digests.contains(&manifest.sched_policy) {
        SchedPolicy::FcfsLane
    } else if width_v3.contains(&manifest.sched_policy) {
        SchedPolicy::FcfsLaneWidthV3
    } else if width_now.contains(&manifest.sched_policy) {
        SchedPolicy::FcfsLaneWidth
    } else {
        SchedPolicy::FcfsLazyLru
    };
    let cfg = DriveConfig {
        sched: config.clone(),
        regulator: *reg_log.policy(),
        ms_per_tick: manifest.ms_per_tick,
        pipeline_depth: verify_depth,
        length_history,
        sched_policy,
        step_cost: crate::config::StepCost::Reported,
        width_seeds,
        activation: None,
    };
    let identity = recorded.identity().clone();
    // The record states whether the run bound kernels (K-R3): a run whose
    // steps name them is replayed with the kernels the spec binds, and the
    // replay's steps must name the same; a run whose steps do not (every
    // run recorded before kernels were bound) is replayed binding none.
    let names_kernels = recorded
        .entries()
        .iter()
        .any(|e| matches!(e, Entry::Step(s) if !s.body().is_version_1()));
    let kernels = if names_kernels {
        match StepKernels::of(spec).map_err(|e| named("engine", e))? {
            Some(k) => Some(k),
            None => {
                return Err(refuse(
                    "drive.verify",
                    "the run's steps name their kernels and the engine spec binds none",
                    format!("file={FILE_CORE}"),
                ))
            }
        }
    } else {
        None
    };
    let engine = build_engine(&cfg, spec, &identity).map_err(|e| named("engine", e))?;
    let owned_env;
    let forward_env = match env {
        Some(e) => e,
        None => {
            owned_env = ForwardEnv::shipped().map_err(|e| named("forward", e))?;
            &owned_env
        }
    };
    let mut pipe = Pipeline::open_with(
        &cfg,
        engine,
        identity,
        RegSide::replaying(&reg_log),
        spec.executor.backend(),
        forward_env,
        kernels,
        spec.draft.clone(),
    )
    .map_err(|e| named(FILE_INPUTS, e))?;
    pipe.record_states_as(recorded.states())
        .map_err(|e| named(FILE_CORE, e))?;
    // The scheduler policy's digest hashes the draft rule (packet B1-LANE):
    // a replay without the run's draft lane, or with another length, is
    // another policy, and is named as that before the Open is compared.
    let replay_policy = pipe.inputs.receipts()[0].body().policy;
    if replay_policy != manifest.sched_policy {
        return Err(refuse(
            "drive.verify",
            "the replay's scheduler policy is not the one the run was made under (a draft lane is part of the policy: replay with the run's draft flags)",
            format!(
                "file={FILE_MANIFEST}, logged={}, replay={replay_policy}, replay_draft={}",
                manifest.sched_policy,
                spec.draft.as_ref().map_or("none".to_string(), |l| format!("{:?} {:?}", l.length, l.source)),
            ),
        ));
    }
    if pipe.inputs.receipts()[0].digest() != first.digest() {
        return Err(refuse(
            "drive.verify",
            "the pools a fresh engine hands out are not the logged Open's",
            format!("file={FILE_INPUTS}, receipt=0"),
        ));
    }
    if let Some(a) = &activation {
        let logged = logged_entries(
            &cfg.sched,
            manifest.regulator_mode,
            cfg.sched_policy,
            cfg.width_seeds.as_ref(),
        );
        // The depth is in the record only when a step was planned ahead.
        let depth = a.get("pipeline_depth").filter(|_| pipe.served().depth == 2);
        for (name, want) in logged
            .into_iter()
            .chain(depth.map(|_| ("pipeline_depth", Some("2".to_string()))))
        {
            let got = a.get(name).map(|e| e.value.as_str());
            if got != want.as_deref() {
                return Err(refuse(
                    "drive.verify",
                    "the activation states another value than the run's own record",
                    format!(
                        "file={FILE_ACTIVATION}, offset=0, entry={name}, activation={}, record={}",
                        got.unwrap_or("absent"),
                        want.as_deref().unwrap_or("absent")
                    ),
                ));
            }
        }
    }
    // Stage OFF. A run that spilled checkpoints is replayed with a store of
    // its own, empty, in a temporary directory: the replay's spills read its
    // own engine's slots and its restores write them back, so the replayed
    // steps resume from bytes the replay computed, never from the run's
    // files. The directory is removed when the replay ends.
    let _restore_dir = if config.spill_snapshots {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!(
            "om-verify-restore-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        pipe.attach_restore_points(&d)
            .map_err(|e| named("restore", e))?;
        // The run's disk budgets are in its log; this disk's room is not asked.
        pipe.set_room(None);
        Some(TempDir(d))
    } else {
        None
    };
    let receipts = inputs.receipts();
    let mut in_flight: std::collections::VecDeque<om_sched::abi::StepPlan> =
        std::collections::VecDeque::new();
    let mut plans_rerun = 0usize;
    let mut plans_failed = 0usize;
    let mut i = 1usize;
    let check = |pipe: &Pipeline, i: usize| -> Result<(), OmError> {
        let ours = pipe.inputs.receipts().get(i).map(|r| r.digest());
        if ours != Some(receipts[i].digest()) {
            return Err(refuse(
                "drive.verify",
                "an input does not reproduce",
                format!(
                    "file={FILE_INPUTS}, receipt={i}, logged={}, replayed={}",
                    receipts[i].digest(),
                    ours.map_or("none".to_string(), |d| d.to_string())
                ),
            ));
        }
        Ok(())
    };
    // Packet ASYNC-1. The replay submits each plan when the log made it and
    // finishes it when the log takes its result, as the live driver did, so
    // at depth 2 the engine runs the same steps in the same order and the
    // regulator is asked in the same order. A plan the log says failed whole
    // is not given to the engine (the live failure may have been injected);
    // its forward decision is still made where the live run made it.
    let outcome_of = |plan_id: u64, from: usize| -> Option<(usize, &InputEvent)> {
        receipts[from..]
            .iter()
            .enumerate()
            .find_map(|(k, r)| match &r.body().event {
                e @ InputEvent::StepResult(res) if res.plan_id == plan_id => Some((from + k, e)),
                e @ InputEvent::StepFailed { plan_id: p, .. } if *p == plan_id => {
                    Some((from + k, e))
                }
                _ => None,
            })
    };
    while i < receipts.len() {
        let event = receipts[i].body().event.clone();
        match &event {
            InputEvent::Open { .. } => {
                return Err(refuse(
                    "drive.verify",
                    "a second Open",
                    format!("file={FILE_INPUTS}, receipt={i}"),
                ));
            }
            InputEvent::RequestStep | InputEvent::RequestStepAhead => {
                let out = pipe.apply(event).map_err(|e| named(FILE_INPUTS, e))?;
                check(&pipe, i)?;
                if let Output::Plan { plan, .. } = out {
                    match outcome_of(plan.plan_id(), i + 1) {
                        // Packet WAL-1. The run stopped with this plan in
                        // flight: it was handed over, as here, and never
                        // finished.
                        None if unclosed.is_some() => {
                            pipe.submit(&plan).map_err(|e| named("engine", e))?
                        }
                        None => {
                            return Err(refuse(
                                "drive.verify",
                                "the log ends with a plan whose result was never logged",
                                format!(
                                    "file={FILE_INPUTS}, receipt={i}, plan_id={}",
                                    plan.plan_id()
                                ),
                            ));
                        }
                        Some((_, InputEvent::StepFailed { status, .. })) => {
                            pipe.submit_as_failed(&plan, *status)
                                .map_err(|e| named(FILE_CORE, e))?;
                        }
                        Some(_) => pipe.submit(&plan).map_err(|e| named("engine", e))?,
                    }
                    in_flight.push_back(plan);
                }
                i += 1;
            }
            InputEvent::StepResult(logged) => {
                let plan = match in_flight.pop_front() {
                    Some(p) if p.plan_id() == logged.plan_id => p,
                    other => {
                        return Err(refuse(
                            "drive.verify",
                            "a step's result is in the log where no plan was made",
                            format!(
                                "file={FILE_INPUTS}, receipt={i}, plan_id={}, oldest_in_flight={:?}",
                                logged.plan_id,
                                other.map(|p| p.plan_id())
                            ),
                        ));
                    }
                };
                let (ran, ex) = pipe
                    .finish(plan.plan_id())
                    .map_err(|e| named("engine", e))?;
                match &ex {
                    Executed::Report { result, .. } if same_result(result, logged) => {}
                    Executed::Report { result, .. } => {
                        return Err(refuse(
                            "drive.verify",
                            "the engine's result for a plan is not the logged one",
                            format!(
                                "file={FILE_INPUTS}, receipt={i}, plan_id={}, logged_receipt={}, rerun_receipt={}",
                                plan.plan_id(),
                                Digest32(logged.receipt_sha256),
                                Digest32(result.receipt_sha256)
                            ),
                        ));
                    }
                    Executed::Failed { status, text } => {
                        return Err(refuse(
                            "drive.verify",
                            "the engine refused a plan that the log says it ran",
                            format!(
                                "file={FILE_INPUTS}, receipt={i}, plan_id={}, status={status}, cause=\"{text}\"",
                                plan.plan_id()
                            ),
                        ));
                    }
                }
                pipe.conclude(&ran, ex).map_err(|e| named(FILE_CORE, e))?;
                pipe.apply(event).map_err(|e| named(FILE_INPUTS, e))?;
                plans_rerun += 1;
                check(&pipe, i)?;
                i += 1;
            }
            InputEvent::StepFailed { plan_id, .. } => {
                let plan = match in_flight.pop_front() {
                    Some(p) if p.plan_id() == *plan_id => p,
                    other => {
                        return Err(refuse(
                            "drive.verify",
                            "a step's result is in the log where no plan was made",
                            format!(
                                "file={FILE_INPUTS}, receipt={i}, plan_id={plan_id}, oldest_in_flight={:?}",
                                other.map(|p| p.plan_id())
                            ),
                        ));
                    }
                };
                let (ran, ex) = pipe
                    .finish(plan.plan_id())
                    .map_err(|e| named("engine", e))?;
                pipe.conclude(&ran, ex).map_err(|e| named(FILE_CORE, e))?;
                pipe.apply(event).map_err(|e| named(FILE_INPUTS, e))?;
                plans_failed += 1;
                check(&pipe, i)?;
                i += 1;
            }
            // Stage OFF. The pipeline confirms a spill itself, right after
            // the input that asked for it, as the live run did: here it has
            // already been applied, and must be the logged one.
            InputEvent::Spilled { .. } | InputEvent::PageSpilled { .. } => {
                check(&pipe, i)?;
                i += 1;
            }
            _ => {
                pipe.apply(event).map_err(|e| named(FILE_INPUTS, e))?;
                check(&pipe, i)?;
                i += 1;
            }
        }
    }
    if let Some(p) = in_flight.front().filter(|_| unclosed.is_none()) {
        return Err(refuse(
            "drive.verify",
            "the log ends with a plan whose result was never logged",
            format!("file={FILE_INPUTS}, plan_id={}", p.plan_id()),
        ));
    }
    // The decision log.
    let ours = &pipe.decisions;
    for (n, (a, b)) in ours.receipts().iter().zip(decisions.receipts()).enumerate() {
        if a.digest() != b.digest() {
            return Err(refuse(
                "drive.verify",
                "a decision does not reproduce",
                format!(
                    "file={FILE_DECISIONS}, receipt={n}, logged={}, replayed={}",
                    b.digest(),
                    a.digest()
                ),
            ));
        }
    }
    if ours.encode() != decisions.encode() {
        return Err(refuse(
            "drive.verify",
            "the replayed decisions are not the logged ones",
            format!(
                "file={FILE_DECISIONS}, logged={}, replayed={}",
                decisions.len(),
                ours.len()
            ),
        ));
    }
    // The regulator's log.
    match pipe.regulator_position() {
        Some((at, total)) if at == total => {}
        Some((at, total)) => {
            return Err(refuse(
                "drive.verify",
                "the regulator log holds receipts the replay did not make",
                format!("file={FILE_REGULATOR}, receipt={at}, logged={total}"),
            ));
        }
        None => {
            return Err(refuse(
                "drive.verify",
                "the replay's regulator is not replaying",
                "",
            ));
        }
    }
    om_regulator::replay(&reg_log).map_err(|e| named(FILE_REGULATOR, e))?;
    // The forward-pass record. Field by field, so a forged digest or answer
    // is named rather than reported as a different file.
    check_forward(pipe.forward_log(), &forward)?;
    // The persistent core's log.
    let replayed = pipe.core_log().map_err(|e| named(FILE_CORE, e))?;
    let report = compare(&recorded, &replayed).map_err(|e| named(FILE_CORE, e))?;
    if let Some(d) = report.first_difference {
        return Err(refuse(
            "drive.verify",
            "the core log does not reproduce",
            format!("file={FILE_CORE}, difference=\"{d}\""),
        ));
    }
    Ok(Verified {
        manifest,
        inputs: receipts.len(),
        plans_rerun,
        plans_failed_as_logged: plans_failed,
        decisions: decisions.len(),
        core_entries: recorded.entries().len(),
        regulator_receipts: reg_log.receipts().len(),
        forward_records: forward.len(),
        served: pipe.served(),
    })
}

fn check_forward(replayed: &ForwardLog, logged: &ForwardLog) -> Result<(), OmError> {
    if replayed.mode() != logged.mode() {
        return Err(refuse(
            "drive.verify",
            "the forward log's mode is not the manifest's",
            format!(
                "file={FILE_FORWARD}, offset=18, log={:?}, replayed={:?}",
                logged.mode(),
                replayed.mode()
            ),
        ));
    }
    let ours = replayed.records();
    let theirs = logged.records();
    if ours.len() != theirs.len() {
        return Err(refuse(
            "drive.verify",
            "the forward log holds other records than the replay wrote",
            format!(
                "file={FILE_FORWARD}, logged={}, replayed={}",
                theirs.len(),
                ours.len()
            ),
        ));
    }
    for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
        let at = |what: &str, detail: String| {
            refuse(
                "drive.verify",
                what,
                format!("file={FILE_FORWARD}, receipt={i}, {detail}"),
            )
        };
        if a.plan_id != b.plan_id || a.seq_id != b.seq_id {
            return Err(at(
                "a forward record is for another step",
                format!(
                    "logged=({}, {}), replayed=({}, {})",
                    b.plan_id, b.seq_id, a.plan_id, a.seq_id
                ),
            ));
        }
        // The hole says what the enumeration could not ask on the machine it
        // ran on, so another one here is first of all another machine.
        if a.hole != b.hole {
            return Err(at(
                "a forward record's hole does not reproduce: recorded by another build or machine, or changed",
                format!("logged={:?}, replayed={:?}", b.hole, a.hole),
            ));
        }
        if a.class != b.class {
            return Err(at(
                "a forward record's class does not reproduce",
                format!("logged={:?}, replayed={:?}", b.class, a.class),
            ));
        }
        if a.enumerated != b.enumerated {
            return Err(at(
                "a forward record's enumeration does not reproduce",
                format!("logged={}, replayed={}", b.enumerated, a.enumerated),
            ));
        }
        if a.option_count != b.option_count {
            return Err(at(
                "an option count does not reproduce",
                format!("logged={}, replayed={}", b.option_count, a.option_count),
            ));
        }
        if a.option_digest != b.option_digest {
            return Err(at(
                "an option digest does not reproduce",
                format!("logged={}, replayed={}", b.option_digest, a.option_digest),
            ));
        }
        if a.regulator_answer != b.regulator_answer {
            return Err(at(
                "a regulator answer does not reproduce",
                format!(
                    "logged={:?}, replayed={:?}",
                    b.regulator_answer, a.regulator_answer
                ),
            ));
        }
        if a.taken_answer != b.taken_answer {
            return Err(at(
                "a taken answer does not reproduce",
                format!("logged={:?}, replayed={:?}", b.taken_answer, a.taken_answer),
            ));
        }
        if a.cause != b.cause {
            return Err(at(
                "a forward record's cause does not reproduce",
                format!("logged={:?}, replayed={:?}", b.cause, a.cause),
            ));
        }
    }
    if replayed.encode() != logged.encode() {
        return Err(refuse(
            "drive.verify",
            "the replayed forward log is not the logged one",
            format!(
                "file={FILE_FORWARD}, logged={}, replayed={}",
                logged.len(),
                replayed.len()
            ),
        ));
    }
    Ok(())
}

/// A directory removed when dropped (stage OFF's replay store).
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
