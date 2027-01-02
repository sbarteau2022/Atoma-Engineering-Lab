//! The two sides of a seal as read from their folders, each checked against
//! itself.
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL; split
//! from the crate root 2026-12-28). No source file is carried.

use crate::{refuse, sha};
use om_core::receipt::RequestReceipt;
use om_core::{CoreLog, Entry};
use om_harness::agent::log::LoopLog;
use om_harness::ir::harness_loop::{EntryKind, LoopPlan};
use om_harness::{replay_loop, DirStore};
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use om_sched::{Decision, DecisionLog, InputEvent, InputLog};
use om_server::edge_log::{
    decode_edge_log, prompt_digest, EdgeFrame, EdgeLog, RecordId, FILE_EDGE_LOG, FILE_RECORD_ID,
};
use om_task::run::{harness_times, requests, times_beside};
use om_times::{Side, Times};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

/// The longest file of a run, and the longest seal, that is read: over it a
/// file is refused, not held in memory.
const MAX_FILE_BYTES: u64 = 1 << 32;

/// The bytes of the regular file at `path`: no link, and no pipe, on which a
/// reader would wait.
pub fn read_file(path: &Path) -> Result<Vec<u8>, OmError> {
    let mut bytes = Vec::new();
    om_private::open_to_read(path, MAX_FILE_BYTES)
        .and_then(|file| file.take(MAX_FILE_BYTES).read_to_end(&mut bytes))
        .map_err(|e| {
            refuse(
                "cannot read a file",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
    Ok(bytes)
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, OmError> {
    read_file(&dir.join(name))
}

/// A server run directory, read and checked against its own manifest.
pub struct ServerRun {
    pub(crate) dir: PathBuf,
    pub id: RecordId,
    pub edge: EdgeLog,
    /// The run's manifest, or for an unclosed run its last checkpoint's.
    pub manifest: om_drive::RunManifest,
    /// Packet SYS: the last whole checkpoint of a run that did not close.
    pub unclosed: Option<om_drive::journal::Checkpoint>,
    pub core: CoreLog,
    /// The tickets the scheduler took a request under.
    pub(crate) admitted: BTreeSet<u64>,
    /// When it happened, when the run was timed.
    pub times: Option<Times>,
}

/// `record-id.bin` and `edge.log` of `dir`, which must name one record.
fn edge_of(dir: &Path) -> Result<(RecordId, EdgeLog), OmError> {
    let id = RecordId::decode(&read(dir, FILE_RECORD_ID)?)?;
    let edge = decode_edge_log(&read(dir, FILE_EDGE_LOG)?)?;
    if edge.record != id.record {
        return Err(refuse(
            "edge.log names another record than record-id.bin",
            format!(
                "dir={}, edge={}, record={}",
                dir.display(),
                edge.record,
                id.record
            ),
        ));
    }
    Ok((id, edge))
}

fn same_identity(
    dir: &Path,
    id: &RecordId,
    manifest: &om_drive::RunManifest,
    whose: &str,
    field: &str,
) -> Result<(), OmError> {
    if let Some(activation) = manifest.activation.filter(|a| *a != id.activation) {
        return Err(refuse(
            &format!("record-id.bin names another activation than the run's {whose}"),
            format!(
                "dir={}, record_id={}, {field}={activation}",
                dir.display(),
                id.activation
            ),
        ));
    }
    if manifest.identity == id.identity {
        return Ok(());
    }
    Err(refuse(
        &format!("record-id.bin names another identity than the run's {whose}"),
        format!(
            "dir={}, record_id={}, {field}={}",
            dir.display(),
            id.identity,
            manifest.identity
        ),
    ))
}

impl ServerRun {
    pub fn open(dir: &Path) -> Result<ServerRun, OmError> {
        use om_drive::run::{FILE_CORE, FILE_DECISIONS, FILE_INPUTS, FILE_MANIFEST};
        if !dir.join(FILE_MANIFEST).is_file() {
            return Err(refuse(
                "the server run has no manifest: an open or dead run is checked with `om-server verify-run --unclosed`, not sealed",
                format!("dir={}", dir.display()),
            ));
        }
        let (id, edge) = edge_of(dir)?;
        let manifest = om_drive::RunManifest::decode(&read(dir, FILE_MANIFEST)?)?;
        same_identity(dir, &id, &manifest, "manifest", "manifest")?;
        let heads = manifest.heads;
        let core = CoreLog::decode_verified(&read(dir, FILE_CORE)?, heads.core)?;
        let inputs = InputLog::decode_verified(&read(dir, FILE_INPUTS)?, heads.input)?;
        let decisions = DecisionLog::decode_verified(&read(dir, FILE_DECISIONS)?, heads.decision)?;
        let admitted = admissions(
            dir,
            &edge,
            &inputs,
            &decisions,
            receipts(&core).map(|(t, _)| t),
            true,
        )?;
        let times = times_beside(dir, Side::Server, id.identity)?;
        if let Some(t) = times.as_ref().filter(|t| !t.closed) {
            return Err(refuse(
                "the server run closed and its times log did not: frames were cut",
                format!(
                    "dir={}, frames={}, torn_bytes={}",
                    dir.display(),
                    t.frames.len(),
                    t.torn
                ),
            ));
        }
        Ok(ServerRun {
            dir: dir.to_path_buf(),
            id,
            edge,
            manifest,
            unclosed: None,
            core,
            admitted,
            times,
        })
    }

    /// Packet SYS. A server run that did not close (killed, or stopped on a
    /// fault): its logs read up to the last whole checkpoint, each chain
    /// checked against that checkpoint's heads. A closed run is refused: it
    /// is opened with [`ServerRun::open`].
    pub fn open_unclosed(dir: &Path) -> Result<ServerRun, OmError> {
        use om_drive::run::FILE_MANIFEST;
        if dir.join(FILE_MANIFEST).exists() {
            return Err(refuse(
                "the server run closed: seal it with its manifest (`ServerRun::open`)",
                format!("dir={}", dir.display()),
            ));
        }
        let (id, edge) = edge_of(dir)?;
        // Packet WAL-2: an unclosed run's frames live in the journal, which
        // rebuilds the five logs as they stood at its last whole checkpoint.
        let journal = om_drive::journal::read_journal(dir)?;
        let found = &journal.checkpoints;
        let Some(last) = found.all.last().copied() else {
            return Err(refuse(
                "the unclosed server run has no whole checkpoint",
                format!("dir={}, torn_bytes={}", dir.display(), found.torn_bytes),
            ));
        };
        let manifest = last.manifest;
        same_identity(dir, &id, &manifest, "last checkpoint", "checkpoint")?;
        // The order of the journal's logs: inputs, decisions, core,
        // regulator, forward (om_drive::journal::LOG_FILES).
        let heads = manifest.heads;
        let core = CoreLog::decode_verified_unclosed(&journal.logs[2], heads.core)?;
        let inputs = InputLog::decode_verified(&journal.logs[0], heads.input)?;
        let decisions = DecisionLog::decode_verified(&journal.logs[1], heads.decision)?;
        let admitted = admissions(
            dir,
            &edge,
            &inputs,
            &decisions,
            receipts(&core).map(|(t, _)| t),
            false,
        )?;
        Ok(ServerRun {
            times: times_beside(dir, Side::Server, id.identity)?,
            dir: dir.to_path_buf(),
            id,
            edge,
            manifest,
            unclosed: Some(last),
            core,
            admitted,
        })
    }

    /// The core log's request receipts by ticket, in log order.
    pub(crate) fn receipts(&self) -> impl Iterator<Item = (u64, &RequestReceipt)> {
        receipts(&self.core)
    }

    /// The core receipt of the last attempt of `ticket`, if closed.
    pub fn closed(&self, ticket: u64) -> Option<&RequestReceipt> {
        let of = |(t, r)| (t == ticket).then_some(r);
        self.receipts().filter_map(of).last()
    }

    /// The digest the seal stands for this run's record: the manifest's, or
    /// for an unclosed run its last checkpoint's.
    pub(crate) fn record_digest(&self) -> Digest32 {
        match &self.unclosed {
            None => self.manifest.digest(),
            Some(c) => c.digest(),
        }
    }
}

fn receipts(core: &CoreLog) -> impl Iterator<Item = (u64, &RequestReceipt)> {
    core.entries().iter().filter_map(|e| match e {
        Entry::Request(r) => Some((r.body().request_id & om_drive::record::MAX_REQUEST_ID, r)),
        _ => None,
    })
}

/// The admission log against the input and decision logs: the tickets the
/// scheduler took a request under (plain or typed, `--prefix dag`), each
/// frame's prompt the one it was given. A submit the scheduler refused (a
/// full queue, a prompt that cannot fit) has no frame.
///
/// A `closed` run is checked both ways. The chain of `edge.log` cannot show
/// that its newest frames are gone (what is left still verifies), and nothing
/// in the server's own record binds its head; the other two heads are in the
/// manifest and name every request the scheduler took. So a closed run holds
/// one whole frame per such request, or it does not open. In an unclosed one a
/// cut tail and a crash look alike, and frames may run past the checkpoint.
fn admissions(
    dir: &Path,
    edge: &EdgeLog,
    inputs: &InputLog,
    decisions: &DecisionLog,
    mut served: impl Iterator<Item = u64>,
    closed: bool,
) -> Result<BTreeSet<u64>, OmError> {
    if closed && edge.torn > 0 {
        return Err(refuse(
            "the admission log of a closed run ends inside a frame: a clean stop leaves whole frames",
            format!("dir={}, torn_bytes={}", dir.display(), edge.torn),
        ));
    }
    // Queued and refused both, a submit counts as taken: a refusal added to
    // the log hides no request.
    let (mut taken, mut refused) = (BTreeSet::new(), BTreeSet::new());
    for d in decisions.receipts().iter().map(|r| r.body()) {
        match d.decision {
            Decision::Queued { .. } => taken.insert(d.input),
            Decision::Refused { .. } | Decision::Faulted { .. } => refused.insert(d.input),
            _ => false,
        };
    }
    // `edge.log` names no ticket twice (`decode_edge_log`).
    let mut frames: BTreeMap<u64, &EdgeFrame> = edge.frames.iter().map(|f| (f.ticket, f)).collect();
    let mut admitted = BTreeSet::new();
    for r in inputs.receipts() {
        let (InputEvent::Submit(q) | InputEvent::SubmitTyped { request: q, .. }) = &r.body().event
        else {
            continue;
        };
        let input = r.body().seq;
        if refused.contains(&input) && !taken.contains(&input) {
            continue;
        }
        if !admitted.insert(q.id) {
            return Err(refuse(
                "the input log admits two requests under one ticket",
                format!("dir={}, ticket={}", dir.display(), q.id),
            ));
        }
        let Some(f) = frames.remove(&q.id) else {
            if !closed {
                continue;
            }
            return Err(refuse(
                "the scheduler admitted a request the admission log does not hold: a frame was lost or cut",
                format!("dir={}, ticket={}", dir.display(), q.id),
            ));
        };
        if prompt_digest(&q.prompt) != f.prompt
            || u32::try_from(q.prompt.len()) != Ok(f.prompt_tokens)
        {
            return Err(refuse(
                "the prompt the scheduler admitted is not the prompt the edge recorded",
                format!(
                    "dir={}, ticket={}, tokens={}, frame_tokens={}",
                    dir.display(),
                    q.id,
                    q.prompt.len(),
                    f.prompt_tokens
                ),
            ));
        }
    }
    if let Some((ticket, f)) = frames.pop_first().filter(|_| closed) {
        return Err(refuse(
            "the admission log holds a request the scheduler never admitted",
            format!("dir={}, ticket={ticket}, frame={}", dir.display(), f.seq),
        ));
    }
    if let Some(ticket) = served.find(|t| !admitted.contains(t)) {
        return Err(refuse(
            "the core log served a request the scheduler never took",
            format!("dir={}, ticket={ticket}", dir.display()),
        ));
    }
    Ok(admitted)
}

/// A harness run directory (`om-loop --out`), with its log replayed.
pub struct LoopRun {
    pub(crate) dir: PathBuf,
    pub log: LoopLog,
    /// The transcript's request files, in order.
    pub(crate) transcript: Vec<PathBuf>,
    /// When its model calls happened, when the run was timed.
    pub times: Option<Times>,
}

impl LoopRun {
    pub fn open(dir: &Path) -> Result<LoopRun, OmError> {
        // Packet STEP: the calls before that turn were served to another
        // run, whose transcript and server record have them.
        if dir.join(om_harness::FILE_FROM).exists() {
            return Err(refuse(
                "the harness run was started from a turn of another run, and such a run cannot be sealed yet",
                format!("dir={}", dir.display()),
            ));
        }
        let plan = LoopPlan::decode(&read(dir, "plan.bin")?)?;
        if !plan.parts().policy.sealed {
            return Err(refuse(
                "the harness run's plan is not sealed: run it with `om-loop --seal`",
                format!("dir={}", dir.display()),
            ));
        }
        let head_text = String::from_utf8_lossy(&read(dir, "loop.head")?).to_string();
        let head = unhex(head_text.trim()).map(Digest32).ok_or_else(|| {
            refuse(
                "loop.head is not 64 lowercase hex digits",
                format!("dir={}", dir.display()),
            )
        })?;
        let log = LoopLog::read_verified(&dir.join("loop.log"), head)?;
        let store = DirStore::open_recorded(dir.join("store"))?;
        let again = replay_loop(&plan, &log, &store)?;
        if again.log.head() != head {
            return Err(refuse(
                "replaying the harness run gives another chain",
                format!("recorded={head}, replayed={}", again.log.head()),
            ));
        }
        let transcript = requests(dir)?;
        let times = harness_times(dir, sha(&[&plan.encode()]))?;
        if let Some(t) = times.as_ref().filter(|t| !t.closed) {
            return Err(refuse(
                "the harness run closed and its times log did not: frames were cut",
                format!(
                    "dir={}, frames={}, torn_bytes={}",
                    dir.display(),
                    t.frames.len(),
                    t.torn
                ),
            ));
        }
        Ok(LoopRun {
            times,
            dir: dir.to_path_buf(),
            log,
            transcript,
        })
    }

    pub(crate) fn plan_digest(&self) -> Result<Digest32, OmError> {
        match self.log.entries().first().map(|e| &e.body().kind) {
            Some(EntryKind::Open { plan, .. }) => Ok(*plan),
            _ => Err(refuse(
                "the loop log does not open with an Open entry",
                "entry=0",
            )),
        }
    }
}

#[cfg(test)]
mod tests;
