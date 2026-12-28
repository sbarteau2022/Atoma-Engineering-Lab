//! The telemetry export: rows of the SQLite store of record sent to an
//! OTLP/HTTP endpoint, resuming from a cursor.
//!
//! Provenance: written in this repository (2026-12-20, packet OBS-3 of the
//! R22 card `evidence/review/harness-r22.txt`; section 4.2: "a separate
//! command reads SQLite and sends OTLP over HTTP ... An unreachable endpoint
//! loses nothing, since SQLite keeps it and the export resumes from a
//! cursor"). No source file is carried.
//!
//! What it reads: the store through `om_telemetry::Database` (read-only; a
//! store of another schema version is refused there). What it never opens:
//! a run folder. So an export changes no receipt (H-OBS-3's other half;
//! `tests/export.rs` holds a run folder's loop log head equal before and
//! after). What it writes: the cursor file, one run id (64 hex) a line,
//! appended and synced after the endpoint accepted the batch that held it.
//! One export at a time holds it; a last line that a crash cut short is cut
//! off and kept beside. A dry run reads it and writes nothing.
//!
//! Which runs: those with a `Close` entry that the cursor does not list. A
//! run cut off before its close is left for later and counted.
//!
//! Answers: 200 is accepted (a `partialSuccess` with rejected spans is
//! reported, and the run is not sent again: the OTLP specification says a
//! partial success is not retried), and an answer of 200 that cannot be read
//! or counted is an error reported after the cursor has moved; 408, 429, 502,
//! 503 and 504 are retryable and leave the cursor where it was; any other
//! status is refused, cursor unmoved.

use crate::endpoint::scrub;
use crate::entry::{hex, parse_hex};
use crate::http::Client;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::Path;

/// The OTLP/HTTP path for traces.
pub const TRACES_PATH: &str = "/v1/traces";
/// Runs per request.
pub(crate) const DEFAULT_BATCH: usize = 16;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-hosted export: {what} ({detail})"))
}

/// What an export did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportReport {
    /// Runs handed to the target by this call.
    pub runs_sent: usize,
    /// Spans the endpoint said it rejected. Their runs are entered in
    /// the cursor.
    pub spans_rejected: u64,
    /// Runs the cursor already listed.
    pub already_sent: usize,
    /// Runs with no close receipt, left for a later export.
    pub not_closed: usize,
    /// Body bytes handed to the target.
    pub bytes_sent: usize,
}

/// Reads the cursor: the run ids already sent.
pub fn read_cursor(path: &Path) -> Result<BTreeSet<Digest32>, OmError> {
    Ok(cursor_at(path)?.0)
}

/// The run ids of the cursor, its bytes, and how many of them are whole: a
/// last line that is part of an id, or ends in zeros, is a write that did not
/// finish.
fn cursor_at(path: &Path) -> Result<(BTreeSet<Digest32>, Vec<u8>, usize), OmError> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            return Err(refuse(
                "cannot read the cursor",
                format!("path={}, error=\"{e}\"", path.display()),
            ))
        }
    };
    let end = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    let last = &bytes[end..];
    let zeros = last.iter().rev().take_while(|b| **b == 0).count();
    let id = &last[..last.len() - zeros];
    let part = id.len() < 64 || (id.len() == 64 && zeros > 0);
    let whole = if part && id.iter().all(|b| b"0123456789abcdef".contains(b)) {
        end
    } else {
        bytes.len()
    };
    let mut out = BTreeSet::new();
    for (n, line) in String::from_utf8_lossy(&bytes[..whole]).lines().enumerate() {
        let d = parse_hex(line).ok_or_else(|| {
            refuse(
                "a cursor line is not a run id (64 lowercase hex)",
                format!("path={}, line={}", path.display(), n + 1),
            )
        })?;
        out.insert(d);
    }
    Ok((out, bytes, whole))
}

/// The cursor held to be written, its cut or unclosed end put right, and the
/// run ids in it.
fn hold_cursor(path: &Path) -> Result<(File, BTreeSet<Digest32>), OmError> {
    let held = |why| refuse("cannot hold the cursor", why);
    let mut file = crate::own::hold(path).map_err(held)?;
    let (done, bytes, whole) = cursor_at(path)?;
    if whole < bytes.len() {
        crate::own::cut(&file, path, &bytes, whole).map_err(held)?;
    } else if bytes.last().is_some_and(|b| *b != b'\n') {
        append_cursor(&mut file, "\n")?;
    }
    Ok((file, done))
}

fn append_cursor(file: &mut File, text: &str) -> Result<(), OmError> {
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_data())
        .map_err(|e| refuse("cannot append to the cursor", format!("error=\"{e}\"")))
}

/// Where the bodies go: an endpoint, or (dry run) a function that is handed
/// each body and answers as the endpoint would.
pub enum Target<'a> {
    Endpoint(&'a Client),
    DryRun(&'a mut dyn FnMut(&[u8]) -> Result<(), OmError>),
}

/// Exports every closed run of `db` that `cursor` does not list.
pub fn export(
    db: &Path,
    target: Target<'_>,
    cursor: &Path,
    anchor_ns: u64,
    batch: usize,
) -> Result<ExportReport, OmError> {
    if batch == 0 {
        return Err(OmError::Invalid(
            "om-hosted export: a batch holds at least one run (batch=0)".into(),
        ));
    }
    let database = om_telemetry::Database::open(db)?;
    let projection = database.contents()?;
    let rows = crate::otlp::by_run(&projection);
    let (mut held, done) = match &target {
        Target::Endpoint(_) => {
            let (file, done) = hold_cursor(cursor)?;
            (Some(file), done)
        }
        Target::DryRun(_) => (None, read_cursor(cursor)?),
    };
    let mut report = ExportReport::default();
    let mut todo = Vec::new();
    for run in &projection.runs {
        if done.contains(&run.run_id) {
            report.already_sent += 1;
        } else if run.close_receipt.is_none() {
            report.not_closed += 1;
        } else {
            todo.push(run);
        }
    }
    let mut target = target;
    for chunk in todo.chunks(batch) {
        let body = crate::otlp::encode(&rows, chunk, anchor_ns)?;
        let said = match &mut target {
            Target::DryRun(f) => f(&body).map(|()| Ok(0))?,
            Target::Endpoint(client) => post(client, &body)?,
        };
        report.bytes_sent += body.len();
        if let Some(file) = &mut held {
            let lines: String = chunk.iter().map(|r| hex(&r.run_id) + "\n").collect();
            append_cursor(file, &lines)?;
        }
        report.runs_sent += chunk.len();
        report.spans_rejected += said.map_err(|why| {
            refuse(
                "the batch was taken and is in the cursor, but its answer cannot be read",
                why,
            )
        })?;
    }
    Ok(report)
}

/// Sends one body. `Ok` means the endpoint took it: inside are the spans it
/// said it rejected, or why its answer does not say.
fn post(client: &Client, body: &[u8]) -> Result<Result<u64, OmError>, OmError> {
    let r = match client.try_call("POST", TRACES_PATH, Some(body), 1024 * 1024) {
        Ok(r) => r,
        Err(e) if e.status == Some(200) => return Ok(Err(e.into())),
        Err(e) => return Err(e.into()),
    };
    let at = client.endpoint().authority();
    match r.status {
        200 => Ok(rejected(client, &r.body)),
        408 | 429 | 502 | 503 | 504 => Err(refuse(
            "the endpoint is busy or away; nothing was lost, run the export again (retryable)",
            format!("endpoint={at}, status={}", r.status),
        )),
        s => Err(refuse(
            "the endpoint refused the batch; the cursor did not move",
            format!("endpoint={at}, status={s}"),
        )),
    }
}

/// The spans an accepting answer says were rejected.
fn rejected(client: &Client, answer: &[u8]) -> Result<u64, OmError> {
    let at = client.endpoint().authority();
    if answer.iter().all(u8::is_ascii_whitespace) {
        return Ok(0);
    }
    let node = om_json::parse(answer).map_err(|e| {
        OmError::Refused(scrub(
            client.secret(),
            format!(
                "om-hosted export: the endpoint's answer is not JSON (endpoint={at}, json=\"{e}\")"
            ),
        ))
    })?;
    // An absent field means none rejected (OTLP omits a zero count); a field
    // present but not a count is refused, never read as zero.
    let Some(n) = node
        .get("partialSuccess")
        .and_then(|p| p.value.get("rejectedSpans"))
    else {
        return Ok(0);
    };
    n.value
        .as_i64()
        .or_else(|| n.value.as_str().and_then(|s| s.parse().ok()))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| {
            refuse(
                "the endpoint's rejectedSpans is not a count",
                format!("endpoint={at}"),
            )
        })
}
