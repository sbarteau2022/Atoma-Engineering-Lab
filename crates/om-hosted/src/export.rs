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
//!
//! Which runs: those with a `Close` entry that the cursor does not list. A
//! run cut off before its close is left for later and counted.
//!
//! Answers: 200 is accepted (a `partialSuccess` with rejected spans is
//! reported, and the run is not sent again: the OTLP specification says a
//! partial success is not retried); 429, 502, 503 and 504 are retryable and
//! leave the cursor where it was; any other status is refused, cursor
//! unmoved.

use crate::endpoint::scrub;
use crate::entry::{hex, parse_hex};
use crate::http::Client;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;

/// The OTLP/HTTP path for traces.
pub const TRACES_PATH: &str = "/v1/traces";
/// Runs per request.
pub const DEFAULT_BATCH: usize = 16;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-hosted export: {what} ({detail})"))
}

/// What an export did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportReport {
    /// Runs entered in the cursor by this call (a dry run counts too).
    pub runs_sent: usize,
    /// Spans the endpoint said it rejected. Their runs are still entered in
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
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeSet::new()),
        Err(e) => {
            return Err(refuse(
                "cannot read the cursor",
                format!("path={}, error=\"{e}\"", path.display()),
            ))
        }
    };
    let mut out = BTreeSet::new();
    for (n, line) in text.lines().enumerate() {
        let d = parse_hex(line).ok_or_else(|| {
            refuse(
                "a cursor line is not a run id (64 lowercase hex)",
                format!("path={}, line={}", path.display(), n + 1),
            )
        })?;
        out.insert(d);
    }
    Ok(out)
}

fn append_cursor(path: &Path, runs: &[Digest32]) -> Result<(), OmError> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| {
            refuse(
                "cannot open the cursor",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
    let mut text = String::new();
    for r in runs {
        text.push_str(&hex(r));
        text.push('\n');
    }
    f.write_all(text.as_bytes())
        .and_then(|()| f.sync_data())
        .map_err(|e| {
            refuse(
                "cannot append to the cursor",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })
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
    let done = read_cursor(cursor)?;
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
        let body = crate::otlp::encode(&projection, chunk, anchor_ns)?;
        match &mut target {
            Target::DryRun(f) => f(&body)?,
            Target::Endpoint(client) => {
                report.spans_rejected += post(client, &body)?;
            }
        }
        report.bytes_sent += body.len();
        let ids: Vec<Digest32> = chunk.iter().map(|r| r.run_id).collect();
        append_cursor(cursor, &ids)?;
        report.runs_sent += ids.len();
    }
    Ok(report)
}

/// Sends one body; answers the spans the endpoint said it rejected.
fn post(client: &Client, body: &[u8]) -> Result<u64, OmError> {
    let r = client.call("POST", TRACES_PATH, Some(body), 1024 * 1024)?;
    let at = client.endpoint().authority();
    match r.status {
        200 => {}
        429 | 502 | 503 | 504 => {
            return Err(refuse(
                "the endpoint is busy or away; nothing was lost, run the export again (retryable)",
                format!("endpoint={at}, status={}", r.status),
            ))
        }
        s => {
            return Err(refuse(
                "the endpoint refused the batch; the cursor did not move",
                format!("endpoint={at}, status={s}"),
            ))
        }
    }
    if r.body.iter().all(u8::is_ascii_whitespace) {
        return Ok(0);
    }
    let node = om_json::parse(&r.body).map_err(|e| {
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
                "the endpoint's rejectedSpans is not a count; the cursor did not move",
                format!("endpoint={at}"),
            )
        })
}
