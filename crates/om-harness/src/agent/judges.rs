//! The nine campaign admission judges (packet PH-2, ONE_MIND.md §8.4.8).
//!
//! Provenance: the rules are `ablations/receipts.py` of
//! `sbarteau2022/PLE-Harness` at `8dc2ff0`
//! (`/Users/alexbutkovich/dev/src-ple-harness/ablations/receipts.py`). No
//! Python is carried, and no threshold is added. Each judge is one slice of
//! `validate_receipt`, `assert_parity` or `assert_mind_ab`, named in the
//! packet:
//!
//! 1. [`source_receipt`] — `harness.source_digest` is 64 lowercase hex
//!    (`validate_receipt`, the `SHA256` check).
//! 2. [`manifest_parity`] — `assert_parity`.
//! 3. [`run_closed`] — `exit.state == "complete"` and `unresolved_error` is
//!    null.
//! 4. [`task_passed`] — every judge passed with a receipt digest.
//! 5. [`telemetry_complete`] — `calls`, `tools`, `tokens`, `latency`,
//!    `memory` and `process` have the fields `validate_receipt` requires,
//!    and `tools.calls >= 1`.
//! 6. [`mind_closed`] — minted atoms match `atom:[A-Za-z0-9_-]+` and the
//!    minted trajectory matches `distilled_trajectory:[A-Za-z0-9_-]+`, the
//!    check `validate_receipt` makes when mind is required.
//! 7. [`final_table_closed`] — `validate_receipt` as a whole, mind required.
//! 8. [`mind_ab_parity`] — `assert_mind_ab`'s field check only: after
//!    `mind_enabled` is removed, the parity projection is the same.
//! 9. [`mind_rescue`] — mind-off did not pass; mind-on passes
//!    `validate_receipt`; a causal trace has `read_step < action_step`.
//!
//! `assert_parity` compares SHA-256 of canonical JSON. This module compares
//! the typed projection for equality, which is that decision for these
//! values, and does not build JSON. The patterns are the source's
//! `SHA256`, `ATOM` and `TRAJECTORY` (lines 14-16).

use std::fmt;

/// Why a receipt cannot be admitted. The text is the source's `ReceiptError`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionError {
    pub message: String,
}

impl AdmissionError {
    fn new(message: impl Into<String>) -> AdmissionError {
        AdmissionError {
            message: message.into(),
        }
    }
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// A config or seed value. Maps are kept sorted by key, so equality does not
/// depend on the order a caller inserted them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigValue {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<ConfigValue>),
    Map(Vec<(String, ConfigValue)>),
}

impl ConfigValue {
    pub fn map(entries: Vec<(&str, ConfigValue)>) -> ConfigValue {
        let mut entries: Vec<(String, ConfigValue)> = entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        ConfigValue::Map(entries)
    }
}

/// JSON null distinguished from a missing key. `validate_receipt` checks
/// both (`unresolved_error is not None` is not the same as a missing key).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NullOr<T> {
    Missing,
    Null,
    Value(T),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessId {
    pub id: Option<String>,
    pub version: Option<String>,
    pub source_digest: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelId {
    pub id: Option<String>,
    pub endpoint_class: Option<String>,
    pub response_ids: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Timing {
    pub started_at: Option<String>,
    pub ended_at: Option<String>,
    pub wall_seconds: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exit {
    pub state: Option<String>,
    pub unresolved_error: NullOr<String>,
    pub finish_refusals: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JudgeRow {
    pub id: Option<String>,
    pub passed: Option<bool>,
    pub score: Option<ConfigValue>,
    pub receipt_digest: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Deliverable {
    pub path: Option<String>,
    pub sha256: Option<String>,
    pub bytes: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Calls {
    pub steps: Option<i64>,
    pub retries: Option<i64>,
    pub no_progress_turns: Option<i64>,
    pub replans: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tools {
    pub offered: Option<ConfigValue>,
    pub calls: Option<i64>,
    pub successes: Option<i64>,
    pub errors: Option<i64>,
    pub by_name: Option<ConfigValue>,
    pub repeated_cycles: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokens {
    pub prompt: Option<i64>,
    pub output: Option<i64>,
    pub cached: Option<i64>,
    pub uncached: Option<i64>,
    pub max_context: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Latency {
    pub ttft_ms: Option<ConfigValue>,
    pub e2e_ms: Option<ConfigValue>,
    pub decode_tokens_per_second: Option<ConfigValue>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalTrace {
    pub source_id: String,
    pub read_step: i64,
    pub action_step: i64,
    pub artifact: String,
    pub judge_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Memory {
    pub enabled: Option<bool>,
    pub recalls: Option<i64>,
    pub atom_reads: Option<Vec<String>>,
    pub minted_atoms: Option<Vec<String>>,
    pub trajectory_reads: Option<Vec<String>>,
    pub minted_trajectory: Option<String>,
    pub causal_traces: Option<Vec<CausalTrace>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Process {
    pub peak_rss_bytes: Option<i64>,
}

/// One campaign receipt. `Option::None` on a field is a missing key.
/// `provider_cost` is a [`NullOr`]: `NullOr::Null` is JSON null (the key is
/// present).
#[derive(Clone, Debug, PartialEq)]
pub struct CampaignReceipt {
    pub schema_version: Option<u64>,
    pub run_id: Option<String>,
    pub campaign: Option<String>,
    pub harness: HarnessId,
    pub model: ModelId,
    pub task: Option<String>,
    pub seed: ConfigValue,
    pub config: ConfigValue,
    pub timing: Timing,
    pub live: Option<bool>,
    pub exit: Exit,
    pub judges: Option<Vec<JudgeRow>>,
    pub deliverables: Option<Vec<Deliverable>>,
    pub calls: Calls,
    pub tools: Tools,
    pub tokens: Tokens,
    pub latency: Latency,
    pub memory: Memory,
    pub process: Process,
    pub provider_cost: NullOr<ConfigValue>,
    /// Keys of `unavailable`. The source only tests that `provider_cost` is
    /// among them when the cost is null.
    pub unavailable: Option<Vec<String>>,
}

/// `validate_receipt` (`receipts.py` lines 46-126). `require_mind` is the
/// keyword of that function; the final table uses the default, true.
pub fn validate_receipt(
    receipt: &CampaignReceipt,
    require_mind: bool,
) -> Result<(), AdmissionError> {
    require(
        "receipt",
        &missing(&[
            ("schema_version", receipt.schema_version.is_some()),
            ("run_id", receipt.run_id.is_some()),
            ("campaign", receipt.campaign.is_some()),
            ("harness", true),
            ("model", true),
            ("task", receipt.task.is_some()),
            ("seed", true),
            ("config", true),
            ("timing", true),
            ("live", receipt.live.is_some()),
            ("exit", true),
            ("judges", receipt.judges.is_some()),
            ("deliverables", receipt.deliverables.is_some()),
            ("calls", true),
            ("tools", true),
            ("tokens", true),
            ("latency", true),
            ("memory", true),
            ("process", true),
            (
                "provider_cost",
                !matches!(receipt.provider_cost, NullOr::Missing),
            ),
            ("unavailable", receipt.unavailable.is_some()),
        ]),
    )?;
    if receipt.schema_version != Some(1u64) {
        return Err(AdmissionError::new("unsupported receipt schema"));
    }
    for (name, value) in [
        ("run_id", receipt.run_id.as_deref()),
        ("campaign", receipt.campaign.as_deref()),
        ("task", receipt.task.as_deref()),
    ] {
        if value.is_none_or(|s| s.trim().is_empty()) {
            return Err(AdmissionError::new(format!("{name} must be nonempty")));
        }
    }
    require(
        "harness",
        &missing(&[
            ("id", receipt.harness.id.is_some()),
            ("version", receipt.harness.version.is_some()),
            ("source_digest", receipt.harness.source_digest.is_some()),
        ]),
    )?;
    require(
        "model",
        &missing(&[
            ("id", receipt.model.id.is_some()),
            ("endpoint_class", receipt.model.endpoint_class.is_some()),
            ("response_ids", receipt.model.response_ids.is_some()),
        ]),
    )?;
    if !receipt
        .harness
        .source_digest
        .as_deref()
        .is_some_and(is_sha256)
    {
        return Err(AdmissionError::new("harness source_digest must be SHA-256"));
    }
    if !matches!(
        receipt.model.endpoint_class.as_deref(),
        Some("nvidia-api" | "local")
    ) {
        return Err(AdmissionError::new("unknown endpoint_class"));
    }
    let ids = receipt.model.response_ids.as_deref().unwrap_or(&[]);
    if ids.is_empty() {
        return Err(AdmissionError::new("live response_ids are required"));
    }
    if ids.iter().any(|v| v.is_empty()) {
        return Err(AdmissionError::new("response_ids must be nonempty strings"));
    }
    check_timing(&receipt.timing)?;
    if receipt.live != Some(true) {
        return Err(AdmissionError::new(
            "scripted, replayed, or simulated runs are inadmissible",
        ));
    }
    run_closed(receipt)?;
    let judges = receipt.judges.as_deref().unwrap_or(&[]);
    if judges.is_empty() {
        return Err(AdmissionError::new("at least one judge is required"));
    }
    task_passed(receipt)?;
    let deliverables = receipt.deliverables.as_deref().unwrap_or(&[]);
    if deliverables.is_empty() {
        return Err(AdmissionError::new("deliverable hashes are required"));
    }
    for item in deliverables {
        require(
            "deliverable",
            &missing(&[
                ("path", item.path.is_some()),
                ("sha256", item.sha256.is_some()),
                ("bytes", item.bytes.is_some()),
            ]),
        )?;
        if !item.sha256.as_deref().is_some_and(is_sha256) || item.bytes.is_none_or(|n| n < 0) {
            return Err(AdmissionError::new("invalid deliverable receipt"));
        }
    }
    telemetry_complete(receipt)?;
    if require_mind {
        mind_closed(receipt)?;
    }
    if matches!(receipt.provider_cost, NullOr::Null)
        && !receipt
            .unavailable
            .as_deref()
            .is_some_and(|keys| keys.iter().any(|k| k == "provider_cost"))
    {
        return Err(AdmissionError::new(
            "unavailable provider cost requires a reason",
        ));
    }
    Ok(())
}

/// Judge 1. `receipts.py` lines 65-66.
pub fn source_receipt(receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
    if receipt
        .harness
        .source_digest
        .as_deref()
        .is_some_and(is_sha256)
    {
        Ok(())
    } else {
        Err(AdmissionError::new("harness source_digest must be SHA-256"))
    }
}

/// Judge 2. `assert_parity`, lines 141-146.
pub fn manifest_parity(receipts: &[CampaignReceipt]) -> Result<(), AdmissionError> {
    if receipts.len() < 2 {
        return Err(AdmissionError::new("parity requires at least two receipts"));
    }
    let expected = projection(&receipts[0]);
    if receipts[1..].iter().any(|r| projection(r) != expected) {
        return Err(AdmissionError::new("manifest parity failed"));
    }
    Ok(())
}

/// Judge 3. `receipts.py` lines 83-86, after the exit fields are required.
pub fn run_closed(receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
    require(
        "exit",
        &missing(&[
            ("state", receipt.exit.state.is_some()),
            (
                "unresolved_error",
                !matches!(receipt.exit.unresolved_error, NullOr::Missing),
            ),
            ("finish_refusals", receipt.exit.finish_refusals.is_some()),
        ]),
    )?;
    let clean = receipt.exit.state.as_deref() == Some("complete")
        && matches!(receipt.exit.unresolved_error, NullOr::Null);
    if clean {
        Ok(())
    } else {
        Err(AdmissionError::new("run did not close cleanly"))
    }
}

/// Judge 4. `receipts.py` lines 88-94.
pub fn task_passed(receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
    let Some(judges) = receipt.judges.as_deref() else {
        return Err(AdmissionError::new("at least one judge is required"));
    };
    if judges.is_empty() {
        return Err(AdmissionError::new("at least one judge is required"));
    }
    for judge in judges {
        require(
            "judge",
            &missing(&[
                ("id", judge.id.is_some()),
                ("passed", judge.passed.is_some()),
                ("score", judge.score.is_some()),
                ("receipt_digest", judge.receipt_digest.is_some()),
            ]),
        )?;
        if judge.passed != Some(true) || !judge.receipt_digest.as_deref().is_some_and(is_sha256) {
            return Err(AdmissionError::new(
                "every judge must pass with a receipt digest",
            ));
        }
    }
    Ok(())
}

/// Judge 5. The field tuples at `receipts.py` lines 104-117, then
/// `tools.calls < 1`.
pub fn telemetry_complete(receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
    require(
        "calls",
        &missing(&[
            ("steps", receipt.calls.steps.is_some()),
            ("retries", receipt.calls.retries.is_some()),
            (
                "no_progress_turns",
                receipt.calls.no_progress_turns.is_some(),
            ),
            ("replans", receipt.calls.replans.is_some()),
        ]),
    )?;
    require(
        "tools",
        &missing(&[
            ("offered", receipt.tools.offered.is_some()),
            ("calls", receipt.tools.calls.is_some()),
            ("successes", receipt.tools.successes.is_some()),
            ("errors", receipt.tools.errors.is_some()),
            ("by_name", receipt.tools.by_name.is_some()),
            ("repeated_cycles", receipt.tools.repeated_cycles.is_some()),
        ]),
    )?;
    require(
        "tokens",
        &missing(&[
            ("prompt", receipt.tokens.prompt.is_some()),
            ("output", receipt.tokens.output.is_some()),
            ("cached", receipt.tokens.cached.is_some()),
            ("uncached", receipt.tokens.uncached.is_some()),
            ("max_context", receipt.tokens.max_context.is_some()),
        ]),
    )?;
    require(
        "latency",
        &missing(&[
            ("ttft_ms", receipt.latency.ttft_ms.is_some()),
            ("e2e_ms", receipt.latency.e2e_ms.is_some()),
            (
                "decode_tokens_per_second",
                receipt.latency.decode_tokens_per_second.is_some(),
            ),
        ]),
    )?;
    require(
        "memory",
        &missing(&[
            ("enabled", receipt.memory.enabled.is_some()),
            ("recalls", receipt.memory.recalls.is_some()),
            ("atom_reads", receipt.memory.atom_reads.is_some()),
            ("minted_atoms", receipt.memory.minted_atoms.is_some()),
            (
                "trajectory_reads",
                receipt.memory.trajectory_reads.is_some(),
            ),
            (
                "minted_trajectory",
                receipt.memory.minted_trajectory.is_some(),
            ),
            ("causal_traces", receipt.memory.causal_traces.is_some()),
        ]),
    )?;
    require(
        "process",
        &missing(&[("peak_rss_bytes", receipt.process.peak_rss_bytes.is_some())]),
    )?;
    if receipt.tools.calls.is_none_or(|n| n < 1) {
        return Err(AdmissionError::new(
            "at least one real tool execution is required",
        ));
    }
    Ok(())
}

/// Judge 6. `receipts.py` lines 119-124, the `require_mind` branch.
pub fn mind_closed(receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
    let atoms = receipt.memory.minted_atoms.as_deref().unwrap_or(&[]);
    if atoms.is_empty() || atoms.iter().any(|a| !is_atom(a)) {
        return Err(AdmissionError::new("validated minted atoms are required"));
    }
    if !receipt
        .memory
        .minted_trajectory
        .as_deref()
        .is_some_and(is_trajectory)
    {
        return Err(AdmissionError::new(
            "validated minted trajectory is required",
        ));
    }
    Ok(())
}

/// Judge 7. `validate_receipt` with mind required, the final-table default.
pub fn final_table_closed(receipt: &CampaignReceipt) -> Result<(), AdmissionError> {
    validate_receipt(receipt, true)
}

/// Judge 8. The field check of `assert_mind_ab` (lines 151-158) and nothing
/// after it. `mind_enabled` may differ; every other parity field may not.
pub fn mind_ab_parity(off: &CampaignReceipt, on: &CampaignReceipt) -> Result<(), AdmissionError> {
    let mut left = projection(off);
    let mut right = projection(on);
    left.config = without_mind(&left.config)?;
    right.config = without_mind(&right.config)?;
    if left != right {
        return Err(AdmissionError::new(
            "mind A/B changed fields other than mind availability",
        ));
    }
    Ok(())
}

/// Judge 9. The rescue half of `assert_mind_ab` (lines 159-168): mind-off
/// did not pass, mind-on passes `validate_receipt` with mind required, and
/// every causal trace has `read_step < action_step`.
pub fn mind_rescue(off: &CampaignReceipt, on: &CampaignReceipt) -> Result<(), AdmissionError> {
    let off_passed = off.exit.state.as_deref() == Some("complete")
        && off
            .judges
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .all(|j| j.passed == Some(true));
    if off_passed {
        return Err(AdmissionError::new(
            "mind-off run did not fail; this is not a rescue",
        ));
    }
    validate_receipt(on, true)?;
    let traces = on.memory.causal_traces.as_deref().unwrap_or(&[]);
    if traces.is_empty() {
        return Err(AdmissionError::new("mind rescue requires a causal trace"));
    }
    for trace in traces {
        if trace.read_step >= trace.action_step {
            return Err(AdmissionError::new(
                "causal source must be read before the influenced action",
            ));
        }
    }
    Ok(())
}

fn without_mind(config: &ConfigValue) -> Result<ConfigValue, AdmissionError> {
    let ConfigValue::Map(entries) = config else {
        return Err(AdmissionError::new("mind A/B config is missing"));
    };
    Ok(ConfigValue::Map(
        entries
            .iter()
            .filter(|(k, _)| k != "mind_enabled")
            .cloned()
            .collect(),
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Projection {
    campaign: Option<String>,
    model: Option<String>,
    endpoint_class: Option<String>,
    task: Option<String>,
    seed: ConfigValue,
    config: ConfigValue,
}

fn projection(receipt: &CampaignReceipt) -> Projection {
    Projection {
        campaign: receipt.campaign.clone(),
        model: receipt.model.id.clone(),
        endpoint_class: receipt.model.endpoint_class.clone(),
        task: receipt.task.clone(),
        seed: receipt.seed.clone(),
        config: receipt.config.clone(),
    }
}

fn check_timing(timing: &Timing) -> Result<(), AdmissionError> {
    require(
        "timing",
        &missing(&[
            ("started_at", timing.started_at.is_some()),
            ("ended_at", timing.ended_at.is_some()),
            ("wall_seconds", timing.wall_seconds.is_some()),
        ]),
    )?;
    let started = instant(
        timing.started_at.as_deref().unwrap_or(""),
        "timing.started_at",
    )?;
    let ended = instant(timing.ended_at.as_deref().unwrap_or(""), "timing.ended_at")?;
    let wall = timing.wall_seconds.unwrap_or(0.0);
    // `receipts.py` line 78: reject only `wall_seconds < 0` (and a reversed clock).
    if ended < started || wall < 0.0 {
        return Err(AdmissionError::new("timing is inconsistent"));
    }
    Ok(())
}

fn missing<'a>(pairs: &[(&'a str, bool)]) -> Vec<&'a str> {
    pairs
        .iter()
        .filter(|(_, present)| !present)
        .map(|(name, _)| *name)
        .collect()
}

fn require(where_: &str, missing: &[&str]) -> Result<(), AdmissionError> {
    if missing.is_empty() {
        Ok(())
    } else {
        Err(AdmissionError::new(format!(
            "{where_} missing fields: {}",
            missing.join(", ")
        )))
    }
}

/// `^[0-9a-f]{64}$` (`receipts.py` line 14).
fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// `^atom:[A-Za-z0-9_-]+$` (line 15).
fn is_atom(text: &str) -> bool {
    let Some(rest) = text.strip_prefix("atom:") else {
        return false;
    };
    !rest.is_empty() && ident(rest)
}

/// `^distilled_trajectory:[A-Za-z0-9_-]+$` (line 16).
fn is_trajectory(text: &str) -> bool {
    let Some(rest) = text.strip_prefix("distilled_trajectory:") else {
        return false;
    };
    !rest.is_empty() && ident(rest)
}

fn ident(text: &str) -> bool {
    text.bytes()
        .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}

/// `datetime.fromisoformat` after `Z` is read as `+00:00` (`receipts.py`
/// lines 29-38). A timestamp with no timezone is refused by name; anything
/// else that is not this subset is "not ISO-8601". Compared as UTC.
fn instant(text: &str, where_: &str) -> Result<(i64, i64, u32), AdmissionError> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let year = take_i32(bytes, &mut i, 4).ok_or_else(|| not_iso(where_))?;
    eat(bytes, &mut i, b'-').ok_or_else(|| not_iso(where_))?;
    let month = take_u32(bytes, &mut i, 2).ok_or_else(|| not_iso(where_))?;
    eat(bytes, &mut i, b'-').ok_or_else(|| not_iso(where_))?;
    let day = take_u32(bytes, &mut i, 2).ok_or_else(|| not_iso(where_))?;
    if i >= bytes.len() || !matches!(bytes[i], b'T' | b't' | b' ') {
        return Err(not_iso(where_));
    }
    i += 1;
    let hour = take_u32(bytes, &mut i, 2).ok_or_else(|| not_iso(where_))?;
    eat(bytes, &mut i, b':').ok_or_else(|| not_iso(where_))?;
    let minute = take_u32(bytes, &mut i, 2).ok_or_else(|| not_iso(where_))?;
    eat(bytes, &mut i, b':').ok_or_else(|| not_iso(where_))?;
    let second = take_u32(bytes, &mut i, 2).ok_or_else(|| not_iso(where_))?;
    let mut nanos = 0u32;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start || i - start > 9 {
            return Err(not_iso(where_));
        }
        let mut frac = std::str::from_utf8(&bytes[start..i])
            .unwrap_or("")
            .to_string();
        while frac.len() < 9 {
            frac.push('0');
        }
        nanos = frac.parse().unwrap_or(0);
    }
    if i == bytes.len() {
        return Err(AdmissionError::new(format!(
            "{where_} must include a timezone"
        )));
    }
    let offset = timezone(bytes, &mut i).ok_or_else(|| not_iso(where_))?;
    if i != bytes.len() || !civil_ok(year, month, day, hour, minute, second) {
        return Err(not_iso(where_));
    }
    let mut days = civil_days(year, month, day);
    let mut secs = hour as i64 * 3600 + minute as i64 * 60 + second as i64 - offset;
    while secs < 0 {
        secs += 86_400;
        days -= 1;
    }
    while secs >= 86_400 {
        secs -= 86_400;
        days += 1;
    }
    Ok((days, secs, nanos))
}

fn not_iso(where_: &str) -> AdmissionError {
    AdmissionError::new(format!("{where_} is not ISO-8601"))
}

fn eat(bytes: &[u8], i: &mut usize, want: u8) -> Option<()> {
    if *i < bytes.len() && bytes[*i] == want {
        *i += 1;
        Some(())
    } else {
        None
    }
}

fn take_u32(bytes: &[u8], i: &mut usize, width: usize) -> Option<u32> {
    take_i32(bytes, i, width).map(|n| n as u32)
}

fn take_i32(bytes: &[u8], i: &mut usize, width: usize) -> Option<i32> {
    if *i + width > bytes.len() {
        return None;
    }
    let text = std::str::from_utf8(&bytes[*i..*i + width]).ok()?;
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    *i += width;
    text.parse().ok()
}

/// `Z`, `+HH:MM`, `-HH:MM`, `+HHMM`, `-HHMM`. Seconds east of UTC.
fn timezone(bytes: &[u8], i: &mut usize) -> Option<i64> {
    if *i < bytes.len() && bytes[*i] == b'Z' {
        *i += 1;
        return Some(0);
    }
    if *i >= bytes.len() || !matches!(bytes[*i], b'+' | b'-') {
        return None;
    }
    let sign: i64 = if bytes[*i] == b'+' { 1 } else { -1 };
    *i += 1;
    let hour = take_u32(bytes, i, 2)? as i64;
    let minute = if *i < bytes.len() && bytes[*i] == b':' {
        *i += 1;
        take_u32(bytes, i, 2)? as i64
    } else {
        take_u32(bytes, i, 2)? as i64
    };
    if hour > 23 || minute > 59 {
        return None;
    }
    Some(sign * (hour * 3600 + minute * 60))
}

fn civil_ok(year: i32, month: u32, day: u32, hour: u32, minute: u32, second: u32) -> bool {
    let dim = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    (1..=dim).contains(&day) && hour <= 23 && minute <= 59 && second <= 59
}

/// Days since 1970-01-01, Howard Hinnant's civil calendar.
fn civil_days(year: i32, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era as i64 * 146_097 + doe as i64 - 719_468
}
