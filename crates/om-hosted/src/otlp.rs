//! The telemetry export's encoding: the store of record's rows as OTLP/HTTP
//! JSON spans with GenAI semantic-convention names, under one allow-list.
//!
//! Provenance: written in this repository (2026-12-20, packet OBS-3 of the
//! R22 card `evidence/review/harness-r22.txt`, sections 4.2, 7 and ruling
//! R-3). Sources read 2026-12-20: the OTLP specification 1.12.0
//! (<https://opentelemetry.io/docs/specs/otlp/>: path `/v1/traces`, JSON
//! field names in lowerCamelCase, trace and span ids as hex and not base64,
//! enum values as integers, 64-bit integers as decimal strings,
//! `Content-Type: application/json`), and the GenAI attribute registry
//! (<https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/>,
//! site version 1.46.0, which marks the names as moved to the
//! `semantic-conventions-genai` repository; the R22 card cites that
//! repository's first release, v0.1.0 of 2026-11-21). The names used are
//! pinned in [`EXPORTED`] and nowhere else. Checked against a real
//! OpenTelemetry Collector 0.167.0 (`scripts/hosted/`, `tests/live.rs`).
//!
//! # The egress rule (R-3, binding)
//!
//! Only timings, counts, digests, decision kinds and token counts leave the
//! machine. [`EXPORTED`] is the one table of what may: every attribute the
//! encoder writes is looked up in it, and a key not in it is a build fault
//! that refuses the export (never a silent drop). No row field that holds
//! text the run wrote is read at all: not the tool's name, not a summary
//! label, not a refusal's detail word. The text fields that are read are
//! closed vocabularies (an outcome, a stop reason, a failure kind, a
//! disposition, a decision kind). A decision kind is the store's typed
//! `DecisionKind`; each of the others is checked against the closed list its
//! writer is made from (`om_telemetry`'s `words`: constants of its source)
//! before it is written, and a value outside it refuses the export, naming
//! the column and the value's length and digest, never the value. So prompt
//! text, a path or a secret planted in the store cannot reach the wire through
//! this encoder (tests below and in `tests/export.rs`).
//!
//! The gen_ai names that would carry a model's name (`gen_ai.request.model`,
//! `gen_ai.provider.name`) and a tool's name (`gen_ai.tool.name`) are not
//! used: a name is not on R-3's list. The model is exported as its identity
//! digest, the tool as the digest of its name.
//!
//! # Time
//!
//! The store holds the run's own clock readings (milliseconds since the run
//! began) and no wall-clock time, on purpose (section 4.1: a measured time is
//! in no digest). OTLP needs absolute times, so every span of one export is
//! placed at `anchor` (the exporter's clock when the batch is built) plus the
//! run's reading, and the resource says so (`om.time.anchor` = `export`). A
//! span's duration is the store's latency where it has one and zero where it
//! has none.

use om_harness::sha256;
use om_ir::digest::hex;
use om_ir::digest::Digest32;
use om_ir::OmError;
use om_telemetry::{
    is_outcome, DecisionRow, InputRow, ModelCallRow, Projection, RunRow, ToolCallRow, DISPOSITIONS,
    FAILURES, STOPS,
};
use std::collections::BTreeMap;

/// What one exported attribute carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carries {
    /// A constant of this exporter (a span's operation name, the service).
    Constant,
    /// A SHA-256 digest from the store, as 64 hex characters.
    Digest,
    /// A count or a token count.
    Count,
    /// A timing in milliseconds.
    Timing,
    /// A word of a closed vocabulary (decision kinds and their kin).
    Word,
}

/// One row of the allow-list.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub key: &'static str,
    pub carries: Carries,
    /// Where the value comes from.
    pub from: &'static str,
}

/// The allow-list: every attribute key the export may write, and nothing
/// else. See the module docs.
pub const EXPORTED: &[Field] = &[
    // Resource.
    Field {
        key: "service.name",
        carries: Carries::Constant,
        from: "`om-loop`",
    },
    Field {
        key: "om.time.anchor",
        carries: Carries::Constant,
        from: "`export`: span times are the export clock plus the run's readings",
    },
    Field {
        key: "om.telemetry.schema",
        carries: Carries::Count,
        from: "the store's schema version",
    },
    // Every span.
    Field {
        key: "gen_ai.operation.name",
        carries: Carries::Constant,
        from: "`invoke_agent`, `chat` or `execute_tool`",
    },
    Field {
        key: "om.receipt",
        carries: Carries::Digest,
        from: "the chained entry the row was projected from",
    },
    // The run (invoke_agent).
    Field {
        key: "gen_ai.conversation.id",
        carries: Carries::Digest,
        from: "run.run_id (the head of the chain)",
    },
    Field {
        key: "om.run.open_receipt",
        carries: Carries::Digest,
        from: "run.open_receipt",
    },
    Field {
        key: "om.plan.digest",
        carries: Carries::Digest,
        from: "run.plan",
    },
    Field {
        key: "om.model.identity",
        carries: Carries::Digest,
        from: "run.model",
    },
    Field {
        key: "om.run.window",
        carries: Carries::Count,
        from: "run.window",
    },
    Field {
        key: "om.run.entries",
        carries: Carries::Count,
        from: "run.entries",
    },
    Field {
        key: "om.run.turns",
        carries: Carries::Count,
        from: "run.turns",
    },
    Field {
        key: "om.run.tool_calls",
        carries: Carries::Count,
        from: "run.tool_calls",
    },
    Field {
        key: "om.run.tokens",
        carries: Carries::Count,
        from: "run.tokens",
    },
    Field {
        key: "om.run.outcome",
        carries: Carries::Word,
        from: "run.outcome (om_telemetry::is_outcome)",
    },
    Field {
        key: "om.run.elapsed_ms",
        carries: Carries::Timing,
        from: "the last input reading of the run",
    },
    // A model attempt (chat).
    Field {
        key: "om.turn",
        carries: Carries::Count,
        from: "the turn number",
    },
    Field {
        key: "om.attempt",
        carries: Carries::Count,
        from: "model_call.attempt",
    },
    Field {
        key: "gen_ai.usage.input_tokens",
        carries: Carries::Count,
        from: "model_call.prompt_tokens",
    },
    Field {
        key: "gen_ai.usage.output_tokens",
        carries: Carries::Count,
        from: "model_call.completion_tokens",
    },
    Field {
        key: "gen_ai.response.finish_reasons",
        carries: Carries::Word,
        from: "model_call.stop (om_telemetry::STOPS), as a one-element array",
    },
    Field {
        key: "error.type",
        carries: Carries::Word,
        from: "model_call.failure (om_telemetry::FAILURES)",
    },
    Field {
        key: "om.request.digest",
        carries: Carries::Digest,
        from: "model_call.request",
    },
    Field {
        key: "om.reply.digest",
        carries: Carries::Digest,
        from: "model_call.reply",
    },
    Field {
        key: "om.reply.bytes",
        carries: Carries::Count,
        from: "model_call.reply_len",
    },
    Field {
        key: "om.latency_ms",
        carries: Carries::Timing,
        from: "model_call.latency_millis, tool_call.latency_millis",
    },
    // A tool call (execute_tool).
    Field {
        key: "gen_ai.tool.call.id",
        carries: Carries::Digest,
        from: "tool_call.call_id",
    },
    Field {
        key: "om.tool.name_digest",
        carries: Carries::Digest,
        from: "tool_call.name_digest",
    },
    Field {
        key: "om.tool.call_index",
        carries: Carries::Count,
        from: "tool_call.call_index",
    },
    Field {
        key: "om.tool.disposition",
        carries: Carries::Word,
        from: "tool_call.disposition (om_telemetry::DISPOSITIONS)",
    },
    Field {
        key: "om.result.digest",
        carries: Carries::Digest,
        from: "tool_call.result",
    },
    Field {
        key: "om.result.bytes",
        carries: Carries::Count,
        from: "tool_call.result_len",
    },
    // A decision (span event on the run).
    Field {
        key: "om.decision.kind",
        carries: Carries::Word,
        from: "decision.kind (the store's DecisionKind)",
    },
];

/// An attribute value.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Val {
    Str(String),
    Int(i64),
    StrArray(Vec<String>),
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-hosted export: {what} ({detail})"))
}

/// An attribute list that admits only [`EXPORTED`] keys.
#[derive(Default)]
struct Attrs(Vec<(&'static str, Val)>);

impl Attrs {
    fn field(key: &'static str) -> Result<&'static Field, OmError> {
        EXPORTED.iter().find(|f| f.key == key).ok_or_else(|| {
            refuse(
                "the encoder asked to write a key that is not in the allow-list (a build fault)",
                format!("key={key}"),
            )
        })
    }
    fn put(&mut self, key: &'static str, v: Val) -> Result<(), OmError> {
        Attrs::field(key)?;
        self.0.push((key, v));
        Ok(())
    }
    fn digest(&mut self, key: &'static str, d: &Digest32) -> Result<(), OmError> {
        self.put(key, Val::Str(d.to_string()))
    }
    fn count(&mut self, key: &'static str, n: u64) -> Result<(), OmError> {
        let n = i64::try_from(n)
            .map_err(|_| refuse("a count is above i64::MAX", format!("key={key}")))?;
        self.put(key, Val::Int(n))
    }
    fn constant(&mut self, key: &'static str, s: &'static str) -> Result<(), OmError> {
        self.put(key, Val::Str(s.to_string()))
    }
    /// A closed-vocabulary word, checked by `ok`; a value outside is refused
    /// without being named.
    fn word(&mut self, key: &'static str, column: &str, w: &str, ok: bool) -> Result<(), OmError> {
        if !ok {
            return Err(refuse(
                "a stored value is not a word of its closed vocabulary and is not exported",
                format!(
                    "column={column}, bytes={}, sha256={}",
                    w.len(),
                    sha256(w.as_bytes())
                ),
            ));
        }
        self.put(key, Val::Str(w.to_string()))
    }
}

/// One span before encoding.
struct Span {
    trace: [u8; 16],
    id: [u8; 8],
    parent: Option<[u8; 8]>,
    name: &'static str,
    start_ms: u64,
    end_ms: u64,
    attrs: Attrs,
    events: Vec<(u64, Attrs)>,
    error: bool,
}

fn span_id(run: &Digest32, kind: u8, a: u64, b: u64) -> [u8; 8] {
    let mut bytes = Vec::with_capacity(52);
    bytes.extend_from_slice(b"om-span\0");
    bytes.extend_from_slice(&run.0);
    bytes.push(kind);
    bytes.extend_from_slice(&a.to_le_bytes());
    bytes.extend_from_slice(&b.to_le_bytes());
    let d = sha256(&bytes);
    let mut id = [0u8; 8];
    id.copy_from_slice(&d.0[..8]);
    if id == [0; 8] {
        id[7] = 1;
    }
    id
}

/// The rows of one run, from a projection.
pub(crate) struct RunRows<'a> {
    run: &'a RunRow,
    inputs: Vec<&'a InputRow>,
    model_calls: Vec<&'a ModelCallRow>,
    tool_calls: Vec<&'a ToolCallRow>,
    decisions: Vec<&'a DecisionRow>,
}

/// Every run's rows, each table gone through once.
pub(crate) fn by_run(p: &Projection) -> BTreeMap<Digest32, RunRows<'_>> {
    let mut out: BTreeMap<Digest32, RunRows<'_>> = p
        .runs
        .iter()
        .map(|run| {
            let rows = RunRows {
                run,
                inputs: Vec::new(),
                model_calls: Vec::new(),
                tool_calls: Vec::new(),
                decisions: Vec::new(),
            };
            (run.run_id, rows)
        })
        .collect();
    macro_rules! file {
        ($table:ident) => {
            for row in &p.$table {
                if let Some(rows) = out.get_mut(&row.run_id) {
                    rows.$table.push(row);
                }
            }
        };
    }
    file!(inputs);
    file!(model_calls);
    file!(tool_calls);
    file!(decisions);
    out
}

fn spans_of(r: &RunRows<'_>) -> Result<Vec<Span>, OmError> {
    let run = r.run;
    let mut trace = [0u8; 16];
    trace.copy_from_slice(&run.run_id.0[..16]);
    let root = span_id(&run.run_id, 0, 0, 0);
    // The reading the loop acted on at a point, by (turn, point, arg).
    let mut at: BTreeMap<(u32, &str, Option<u32>), u64> = BTreeMap::new();
    let mut read_at: BTreeMap<u64, u64> = BTreeMap::new();
    let mut last = 0u64;
    for i in &r.inputs {
        read_at.entry(i.entry_seq).or_insert(i.elapsed_millis);
        at.entry((i.turn, i.point.as_str(), i.point_arg))
            .or_insert(i.elapsed_millis);
        last = last.max(i.elapsed_millis);
    }
    let turn_start = |turn: u32| at.get(&(turn, "turn_start", None)).copied().unwrap_or(0);

    let mut out = Vec::new();
    let mut a = Attrs::default();
    a.constant("gen_ai.operation.name", "invoke_agent")?;
    a.digest("gen_ai.conversation.id", &run.run_id)?;
    a.digest("om.run.open_receipt", &run.open_receipt)?;
    if let Some(c) = &run.close_receipt {
        a.digest("om.receipt", c)?;
    }
    a.digest("om.plan.digest", &run.plan)?;
    a.digest("om.model.identity", &run.model)?;
    a.count("om.run.window", u64::from(run.window))?;
    a.count("om.run.entries", run.entries)?;
    a.count("om.run.turns", u64::from(run.turns))?;
    a.count("om.run.tool_calls", u64::from(run.tool_calls))?;
    a.count("om.run.tokens", run.tokens)?;
    a.count("om.run.elapsed_ms", last)?;
    let failed_run = match &run.outcome {
        Some(o) => {
            a.word("om.run.outcome", "run.outcome", o, is_outcome(o))?;
            o != "finished" && o != "turns_done"
        }
        None => false,
    };
    let mut events = Vec::new();
    for d in &r.decisions {
        let mut e = Attrs::default();
        e.word("om.decision.kind", "decision.kind", d.kind.name(), true)?;
        e.digest("om.receipt", &d.receipt)?;
        if let Some(t) = d.turn {
            e.count("om.turn", u64::from(t))?;
        }
        let when = d
            .input_seq
            .and_then(|s| read_at.get(&s))
            .copied()
            .unwrap_or(0);
        events.push((when, e));
    }
    out.push(Span {
        trace,
        id: root,
        parent: None,
        name: "invoke_agent",
        start_ms: 0,
        end_ms: last,
        attrs: a,
        events,
        error: failed_run,
    });

    for m in &r.model_calls {
        let mut a = Attrs::default();
        a.constant("gen_ai.operation.name", "chat")?;
        a.digest("om.receipt", &m.receipt)?;
        a.count("om.turn", u64::from(m.turn))?;
        a.count("om.attempt", u64::from(m.attempt))?;
        a.digest("om.request.digest", &m.request)?;
        if let Some(n) = m.prompt_tokens {
            a.count("gen_ai.usage.input_tokens", u64::from(n))?;
        }
        if let Some(n) = m.completion_tokens {
            a.count("gen_ai.usage.output_tokens", u64::from(n))?;
        }
        if let Some(s) = &m.stop {
            if !STOPS.contains(&s.as_str()) {
                a.word(
                    "gen_ai.response.finish_reasons",
                    "model_call.stop",
                    s,
                    false,
                )?;
            }
            Attrs::field("gen_ai.response.finish_reasons")?;
            a.0.push((
                "gen_ai.response.finish_reasons",
                Val::StrArray(vec![s.clone()]),
            ));
        }
        if let Some(f) = &m.failure {
            a.word(
                "error.type",
                "model_call.failure",
                f,
                FAILURES.contains(&f.as_str()),
            )?;
        }
        if let Some(d) = &m.reply {
            a.digest("om.reply.digest", d)?;
        }
        if let Some(n) = m.reply_len {
            a.count("om.reply.bytes", n)?;
        }
        if let Some(l) = m.latency_millis {
            a.count("om.latency_ms", l)?;
        }
        let start = turn_start(m.turn);
        out.push(Span {
            trace,
            id: span_id(&run.run_id, 1, u64::from(m.turn), u64::from(m.attempt)),
            parent: Some(root),
            name: "chat",
            start_ms: start,
            end_ms: start + m.latency_millis.unwrap_or(0),
            attrs: a,
            events: Vec::new(),
            error: m.failure.is_some(),
        });
    }

    for t in &r.tool_calls {
        let mut a = Attrs::default();
        a.constant("gen_ai.operation.name", "execute_tool")?;
        a.digest("om.receipt", &t.receipt)?;
        a.count("om.turn", u64::from(t.turn))?;
        a.count("om.tool.call_index", u64::from(t.call_index))?;
        a.digest("gen_ai.tool.call.id", &t.call_id)?;
        a.digest("om.tool.name_digest", &t.name_digest)?;
        a.word(
            "om.tool.disposition",
            "tool_call.disposition",
            &t.disposition,
            DISPOSITIONS.contains(&t.disposition.as_str()),
        )?;
        if let Some(d) = &t.result {
            a.digest("om.result.digest", d)?;
        }
        if let Some(n) = t.result_len {
            a.count("om.result.bytes", n)?;
        }
        if let Some(l) = t.latency_millis {
            a.count("om.latency_ms", l)?;
        }
        let start = at
            .get(&(t.turn, "before_call", Some(t.call_index)))
            .copied()
            .unwrap_or_else(|| turn_start(t.turn));
        out.push(Span {
            trace,
            id: span_id(&run.run_id, 2, u64::from(t.turn), u64::from(t.call_index)),
            parent: Some(root),
            name: "execute_tool",
            start_ms: start,
            end_ms: start + t.latency_millis.unwrap_or(0),
            attrs: a,
            events: Vec::new(),
            error: matches!(
                t.disposition.as_str(),
                "refused" | "gated" | "executor_failed"
            ),
        });
    }
    Ok(out)
}

fn write_attrs(out: &mut Vec<u8>, attrs: &Attrs) {
    use om_json::write_string;
    out.push(b'[');
    for (i, (k, v)) in attrs.0.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"key\":");
        write_string(out, k);
        out.extend_from_slice(b",\"value\":");
        match v {
            Val::Str(s) => {
                out.extend_from_slice(b"{\"stringValue\":");
                write_string(out, s);
                out.push(b'}');
            }
            Val::Int(n) => out.extend_from_slice(format!("{{\"intValue\":\"{n}\"}}").as_bytes()),
            Val::StrArray(items) => {
                out.extend_from_slice(b"{\"arrayValue\":{\"values\":[");
                for (j, s) in items.iter().enumerate() {
                    if j > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(b"{\"stringValue\":");
                    write_string(out, s);
                    out.push(b'}');
                }
                out.extend_from_slice(b"]}}");
            }
        }
        out.push(b'}');
    }
    out.push(b']');
}

fn nanos(anchor_ns: u64, ms: u64) -> String {
    anchor_ns
        .saturating_add(ms.saturating_mul(1_000_000))
        .to_string()
}

/// The exact body sent for `runs`, whose rows are `rows` ([`by_run`]): one
/// `ExportTraceServiceRequest`, one resource, one scope, the spans of each
/// run. `anchor_ns` is the export clock in Unix nanoseconds.
pub(crate) fn encode(
    rows: &BTreeMap<Digest32, RunRows<'_>>,
    runs: &[&RunRow],
    anchor_ns: u64,
) -> Result<Vec<u8>, OmError> {
    use om_json::write_string;
    let mut resource = Attrs::default();
    resource.constant("service.name", "om-loop")?;
    resource.constant("om.time.anchor", "export")?;
    resource.count(
        "om.telemetry.schema",
        u64::from(om_telemetry::SCHEMA_VERSION),
    )?;
    let mut spans = Vec::new();
    for run in runs {
        if let Some(rows) = rows.get(&run.run_id) {
            spans.extend(spans_of(rows)?);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"{\"resourceSpans\":[{\"resource\":{\"attributes\":");
    write_attrs(&mut out, &resource);
    out.extend_from_slice(b"},\"scopeSpans\":[{\"scope\":{\"name\":");
    write_string(&mut out, "om-hosted");
    out.extend_from_slice(b",\"version\":");
    write_string(&mut out, env!("CARGO_PKG_VERSION"));
    out.extend_from_slice(b"},\"spans\":[");
    for (i, s) in spans.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"traceId\":\"");
        out.extend_from_slice(hex(&s.trace).as_bytes());
        out.extend_from_slice(b"\",\"spanId\":\"");
        out.extend_from_slice(hex(&s.id).as_bytes());
        out.push(b'"');
        if let Some(p) = s.parent {
            out.extend_from_slice(b",\"parentSpanId\":\"");
            out.extend_from_slice(hex(&p).as_bytes());
            out.push(b'"');
        }
        out.extend_from_slice(b",\"name\":");
        write_string(&mut out, s.name);
        // SPAN_KIND_INTERNAL (1) for the run and the tools, CLIENT (3) for a
        // model call (it crossed to the server).
        let kind = if s.name == "chat" { 3 } else { 1 };
        out.extend_from_slice(
            format!(
                ",\"kind\":{kind},\"startTimeUnixNano\":\"{}\",\"endTimeUnixNano\":\"{}\",\"attributes\":",
                nanos(anchor_ns, s.start_ms),
                nanos(anchor_ns, s.end_ms)
            )
            .as_bytes(),
        );
        write_attrs(&mut out, &s.attrs);
        if !s.events.is_empty() {
            out.extend_from_slice(b",\"events\":[");
            for (j, (when, e)) in s.events.iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"timeUnixNano\":\"");
                out.extend_from_slice(nanos(anchor_ns, *when).as_bytes());
                out.extend_from_slice(b"\",\"name\":\"om.decision\",\"attributes\":");
                write_attrs(&mut out, e);
                out.push(b'}');
            }
            out.push(b']');
        }
        // STATUS_CODE_ERROR (2) or UNSET (0, omitted).
        if s.error {
            out.extend_from_slice(b",\"status\":{\"code\":2}");
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"]}]}]}");
    Ok(out)
}

/// Every attribute key in an encoded body (resource, spans and events), for
/// the tests that hold the body to [`EXPORTED`].
pub fn keys_in(body: &[u8]) -> Result<Vec<String>, OmError> {
    use om_json::{parse, Node, Value};
    fn walk(n: &Node, out: &mut Vec<String>) {
        match &n.value {
            Value::Object(members) => {
                for m in members {
                    if m.key == "attributes" {
                        if let Some(items) = m.value.as_array() {
                            for a in items {
                                if let Some(k) = a.get("key").and_then(|k| k.value.as_str()) {
                                    out.push(k.to_string());
                                }
                            }
                        }
                    }
                    walk(&m.value, out);
                }
            }
            Value::Array(items) => items.iter().for_each(|i| walk(i, out)),
            _ => {}
        }
    }
    let node = parse(body).map_err(|e| refuse("the body is not JSON", e))?;
    let mut out = Vec::new();
    walk(&node, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_telemetry::DecisionKind;
    use om_telemetry::OUTCOMES;

    fn d(b: u8) -> Digest32 {
        Digest32([b; 32])
    }

    fn projection() -> Projection {
        let run = d(1);
        let mut p = Projection::default();
        p.runs.push(RunRow {
            run_id: run,
            open_receipt: d(2),
            close_receipt: Some(d(3)),
            plan: d(4),
            model: d(5),
            window: 8192,
            entries: 9,
            outcome: Some("finished".into()),
            turns: 1,
            tool_calls: 1,
            tokens: 120,
            // Text the run wrote: never read by the encoder.
            summary_label: Some("finish_claim".into()),
            summary: Some(d(6)),
        });
        p.inputs.push(InputRow {
            run_id: run,
            entry_seq: 1,
            receipt: d(7),
            turn: 1,
            point: "turn_start".into(),
            point_arg: None,
            elapsed_millis: 10,
            cancelled: false,
        });
        p.model_calls.push(ModelCallRow {
            run_id: run,
            turn: 1,
            attempt: 1,
            entry_seq: 2,
            receipt: d(8),
            request: d(9),
            failure: None,
            reply: Some(d(10)),
            reply_len: Some(300),
            prompt_tokens: Some(100),
            completion_tokens: Some(20),
            stop: Some("tool_calls".into()),
            request_id: Some(77),
            latency_millis: Some(1500),
        });
        p.tool_calls.push(ToolCallRow {
            run_id: run,
            turn: 1,
            call_index: 0,
            entry_seq: 3,
            receipt: d(11),
            call_id: d(12),
            name_digest: d(13),
            tool_name: Some("shell".into()),
            args: d(14),
            shown: d(15),
            disposition: "ran".into(),
            detail: Some("exited".into()),
            detail_arg: Some(0),
            dispatch: Some("process".into()),
            executor: Some(d(16)),
            result: Some(d(17)),
            result_len: Some(42),
            pass: None,
            latency_millis: Some(30),
        });
        p.decisions.push(DecisionRow {
            run_id: run,
            entry_seq: 3,
            ordinal: 0,
            turn: Some(1),
            input_seq: Some(1),
            kind: DecisionKind::CallRan,
            choice: "exited".into(),
            arg: Some(0),
            receipt: d(11),
        });
        p
    }

    #[test]
    fn every_key_written_is_in_the_allow_list() {
        let p = projection();
        let body = encode(&by_run(&p), &[&p.runs[0]], 1_700_000_000_000_000_000).unwrap();
        let keys = keys_in(&body).unwrap();
        assert!(keys.len() > 30, "{keys:?}");
        for k in &keys {
            assert!(
                EXPORTED.iter().any(|f| f.key == k),
                "{k} is not allow-listed"
            );
        }
        // The fields that carry text the run wrote are not read.
        let text = String::from_utf8(body.clone()).unwrap();
        for absent in ["shell", "finish_claim", "exited", "process"] {
            assert!(!text.contains(&format!("\"{absent}\"")), "{absent} leaked");
        }
        assert!(text.contains("\"gen_ai.usage.input_tokens\",\"value\":{\"intValue\":\"100\"}"));
        assert!(text.contains(&format!("\"traceId\":\"{}\"", &d(1).to_string()[..32])));
    }

    #[test]
    fn a_planted_word_refuses_the_export_without_naming_it() {
        for plant in [
            "please summarise the secret plan",
            "/home/owner/notes.md",
            "om-planted-secret-abcdefghijklmnop",
        ] {
            let mut p = projection();
            p.runs[0].outcome = Some(plant.into());
            let why = encode(&by_run(&p), &[&p.runs[0]], 0)
                .unwrap_err()
                .to_string();
            assert!(why.contains("column=run.outcome"), "{why}");
            assert!(!why.contains(plant), "{why}");
            let mut p = projection();
            p.tool_calls[0].disposition = plant.into();
            assert!(encode(&by_run(&p), &[&p.runs[0]], 0).is_err());
            let mut p = projection();
            p.model_calls[0].stop = Some(plant.into());
            assert!(encode(&by_run(&p), &[&p.runs[0]], 0).is_err());
            let mut p = projection();
            p.model_calls[0].failure = Some(plant.into());
            assert!(encode(&by_run(&p), &[&p.runs[0]], 0).is_err());
        }
    }

    #[test]
    fn a_key_outside_the_list_is_a_build_fault() {
        let mut a = Attrs::default();
        let why = a
            .constant("gen_ai.request.model", "x")
            .unwrap_err()
            .to_string();
        assert!(why.contains("not in the allow-list"), "{why}");
    }

    /// Every word the projection can write leaves; a word beside them does
    /// not. `halted` and `proposed` were refused while the export kept lists
    /// of its own.
    #[test]
    fn every_word_the_projection_writes_is_exported() {
        let kinds = FAILURES.iter().map(|f| format!("model_failed_{f}"));
        // A failed model's outcome is stored with its kind, never bare.
        let outcomes: Vec<String> = OUTCOMES
            .iter()
            .filter(|o| **o != "model_failed")
            .map(|o| o.to_string())
            .chain(kinds)
            .collect();
        assert!(outcomes.contains(&"halted".to_string()));
        for o in &outcomes {
            let mut p = projection();
            p.runs[0].outcome = Some(o.clone());
            let body = encode(&by_run(&p), &[&p.runs[0]], 0).unwrap();
            let text = String::from_utf8(body).unwrap();
            assert!(text.contains(&format!("\"stringValue\":\"{o}\"")), "{o}");
        }
        assert!(DISPOSITIONS.contains(&"proposed"));
        for d in DISPOSITIONS {
            let mut p = projection();
            p.tool_calls[0].disposition = d.to_string();
            let body = encode(&by_run(&p), &[&p.runs[0]], 0).unwrap();
            let text = String::from_utf8(body).unwrap();
            assert!(text.contains(&format!("\"stringValue\":\"{d}\"")), "{d}");
        }
        // A reply that stopped, and an attempt that failed: each in a store
        // of its own, since a model call has one or the other.
        let leaves = |stop: Option<&str>, failure: Option<&str>, word: &str| {
            let mut p = projection();
            p.model_calls[0].stop = stop.map(str::to_string);
            p.model_calls[0].failure = failure.map(str::to_string);
            let text = String::from_utf8(encode(&by_run(&p), &[&p.runs[0]], 0).unwrap()).unwrap();
            assert!(text.contains(&format!("\"{word}\"")), "{word}");
        };
        for stop in STOPS {
            leaves(Some(stop), None, stop);
        }
        for failure in FAILURES {
            leaves(None, Some(failure), failure);
        }
        for near in [
            "model_failed",
            "model_failed_",
            "model_failed_other",
            "halted ",
        ] {
            let mut p = projection();
            p.runs[0].outcome = Some(near.into());
            assert!(encode(&by_run(&p), &[&p.runs[0]], 0).is_err(), "{near}");
        }
    }
}
