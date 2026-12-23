//! The recorded session corpus (packet DAG-3, input of PR-MEM-1 and PR-MEM-2).
//!
//! Provenance: written in this repository (packet DAG-3); reads the relay
//! records with om-server and om-telemetry, no outside code.
//!
//! A session is one `om-loop` run whose model calls went through
//! `om-server relay` (scripts/bench/mem_corpus_record.sh). The relay keeps
//! every request body the harness sent; this module turns each one into the
//! ids and typed spans the served path would compute for it, with the
//! checkpoint's own tokenizer and chat template (`om_server::text::
//! chat_history`, then `TransducerProgram::render_chat`, the calls
//! `TextEdge::prepare` makes). So the prompts are exactly what our server
//! would prefill for these requests; only the replies were written by the
//! API model that ran the session, and a reply enters only as its length.
//!
//! What each request carries besides its prompt:
//! - `reply_len`: the ids of the reply under the checkpoint's tokenizer
//!   (reasoning, content and every tool call's name and arguments, ingressed
//!   as one text). Decode cost and the pages a running reply holds.
//! - `reply_tool`: whether the reply called a tool (the session's phase).
//! - `think_ms`: from the reply to the next request, the sum of the measured
//!   latencies of the tools the harness ran for it (`om-telemetry`
//!   projection of the run's chained log). 0 for the last request.
//! - `calls`: the reply's tool calls, name and arguments as sent, which
//!   PR-MEM-2 reads for its ground truth of re-reads.
//!
//! The file format is text, one record a line, ids stored as a delta against
//! the session's previous prompt (`keep` leading ids, then the new ones), so
//! the corpus holds each shared prefix once. [`Corpus::parse`] refuses any
//! line it does not expect, and a prompt whose spans do not tile it.

use om_ir::text::{check_tiling, Span, SpanKind, TokenId};
use om_ir::OmError;
use om_transduce::TransducerProgram;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::Path;

pub const MAGIC: &str = "om-reuse-corpus v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Dev,
    Held,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Held => "held",
        }
    }
    pub(crate) fn parse(s: &str) -> Result<Self, OmError> {
        match s {
            "dev" => Ok(Split::Dev),
            "held" => Ok(Split::Held),
            _ => Err(bad(format!("split={s}"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub name: String,
    /// The arguments as one line of JSON.
    pub args: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub ids: Vec<TokenId>,
    pub spans: Vec<Span>,
    pub reply_len: u32,
    pub reply_tool: bool,
    pub think_ms: u64,
    pub calls: Vec<Call>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    pub name: String,
    pub split: Split,
    /// The run's log head (`run.txt`), naming the source run.
    pub run_head: String,
    pub requests: Vec<Request>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Corpus {
    pub tokenizer: String,
    pub template: String,
    pub sessions: Vec<Session>,
}

pub(crate) fn bad(detail: String) -> OmError {
    OmError::Refused(format!("om-reuse corpus: malformed ({detail})"))
}

fn sha_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

pub(crate) fn read(path: &Path) -> Result<Vec<u8>, OmError> {
    std::fs::read(path)
        .map_err(|e| OmError::Refused(format!("om-reuse: cannot read {} ({e})", path.display())))
}

/// The checkpoint's tokenizer and template, loaded as the text edge loads them.
pub struct Edge {
    pub program: TransducerProgram,
    pub template: om_ir::text::Template,
    pub tokenizer_sha: String,
    pub template_sha: String,
}

impl Edge {
    pub fn load(dir: &Path) -> Result<Self, OmError> {
        let vocabulary = om_discover::vocabulary(dir)?;
        let template = om_discover::template(dir)?;
        Ok(Edge {
            program: om_transduce::compile(&vocabulary)?,
            template,
            tokenizer_sha: sha_hex(&read(&dir.join("tokenizer.json"))?),
            template_sha: sha_hex(&read(&dir.join("chat_template.jinja"))?),
        })
    }
}

pub(crate) fn json(bytes: &[u8], what: &Path) -> Result<serde_json::Value, OmError> {
    serde_json::from_slice(bytes)
        .map_err(|e| OmError::Refused(format!("om-reuse: {} is not JSON ({e})", what.display())))
}

/// The reply of one exchange: its text under the tokenizer and its calls.
fn reply_of(edge: &Edge, body: &serde_json::Value) -> Result<(u32, Vec<Call>), OmError> {
    let msg = &body["choices"][0]["message"];
    if msg.is_null() {
        return Err(bad("a response has no choices[0].message".into()));
    }
    let mut text = String::new();
    for key in ["reasoning_content", "content"] {
        if let Some(t) = msg[key].as_str() {
            text.push_str(t);
        }
    }
    let mut calls = Vec::new();
    if let Some(list) = msg["tool_calls"].as_array() {
        for c in list {
            let name = c["function"]["name"].as_str().unwrap_or("").to_string();
            let args = c["function"]["arguments"]
                .as_str()
                .unwrap_or("")
                .to_string();
            text.push_str(&name);
            text.push_str(&args);
            let args = match serde_json::from_str::<serde_json::Value>(&args) {
                Ok(v) => v.to_string(),
                Err(_) => args.replace('\n', " "),
            };
            calls.push(Call { name, args });
        }
    }
    let ids = edge.program.ingress(text.as_bytes())?.ids.len();
    Ok((
        u32::try_from(ids).map_err(|_| bad("reply too long".into()))?,
        calls,
    ))
}

/// One recorded session folder: `record/` (the relay's run folder) and `run/`
/// (the loop's run folder).
pub fn convert_session(
    edge: &Edge,
    dir: &Path,
    name: &str,
    split: Split,
) -> Result<Session, OmError> {
    let ex = dir.join("record").join("exchanges");
    let mut seqs: Vec<String> = std::fs::read_dir(&ex)
        .map_err(|e| OmError::Refused(format!("om-reuse: {} ({e})", ex.display())))?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|f| f.strip_suffix(".request.json").map(str::to_string))
        .collect();
    seqs.sort();
    // An exchange the upstream refused (a rate limit, say) has no reply and
    // no answered model call: it is not a request the engine would serve.
    seqs.retain(|q| {
        std::fs::read(ex.join(format!("{q}.response.body")))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .is_some_and(|v| !v["choices"][0]["message"].is_null())
    });
    if seqs.is_empty() {
        return Err(bad(format!("{} holds no exchange", ex.display())));
    }
    let run = dir.join("run");
    let proj = om_telemetry::project_folder(&run)?;
    // Model calls that returned a reply, in order: exchange k answers the
    // k-th of them; its turn's tool calls are the work before the next one.
    let mut replies: Vec<u32> = proj
        .model_calls
        .iter()
        .filter(|m| m.failure.is_none())
        .map(|m| m.turn)
        .collect();
    replies.dedup();
    if replies.len() != seqs.len() {
        return Err(bad(format!(
            "{}: {} exchanges but {} answered model calls",
            dir.display(),
            seqs.len(),
            replies.len()
        )));
    }
    let run_head = std::fs::read_to_string(run.join("loop.head"))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "-".into());
    let mut requests = Vec::with_capacity(seqs.len());
    for (k, seq) in seqs.iter().enumerate() {
        let rs = ex.join(format!("{seq}.response.body"));
        let reply = json(&read(&rs)?, &rs)?;
        let rq = ex.join(format!("{seq}.request.json"));
        let body = read(&rq)?;
        let chat = om_server::text::chat_history(&body)?;
        let t = edge.program.render_chat(&edge.template, &chat, b"")?;
        check_tiling(&t.spans, t.ids.len())?;
        let (reply_len, calls) = reply_of(edge, &reply)?;
        let turn = replies[k];
        let think_ms = if k + 1 == seqs.len() {
            0
        } else {
            proj.tool_calls
                .iter()
                .filter(|c| c.turn == turn)
                .map(|c| c.latency_millis.unwrap_or(0))
                .sum()
        };
        requests.push(Request {
            ids: t.ids,
            spans: t.spans,
            reply_len,
            reply_tool: !calls.is_empty(),
            think_ms,
            calls,
        });
    }
    Ok(Session {
        name: name.to_string(),
        split,
        run_head,
        requests,
    })
}

fn parse_number(s: &str, n: usize) -> Result<u64, OmError> {
    s.parse::<u64>()
        .map_err(|_| bad(format!("line {n}: number {s}")))
}

fn parse_field(line: &str, key: &str) -> Result<String, OmError> {
    line.strip_prefix(key)
        .and_then(|r| r.strip_prefix(' '))
        .map(str::to_string)
        .ok_or_else(|| bad(format!("expected {key}, got {line}")))
}

fn parse_session_header(line: &str, n: usize) -> Result<(String, Split, String), OmError> {
    let w: Vec<&str> = line.split(' ').collect();
    if w.len() != 4 || w[0] != "session" {
        return Err(bad(format!("line {n}: expected session, got {line}")));
    }
    Ok((w[1].to_string(), Split::parse(w[2])?, w[3].to_string()))
}

fn parse_req_header(
    w: &[&str],
    n: usize,
    prev_len: usize,
) -> Result<(u64, u64, bool, usize, usize), OmError> {
    let think_ms = parse_number(w[1], n)?;
    let reply_len = parse_number(w[2], n)?;
    let reply_tool = parse_number(w[3], n)? == 1;
    let keep = parse_number(w[4], n)? as usize;
    let add = parse_number(w[5], n)? as usize;
    if keep > prev_len {
        return Err(bad(format!("line {n}: keep {keep} > {prev_len}")));
    }
    Ok((think_ms, reply_len, reply_tool, keep, add))
}

fn parse_ids_line(
    line: &str,
    n: usize,
    prev: &[TokenId],
    keep: usize,
    add: usize,
) -> Result<Vec<TokenId>, OmError> {
    let rest = line
        .strip_prefix("ids")
        .ok_or_else(|| bad(format!("line {n}: expected ids")))?;
    let mut ids: Vec<TokenId> = prev[..keep].to_vec();
    for t in rest.split(' ').filter(|t| !t.is_empty()) {
        ids.push(parse_number(t, n)? as TokenId);
    }
    if ids.len() != keep + add {
        return Err(bad(format!(
            "line {n}: {} ids, want {}",
            ids.len(),
            keep + add
        )));
    }
    Ok(ids)
}

fn parse_spans_line(line: &str, n: usize, ids_len: usize) -> Result<Vec<Span>, OmError> {
    let rest = line
        .strip_prefix("spans")
        .ok_or_else(|| bad(format!("line {n}: expected spans")))?;
    let mut spans = Vec::new();
    for t in rest.split(' ').filter(|t| !t.is_empty()) {
        let p: Vec<&str> = t.split(':').collect();
        if p.len() != 3 {
            return Err(bad(format!("line {n}: span {t}")));
        }
        let k = parse_number(p[0], n)? as usize;
        let kind = *SpanKind::ALL
            .get(k)
            .ok_or_else(|| bad(format!("line {n}: kind {k}")))?;
        spans.push(Span {
            kind,
            start: parse_number(p[1], n)? as u32,
            end: parse_number(p[2], n)? as u32,
        });
    }
    check_tiling(&spans, ids_len)?;
    Ok(spans)
}

fn parse_call(rest: &str) -> (String, String) {
    let (name, args) = rest.split_once(' ').unwrap_or((rest, ""));
    (name.to_string(), args.to_string())
}

impl Corpus {
    pub fn write(&self) -> String {
        let mut o = String::new();
        let _ = writeln!(o, "{MAGIC}");
        let _ = writeln!(o, "tokenizer {}", self.tokenizer);
        let _ = writeln!(o, "template {}", self.template);
        for s in &self.sessions {
            let _ = writeln!(o, "session {} {} {}", s.name, s.split.name(), s.run_head);
            let mut prev: &[TokenId] = &[];
            for r in &s.requests {
                let keep = prev.iter().zip(&r.ids).take_while(|(a, b)| a == b).count();
                let _ = writeln!(
                    o,
                    "req {} {} {} {} {}",
                    r.think_ms,
                    r.reply_len,
                    u8::from(r.reply_tool),
                    keep,
                    r.ids.len() - keep
                );
                o.push_str("ids");
                for id in &r.ids[keep..] {
                    let _ = write!(o, " {id}");
                }
                o.push('\n');
                o.push_str("spans");
                for sp in &r.spans {
                    let _ = write!(o, " {}:{}:{}", sp.kind.index(), sp.start, sp.end);
                }
                o.push('\n');
                for c in &r.calls {
                    let _ = writeln!(o, "call {} {}", c.name, c.args);
                }
                prev = &r.ids;
            }
            o.push_str("end\n");
        }
        o
    }

    pub fn parse(text: &str) -> Result<Corpus, OmError> {
        let lines: Vec<String> = text.lines().map(str::to_string).collect();
        let mut i = 0usize;

        if i >= lines.len() {
            return Err(bad("ends before magic".into()));
        }
        let m = lines[i].clone();
        i += 1;
        if m != MAGIC {
            return Err(bad(format!("magic={m}")));
        }

        if i >= lines.len() {
            return Err(bad("ends before tokenizer".into()));
        }
        let tok_line = lines[i].clone();
        i += 1;
        let tokenizer = parse_field(&tok_line, "tokenizer")?;

        if i >= lines.len() {
            return Err(bad("ends before template".into()));
        }
        let tpl_line = lines[i].clone();
        i += 1;
        let template = parse_field(&tpl_line, "template")?;

        let mut sessions = Vec::new();
        while i < lines.len() {
            let n = i + 1;
            let l = lines[i].clone();
            i += 1;
            let (name, split, run_head) = parse_session_header(&l, n)?;
            let mut s = Session {
                name,
                split,
                run_head,
                requests: Vec::new(),
            };
            let mut prev: Vec<TokenId> = Vec::new();
            loop {
                if i >= lines.len() {
                    return Err(bad(format!("session {} has no end", s.name)));
                }
                let n = i + 1;
                let l = lines[i].clone();
                i += 1;
                if l == "end" {
                    break;
                }
                if let Some(rest) = l.strip_prefix("call ") {
                    let r = s
                        .requests
                        .last_mut()
                        .ok_or_else(|| bad(format!("line {n}: call before req")))?;
                    let (name, args) = parse_call(rest);
                    r.calls.push(Call { name, args });
                    continue;
                }
                let w: Vec<&str> = l.split(' ').collect();
                if w.len() != 6 || w[0] != "req" {
                    return Err(bad(format!("line {n}: expected req, got {l}")));
                }
                let (think_ms, reply_len, reply_tool, keep, add) =
                    parse_req_header(&w, n, prev.len())?;

                if i >= lines.len() {
                    return Err(bad("ids missing".into()));
                }
                let n2 = i + 1;
                let ids_line = lines[i].clone();
                i += 1;
                let ids = parse_ids_line(&ids_line, n2, &prev, keep, add)?;

                if i >= lines.len() {
                    return Err(bad("spans missing".into()));
                }
                let n3 = i + 1;
                let sp_line = lines[i].clone();
                i += 1;
                let spans = parse_spans_line(&sp_line, n3, ids.len())?;

                prev = ids.clone();
                s.requests.push(Request {
                    ids,
                    spans,
                    reply_len: reply_len as u32,
                    reply_tool,
                    think_ms,
                    calls: Vec::new(),
                });
            }
            sessions.push(s);
        }

        Ok(Corpus {
            tokenizer,
            template,
            sessions,
        })
    }
}
