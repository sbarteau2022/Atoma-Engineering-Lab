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
use std::io::Read as _;
use std::path::Path;

pub const MAGIC: &str = "om-reuse-corpus v1";

/// The most a reply of a corpus may hold, in ids, and the most that may pass
/// between a reply and the next request, ms: past these the sums of the
/// simulators would not fit their numbers.
const MOST_REPLY_IDS: u64 = 1 << 24;
const MOST_THINK_MS: u64 = 1_000_000_000;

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

pub(crate) fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn sha_hex(bytes: &[u8]) -> String {
    om_ir::digest::hex(&sha(bytes))
}

/// The most bytes this crate reads of one file. The largest a recorded command
/// reads is the tokenizer, 19,989,343 bytes.
const MOST_FILE: u64 = 1 << 28;

/// The bytes of a file, refused by name past [`MOST_FILE`]. A pipe is read as
/// a file is.
pub(crate) fn read(path: &Path) -> Result<Vec<u8>, OmError> {
    read_at_most(path, MOST_FILE)
}

fn read_at_most(path: &Path, most: u64) -> Result<Vec<u8>, OmError> {
    let name = path.display();
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(most + 1).read_to_end(&mut bytes))
        .map_err(|e| OmError::Refused(format!("om-reuse: cannot read {name} ({e})")))?;
    if bytes.len() as u64 > most {
        return Err(OmError::Refused(format!(
            "om-reuse: {name} holds more than {most} bytes"
        )));
    }
    Ok(bytes)
}

/// [`read`], of a file that is text.
pub(crate) fn read_text(path: impl AsRef<Path>) -> Result<String, OmError> {
    let path = path.as_ref();
    String::from_utf8(read(path)?)
        .map_err(|e| OmError::Refused(format!("om-reuse: {} ({e})", path.display())))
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

/// The answered calls of a session folder's relay record, in order: each
/// request body with its reply. `relay.log` says which calls were answered
/// (status 200) and names each file by its digest; a file that is cut, changed
/// or gone ends the run, as does a log that has lost lines or a request with no
/// line in it. A call the upstream refused, one that ended in a fault and one
/// whose whole reply holds no message are no requests the engine would serve.
///
/// `om_server::relay::verify` checks more, and cannot be used here: the
/// committed sessions of corpus c1 were packed without their forwarded bodies.
pub(crate) fn answered(dir: &Path) -> Result<Vec<(Vec<u8>, serde_json::Value)>, OmError> {
    let record = dir.join("record");
    let said = |what: String| OmError::Refused(format!("om-reuse: {}: {what}", record.display()));
    let text = |name: &str| {
        let bytes = read(&record.join(name))?;
        String::from_utf8(bytes).map_err(|e| said(format!("{name}: {e}")))
    };
    let log = text("relay.log")?;
    let mut lines = log.lines();
    if !lines.next().is_some_and(|l| l.starts_with("om-relay-v1\t")) {
        return Err(said("relay.log is not an om-relay-v1 log".into()));
    }
    let last = log.lines().last().and_then(|l| l.rsplit_once("\tchain="));
    if last.map(|(_, chain)| chain) != Some(text("relay.head")?.trim()) {
        return Err(said("relay.log does not end where relay.head says".into()));
    }
    let ex = record.join("exchanges");
    let requests = std::fs::read_dir(&ex)
        .map_err(|e| said(format!("exchanges: {e}")))?
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".request.json"))
        .count();
    let mut out = Vec::new();
    let mut count = 0;
    for line in lines {
        count += 1;
        let field = |key: &str| {
            line.split('\t')
                .filter_map(|f| f.split_once('='))
                .find_map(|(k, v)| (k == key).then_some(v))
                .ok_or_else(|| said(format!("relay.log: exchange {count} has no {key}")))
        };
        if field("seq")?.parse() != Ok(count) {
            return Err(said(format!(
                "relay.log: exchange {count} is not in its place"
            )));
        }
        if field("outcome")? != "status:200" {
            continue;
        }
        let file = |end: &str, key: &str| {
            let name = format!("{count:06}.{end}");
            let bytes = read(&ex.join(&name))?;
            if sha_hex(&bytes) != field(key)? {
                return Err(said(format!("{name} is not the file relay.log recorded")));
            }
            Ok(bytes)
        };
        let request = file("request.json", "request")?;
        let reply = file("response.body", "response")?;
        // A whole body with no reply message, an error say, is a call that
        // gave nothing.
        let reply = serde_json::from_slice::<serde_json::Value>(&reply).ok();
        if let Some(reply) = reply.filter(|r| !r["choices"][0]["message"].is_null()) {
            out.push((request, reply));
        }
    }
    if requests != count {
        return Err(said(format!(
            "relay.log has {count} exchanges and there are {requests} requests"
        )));
    }
    if out.is_empty() {
        return Err(said("holds no answered exchange".into()));
    }
    Ok(out)
}

/// One recorded session folder: `record/` (the relay's run folder) and `run/`
/// (the loop's run folder).
pub fn convert_session(
    edge: &Edge,
    dir: &Path,
    name: &str,
    split: Split,
) -> Result<Session, OmError> {
    let calls = answered(dir)?;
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
    if replies.len() != calls.len() {
        return Err(bad(format!(
            "{}: {} exchanges but {} answered model calls",
            dir.display(),
            calls.len(),
            replies.len()
        )));
    }
    let run_head = read_text(run.join("loop.head"))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "-".into());
    let mut requests = Vec::with_capacity(calls.len());
    let count = calls.len();
    for (k, (body, reply)) in calls.into_iter().enumerate() {
        let chat = om_server::text::chat_history(&body)?;
        let t = edge.program.render_chat(&edge.template, &chat)?;
        check_tiling(&t.spans, t.ids.len())?;
        let (reply_len, calls) = reply_of(edge, &reply)?;
        let turn = replies[k];
        let think_ms = if k + 1 == count {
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

/// A number that fits 32 bits (token ids and span ends).
fn parse_u32(s: &str, n: usize) -> Result<u32, OmError> {
    s.parse::<u32>()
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
    if think_ms > MOST_THINK_MS || reply_len > MOST_REPLY_IDS {
        return Err(bad(format!(
            "line {n}: think {think_ms} ms, reply {reply_len} ids"
        )));
    }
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
        ids.push(parse_u32(t, n)?);
    }
    if ids.len().checked_sub(keep) != Some(add) {
        return Err(bad(format!(
            "line {n}: {} ids, want {}",
            ids.len(),
            keep.saturating_add(add)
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
            start: parse_u32(p[1], n)?,
            end: parse_u32(p[2], n)?,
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
                    if s.requests.is_empty() {
                        return Err(bad(format!("session {} holds no request", s.name)));
                    }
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
                    reply_len: u32::try_from(reply_len)
                        .map_err(|_| bad(format!("line {n}: reply {reply_len}")))?,
                    reply_tool,
                    think_ms,
                    calls: Vec::new(),
                });
            }
            sessions.push(s);
        }

        if sessions.is_empty() {
            return Err(bad("holds no session".into()));
        }
        Ok(Corpus {
            tokenizer,
            template,
            sessions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_server::relay::{Answer, Fault, Mode, Record, RelayConfig, UpstreamUrl};
    use std::path::PathBuf;
    use std::time::Duration;

    fn reply(status: u16, body: &str) -> Result<Answer, Fault> {
        Ok(Answer {
            status,
            content_type: "application/json".into(),
            passed: Vec::new(),
            body: body.as_bytes().to_vec(),
        })
    }

    /// A session folder whose relay record holds one exchange per outcome.
    fn session(name: &str, outcomes: &[Result<Answer, Fault>]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("om-reuse-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let run = dir.join("record");
        std::fs::create_dir_all(&run).unwrap();
        let cfg = RelayConfig {
            mode: Mode::Live {
                url: UpstreamUrl::parse("http://127.0.0.1:9/v1").unwrap(),
                bearer: None,
                timeout: Duration::from_secs(1),
            },
            model: "m".into(),
            context_window: 4096,
            run_dir: run.clone(),
        };
        let mut record = Record::create(&run, &cfg).unwrap();
        for (i, o) in outcomes.iter().enumerate() {
            let request = format!("{{\"n\":{i}}}");
            record
                .exchange(request.as_bytes(), request.as_bytes(), o, None)
                .unwrap();
        }
        dir
    }

    const SAID: &str = r#"{"choices":[{"message":{"content":"a"}}]}"#;

    /// REU-6: which calls were answered is what the record says, and a reply
    /// that is cut or gone ends the run.
    #[test]
    fn a_damaged_reply_ends_the_run_and_a_refused_call_is_no_request() {
        let refused = reply(429, "slow down");
        let dir = session("answered", &[reply(200, SAID), refused, reply(200, SAID)]);
        let got = answered(&dir).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[1].0, b"{\"n\":2}");
        let body = dir.join("record/exchanges/000003.response.body");
        std::fs::write(&body, &SAID[..20]).unwrap();
        assert!(answered(&dir).is_err(), "a cut reply was passed over");
        std::fs::remove_file(&body).unwrap();
        assert!(answered(&dir).is_err(), "a missing reply was passed over");
        std::fs::write(&body, SAID).unwrap();
        // A record without its forwarded bodies is what corpus c1 is.
        for i in 1..=3 {
            std::fs::remove_file(dir.join(format!("record/exchanges/{i:06}.forwarded.json")))
                .unwrap();
        }
        assert_eq!(answered(&dir).unwrap().len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A reply the relay recorded whole and that holds no message, an error
    /// say, is a call that gave nothing: the digests are what finds damage.
    #[test]
    fn a_whole_reply_without_a_message_is_no_request() {
        for empty in [r#"{"error":{"message":"overloaded"}}"#, "{}", "<html>"] {
            let dir = session("empty-reply", &[reply(200, empty), reply(200, SAID)]);
            let got = answered(&dir).unwrap();
            assert_eq!(got.len(), 1, "{empty}");
            assert_eq!(got[0].0, b"{\"n\":1}", "{empty}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        for none in [reply(429, "slow down"), reply(200, "{}")] {
            let dir = session("none", &[none]);
            assert!(answered(&dir).is_err());
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn a_file_past_the_bound_is_refused_by_name() {
        let p = std::env::temp_dir().join(format!("om-reuse-bound-{}", std::process::id()));
        std::fs::write(&p, "1234").unwrap();
        assert_eq!(read_at_most(&p, 4).unwrap(), b"1234");
        let said = read_at_most(&p, 3).unwrap_err().to_string();
        assert!(
            said.contains(&format!("{} holds more than 3 bytes", p.display())),
            "{said}"
        );
        std::fs::remove_file(&p).unwrap();
    }

    /// Each check of the record alone: what it guards is changed and the
    /// rest left as recorded.
    #[test]
    fn each_check_of_the_record_refuses_on_its_own() {
        const OTHER: &str = r#"{"choices":[{"message":{"content":"b"}}]}"#;
        type Change<'a> = &'a dyn Fn(String) -> String;
        let edit = |file: &str, change: Change| {
            let dir = session("checks", &[reply(200, SAID), reply(200, SAID)]);
            let p = dir.join("record").join(file);
            let text = std::fs::read_to_string(&p).unwrap_or_default();
            std::fs::write(&p, change(text)).unwrap();
            let got = answered(&dir).map_err(|e| e.to_string());
            std::fs::remove_dir_all(&dir).unwrap();
            got.expect_err(file)
        };
        let cases: [(&str, Change, &str); 5] = [
            (
                "exchanges/000001.request.json",
                &|_| "{\"n\":7}".into(),
                "000001.request.json is not the file",
            ),
            (
                "exchanges/000002.response.body",
                &|_| OTHER.into(),
                "000002.response.body is not the file",
            ),
            (
                "relay.head",
                &|_| "0".repeat(64),
                "does not end where relay.head says",
            ),
            (
                "relay.log",
                &|log| log.replacen("seq=1\t", "seq=7\t", 1),
                "exchange 1 is not in its place",
            ),
            (
                "exchanges/000003.request.json",
                &|_| "{}".into(),
                "2 exchanges and there are 3 requests",
            ),
        ];
        for (file, change, says) in cases {
            let said = edit(file, change);
            assert!(said.contains(says), "{file}: {said}");
        }
    }

    /// Every refusal of a line names that line, counted from 1.
    #[test]
    fn a_refused_line_is_named_by_its_number() {
        let good = "om-reuse-corpus v1\ntokenizer t\ntemplate t\n\
                    session a dev -\nreq 0 1 0 0 2\nids 5 6\nspans 0:0:2\ncall f {}\n\
                    req 0 1 0 2 1\nids 7\nspans 0:0:3\nend\n";
        assert!(Corpus::parse(good).is_ok());
        let said = |from: &str, to: &str| {
            let text = good.replacen(from, to, 1);
            assert_ne!(text, good);
            format!("{:?}", Corpus::parse(&text).unwrap_err())
        };
        for (from, to, line) in [
            ("session a dev -", "session a dev - x", 4),
            ("session a dev -", "sessions a dev -", 4),
            ("req 0 1 0 0 2", "req x 1 0 0 2", 5),
            ("ids 5 6", "idx 5 6", 6),
            ("spans 0:0:2", "spans 0:0", 7),
            ("call f {}\nreq 0 1 0 2 1", "call f {}\nrex 0 1 0 2 1", 9),
            ("req 0 1 0 0 2", "req 0 1 0 0 2 9", 5),
            ("ids 7", "ids 7 8", 10),
            ("spans 0:0:3", "spans 0:0:x", 11),
        ] {
            let why = said(from, to);
            assert!(
                why.contains(&format!("line {line}:")),
                "{from} -> {to}: {why}"
            );
        }
        assert!(
            said("req 0 1 0 0 2", "call f {}\nreq 0 1 0 0 2").contains("line 5: call before req")
        );
    }

    #[test]
    fn a_think_time_and_a_reply_at_their_bounds_are_taken() {
        let of = |think: u64, reply: u64| {
            let (t, r) = (think.to_string(), reply.to_string());
            parse_req_header(&["req", &t, &r, "1", "0", "0"], 9, 0)
        };
        assert_eq!(
            of(MOST_THINK_MS, MOST_REPLY_IDS).unwrap(),
            (MOST_THINK_MS, MOST_REPLY_IDS, true, 0, 0)
        );
        assert!(of(MOST_THINK_MS + 1, 1).is_err());
        assert!(of(1, MOST_REPLY_IDS + 1).is_err());
    }
}
