//! `om-server relay-report`: what a relay record says about this server and
//! the harness that drove it (packet RELAY-1).
//!
//! Provenance: written in this repository, 2026-12-19
//! (`evidence/review/relay-r22.txt` part 4). No source file is carried.
//!
//! The report is a pure function of a verified record's bytes and, when they
//! are given, of a tokenizer folder, a recall store and a harness run folder.
//! Nothing here is measured while serving, so it can be made again from the
//! same record with another tokenizer or store. Durations come from
//! `timings.log`, which is outside the chain, and are marked so.
//!
//! Sections, each present only when its input is:
//!
//! - **record**: exchanges by status and by fault, what the upstream states it
//!   used, finish reasons, tool calls by name, and the spread of request sizes
//!   and of upstream times.
//! - **own edge** (`--tokenizer-dir`): each recorded request is given to this
//!   server's own text edge ([`crate::text::TextEdge::prepare`]). The ones it
//!   refuses are counted by reason: a real client's requests this server
//!   would not have served. For the ones it prepares, the prompt's tokens
//!   under the served tokenizer and the **prefix a cache would have held**:
//!   the longest run of leading tokens shared with an earlier request, as a
//!   share of the later prompts (which also falls with how much each turn
//!   adds) and as a count of requests that hold an earlier request's
//!   **context** whole (which falls only when earlier context was
//!   rewritten). The context is the prompt before its generation prompt:
//!   the generation prompt is this server opening the reply, not something
//!   the client sent, and what stands in its place in the next request is
//!   the reply as the client sends it back. A request that keeps the
//!   context and goes on otherwise than the generation prompt did (a reply
//!   with its own reasoning block, or a user turn after a call nobody
//!   answered) is listed on a line of its own and is not a rewrite
//!   (`evidence/review/relay-r22.txt` 4.9 a). A rewrite whose request's
//!   `tools` differ from those of the prepared request before it is marked
//!   `(tool list changed)`: the tools render ahead of the messages, so a
//!   tool offered from a later user turn (packet HAR-LATE) rewrites the
//!   prefix by design, and the mark says that is the cause.
//! - **recall** (`--recall-store`): lane R read against the upstream's reply
//!   as if this server had been decoding it (the reply as its own model, the
//!   method of `evidence/review/toroidal-recall-r22.txt` part 4): tokens per
//!   step, drafted and accepted. A counterfactual on text, not a served run.
//! - **harness** (`--harness-run`): the `om-loop` run folder's requests are
//!   matched to the record's by digest, and its `run.txt` is quoted.

use crate::record_file::{read_regular, MAX_RECORD_BYTES};
use crate::relay::{verify, Answer};
use crate::text::{TextEdge, TextRoute};
use om_ir::digest::hex;
use om_torus::recall_store::{Rule, Store, Verdict};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// What the report is made from besides the record.
#[derive(Default)]
pub struct Inputs<'a> {
    pub text: Option<&'a TextEdge>,
    pub recall: Option<(&'a Store, Rule)>,
    pub harness_run: Option<&'a Path>,
    /// The listener's limits, as `prepare` takes them.
    pub max_prompt_tokens: usize,
    pub max_new_tokens: u32,
}

/// `min / median / p90 / max` of a sample, or `none`.
fn spread(mut xs: Vec<u64>) -> String {
    if xs.is_empty() {
        return "none".into();
    }
    xs.sort_unstable();
    let at = |q: usize| xs[(xs.len() - 1) * q / 100];
    format!(
        "min {} / median {} / p90 {} / max {} (n={})",
        xs[0],
        at(50),
        at(90),
        xs[xs.len() - 1],
        xs.len()
    )
}

fn counted(map: &BTreeMap<String, u64>) -> String {
    if map.is_empty() {
        return "none".into();
    }
    let mut v: Vec<(&String, &u64)> = map.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    v.iter()
        .map(|(k, n)| format!("{k} {n}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// What a 200 reply holds, as far as it follows the chat-completion shape.
#[derive(Default)]
struct Reply {
    finish: Option<String>,
    /// The reply's text in order: the content, then each call's arguments.
    segments: Vec<String>,
    calls: Vec<String>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    cached_tokens: Option<u64>,
}

fn read_reply(a: &Answer) -> Option<Reply> {
    let v: serde_json::Value = serde_json::from_slice(&a.body).ok()?;
    let choice = v.get("choices")?.get(0)?;
    let mut r = Reply {
        finish: choice
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .map(str::to_string),
        ..Reply::default()
    };
    let message = choice.get("message")?;
    if let Some(c) = message.get("content").and_then(|c| c.as_str()) {
        if !c.is_empty() {
            r.segments.push(c.to_string());
        }
    }
    if let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) {
        for call in calls {
            let f = call.get("function");
            let name = f
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("(unnamed)");
            r.calls.push(name.to_string());
            if let Some(args) = f.and_then(|f| f.get("arguments")).and_then(|a| a.as_str()) {
                if !args.is_empty() {
                    r.segments.push(args.to_string());
                }
            }
        }
    }
    if let Some(u) = v.get("usage") {
        r.prompt_tokens = u.get("prompt_tokens").and_then(serde_json::Value::as_u64);
        r.completion_tokens = u
            .get("completion_tokens")
            .and_then(serde_json::Value::as_u64);
        r.cached_tokens = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(serde_json::Value::as_u64);
    }
    Some(r)
}

/// The request as this server's own edge would be asked it: the client's
/// body without `model` (the relay's model is the upstream's, not the served
/// tokenizer's name).
fn own_body(request: &[u8]) -> Option<Vec<u8>> {
    let mut v: serde_json::Value = serde_json::from_slice(request).ok()?;
    v.as_object_mut()?.remove("model");
    Some(v.to_string().into_bytes())
}

/// The request's `tools` value, if it is JSON with one. Two requests whose
/// values differ offer different tools; a rewrite between them has that
/// cause (packet HAR-LATE: a tool offered from a later user turn).
fn request_tools(request: &[u8]) -> Option<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_slice(request).ok()?;
    v.get("tools").cloned()
}

/// Lane R against one reply decoded as its own model: `(steps, drafted,
/// accepted)`. Each step asks the store with everything before the next
/// token; an accepted draft of `a` tokens advances `a + 1` (the verify pass
/// yields one token past the accepted ones), a miss or a hold advances 1.
fn recall_walk(store: &Store, rule: Rule, prompt: &[u32], reply: &[u32]) -> (u64, u64, u64) {
    let mut ctx = prompt.to_vec();
    let mut cursor = store.scope_cursor();
    let (mut steps, mut drafted, mut accepted) = (0u64, 0u64, 0u64);
    let mut i = 0usize;
    while i < reply.len() {
        let verdict = if rule == Rule::Scope {
            cursor.advance(store, &ctx);
            store.read_scoped(&ctx, &cursor, None)
        } else {
            store.read(&ctx, rule, None)
        };
        let mut a = 0usize;
        if let Verdict::Recall { tokens, .. } = verdict {
            drafted += tokens.len() as u64;
            a = tokens
                .iter()
                .zip(&reply[i..])
                .take_while(|(d, r)| d == r)
                .count();
            accepted += a as u64;
        }
        let take = (a + 1).min(reply.len() - i);
        ctx.extend_from_slice(&reply[i..i + take]);
        i += take;
        steps += 1;
    }
    (steps, drafted, accepted)
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The report of the record in `dir`. The record is verified first; one that
/// does not verify has no report.
pub fn report(dir: &Path, inputs: &Inputs<'_>) -> Result<String, String> {
    let v = verify(dir)?;
    let mut out = String::new();
    let header: Vec<String> = v.header.iter().map(|(k, x)| format!("{k}={x}")).collect();
    let _ = writeln!(out, "relay record {}", dir.display());
    let _ = writeln!(out, "  verified: head {}", hex(&v.head));
    let _ = writeln!(out, "  {}", header.join(" "));

    // ---- record
    let mut by_status: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_fault: BTreeMap<String, u64> = BTreeMap::new();
    let mut finishes: BTreeMap<String, u64> = BTreeMap::new();
    let mut calls: BTreeMap<String, u64> = BTreeMap::new();
    let (mut stated_prompt, mut stated_completion, mut stated_cached) = (0u64, 0u64, 0u64);
    let mut stated_usage = 0u64;
    let mut unread = 0u64;
    let mut replies: Vec<Option<Reply>> = Vec::with_capacity(v.exchanges.len());
    for e in &v.exchanges {
        match &e.outcome {
            Ok(a) => {
                *by_status.entry(a.status.to_string()).or_default() += 1;
                let r = if a.status == 200 { read_reply(a) } else { None };
                if a.status == 200 && r.is_none() {
                    unread += 1;
                }
                if let Some(r) = &r {
                    *finishes
                        .entry(r.finish.clone().unwrap_or_else(|| "(none)".into()))
                        .or_default() += 1;
                    for c in &r.calls {
                        *calls.entry(c.clone()).or_default() += 1;
                    }
                    if r.prompt_tokens.is_some() || r.completion_tokens.is_some() {
                        stated_usage += 1;
                    }
                    stated_prompt += r.prompt_tokens.unwrap_or(0);
                    stated_completion += r.completion_tokens.unwrap_or(0);
                    stated_cached += r.cached_tokens.unwrap_or(0);
                }
                replies.push(r);
            }
            Err(word) => {
                let word = match e.not_passed {
                    Some((status, why)) => format!("{word} ({status} {})", why.word()),
                    None => word.clone(),
                };
                *by_fault.entry(word).or_default() += 1;
                replies.push(None);
            }
        }
    }
    let _ = writeln!(out, "\nrecord");
    let _ = writeln!(out, "  exchanges: {}", v.exchanges.len());
    let _ = writeln!(out, "  by status: {}", counted(&by_status));
    let _ = writeln!(out, "  faults: {}", counted(&by_fault));
    let _ = writeln!(
        out,
        "  status 200 replies not in the chat-completion shape: {unread}"
    );
    let _ = writeln!(out, "  finish reasons: {}", counted(&finishes));
    let _ = writeln!(out, "  tool calls by name: {}", counted(&calls));
    let _ = writeln!(
        out,
        "  upstream's stated usage ({stated_usage} replies state one): prompt_tokens {stated_prompt}, completion_tokens {stated_completion}, cached prompt tokens {stated_cached}"
    );
    let _ = writeln!(
        out,
        "  request bytes: {}",
        spread(v.exchanges.iter().map(|e| e.request.len() as u64).collect())
    );
    let _ = writeln!(
        out,
        "  upstream_ms (timings.log, not in the chain): {}",
        spread(v.exchanges.iter().filter_map(|e| e.upstream_ms).collect())
    );

    // ---- own edge
    let mut prompts: Vec<Option<Vec<u32>>> = vec![None; v.exchanges.len()];
    if let Some(edge) = inputs.text {
        let mut refused: BTreeMap<String, u64> = BTreeMap::new();
        let (mut prepared, mut shared_sum, mut later_sum) = (0u64, 0u64, 0u64);
        // Later requests that hold some earlier request's context whole.
        let (mut whole, mut later) = (0u64, 0u64);
        let mut sizes = Vec::new();
        let mut earlier: Vec<usize> = Vec::new();
        // Where each prepared prompt's generation prompt starts: the ids
        // before it are the request's context.
        let mut contexts: Vec<usize> = vec![0; v.exchanges.len()];
        // Later requests that hold no earlier context whole: the exchange,
        // and how much of the context of the prepared request before it they
        // still begin with.
        let mut breaks: Vec<String> = Vec::new();
        // Later requests that hold an earlier context whole and then leave
        // its generation prompt: the exchange, and how much of that
        // generation prompt they keep.
        let mut tails: Vec<String> = Vec::new();
        for (i, e) in v.exchanges.iter().enumerate() {
            let body = own_body(&e.request).unwrap_or_else(|| e.request.clone());
            match edge.prepare(
                TextRoute::ChatCompletions,
                &body,
                inputs.max_prompt_tokens,
                inputs.max_new_tokens,
            ) {
                Ok(p) => {
                    prepared += 1;
                    let ids = p.request.prompt_tokens;
                    // The chat route always renders a generation prompt, as
                    // the last span. A prompt with no spans is all context.
                    contexts[i] = p
                        .request
                        .spans
                        .as_deref()
                        .and_then(<[_]>::last)
                        .map_or(ids.len(), |s| s.start as usize);
                    sizes.push(ids.len() as u64);
                    if let Some(&before) = earlier.last() {
                        // What this request shares with each earlier one.
                        let shared =
                            |j: usize| common_prefix(&ids, prompts[j].as_deref().unwrap_or(&[]));
                        let best = earlier.iter().map(|&j| shared(j)).max().unwrap_or(0);
                        // The longest earlier request whose context is held
                        // whole: the one this request goes on from.
                        let from = earlier
                            .iter()
                            .copied()
                            .filter(|&j| shared(j) >= contexts[j])
                            .max_by_key(|&j| contexts[j]);
                        shared_sum += best as u64;
                        later_sum += ids.len() as u64;
                        later += 1;
                        whole += u64::from(from.is_some());
                        match from {
                            None => breaks.push(format!(
                                "{}: {} of {}{}",
                                i + 1,
                                shared(before),
                                contexts[before],
                                if request_tools(&e.request)
                                    != request_tools(&v.exchanges[before].request)
                                {
                                    " (tool list changed)"
                                } else {
                                    ""
                                }
                            )),
                            Some(j) => {
                                let all = prompts[j].as_deref().map_or(0, <[u32]>::len);
                                if shared(j) < all {
                                    tails.push(format!(
                                        "{}: {} of {}",
                                        i + 1,
                                        shared(j) - contexts[j],
                                        all - contexts[j]
                                    ));
                                }
                            }
                        }
                    }
                    prompts[i] = Some(ids);
                    earlier.push(i);
                }
                Err(err) => {
                    // The refusal without its bracketed detail (which names
                    // the message it met), so like refusals group.
                    let full = err.to_string();
                    let why = full.split(" (").next().unwrap_or(&full).trim();
                    *refused.entry(format!("\"{why}\"")).or_default() += 1;
                }
            }
        }
        let _ = writeln!(
            out,
            "\nown edge (this server's tokenizer and chat template on the recorded requests)"
        );
        let _ = writeln!(
            out,
            "  prepared: {prepared} of {}; refused by reason: {}",
            v.exchanges.len(),
            counted(&refused)
        );
        let in_order: Vec<String> = sizes.iter().take(32).map(u64::to_string).collect();
        let _ = writeln!(
            out,
            "  prompt tokens, prepared requests in order{}: {}",
            if sizes.len() > 32 { " (first 32)" } else { "" },
            if in_order.is_empty() {
                "none".into()
            } else {
                in_order.join(" ")
            }
        );
        let _ = writeln!(out, "  prompt tokens: {}", spread(sizes));
        if later_sum > 0 {
            let listed = |xs: &[String]| {
                if xs.is_empty() {
                    "none".to_string()
                } else {
                    xs.iter()
                        .take(32)
                        .map(String::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            };
            let first = |xs: &[String]| if xs.len() > 32 { " (first 32)" } else { "" };
            let _ = writeln!(
                out,
                "  requests after the first that hold an earlier request's whole context as their prefix: {whole} of {later}"
            );
            let _ = writeln!(
                out,
                "  requests that rewrite earlier context (exchange: tokens kept of the context of the prepared request before it){}: {}",
                first(&breaks),
                listed(&breaks)
            );
            let _ = writeln!(
                out,
                "  requests that keep an earlier context whole and do not go on with its generation prompt (exchange: tokens kept of the generation prompt){}: {}",
                first(&tails),
                listed(&tails)
            );
            let _ = writeln!(
                out,
                "  prefix an earlier request already held: {shared_sum} of {later_sum} prompt tokens after the first request ({:.4})",
                shared_sum as f64 / later_sum as f64
            );
        } else {
            let _ = writeln!(
                out,
                "  prefix an earlier request already held: no second prepared request"
            );
        }

        // ---- recall
        if let Some((store, rule)) = inputs.recall {
            let (mut tokens, mut steps, mut drafted, mut accepted, mut walked) =
                (0u64, 0u64, 0u64, 0u64, 0u64);
            let mut untokenized = 0u64;
            for (i, r) in replies.iter().enumerate() {
                let (Some(r), Some(prompt)) = (r, prompts[i].as_deref()) else {
                    continue;
                };
                let mut ids = Vec::new();
                let mut ok = true;
                for s in &r.segments {
                    match edge.program().ingress(s.as_bytes()) {
                        Ok(g) => ids.extend(g.ids),
                        Err(_) => ok = false,
                    }
                }
                if !ok {
                    untokenized += 1;
                    continue;
                }
                if ids.is_empty() {
                    continue;
                }
                let (s, d, a) = recall_walk(store, rule, prompt, &ids);
                tokens += ids.len() as u64;
                steps += s;
                drafted += d;
                accepted += a;
                walked += 1;
            }
            let _ = writeln!(
                out,
                "\nrecall counterfactual (lane R, rule {}, store {}; the reply as its own model, not a served run)",
                rule.name(),
                hex(&store.digest())
            );
            let _ = writeln!(
                out,
                "  replies walked: {walked}; replies whose text the tokenizer refused: {untokenized}"
            );
            if steps > 0 {
                let _ = writeln!(
                    out,
                    "  reply tokens {tokens}, steps {steps}, tokens per step {:.4}; drafted {drafted}, accepted {accepted}{}",
                    tokens as f64 / steps as f64,
                    if drafted > 0 {
                        format!(" (precision {:.4})", accepted as f64 / drafted as f64)
                    } else {
                        String::new()
                    }
                );
            }
        }
    } else if inputs.recall.is_some() {
        return Err("--recall-store needs --tokenizer-dir: the store is read in token ids".into());
    }

    // ---- harness
    if let Some(run) = inputs.harness_run {
        let _ = writeln!(out, "\nharness run {}", run.display());
        let mut digests: BTreeMap<String, u64> = BTreeMap::new();
        for e in &v.exchanges {
            *digests.entry(hex(&Sha256::digest(&e.request))).or_default() += 1;
        }
        let dir = run.join("transcript");
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(Result::ok)
            .map(|d| d.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with("-request.json"))
            .collect();
        names.sort();
        let mut joined = 0u64;
        let mut missing = Vec::new();
        for n in &names {
            let bytes =
                read_regular(&dir.join(n), MAX_RECORD_BYTES).map_err(|e| format!("{n}: {e}"))?;
            if digests.contains_key(&hex(&Sha256::digest(&bytes))) {
                joined += 1;
            } else {
                missing.push(n.clone());
            }
        }
        let _ = writeln!(
            out,
            "  requests in the harness transcript: {}; found in this record by digest: {joined}",
            names.len()
        );
        if !missing.is_empty() {
            let _ = writeln!(out, "  not in this record: {}", missing.join(", "));
        }
        match read_regular(&run.join("run.txt"), MAX_RECORD_BYTES)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
        {
            Ok(text) => {
                let _ = writeln!(out, "  run.txt:");
                for l in text.lines() {
                    let _ = writeln!(out, "    {l}");
                }
            }
            Err(e) => {
                let _ = writeln!(out, "  run.txt: {e}");
            }
        }
    }
    Ok(out)
}
