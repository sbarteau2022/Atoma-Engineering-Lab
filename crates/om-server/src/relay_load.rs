//! `om-server relay-load`: a recorded agentic session served by this
//! server's own engine, the recorded replies committed token by token
//! (packet SYS-1, RELAY-2 of `evidence/review/relay-r22.txt` part 7;
//! ONE_MIND.md §8.4.50).
//!
//! Provenance: written in this repository, 2026-12-24. No source file is
//! carried.
//!
//! A relay record (packet RELAY-1) holds what a harness asked an API model
//! and what it answered. Here each answered exchange, in record order, is
//! rendered through this server's tokenizer and chat template
//! ([`TextEdge::forced_reply`]) and submitted to the running engine with the
//! recorded reply as a forced reply ([`om_sched::RequestSampling::Forced`]):
//! the engine computes every step, the scheduler admits, pages, reuses
//! prefixes and regulates as for any request, and the core commits the
//! recorded token at each position, so the next exchange meets the K/V of
//! the conversation as the client sent it back. The scheduler, the regulator
//! and prefix reuse are then exercised by real agentic load; the counts the
//! relay report gave as counterfactuals on text become served measurements.
//!
//! What it is not: the engine's own tokens are not what the client saw. On
//! the reference executor they are the oracle's (no model runs); on a real
//! checkpoint they are the model's greedy choice at each forced position,
//! recorded in the core log's step outputs and nowhere else. Exchanges the
//! record holds no answer for (a fault, a status other than 200, a body with
//! no message) or that the template cannot force are listed by reason, never
//! served in some other form.
//!
//! The submit carries the SHA-256 of the recorded request bytes as its body
//! digest, so the server's edge log (packet SEAL) binds each served request
//! to the exchange it came from.

use crate::edge_log::Gated;
use crate::engine::{Asked, EngineHandle, Event, GenerateRequest, Ticket};
use crate::relay::verify;
use crate::text::TextEdge;
use om_ir::digest::{hex, Digest32};
use om_ir::lane::Lane;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::Path;

/// One exchange the engine served.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Served {
    /// The exchange's number in the record.
    pub seq: u64,
    /// SHA-256 of the recorded request bytes (the edge log's body digest).
    pub body: Digest32,
    pub prompt_tokens: u32,
    /// Tokens of the forced reply, all committed.
    pub reply_tokens: u32,
    /// Prompt tokens the scheduler served from its prefix cache.
    pub prefix_hit_tokens: u32,
    /// The driver's ticket (the run record's request id).
    pub ticket: u64,
}

/// One exchange not served, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    pub seq: u64,
    pub why: String,
}

/// What a load did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Load {
    /// The record's chain head, as `relay-verify` reads it.
    pub record_head: [u8; 32],
    pub served: Vec<Served>,
    pub skipped: Vec<Skipped>,
}

impl Load {
    /// The report `om-server relay-load` prints.
    pub fn render(&self, record: &Path) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "relay-load {} (record head {})",
            record.display(),
            hex(&self.record_head)
        );
        for s in &self.served {
            let _ = writeln!(
                out,
                "  served seq={} ticket={} prompt_tokens={} prefix_hit_tokens={} forced_reply_tokens={} body_sha256={}",
                s.seq,
                s.ticket,
                s.prompt_tokens,
                s.prefix_hit_tokens,
                s.reply_tokens,
                hex(&s.body.0)
            );
        }
        for s in &self.skipped {
            let _ = writeln!(out, "  skipped seq={} why={}", s.seq, s.why);
        }
        let prompt: u64 = self.served.iter().map(|s| u64::from(s.prompt_tokens)).sum();
        let hit: u64 = self
            .served
            .iter()
            .map(|s| u64::from(s.prefix_hit_tokens))
            .sum();
        let reply: u64 = self.served.iter().map(|s| u64::from(s.reply_tokens)).sum();
        let _ = writeln!(
            out,
            "  total served={} skipped={} prompt_tokens={prompt} prefix_hit_tokens={hit} forced_reply_tokens={reply}",
            self.served.len(),
            self.skipped.len()
        );
        out
    }
}

/// Drives every answered exchange of the relay record in `record` through
/// `engine`, in record order, one at a time, under `text`'s tokenizer and
/// template. Refused (`Err`) when the record does not verify, when the engine
/// refuses or fails a request, or when the tokens it committed are not the
/// forced reply: each of those is a fault of the system under load, not of
/// the record.
pub async fn drive(record: &Path, text: &TextEdge, engine: &EngineHandle) -> Result<Load, String> {
    let verified = verify(record)?;
    let mut load = Load {
        record_head: verified.head,
        served: Vec::new(),
        skipped: Vec::new(),
    };
    for x in &verified.exchanges {
        let skip = |why: String| Skipped { seq: x.seq, why };
        let answer = match &x.outcome {
            Err(fault) => {
                load.skipped.push(skip(format!("fault:{fault}")));
                continue;
            }
            Ok(a) if a.status != 200 => {
                load.skipped.push(skip(format!("status:{}", a.status)));
                continue;
            }
            Ok(a) => a,
        };
        let message = serde_json::from_slice::<serde_json::Value>(&answer.body)
            .ok()
            .and_then(|v| v.get("choices")?.get(0)?.get("message").cloned());
        let Some(message) = message else {
            load.skipped.push(skip("no_message".into()));
            continue;
        };
        let forced = match text.forced_reply(&x.request, &message) {
            Ok(f) => f,
            Err(e) => {
                load.skipped.push(skip(format!("not_forceable:{e}")));
                continue;
            }
        };
        // Nothing listens here, so there is no gate to have decided.
        let asked = Asked {
            body: Digest32(Sha256::digest(&x.request).into()),
            gated: Gated::NoGate,
        };
        let request = GenerateRequest {
            prompt_tokens: forced.prompt.clone(),
            max_new_tokens: forced.reply.len() as u32,
            stop_tokens: Vec::new(),
            spans: Some(forced.spans.clone()),
            lane: Lane::interactive(),
            forced: Some(forced.reply.clone()),
        };
        let (_, mut rx, ticket): (u64, _, Ticket) = engine
            .try_submit_body(request, forced.reply.len().max(1), asked)
            .map_err(|e| {
                format!(
                    "relay-load: seq={}: the engine refused the submit: {e}",
                    x.seq
                )
            })?;
        let mut got = Vec::with_capacity(forced.reply.len());
        let hit = loop {
            match rx.recv().await {
                Some(Event::Admitted) => {}
                Some(Event::Token(t)) => got.push(t),
                Some(Event::Done {
                    prefix_hit_tokens, ..
                }) => break prefix_hit_tokens,
                Some(Event::Error(e)) => {
                    return Err(format!(
                        "relay-load: seq={}: the engine answered an error: {e}",
                        x.seq
                    ))
                }
                Some(Event::Backpressure(w)) | Some(Event::EngineFault(w)) => {
                    return Err(format!("relay-load: seq={}: {w}", x.seq))
                }
                None => {
                    return Err(format!(
                        "relay-load: seq={}: the event stream closed before its end",
                        x.seq
                    ))
                }
            }
        };
        if got != forced.reply {
            let at = got
                .iter()
                .zip(&forced.reply)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(forced.reply.len()));
            return Err(format!(
                "relay-load: seq={}: the committed tokens are not the forced reply (committed={}, forced={}, first_difference={at})",
                x.seq,
                got.len(),
                forced.reply.len()
            ));
        }
        let ticket = *ticket.get().ok_or_else(|| {
            format!(
                "relay-load: seq={}: the request ended with no driver ticket",
                x.seq
            )
        })?;
        load.served.push(Served {
            seq: x.seq,
            body: asked.body,
            prompt_tokens: forced.prompt.len() as u32,
            reply_tokens: forced.reply.len() as u32,
            prefix_hit_tokens: hit,
            ticket,
        });
    }
    Ok(load)
}
