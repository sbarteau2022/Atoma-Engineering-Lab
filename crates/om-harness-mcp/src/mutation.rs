//! PREREG A1: messages made from good ones by changed, cut and repeated
//! bytes, over both transports' message rules and into the offer. None may
//! panic, and none may pass for an answer unless it is one JSON object with
//! the id asked, as `serde_json` reads it.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-harness-mcp).

use crate::stdio::{Capture, Event, Exchange, Session, Wire};
use crate::{tool_offer, HttpAnswer, HttpPost, ListedTool, McpClient, McpHttpConfig, PostFault};
use om_harness::ir::harness::{Digest32, ToolId};
use om_harness::{CallLimits, ToolTransport, TransportReply};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// xorshift64: the same mutations on every machine and every run.
struct Seeded(u64);

impl Seeded {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }

    fn mutate(&mut self, good: &[u8]) -> Vec<u8> {
        const PIECES: &[u8] = b"\"{}[],:\\\n\r0123456789.-e tfn\x00\xff";
        let mut out = good.to_vec();
        for _ in 0..1 + self.below(4) {
            let at = self.below(out.len());
            let end = out.len().min(at + 1 + self.below(24));
            match self.below(4) {
                0 => out[at..end.min(at + 1)].fill(PIECES[self.below(PIECES.len())]),
                1 => out.insert(at, PIECES[self.below(PIECES.len())]),
                2 => drop(out.drain(at..end)),
                _ => {
                    let again = out[at..end].to_vec();
                    let to = self.below(out.len());
                    out.splice(to..to, again);
                }
            }
            if out.is_empty() {
                break;
            }
        }
        out
    }
}

/// Whether `message` is one JSON object with `id` that holds `raw`.
fn answers(message: &[u8], id: i64, raw: &[u8]) -> bool {
    let holds = message.windows(raw.len()).any(|w| w == raw);
    match serde_json::from_slice::<serde_json::Value>(message) {
        Ok(v) => holds && v.is_object() && v["id"].as_i64() == Some(id),
        // serde_json reads no number past f64, which this reader may carry.
        Err(e) => holds && e.to_string().contains("number out of range"),
    }
}

const ANSWERS: [&str; 6] = [
    r#"{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"a\u0041"}]}}"#,
    r#"{"jsonrpc":"2.0","id":3,"error":{"code":-1,"message":"no","data":[1.5,null]}}"#,
    r#"{"jsonrpc":"2.0","method":"notifications/message","params":{"level":"info"}}"#,
    r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#,
    r#"{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}"#,
    r#"{"jsonrpc":"2.0","id":4,"result":{}}"#,
];

/// One stdio exchange over a stream of mutated lines, cut into two reads.
fn over_pipes(random: &mut Seeded) {
    let mut good = Vec::new();
    for _ in 0..random.below(3) {
        good.extend_from_slice(ANSWERS[random.below(ANSWERS.len())].as_bytes());
        good.push(b'\n');
    }
    good.extend_from_slice(ANSWERS[random.below(2)].as_bytes());
    good.push(b'\n');
    let stream = random.mutate(&good);
    let (events_tx, events) = mpsc::sync_channel(3);
    let cut = random.below(stream.len());
    for part in [&stream[..cut], &stream[cut..]] {
        events_tx.send(Event::Chunk(part.to_vec())).unwrap();
    }
    events_tx.send(Event::Eof).unwrap();
    let (writer, _written) = mpsc::channel();
    let stderr = Capture {
        done: true,
        ..Capture::default()
    };
    let mut session = Session::new(events, writer, Arc::new(Mutex::new(stderr)), 2048);
    let deadline = Instant::now() + Duration::from_secs(60);
    let got = session.exchange(Vec::new(), 3, deadline, Some(1024));
    if let Ok(Exchange::Answered(answer)) = got {
        let at = answer.stream_offset as usize;
        assert_eq!(&stream[at..at + answer.raw.len()], &answer.raw[..]);
        let from = stream[..at].iter().rposition(|b| *b == b'\n');
        let line = stream[from.map_or(0, |n| n + 1)..]
            .split(|b| *b == b'\n')
            .next()
            .unwrap();
        assert!(answers(line, 3, &answer.raw), "{stream:?}");
    }
}

const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"s","version":"1"}}}"#;
const LIST: &str = r#"{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"d","inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}],"nextCursor":null}}"#;

/// The three answers of a handshake and a call, in turn.
struct Scripted {
    bodies: std::vec::IntoIter<Vec<u8>>,
    kind: &'static str,
}

impl HttpPost for Scripted {
    fn post(
        &mut self,
        _: &[(&str, &str)],
        body: &[u8],
        _: usize,
        _: Duration,
    ) -> Result<HttpAnswer, PostFault> {
        let notification = body.starts_with(b"{\"jsonrpc\":\"2.0\",\"method\"");
        let body = match notification {
            true => Vec::new(),
            false => self.bodies.next().unwrap_or_default(),
        };
        Ok(HttpAnswer {
            status: if notification { 202 } else { 200 },
            headers: vec![("content-type".to_string(), self.kind.to_string())],
            body,
        })
    }
    fn delete(&mut self, _: &[(&str, &str)], _: Duration) -> Result<u16, PostFault> {
        Ok(204)
    }
}

/// A handshake and a call over HTTP, one of the three answers mutated.
fn over_http(random: &mut Seeded) {
    let list = LIST.replace(r#","nextCursor":null"#, "");
    let good = [INIT, &list, ANSWERS[random.below(2)]];
    let sse = random.below(2) == 0;
    let mutated = random.below(3);
    let bodies: Vec<Vec<u8>> = good
        .iter()
        .enumerate()
        .map(|(n, text)| {
            let body = match sse {
                true => format!("data: {text}\n\n").into_bytes(),
                false => text.as_bytes().to_vec(),
            };
            match n == mutated {
                true => random.mutate(&body),
                false => body,
            }
        })
        .collect();
    let call = bodies[2].clone();
    let poster = Scripted {
        bodies: bodies.into_iter(),
        kind: if sse {
            "text/event-stream"
        } else {
            "application/json"
        },
    };
    let config = McpHttpConfig::new("https://x/mcp");
    let Ok(mut client) = McpClient::connect_http(config, Box::new(poster)) else {
        return;
    };
    let Some(tool) = client.tools().first().copied() else {
        return;
    };
    let limits = CallLimits {
        wall_millis: 60_000,
        max_output_bytes: 1024,
    };
    if let Ok(TransportReply::Returned(raw) | TransportReply::Failed(raw)) =
        client.call(&tool, br#"{"text":"a"}"#, &limits)
    {
        let messages = match sse {
            true => crate::http::sse_messages(&call),
            false => vec![(0, call)],
        };
        assert!(
            messages.iter().any(|(_, m)| answers(m, 3, &raw)),
            "{messages:?}"
        );
    }
}

/// A schema that uses every keyword the offer reads, mutated.
fn into_the_offer(random: &mut Seeded) {
    const SCHEMA: &str = r#"{"type":"object","properties":{"a":{"type":"string","maxLength":9,"format":"uri","default":"x"},"b":{"type":"integer","minimum":-1,"maximum":5,"optional":true},"c":{"type":"array","items":{"type":"number","minimum":0.5,"maximum":1e3},"minItems":1,"maxItems":3},"d":{"type":"object","properties":{"e":{"type":"boolean"}},"required":["e"],"additionalProperties":false},"f":{"type":"string","enum":["p","q"]}},"required":["a"],"additionalProperties":false}"#;
    let tool = ListedTool {
        name: "t".to_string(),
        id: ToolId {
            name: Digest32([0; 32]),
            schema: Digest32([0; 32]),
        },
        input_schema: random.mutate(SCHEMA.as_bytes()),
        description: None,
    };
    let _ = tool_offer(&tool, 100, 10);
}

fn run(messages: u32) {
    let mut random = Seeded(0x9e37_79b9_7f4a_7c15);
    for n in 0..messages {
        match n % 3 {
            0 => over_pipes(&mut random),
            1 => over_http(&mut random),
            _ => into_the_offer(&mut random),
        }
    }
}

#[test]
fn no_mutated_message_panics_or_passes_for_an_answer() {
    run(30_000);
}

#[test]
#[ignore = "A1: the million, run once in release"]
fn a_million_mutated_messages() {
    run(1_000_000);
}
