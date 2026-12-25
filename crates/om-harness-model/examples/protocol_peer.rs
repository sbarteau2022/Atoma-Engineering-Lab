//! A protocol conformance peer for the HTTP client of this crate.
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! This is **not a model and it never answers as one**. It is a small real
//! server process that speaks (or misspeaks) HTTP/1.1 and the shape of an
//! OpenAI-compatible chat completion, so the client's framing, timeouts,
//! status mapping and strict reader are tested over a real socket against a
//! program that is not the code under test. Every body it sends is a fixed
//! protocol fixture, chosen by the script, chosen by the test; nothing here
//! decides anything.
//!
//! ```text
//! om-protocol-peer --script FILE [--log-dir DIR] [--port N]
//! ```
//!
//! It binds `127.0.0.1:PORT` (0 asks the system for a port) and prints one
//! line, `listening 127.0.0.1:PORT`, on standard output. The script has one
//! fixture per line, fields separated by a tab, `#` lines ignored; the nth
//! connection is served the nth fixture and closed. After the script is
//! spent every connection gets a 503 whose body names that. With `--log-dir`
//! the full bytes of the nth request are written to `request-N.bin`.
//!
//! Fixtures: `text`, `call`, `calls`, `finish-call`, `length`, `filtered`,
//! `other-finish`, `slow`, `slow-http`, `malformed-json`, `trailing-garbage`,
//! `duplicate-member`, `cut-body`, `http`, `http-400-context`, `http-302`,
//! `wrong-content-type`, `chunked`, `chunked-bad`, `chunked-cut`,
//! `close-delimited`, `te-and-cl`, `no-usage`, `two-choices`,
//! `no-finish-reason`, `tool-calls-empty`, `args-object`, `call-no-id`,
//! `content-null`, `content-absent`, `unknown-members`, `models`,
//! `models-none`, `huge-header`, `status-garbage`, `content-encoding`,
//! `reset`, `stall`, `hold`, `served`, `header`, `reasoned-call`, `reasoned-text`,
//! `reasoning-not-text`, `stream`, `stream-cut`, `stream-bytes`, `needs`, `file`. See `fixture` below for each.
//!
//! `--route MARKER=FILE` (repeatable, packet DISPATCH) gives a second
//! script, kept by itself: a connection whose request holds the bytes
//! MARKER is served the next line of FILE instead of the next line of
//! `--script`, and each route counts its own lines. It is how one peer
//! serves several runs at once (the dispatcher's children) with each run's
//! replies fixed whatever order their connections arrive in. The marker is
//! the test's (a word of each run's task), and the first route whose
//! marker the request holds is the one used.
//!
//! One line reads the request (packet HAR-LIVE): `needs<TAB>BYTES<TAB>
//! FIXTURE...` serves the inner fixture when the request holds `BYTES`
//! exactly, and otherwise a 400 whose body names what is missing. It is the
//! check an endpoint makes when it requires a member to be sent back; the
//! bytes are the test's, and the peer decides nothing else.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

fn escape(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

struct Call<'a> {
    id: &'a str,
    name: &'a str,
    arguments: &'a str,
}

fn completion(
    content: Option<&str>,
    calls: &[Call<'_>],
    finish: &str,
    usage: Option<(u32, u32)>,
) -> String {
    let content = match content {
        Some(t) => format!("\"content\":\"{}\",", escape(t)),
        None => "\"content\":null,".to_string(),
    };
    let calls_json = if calls.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = calls
            .iter()
            .map(|c| {
                format!(
                    "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                    escape(c.id),
                    escape(c.name),
                    escape(c.arguments)
                )
            })
            .collect();
        format!(",\"tool_calls\":[{}]", items.join(","))
    };
    let usage = match usage {
        Some((p, c)) => format!(
            ",\"usage\":{{\"prompt_tokens\":{p},\"completion_tokens\":{c},\"total_tokens\":{}}}",
            p + c
        ),
        None => String::new(),
    };
    format!(
        "{{\"id\":\"fixture-1\",\"object\":\"chat.completion\",\"model\":\"peer-model\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",{content}\"refusal\":null{calls_json}}},\"finish_reason\":\"{finish}\"}}]{usage}}}"
    )
}

/// `completion` with a `reasoning_content` member after `refusal`.
fn with_reasoning(completion: &str, reasoning: &str) -> String {
    completion.replacen(
        "\"refusal\":null",
        &format!(
            "\"refusal\":null,\"reasoning_content\":\"{}\"",
            escape(reasoning)
        ),
        1,
    )
}

fn http(status: &str, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
    let mut out = format!("HTTP/1.1 {status}\r\n");
    for (n, v) in headers {
        out.push_str(&format!("{n}: {v}\r\n"));
    }
    out.push_str("\r\n");
    let mut bytes = out.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

fn json_ok(body: &str) -> Vec<u8> {
    http(
        "200 OK",
        &[
            ("Content-Type", "application/json".to_string()),
            ("Content-Length", body.len().to_string()),
        ],
        body.as_bytes(),
    )
}

enum Serve {
    Bytes(Vec<u8>),
    /// Sleep, then bytes.
    After(u64, Vec<u8>),
    /// Send these one after another, this many milliseconds apart.
    Paced(u64, Vec<Vec<u8>>),
    /// Send these bytes and close without finishing the message.
    Cut(Vec<u8>),
    /// Close with nothing sent.
    Reset,
    /// Read the request and never answer: hold the connection this long.
    Stall(u64),
    /// Read the request and never answer: hold until the client hangs up.
    Hold,
}

fn fixture(fields: &[&str]) -> Serve {
    let arg = |i: usize| fields.get(i).copied().unwrap_or("");
    let ok_text = || completion(Some("protocol fixture text"), &[], "stop", Some((11, 7)));
    match fields[0] {
        "text" => Serve::Bytes(json_ok(&completion(Some(arg(1)), &[], "stop", Some((11, 7))))),
        // One call: id, name, arguments, and the prompt tokens the reply
        // reports, 20 when none are given.
        "call" => Serve::Bytes(json_ok(&completion(
            Some(""),
            &[Call {
                id: arg(1),
                name: arg(2),
                arguments: arg(3),
            }],
            "tool_calls",
            Some((
                fields.get(4).map_or(20, |n| n.parse().expect("the prompt tokens of `call`")),
                9,
            )),
        ))),
        // Several calls in one reply: `calls`, then id, name and arguments
        // for each (packet HAR-ARGS).
        "calls" => {
            let calls: Vec<Call<'_>> = fields[1..]
                .chunks(3)
                .map(|c| Call {
                    id: c[0],
                    name: c.get(1).copied().unwrap_or(""),
                    arguments: c.get(2).copied().unwrap_or(""),
                })
                .collect();
            Serve::Bytes(json_ok(&completion(
                Some(""),
                &calls,
                "tool_calls",
                Some((20, 9)),
            )))
        }
        "finish-call" => Serve::Bytes(json_ok(&completion(
            None,
            &[Call {
                id: "call_fin",
                name: "finish",
                arguments: "{\"summary\":\"fixture done\"}",
            }],
            "tool_calls",
            Some((12, 6)),
        ))),
        "length" => Serve::Bytes(json_ok(&completion(Some("cut off"), &[], "length", Some((11, 256))))),
        "filtered" => Serve::Bytes(json_ok(&completion(Some(""), &[], "content_filter", Some((11, 1))))),
        "other-finish" => Serve::Bytes(json_ok(&completion(Some("x"), &[], "function_call", Some((1, 1))))),
        "slow" => Serve::After(
            arg(1).parse().unwrap_or(1000),
            json_ok(&ok_text()),
        ),
        // `slow-http<TAB>MILLIS<TAB>STATUS`: the `http` fixture's response
        // for STATUS, sent after MILLIS (packet HAR-WALL-END: a failure that
        // arrives after the run's wall).
        "slow-http" => {
            let status = arg(2);
            let body = format!("{{\"error\":{{\"message\":\"fixture {status}\"}}}}");
            Serve::After(
                arg(1).parse().unwrap_or(1000),
                http(
                    &format!("{status} Fixture"),
                    &[
                        ("Content-Type", "application/json".to_string()),
                        ("Content-Length", body.len().to_string()),
                    ],
                    body.as_bytes(),
                ),
            )
        }
        "malformed-json" => Serve::Bytes(json_ok("{\"choices\":[{\"message\"")),
        "trailing-garbage" => Serve::Bytes(json_ok(&format!("{} x", ok_text()))),
        "duplicate-member" => Serve::Bytes(json_ok("{\"choices\":[],\"choices\":[]}")),
        "cut-body" => {
            let body = ok_text();
            Serve::Cut(http(
                "200 OK",
                &[
                    ("Content-Type", "application/json".to_string()),
                    ("Content-Length", (body.len() + 500).to_string()),
                ],
                &body.as_bytes()[..body.len() / 2],
            ))
        }
        "http" => {
            let status = arg(1);
            let body = format!("{{\"error\":{{\"message\":\"fixture {status}\"}}}}");
            Serve::Bytes(http(
                &format!("{status} Fixture"),
                &[
                    ("Content-Type", "application/json".to_string()),
                    ("Content-Length", body.len().to_string()),
                ],
                body.as_bytes(),
            ))
        }
        "http-400-context" => {
            let body = "{\"error\":{\"message\":\"too long\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
            Serve::Bytes(http(
                "400 Bad Request",
                &[
                    ("Content-Type", "application/json".to_string()),
                    ("Content-Length", body.len().to_string()),
                ],
                body.as_bytes(),
            ))
        }
        "http-302" => Serve::Bytes(http(
            "302 Found",
            &[
                ("Location", "http://127.0.0.1:1/elsewhere".to_string()),
                ("Content-Length", "0".to_string()),
            ],
            b"",
        )),
        "wrong-content-type" => {
            let body = ok_text();
            Serve::Bytes(http(
                "200 OK",
                &[
                    ("Content-Type", "text/html".to_string()),
                    ("Content-Length", body.len().to_string()),
                ],
                body.as_bytes(),
            ))
        }
        "chunked" | "chunked-bad" | "chunked-cut" => {
            let body = ok_text();
            let mut out = Vec::new();
            for (i, piece) in body.as_bytes().chunks(7).enumerate() {
                if fields[0] == "chunked-bad" && i == 1 {
                    out.extend_from_slice(b"zz\r\n");
                } else {
                    out.extend_from_slice(format!("{:x};ext=1\r\n", piece.len()).as_bytes());
                }
                out.extend_from_slice(piece);
                out.extend_from_slice(b"\r\n");
                if fields[0] == "chunked-cut" && i == 2 {
                    break;
                }
            }
            if fields[0] != "chunked-cut" {
                out.extend_from_slice(b"0\r\nX-Trailer: yes\r\n\r\n");
            }
            let bytes = http(
                "200 OK",
                &[
                    ("Content-Type", "application/json".to_string()),
                    ("Transfer-Encoding", "chunked".to_string()),
                ],
                &out,
            );
            if fields[0] == "chunked-cut" {
                Serve::Cut(bytes)
            } else {
                Serve::Bytes(bytes)
            }
        }
        "close-delimited" => Serve::Bytes(http(
            "200 OK",
            &[("Content-Type", "application/json".to_string())],
            ok_text().as_bytes(),
        )),
        "te-and-cl" => {
            let body = ok_text();
            Serve::Bytes(http(
                "200 OK",
                &[
                    ("Content-Type", "application/json".to_string()),
                    ("Transfer-Encoding", "chunked".to_string()),
                    ("Content-Length", body.len().to_string()),
                ],
                body.as_bytes(),
            ))
        }
        // The body is the file at this path: a reply another program wrote.
        "file" => Serve::Bytes(json_ok(
            &std::fs::read_to_string(arg(1)).expect("the script names a file that is not there"),
        )),
        "no-usage" => Serve::Bytes(json_ok(&completion(Some("x"), &[], "stop", None))),
        "two-choices" => {
            let one = completion(Some("x"), &[], "stop", Some((1, 1)));
            let choice_start = one.find("\"choices\":[").unwrap() + "\"choices\":[".len();
            let choice_end = one.rfind("}]").unwrap() + 1;
            let choice = &one[choice_start..choice_end];
            Serve::Bytes(json_ok(&one.replacen(choice, &format!("{choice},{choice}"), 1)))
        }
        "no-finish-reason" => Serve::Bytes(json_ok(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"x\"}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}",
        )),
        "tool-calls-empty" => Serve::Bytes(json_ok(&completion(Some(""), &[], "tool_calls", Some((1, 1))))),
        "args-object" => Serve::Bytes(json_ok(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"echo\",\"arguments\":{\"text\":\"x\"}}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}",
        )),
        "call-no-id" => Serve::Bytes(json_ok(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"echo\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}",
        )),
        "content-null" => Serve::Bytes(json_ok(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":null},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":3}}",
        )),
        "content-absent" => Serve::Bytes(json_ok(
            "{\"choices\":[{\"message\":{\"role\":\"assistant\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":3}}",
        )),
        "unknown-members" => Serve::Bytes(json_ok(
            "{\"id\":\"x\",\"created\":1,\"system_fingerprint\":\"fp\",\"choices\":[{\"index\":0,\"logprobs\":null,\"message\":{\"role\":\"assistant\",\"content\":\"hi\",\"reasoning_content\":\"thought\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":0}}}",
        )),
        "models" => Serve::Bytes(json_ok(
            "{\"object\":\"list\",\"data\":[{\"id\":\"other-model\",\"max_model_len\":1},{\"id\":\"peer-model\",\"object\":\"model\",\"max_model_len\":8192}]}",
        )),
        "models-none" => Serve::Bytes(json_ok(
            "{\"object\":\"list\",\"data\":[{\"id\":\"peer-model\",\"object\":\"model\"}]}",
        )),
        "huge-header" => Serve::Bytes(http(
            "200 OK",
            &[
                ("Content-Type", "application/json".to_string()),
                ("X-Padding", "a".repeat(70_000)),
                ("Content-Length", "2".to_string()),
            ],
            b"{}",
        )),
        "status-garbage" => Serve::Bytes(b"HTTP/9 hello\r\n\r\n".to_vec()),
        "content-encoding" => {
            let body = ok_text();
            Serve::Bytes(http(
                "200 OK",
                &[
                    ("Content-Type", "application/json".to_string()),
                    ("Content-Encoding", "gzip".to_string()),
                    ("Content-Length", body.len().to_string()),
                ],
                body.as_bytes(),
            ))
        }
        // Packet HAR-LIVE: a reply with a `reasoning_content` member beside
        // its content, the way an endpoint that returns its reasoning does.
        // `reasoned-call<TAB>REASONING<TAB>ID<TAB>NAME<TAB>ARGUMENTS` and
        // `reasoned-text<TAB>REASONING<TAB>TEXT`.
        "reasoned-call" => Serve::Bytes(json_ok(&with_reasoning(
            &completion(
                Some(""),
                &[Call {
                    id: arg(2),
                    name: arg(3),
                    arguments: arg(4),
                }],
                "tool_calls",
                Some((20, 9)),
            ),
            arg(1),
        ))),
        "reasoned-text" => Serve::Bytes(json_ok(&with_reasoning(
            &completion(Some(arg(2)), &[], "stop", Some((11, 7))),
            arg(1),
        ))),
        // The `finish-call` reply with a `reasoning_content` that is not a
        // string.
        "reasoning-not-text" => Serve::Bytes(json_ok(
            &completion(
                None,
                &[Call {
                    id: "call_fin",
                    name: "finish",
                    arguments: "{\"summary\":\"fixture done\"}",
                }],
                "tool_calls",
                Some((12, 6)),
            )
            .replacen("\"refusal\":null", "\"refusal\":null,\"reasoning_content\":7", 1),
        )),
        // Packet TAP. `stream<TAB>MILLIS<TAB>EVENT...`: an event stream, one
        // event a chunk, MILLIS between them. `stream-cut` leaves out the
        // chunk that ends it; `stream-bytes<TAB>EVENT...` sends each byte as
        // a chunk of its own.
        "stream" | "stream-cut" | "stream-bytes" => {
            let mut parts = vec![http(
                "200 OK",
                &[
                    ("Content-Type", "text/event-stream; charset=utf-8".into()),
                    ("Transfer-Encoding", "chunked".into()),
                ],
                b"",
            )];
            let chunk = |b: &[u8]| {
                let mut out = format!("{:x}\r\n", b.len()).into_bytes();
                out.extend_from_slice(b);
                out.extend_from_slice(b"\r\n");
                out
            };
            let bytes = fields[0] == "stream-bytes";
            for event in &fields[if bytes { 1 } else { 2 }..] {
                let event = format!("data: {event}\n\n");
                if bytes {
                    parts.extend(event.as_bytes().chunks(1).map(chunk));
                } else {
                    parts.push(chunk(event.as_bytes()));
                }
            }
            if fields[0] != "stream-cut" {
                parts.push(b"0\r\n\r\n".to_vec());
            }
            Serve::Paced(if bytes { 0 } else { arg(1).parse().unwrap_or(0) }, parts)
        }
        "reset" => Serve::Reset,
        "stall" => Serve::Stall(arg(1).parse().unwrap_or(5000)),
        "hold" => Serve::Hold,
        // `served<TAB>VALUE<TAB>FIXTURE...`: the inner fixture's answer with
        // an `x-om-request-id: VALUE` header after the status line, the way
        // om-server marks every answer.
        "served" if fields.len() > 2 => match fixture(&fields[2..]) {
            Serve::Bytes(bytes) => {
                let line_end = bytes
                    .windows(2)
                    .position(|w| w == b"\r\n")
                    .map_or(bytes.len(), |i| i + 2);
                let mut out = bytes[..line_end].to_vec();
                out.extend_from_slice(format!("x-om-request-id: {}\r\n", arg(1)).as_bytes());
                out.extend_from_slice(&bytes[line_end..]);
                Serve::Bytes(out)
            }
            _ => Serve::Bytes(http(
                "500 Fixture Error",
                &[("Content-Length", "0".to_string())],
                b"",
            )),
        },
        // `header<TAB>NAME<TAB>VALUE<TAB>FIXTURE...` (packet SEAL): the inner
        // fixture's answer with `NAME: VALUE` after the status line; nests,
        // so a test can give an answer om-server's `x-om-ticket` and
        // `x-om-record` as well as `x-om-request-id`.
        "header" if fields.len() > 3 => match fixture(&fields[3..]) {
            Serve::Bytes(bytes) => {
                let line_end = bytes
                    .windows(2)
                    .position(|w| w == b"\r\n")
                    .map_or(bytes.len(), |i| i + 2);
                let mut out = bytes[..line_end].to_vec();
                out.extend_from_slice(format!("{}: {}\r\n", arg(1), arg(2)).as_bytes());
                out.extend_from_slice(&bytes[line_end..]);
                Serve::Bytes(out)
            }
            _ => Serve::Bytes(http(
                "500 Fixture Error",
                &[("Content-Length", "0".to_string())],
                b"",
            )),
        },
        other => {
            let body = format!("unknown fixture {other}");
            Serve::Bytes(http(
                "500 Fixture Error",
                &[("Content-Length", body.len().to_string())],
                body.as_bytes(),
            ))
        }
    }
}

/// Reads one request (head and the body its Content-Length names).
fn read_request(stream: &mut TcpStream) -> Vec<u8> {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(at) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return bytes,
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
        }
    };
    let head = String::from_utf8_lossy(&bytes[..head_end]).to_ascii_lowercase();
    let length = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    while bytes.len() < head_end + length {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
        }
    }
    bytes
}

fn main() {
    let mut script = None;
    let mut log_dir = None;
    let mut port = 0u16;
    let mut routes: Vec<(String, String)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| panic!("om-protocol-peer: {name} needs a value"))
        };
        match a.as_str() {
            "--script" => script = Some(value("--script")),
            "--log-dir" => log_dir = Some(value("--log-dir")),
            "--route" => {
                let v = value("--route");
                let (marker, file) = v
                    .split_once('=')
                    .unwrap_or_else(|| panic!("om-protocol-peer: --route needs MARKER=FILE"));
                routes.push((marker.to_string(), file.to_string()));
            }
            "--port" => {
                port = value("--port")
                    .parse()
                    .expect("om-protocol-peer: bad --port")
            }
            other => panic!("om-protocol-peer: unknown argument {other}"),
        }
    }
    let script = script.expect("om-protocol-peer: --script FILE is required");
    let text = std::fs::read_to_string(&script)
        .unwrap_or_else(|e| panic!("om-protocol-peer: cannot read {script}: {e}"));
    let script_lines = |text: &str| -> Vec<String> {
        text.lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect()
    };
    let lines = script_lines(&text);
    // Each route: its marker, its lines and how many it has served.
    let mut routed: Vec<(Vec<u8>, Vec<String>, usize)> = routes
        .iter()
        .map(|(marker, file)| {
            let text = std::fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("om-protocol-peer: cannot read {file}: {e}"));
            (marker.as_bytes().to_vec(), script_lines(&text), 0)
        })
        .collect();
    let mut unrouted = 0usize;

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("om-protocol-peer: bind");
    let addr = listener.local_addr().expect("local addr");
    println!("listening {addr}");
    std::io::stdout().flush().expect("flush");

    for (n, stream) in listener.incoming().enumerate() {
        let Ok(mut stream) = stream else { continue };
        let request = read_request(&mut stream);
        if let Some(dir) = &log_dir {
            std::fs::write(format!("{dir}/request-{}.bin", n + 1), &request)
                .expect("om-protocol-peer: write request log");
        }
        let line = match routed
            .iter_mut()
            .find(|(m, _, _)| request.windows(m.len()).any(|w| w == m.as_slice()))
        {
            Some((_, route, served)) => {
                *served += 1;
                route.get(*served - 1)
            }
            None => {
                unrouted += 1;
                lines.get(unrouted - 1)
            }
        };
        let serve = match line {
            Some(line) => {
                let fields: Vec<&str> = line.split('\t').collect();
                if fields[0] == "needs" && fields.len() > 2 {
                    let wanted = fields[1].as_bytes();
                    if request.windows(wanted.len()).any(|w| w == wanted) {
                        fixture(&fields[2..])
                    } else {
                        let body = format!(
                            "{{\"error\":{{\"message\":\"the request does not hold the bytes this line needs: {}\",\"type\":\"invalid_request_error\"}}}}",
                            escape(fields[1])
                        );
                        Serve::Bytes(http(
                            "400 Bad Request",
                            &[
                                ("Content-Type", "application/json".to_string()),
                                ("Content-Length", body.len().to_string()),
                            ],
                            body.as_bytes(),
                        ))
                    }
                } else {
                    fixture(&fields)
                }
            }
            None => {
                let body = "the protocol peer's script is spent";
                Serve::Bytes(http(
                    "503 Script Spent",
                    &[("Content-Length", body.len().to_string())],
                    body.as_bytes(),
                ))
            }
        };
        match serve {
            Serve::Bytes(b) => {
                let _ = stream.write_all(&b);
            }
            Serve::After(ms, b) => {
                std::thread::sleep(Duration::from_millis(ms));
                let _ = stream.write_all(&b);
            }
            Serve::Paced(ms, parts) => {
                let _ = stream.set_nodelay(true);
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 && ms > 0 {
                        std::thread::sleep(Duration::from_millis(ms));
                    }
                    let _ = stream.write_all(part);
                }
            }
            Serve::Cut(b) => {
                let _ = stream.write_all(&b);
            }
            Serve::Reset => {}
            Serve::Stall(ms) => std::thread::sleep(Duration::from_millis(ms)),
            Serve::Hold => {
                let mut rest = [0u8; 64];
                while matches!(stream.read(&mut rest), Ok(n) if n > 0) {}
            }
        }
        let _ = stream.flush();
    }
}
