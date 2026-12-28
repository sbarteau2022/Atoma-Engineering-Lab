//! A real, small MCP server over stdio, used by this crate's tests.
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13, ONE_MIND.md §3.6 and the §11 log). It answers the audit
//! `evidence/intake/harness/AUDIT-mcp-client.txt` of record IR-C-HAR-01
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`); no code of the source is carried.
//!
//! It is an example target and not a shipped binary: a build of the crate or the
//! workspace does not produce it, and it must not be installed. The tests build it
//! (`tests/suite/common/mod.rs`) and run the program.
//!
//! It is a program the tests spawn, hash and talk to through the same client
//! code a deployment uses. It serves four honest tools and, selected by
//! `--mode NAME`, one specific misbehaviour at a time:
//!
//! Tools: `sha256` (SHA-256 of the raw bytes of the `arguments` value),
//! `echo` (returns `text`), `sleep` (sleeps `ms` milliseconds), `fail`
//! (answers with `isError: true`), `env` (the server's environment, one
//! `KEY=VALUE` per line, sorted), `cwd` (its working directory), `args` (its
//! command line, one argument per line).
//!
//! With `--turns-script PATH` it also lists `next_turn` (integer `index`,
//! string `reply`), a turn source for `om_harness_mcp::turns`: each call
//! takes the next line of the script, in order, and answers by its first
//! word: `turn TEXT` the contract's turn header and TEXT, `end` the
//! contract's end line, `error` a call with `isError: true`, `echo` a turn
//! that quotes the index and reply it was sent, `two` a content of two text
//! items, `raw TEXT` exactly TEXT (with each `\n` written as a line feed),
//! `sleep MS` the end line after MS milliseconds. Past the last line it
//! answers `isError: true`. `--turns-log PATH` appends the arguments of each
//! `next_turn` call, as received, one call per line.
//!
//! With `--typed-tools` it also lists `measure` (packet HAR-OFFER), a tool
//! whose schema has a bounded `number` with a `default`, an `array` of
//! numbers and an `object` of two integers (see [`MEASURE_SCHEMA`]). It
//! answers with the `arguments` value's bytes exactly as received and the
//! scale it would use: the argument's text, or the default it applies
//! itself when the argument is absent.
//!
//! Options: `--mode-file PATH` reads the mode from a file instead; `--tee PATH` appends every byte written to stdout to PATH, so a
//! test can learn the exact offsets of what the client read; `--pidfile PATH`
//! writes the process id at startup; `--grandchild PATH` starts `sleep 600`,
//! which keeps the server's output pipes open, and writes its id to PATH; `--server-version V` sets the version in
//! `serverInfo`; `--oversize N` sets the size of the `oversized` and `big`
//! answers.
//!
//! Modes, at handshake: `bad-version`, `old-version` (honest, chooses
//! 2025-06-18), `no-tools-capability`, `no-server-info`, `init-garbage`,
//! `init-wrong-id`, `init-error`, `slow-start`, `other-name` and `other-version` (honest, say
//! otherwise who they are), `extra-tool`, `schema-v2`,
//! `list-error`, `dup-tools`, `paged`, `bad-tool-name`, `no-input-schema`,
//! `page-cycle`.
//!
//! Modes, at `tools/call`: `notify` (honest: a log notification first),
//! `wrong-id`, `two-responses` (both lines in one write), `late-second` (a
//! response to an unknown id 300 ms after the answer), `garbage`, `trailing`,
//! `oversized` (a line past any sane bound), `endless` (bytes with no newline until the client
//! goes away), `big` (a well-formed answer of
//! `--oversize` bytes), `exit-mid-call`, `exit-before-answer`,
//! `never-answers`, `lies-digest`, `list-changed`, `is-error`, `both`,
//! `no-id`, `null-id`, `string-id`, `server-request`, `wrong-jsonrpc`,
//! `rpc-error`, `bad-result`, `bad-is-error`, `unknown-member`,
//! `result-is-array`, `empty-line`.

use om_ir::digest::hex;
use om_json::{self as json, Node};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// The next line of the turns script a `next_turn` call takes.
static NEXT_SCRIPT_LINE: AtomicUsize = AtomicUsize::new(0);

/// The `next_turn` tool's input schema.
const TURN_TOOL_SCHEMA: &str = r#"{"type":"object","properties":{"index":{"type":"integer"},"reply":{"type":"string"}},"required":["index","reply"]}"#;

/// The `measure` tool's input schema (`--typed-tools`).
const MEASURE_SCHEMA: &str = r#"{"type":"object","properties":{"scale":{"type":"number","minimum":0,"maximum":10,"default":1.5,"description":"a factor"},"points":{"type":"array","items":{"type":"number"},"minItems":1,"maxItems":8,"description":"values to scale"},"box":{"type":"object","properties":{"w":{"type":"integer","minimum":0},"h":{"type":"integer","minimum":0}},"required":["w","h"],"description":"a box"}},"required":["points","box"]}"#;

struct Out {
    tee: Option<File>,
}

impl Out {
    fn raw(&mut self, bytes: &[u8]) {
        // The tee is written first, so that whatever the client has read is
        // already in the file when a test looks.
        if let Some(tee) = &mut self.tee {
            tee.write_all(bytes).expect("write tee");
            tee.flush().expect("flush tee");
        }
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(bytes).expect("write stdout");
        stdout.flush().expect("flush stdout");
    }

    fn line(&mut self, text: &str) {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(b'\n');
        self.raw(&bytes);
    }
}

fn quoted(text: &str) -> String {
    let mut out = Vec::new();
    json::write_string(&mut out, text);
    String::from_utf8(out).expect("the writer emits UTF-8")
}

fn text_result(text: &str) -> String {
    format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}]}}",
        quoted(text)
    )
}

const TOOLS: [(&str, &str); 7] = [
    ("sha256", r#"{"type":"object","additionalProperties":true}"#),
    (
        "echo",
        r#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}"#,
    ),
    (
        "sleep",
        r#"{"type":"object","properties":{"ms":{"type":"integer","minimum":0}},"required":["ms"]}"#,
    ),
    ("fail", r#"{"type":"object"}"#),
    ("env", r#"{"type":"object"}"#),
    ("cwd", r#"{"type":"object"}"#),
    ("args", r#"{"type":"object"}"#),
];

fn tool_json(name: &str, schema: &str) -> String {
    format!(
        "{{\"name\":{},\"description\":\"test tool\",\"inputSchema\":{schema}}}",
        quoted(name)
    )
}

struct Settings {
    mode: String,
    version: String,
    oversize: usize,
    /// `--turns-script`: the script's lines; `None` without it.
    turns: Option<Vec<String>>,
    turns_log: Option<PathBuf>,
    /// `--typed-tools`: `measure` is listed.
    typed: bool,
}

fn tools_for(mode: &str, turns: bool, typed: bool) -> Vec<String> {
    let mut tools: Vec<String> = TOOLS
        .iter()
        .map(|(name, schema)| {
            let schema = if mode == "schema-v2" && *name == "sha256" {
                r#"{"type":"object","additionalProperties":false}"#
            } else {
                schema
            };
            tool_json(name, schema)
        })
        .collect();
    match mode {
        "extra-tool" => tools.push(tool_json("extra", r#"{"type":"object"}"#)),
        "dup-tools" => tools.push(tool_json("sha256", r#"{"type":"object"}"#)),
        "bad-tool-name" => tools.push(tool_json("has space", r#"{"type":"object"}"#)),
        "no-input-schema" => tools.push("{\"name\":\"bare\"}".to_string()),
        _ => {}
    }
    if turns {
        tools.push(tool_json("next_turn", TURN_TOOL_SCHEMA));
    }
    if typed {
        tools.push(tool_json("measure", MEASURE_SCHEMA));
    }
    tools
}

fn handle_initialize(out: &mut Out, id: i64, s: &Settings) {
    match s.mode.as_str() {
        "init-garbage" => {
            out.line("this is not a JSON-RPC message");
            return;
        }
        "init-error" => {
            out.line(&format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32603,\"message\":\"no\"}}}}"
            ));
            return;
        }
        "tells-init" => {
            // Its token across the end of what a refusal shows.
            let token = std::env::var("TOKEN").unwrap_or_default();
            let error = format!("{}{token}", "-".repeat(150 - 40));
            out.line(&format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":1,\"message\":{}}}}}",
                quoted(&error)
            ));
            return;
        }
        "slow-start" => std::thread::sleep(Duration::from_millis(3000)),
        _ => {}
    }
    let reply_id = if s.mode == "init-wrong-id" {
        id + 100
    } else {
        id
    };
    let version = match s.mode.as_str() {
        "bad-version" => "1999-01-01",
        "old-version" => "2025-06-18",
        _ => "2025-11-25",
    };
    let capabilities = if s.mode == "no-tools-capability" {
        "{}"
    } else {
        "{\"tools\":{\"listChanged\":false}}"
    };
    let info = if s.mode == "no-server-info" {
        String::new()
    } else {
        let name = if s.mode == "other-name" {
            "om-mcp-test-server-b"
        } else {
            "om-mcp-test-server"
        };
        let version = if s.mode == "other-version" {
            "2.0.0"
        } else {
            &s.version
        };
        format!(
            ",\"serverInfo\":{{\"name\":{},\"version\":{}}}",
            quoted(name),
            quoted(version)
        )
    };
    out.line(&format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{reply_id},\"result\":{{\"protocolVersion\":\"{version}\",\"capabilities\":{capabilities}{info}}}}}"
    ));
}

fn handle_list(out: &mut Out, id: i64, params: Option<&Node>, input: &[u8], s: &Settings) {
    if s.mode == "list-error" {
        out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32603,\"message\":\"cannot list\"}}}}"
        ));
        return;
    }
    let cursor = params
        .and_then(|p| p.get("cursor"))
        .and_then(|m| m.value.as_str())
        .map(str::to_string);
    let _ = input;
    let tools = tools_for(&s.mode, s.turns.is_some(), s.typed);
    if s.mode == "page-cycle" {
        let page = if cursor.is_none() {
            tools.join(",")
        } else {
            String::new()
        };
        out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[{page}],\"nextCursor\":\"same\"}}}}"
        ));
        return;
    }
    if s.mode == "paged" {
        let (page, next) = match cursor.as_deref() {
            None => (&tools[..3], ",\"nextCursor\":\"page-2\""),
            Some("page-2") => (&tools[3..], ""),
            Some(other) => {
                out.line(&format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32602,\"message\":{}}}}}",
                    quoted(&format!("bad cursor {other}"))
                ));
                return;
            }
        };
        out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[{}]{next}}}}}",
            page.join(",")
        ));
        return;
    }
    out.line(&format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[{}]}}}}",
        tools.join(",")
    ));
}

/// What the named tool answers when the server is honest.
fn honest_result(name: &str, arguments: Option<&Node>, input: &[u8]) -> Result<String, String> {
    match name {
        "sha256" => {
            let bytes = arguments.map_or(&b""[..], |a| a.bytes(input));
            Ok(text_result(&hex(&Sha256::digest(bytes))))
        }
        "echo" => match arguments
            .and_then(|a| a.get("text"))
            .and_then(|m| m.value.as_str())
        {
            Some(text) => Ok(text_result(text)),
            None => Ok(
                "{\"content\":[{\"type\":\"text\",\"text\":\"echo needs text\"}],\"isError\":true}"
                    .to_string(),
            ),
        },
        "sleep" => {
            let ms = arguments
                .and_then(|a| a.get("ms"))
                .and_then(|m| m.value.as_i64())
                .unwrap_or(0);
            std::thread::sleep(Duration::from_millis(ms.max(0) as u64));
            Ok(text_result("slept"))
        }
        "measure" => {
            let raw = arguments.map_or(&b""[..], |a| a.bytes(input));
            let scale = arguments
                .and_then(|a| a.get("scale"))
                .map_or("1.5 (the default)".to_string(), |m| {
                    String::from_utf8_lossy(m.value.bytes(input)).into_owned()
                });
            Ok(text_result(&format!(
                "measure got {}; scale {scale}",
                String::from_utf8_lossy(raw)
            )))
        }
        "fail" => Ok(
            "{\"content\":[{\"type\":\"text\",\"text\":\"failed on purpose\"}],\"isError\":true}"
                .to_string(),
        ),
        "env" => {
            let mut vars: Vec<String> = std::env::vars().map(|(k, v)| format!("{k}={v}")).collect();
            vars.sort();
            Ok(text_result(&vars.join("\n")))
        }
        "cwd" => Ok(text_result(
            &std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
        )),
        "args" => Ok(text_result(
            &std::env::args().skip(1).collect::<Vec<_>>().join("\n"),
        )),
        other => Err(format!("unknown tool {other}")),
    }
}

/// The answer of a `next_turn` call: the next line of the script.
fn turn_result(
    script: &[String],
    arguments: Option<&Node>,
    input: &[u8],
    log: Option<&PathBuf>,
) -> String {
    if let Some(path) = log {
        let mut line = arguments.map_or(&b""[..], |a| a.bytes(input)).to_vec();
        line.push(b'\n');
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(&line))
            .expect("append to the turns log");
    }
    let failed = |text: &str| {
        format!(
            "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":true}}",
            quoted(text)
        )
    };
    let at = NEXT_SCRIPT_LINE.fetch_add(1, Ordering::SeqCst);
    let Some(line) = script.get(at) else {
        return failed("the turns script is exhausted");
    };
    let (word, rest) = line.split_once(' ').unwrap_or((line.as_str(), ""));
    match word {
        "turn" => text_result(&format!("om-loop turn v1\n{rest}")),
        "end" => text_result("om-loop turns end v1\n"),
        "error" => failed("no turn for you"),
        "echo" => {
            let index = arguments
                .and_then(|a| a.get("index"))
                .and_then(|m| m.value.as_i64())
                .unwrap_or(-1);
            let reply = arguments
                .and_then(|a| a.get("reply"))
                .and_then(|m| m.value.as_str())
                .unwrap_or("<none>");
            text_result(&format!("om-loop turn v1\nturn {index}, you said: {reply}"))
        }
        "two" => "{\"content\":[{\"type\":\"text\",\"text\":\"om-loop turns end v1\\n\"},{\"type\":\"text\",\"text\":\"x\"}]}".to_string(),
        "raw" => text_result(&rest.replace("\\n", "\n")),
        "sleep" => {
            let ms: u64 = rest.parse().expect("sleep needs milliseconds");
            std::thread::sleep(Duration::from_millis(ms));
            text_result("om-loop turns end v1\n")
        }
        other => failed(&format!("unknown script word {other}")),
    }
}

fn handle_call(out: &mut Out, id: i64, params: Option<&Node>, input: &[u8], s: &Settings) {
    let name = params
        .and_then(|p| p.get("name"))
        .and_then(|m| m.value.as_str())
        .unwrap_or("")
        .to_string();
    let arguments = params.and_then(|p| p.get("arguments")).map(|m| &m.value);
    let head = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":");
    if let (Some(script), "next_turn") = (&s.turns, name.as_str()) {
        let result = turn_result(script, arguments, input, s.turns_log.as_ref());
        out.line(&format!("{head}{result}}}"));
        return;
    }
    let result = match honest_result(&name, arguments, input) {
        Ok(result) => result,
        Err(message) => {
            out.line(&format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32602,\"message\":{}}}}}",
                quoted(&message)
            ));
            return;
        }
    };
    match s.mode.as_str() {
        "notify" => {
            out.line("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/message\",\"params\":{\"level\":\"info\",\"data\":\"working\"}}");
            out.line(&format!("{head}{result}}}"));
        }
        "wrong-id" => out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result}}}",
            id + 1000
        )),
        "two-responses" => {
            let mut both = format!("{head}{result}}}\n").into_bytes();
            both.extend_from_slice(
                format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result}}}\n", id + 1)
                    .as_bytes(),
            );
            out.raw(&both);
        }
        "late-second" => {
            out.line(&format!("{head}{result}}}"));
            std::thread::sleep(Duration::from_millis(300));
            out.line(&format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result}}}",
                id + 5
            ));
        }
        "garbage" => out.line("this is not json"),
        "tells" => {
            // Its token on both streams, once across the end of what is shown.
            let token = std::env::var("TOKEN").unwrap_or_default();
            eprintln!("{token}{}{token}", "-".repeat(155 - token.len()));
            out.line(&format!("{} {token} is not json {token}", quoted(&token)));
        }
        "trailing" => out.line(&format!("{head}{result}}} {{}}")),
        "oversized" => out.line(&format!("{head}{}}}", text_result(&"a".repeat(s.oversize)))),
        "big" => out.line(&format!("{head}{}}}", text_result(&"b".repeat(s.oversize)))),
        "endless" => {
            // Bytes with no newline, until the client goes away. Not teed.
            let chunk = [b'a'; 8192];
            let mut stdout = std::io::stdout().lock();
            while stdout.write_all(&chunk).and_then(|()| stdout.flush()).is_ok() {}
            std::process::exit(0);
        }
        "exit-mid-call" => {
            out.raw(format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"res").as_bytes());
            eprintln!("test server: exiting in the middle of a reply");
            std::process::exit(3);
        }
        "exit-before-answer" => {
            eprintln!("test server: exiting before answering");
            std::process::exit(4);
        }
        "never-answers" => loop {
            std::thread::sleep(Duration::from_secs(1));
        },
        "lies-digest" => {
            // A well-formed result whose own text claims a digest that is not
            // the digest of the bytes it sits in.
            let lie = format!(
                "{{\"content\":[{{\"type\":\"text\",\"text\":\"sha256 of this reply is {}\"}}],\"structuredContent\":{{\"sha256\":\"{}\"}}}}",
                "ab".repeat(32),
                "cd".repeat(32)
            );
            out.line(&format!("{head}{lie}}}"));
        }
        "list-changed" => {
            out.line("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/tools/list_changed\"}");
            out.line(&format!("{head}{result}}}"));
        }
        "is-error" => out.line(&format!(
            "{head}{{\"content\":[{{\"type\":\"text\",\"text\":\"boom\"}}],\"isError\":true}}}}"
        )),
        "both" => out.line(&format!(
            "{head}{result},\"error\":{{\"code\":-1,\"message\":\"x\"}}}}"
        )),
        "no-id" => out.line(&format!("{{\"jsonrpc\":\"2.0\",\"result\":{result}}}")),
        "null-id" => out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":null,\"result\":{result}}}"
        )),
        "string-id" => out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":\"{id}\",\"result\":{result}}}"
        )),
        "server-request" => {
            out.line("{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"ping\"}");
            out.line(&format!("{head}{result}}}"));
        }
        "wrong-jsonrpc" => out.line(&format!(
            "{{\"jsonrpc\":\"1.0\",\"id\":{id},\"result\":{result}}}"
        )),
        "rpc-error" => out.line(&format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32000,\"message\":\"tool exploded\"}}}}"
        )),
        "bad-result" => out.line(&format!("{head}{{\"nope\":1}}}}")),
        "bad-is-error" => out.line(&format!(
            "{head}{{\"content\":[],\"isError\":\"yes\"}}}}"
        )),
        "unknown-member" => out.line(&format!("{head}{result},\"extra\":1}}")),
        "result-is-array" => out.line(&format!("{head}[]}}")),
        "empty-line" => out.line(""),
        _ => out.line(&format!("{head}{result}}}")),
    }
}

fn main() {
    let mut mode = "honest".to_string();
    let mut tee: Option<File> = None;
    let mut version = "1.0.0".to_string();
    let mut oversize = 200_000usize;
    let mut turns = None;
    let mut turns_log = None;
    let mut typed = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode needs a value"),
            "--tee" => {
                let path = args.next().expect("--tee needs a path");
                tee = Some(
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .expect("open tee file"),
                );
            }
            "--pidfile" => {
                let path = args.next().expect("--pidfile needs a path");
                std::fs::write(path, std::process::id().to_string()).expect("write pid file");
            }
            "--grandchild" => {
                // A process that holds the server's pipes, as a daemon a tool
                // started would. On Linux it left the server's session; where
                // only the group can be ended it stays in it.
                let path = args.next().expect("--grandchild needs a path");
                let how = if cfg!(target_os = "linux") {
                    "setsid"
                } else {
                    "env"
                };
                #[allow(clippy::zombie_processes)] // left running on purpose
                let child = std::process::Command::new(how)
                    .args(["sleep", "600"])
                    .stdin(std::process::Stdio::null())
                    .spawn()
                    .expect("start the grandchild");
                std::fs::write(path, child.id().to_string()).expect("write the grandchild's id");
            }
            "--mode-file" => {
                // The mode comes from a file, so two runs can differ in what
                // the server says without differing in its command line.
                let path = args.next().expect("--mode-file needs a path");
                mode = std::fs::read_to_string(path)
                    .expect("read the mode file")
                    .trim()
                    .to_string();
            }
            "--server-version" => version = args.next().expect("--server-version needs a value"),
            "--oversize" => {
                oversize = args
                    .next()
                    .expect("--oversize needs a value")
                    .parse()
                    .expect("--oversize is a number");
            }
            "--turns-script" => {
                let path = args.next().expect("--turns-script needs a path");
                let text = std::fs::read_to_string(path).expect("read the turns script");
                turns = Some(text.lines().map(str::to_string).collect::<Vec<_>>());
            }
            "--turns-log" => {
                turns_log = Some(PathBuf::from(
                    args.next().expect("--turns-log needs a path"),
                ))
            }
            "--typed-tools" => typed = true,
            // Arguments the `args` tool reports; ignored here.
            _ => {}
        }
    }
    let settings = Settings {
        mode,
        version,
        oversize,
        turns,
        turns_log,
        typed,
    };
    let mut out = Out { tee };
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut line = Vec::new();
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line) {
            Ok(0) => return,
            Ok(_) => {}
            Err(e) => {
                eprintln!("test server: read failed: {e}");
                std::process::exit(2);
            }
        }
        while matches!(line.last(), Some(b'\n' | b'\r')) {
            line.pop();
        }
        let message = match json::parse(&line) {
            Ok(message) => message,
            Err(e) => {
                eprintln!("test server: the client sent bad JSON: {e}");
                std::process::exit(2);
            }
        };
        let method = message
            .get("method")
            .and_then(|m| m.value.as_str())
            .unwrap_or("")
            .to_string();
        let id = message.get("id").and_then(|m| m.value.as_i64());
        let params = message.get("params").map(|m| &m.value);
        match (method.as_str(), id) {
            ("initialize", Some(id)) => handle_initialize(&mut out, id, &settings),
            ("notifications/initialized", None) => {}
            ("tools/list", Some(id)) => handle_list(&mut out, id, params, &line, &settings),
            ("tools/call", Some(id)) => handle_call(&mut out, id, params, &line, &settings),
            (other, _) => {
                eprintln!("test server: unexpected method {other:?}");
                std::process::exit(2);
            }
        }
    }
}
