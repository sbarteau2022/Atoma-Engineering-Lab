//! Packet S-2's acceptance, on the `om-server` binary with real weights
//! (`mlx` feature; ONE_MIND.md §8.4.7).
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders of R-030. With a variable unset its test prints `not run` and
//! checks nothing. `OM_S2_REPORT` names a directory that gets a report
//! and the raw replies of each checkpoint (read by `scripts/verify/s2_accept.py`);
//! unset, the report goes to stdout only. `OM_S2_PIECE` is passed as
//! `--piece-tokens` (packet PIECE-SERVE); unset, the server's default.
//!
//! The prompts are passages of the committed PR-MLX-3 texts
//! (`evidence/m1/mlx3/held-out/*.u32`), tokenized there by the checkpoint's
//! own tokenizer, at lengths on both sides of every page boundary they cross.
//!
//! What it proves: a reply's tokens do not depend on what else is running. It
//! does not prove the tokens are right; that is R-030, whose own greedy tokens
//! are compared here as well. The inter-token gaps are this process's clock at
//! the client, a record and not a speed claim.
//!
//! Provenance: written in this repository (2026-12-15, packet S-2).

mod common;

use common::process::*;
use common::Dir;
use om_sched::log::DecisionLog;
use om_sched::record::Decision;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write as _};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const REQUESTS: usize = 100;
const NEW_TOKENS: u32 = 24;
const CONTEXT: u32 = 2048;
/// Between two arrivals of the concurrent phases: shorter than one reply, so
/// requests arrive while others are being generated.
const ARRIVAL: Duration = Duration::from_millis(40);

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn passage(name: &str) -> Vec<u32> {
    let path = repo().join(format!("evidence/m1/mlx3/held-out/{name}.u32"));
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// 100 different passages, 5 to 449 tokens long.
fn prompts() -> Vec<Vec<u32>> {
    const LENGTHS: [usize; 10] = [5, 63, 64, 65, 100, 128, 129, 200, 321, 449];
    let texts = [passage("held-c"), passage("held-d")];
    let out: Vec<Vec<u32>> = (0..REQUESTS)
        .map(|i| {
            let (text, n) = (&texts[i % 2], LENGTHS[(i / 2) % 10]);
            let at = (i * 29) % (text.len() - n);
            text[at..at + n].to_vec()
        })
        .collect();
    let distinct: std::collections::BTreeSet<_> = out.iter().collect();
    assert_eq!(distinct.len(), REQUESTS, "the prompts are all different");
    out
}

/// The report, printed as it is written so that a failure keeps what came
/// before it.
struct Report(String);

impl std::fmt::Write for Report {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        print!("{s}");
        self.0.push_str(s);
        Ok(())
    }
}

/// `kind name n n n ...`, one line of the raw file.
fn raw_line(raw: &mut String, kind: &str, name: impl std::fmt::Display, v: &[u32]) {
    write!(raw, "{kind} {name}").unwrap();
    for n in v {
        write!(raw, " {n}").unwrap();
    }
    raw.push('\n');
}

/// A streamed reply: each token with the time it reached the client.
struct Stream {
    reader: BufReader<TcpStream>,
    tokens: Vec<u32>,
    times: Vec<Instant>,
    end: Option<Value>,
}

impl Stream {
    fn open(addr: SocketAddr, prompt: &[u32], new: u32) -> Stream {
        let body = json!({"prompt_tokens": prompt, "max_new_tokens": new, "stream": true});
        let body = body.to_string();
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
        write!(
            s,
            "POST /v1/generate HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        Stream {
            reader: BufReader::new(s),
            tokens: Vec::new(),
            times: Vec::new(),
            end: None,
        }
    }

    /// Reads until `n` tokens are in or the stream has ended.
    fn read(&mut self, n: usize) {
        let mut event = String::new();
        while self.tokens.len() < n && self.end.is_none() {
            let mut line = String::new();
            let got = self.reader.read_line(&mut line).unwrap();
            assert!(got > 0, "the connection closed before the end event");
            let line = line.trim_end();
            assert!(
                !line.starts_with("HTTP/1.1") || line.ends_with("200 OK"),
                "{line}"
            );
            if let Some(name) = line.strip_prefix("event: ") {
                event = name.to_string();
            } else if let Some(data) = line.strip_prefix("data: ") {
                let v: Value = serde_json::from_str(data).unwrap();
                match event.as_str() {
                    "token" => {
                        for t in v["t"].as_array().unwrap() {
                            self.tokens.push(t.as_u64().unwrap() as u32);
                            self.times.push(Instant::now());
                        }
                    }
                    "done" => self.end = Some(v),
                    other => panic!("event {other}: {v}"),
                }
            }
        }
    }

    fn finish(mut self) -> Stream {
        self.read(usize::MAX);
        self
    }
}

fn ask(addr: SocketAddr, prompt: &[u32], new: u32) -> Vec<u32> {
    let s = Stream::open(addr, prompt, new).finish();
    let end = s.end.unwrap();
    assert_eq!(end["reason"], "length");
    assert_eq!(s.tokens.len(), new as usize);
    s.tokens
}

/// Every prompt at its own time, `ARRIVAL` apart, in `order`.
fn together(addr: SocketAddr, prompts: &[Vec<u32>], order: &[usize]) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); prompts.len()];
    std::thread::scope(|scope| {
        let started: Vec<_> = order
            .iter()
            .map(|&i| {
                std::thread::sleep(ARRIVAL);
                (i, scope.spawn(move || ask(addr, &prompts[i], NEW_TOKENS)))
            })
            .collect();
        for (i, t) in started {
            out[i] = t.join().unwrap();
        }
    });
    out
}

fn chat(addr: SocketAddr, question: &str) -> String {
    let body = json!({
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 32,
        "temperature": 0,
    });
    let (status, _, body) = http(addr, "POST", "/v1/chat/completions", &body.to_string());
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    v["choices"][0]["message"].to_string()
}

fn digest(replies: &[Vec<u32>]) -> String {
    let mut h = Sha256::new();
    for r in replies {
        h.update((r.len() as u32).to_le_bytes());
        for t in r {
            h.update(t.to_le_bytes());
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Milliseconds between one token and the next, over the pairs whose later
/// token came in `[from, to)`. Times are the microseconds the raw file keeps,
/// so the report can be derived from that file.
fn gaps(times: &[i64], from: i64, to: i64) -> Vec<f64> {
    times
        .windows(2)
        .filter(|w| w[1] >= from && w[1] < to)
        .map(|w| (w[1] - w[0]) as f64 / 1e3)
        .collect()
}

fn median_and_max(mut g: Vec<f64>) -> (f64, f64) {
    assert!(!g.is_empty());
    g.sort_by(f64::total_cmp);
    (g[g.len() / 2], g[g.len() - 1])
}

/// R-030's 13 cases with the 32 greedy tokens its float32-judged run produced.
fn r030_cases(bits: &str) -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let read = |path: String| std::fs::read_to_string(repo().join(&path)).expect(&path);
    let numbers = |line: &str, skip: usize| -> Vec<u32> {
        line.split(' ')
            .skip(skip)
            .map(|n| n.parse().unwrap())
            .collect()
    };
    let mut prompts = Vec::new();
    let mut name = String::new();
    for line in read("evidence/m1/mlx3/cases-mlx3.txt".into()).lines() {
        if let Some(n) = line.strip_prefix("case ") {
            name = n.to_string();
        } else if line.starts_with("ids ") {
            prompts.push((name.clone(), numbers(line, 2)));
        }
    }
    let ours = read(format!(
        "evidence/m1/mlx3/run/paged-decode/{bits}-ours-A.txt"
    ));
    prompts
        .into_iter()
        .map(|(name, ids)| {
            let fed = ours
                .lines()
                .skip_while(|l| *l != format!("case {name}"))
                .find_map(|l| l.strip_prefix("fed32 "))
                .unwrap_or_else(|| panic!("no fed32 line for {name}"));
            (name, ids, numbers(fed, 0))
        })
        .collect()
}

fn acceptance(variable: &str, bits: &str) {
    let Some(model) = std::env::var_os(variable) else {
        println!("not run ({variable} unset)");
        return;
    };
    let model = model.to_str().unwrap().to_string();
    let width = std::env::var("OM_S2_WIDTH").unwrap_or_else(|_| "4".to_string());
    let piece_asked = std::env::var("OM_S2_PIECE").ok();
    let mut report = Report(String::new());
    writeln!(report, "S-2 acceptance, {bits}, width {width}").unwrap();
    // What the verdict is taken from: every prompt and reply, and the token
    // times of the long-prompt phase in microseconds.
    let mut raw = String::new();
    let run_dir = Dir::new("s2-run");
    let run_path = run_dir.0.to_str().unwrap();
    let listen = format!("127.0.0.1:{}", free_port());
    let context = CONTEXT.to_string();
    let mut args = vec![
        "--engine",
        "mlx",
        "--model",
        model.as_str(),
        "--tokenizer-dir",
        model.as_str(),
        "--run-dir",
        run_path,
        "--listen",
        listen.as_str(),
        "--context",
        context.as_str(),
        "--max-running",
        width.as_str(),
    ];
    if let Some(v) = &piece_asked {
        args.extend(["--piece-tokens", v.as_str()]);
    }
    let mut srv = Server::start(&args);
    let listening = srv.wait_for("listening on");
    let addr = listen_addr(&listening);
    // Packet B1-FACTS: the page size is the one the server attached with, read
    // from its own start line, and each fact is printed with its source.
    let page: usize = listening
        .split("page_tokens=")
        .nth(1)
        .and_then(|t| t.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|n| n.parse().ok())
        .expect("page_tokens on the listening line");
    let width_line = srv.wait_for("om-server: attached with max_running=");
    assert!(
        width_line.contains(&format!(
            "max_running={width} (source: operator: --max-running)"
        )),
        "{width_line}"
    );
    // Packet PIECE-SERVE: how long a prefill piece is, as the server says;
    // `page` is one page a piece.
    let piece_line = srv.wait_for("om-server: attached with piece_tokens=");
    let piece: usize = match piece_line
        .split("piece_tokens=")
        .nth(1)
        .and_then(|t| t.split(' ').next())
    {
        Some("page") => page,
        Some(n) => n.parse().expect("a count of tokens"),
        None => panic!("{piece_line}"),
    };
    // A prompt with no spans is one span, so its pieces also end at its last
    // page edge: it is read in one step when it is at most a page, or a whole
    // number of pages no longer than a piece.
    let one_step = |n: usize| n <= page || (n <= piece && n.is_multiple_of(page));
    writeln!(
        report,
        "prefill piece: {piece} tokens, pages of {page} ({})",
        piece_line.trim_start_matches("om-server: attached with ")
    )
    .unwrap();

    // 1. Each prompt served alone, then all of them twice with arrivals in the
    // middle of other replies, the second time in the opposite order.
    let prompts = prompts();
    let solo: Vec<_> = prompts.iter().map(|p| ask(addr, p, NEW_TOKENS)).collect();
    for (i, (p, r)) in prompts.iter().zip(&solo).enumerate() {
        raw_line(&mut raw, "prompt", i, p);
        raw_line(&mut raw, "solo", i, r);
    }
    let forward: Vec<usize> = (0..prompts.len()).collect();
    let backward: Vec<usize> = forward.iter().rev().copied().collect();
    for (what, order) in [("first", &forward), ("second", &backward)] {
        let got = together(addr, &prompts, order);
        for (i, r) in got.iter().enumerate() {
            raw_line(&mut raw, what, i, r);
        }
        let differ: Vec<usize> = (0..solo.len()).filter(|&i| got[i] != solo[i]).collect();
        writeln!(
            report,
            "{what} concurrent pass: {} of {} replies equal the same prompt alone; replies sha256 {}",
            solo.len() - differ.len(),
            solo.len(),
            digest(&got)
        )
        .unwrap();
        assert!(
            differ.is_empty(),
            "{what} pass: replies {differ:?} differ from solo"
        );
    }
    writeln!(report, "solo replies sha256 {}", digest(&solo)).unwrap();

    // 2. The tokens R-030 judged, from prompts it prefilled in one step.
    let cases = r030_cases(bits);
    let mut agree = 0;
    for (name, ids, fed) in &cases {
        let got = ask(addr, ids, fed.len() as u32);
        raw_line(&mut raw, "r030", name, &got);
        let same = got.iter().zip(fed).take_while(|(a, b)| a == b).count();
        agree += usize::from(same == fed.len());
        if same != fed.len() {
            writeln!(
                report,
                "R-030 case {name}: first {same} of {} tokens equal",
                fed.len()
            )
            .unwrap();
            // One prefill step, as R-030 had it: then nothing differs, the bits included.
            assert!(
                !one_step(ids.len()),
                "R-030 case {name} fits one prefill step and its reply still differs"
            );
        }
    }
    writeln!(
        report,
        "R-030 cases with the same 32 greedy tokens: {agree} of {}",
        cases.len()
    )
    .unwrap();

    // 3. Text in, text out, alone and at once.
    let questions = [
        "What is a page table?",
        "Name three uses of a hash chain.",
        "Why is the sky blue?",
        "Write one sentence about the sea.",
    ];
    let alone: Vec<String> = questions.iter().map(|q| chat(addr, q)).collect();
    let at_once: Vec<String> = std::thread::scope(|s| {
        let t: Vec<_> = questions
            .iter()
            .map(|q| s.spawn(move || chat(addr, q)))
            .collect();
        t.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(at_once, alone, "chat replies at once and alone");
    writeln!(report, "chat replies equal alone and at once: 4 of 4").unwrap();

    // 4. A 1,024-token prompt arriving while streams are running.
    let long = passage("held-d");
    assert_eq!(long.len(), 1024);
    let streams = [&prompts[12], &prompts[13], &prompts[8]];
    let (before, after) = (40usize, 160u32);
    let want: Vec<_> = streams.iter().map(|p| ask(addr, p, after)).collect();
    let long_want = ask(addr, &long, 8);
    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let running: Vec<_> = streams
            .iter()
            .map(|p| {
                let ready = ready_tx.clone();
                scope.spawn(move || {
                    let mut s = Stream::open(addr, p, after);
                    s.read(before);
                    ready.send(()).unwrap();
                    s.finish()
                })
            })
            .collect();
        for _ in 0..streams.len() {
            ready_rx.recv().unwrap();
        }
        let sent = Instant::now();
        let long_reply = Stream::open(addr, &long, 8).finish();
        let first = long_reply.times[0];
        let micros = |t: &Instant| t.saturating_duration_since(sent).as_micros() as u32;
        raw_line(&mut raw, "long", "first-token-us", &[micros(&first)]);
        assert_eq!(long_reply.tokens, long_want, "the long prompt's reply");
        writeln!(
            report,
            "1,024-token prompt sent with {} streams running: first token after {:.0} ms",
            streams.len(),
            (first - sent).as_secs_f64() * 1e3
        )
        .unwrap();
        for (i, s) in running.into_iter().enumerate() {
            let s = s.join().unwrap();
            assert_eq!(s.tokens, want[i], "stream {i}");
            // Times before the long prompt was sent are counted back from it.
            let before: Vec<u32> = s
                .times
                .iter()
                .filter(|t| **t < sent)
                .map(|t| (sent - *t).as_micros() as u32)
                .collect();
            let after: Vec<u32> = s.times.iter().filter(|t| **t >= sent).map(micros).collect();
            raw_line(&mut raw, "stream-before-us", i, &before);
            raw_line(&mut raw, "stream-after-us", i, &after);
            let times: Vec<i64> = before
                .iter()
                .map(|t| -i64::from(*t))
                .chain(after.iter().map(|t| i64::from(*t)))
                .collect();
            let (m0, x0) = median_and_max(gaps(&times, times[0], 0));
            let during = gaps(&times, 0, i64::from(micros(&first)));
            let n = during.len();
            // 1,024 tokens are a whole number of pages, so 1,024 / piece
            // pieces (16 of a page of 64, 2 of 512) and as many steps, and
            // every running stream is in each.
            let steps = long.len().div_ceil(piece);
            assert!(
                (steps.saturating_sub(1)..=steps + 2).contains(&n),
                "stream {i} had {n} tokens during the prefill of {steps} pieces"
            );
            let (m1, x1) = median_and_max(during);
            writeln!(
                report,
                "stream {i}: gap before: median {m0:.1} ms, longest {x0:.1} ms; during the prefill: {n} tokens, median {m1:.1} ms, longest {x1:.1} ms"
            )
            .unwrap();
        }
    });

    // 5. A client that leaves takes nothing with it, and a request longer than
    // its share is refused.
    let mut gone = Stream::open(addr, &prompts[18], 400);
    gone.read(5);
    drop(gone);
    assert_eq!(ask(addr, &prompts[18], NEW_TOKENS), solo[18]);
    let body = json!({"prompt_tokens": long, "max_new_tokens": CONTEXT}).to_string();
    let (status, _, body) = http(addr, "POST", "/v1/generate", &body);
    assert_eq!(status, "HTTP/1.1 400 Bad Request", "{body}");
    let (_, headers, body) = http(addr, "GET", "/v1/engine", "");
    let engine: Value = serde_json::from_str(&body).unwrap();
    let engine = &engine["engine"];
    assert_eq!(engine["kind"], "mlx");
    assert_eq!(engine["proven_by"], "R-030");
    assert!(!headers.to_lowercase().contains("x-om-engine"));
    for k in ["cancel_refusals", "pump_faults", "lost_faults"] {
        assert_eq!(engine[k], 0, "{k}");
    }

    // 6. The run record, replayed on a fresh engine.
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    let find = |needle: &str| -> String {
        let l = lines.iter().find(|l| l.contains(needle));
        l.unwrap_or_else(|| panic!("no {needle:?} in {lines:#?}"))
            .clone()
    };
    let manifest = find("manifest digest ");
    let manifest = manifest.rsplit(' ').next().unwrap();
    writeln!(report, "{}", find("om-server: run: ")).unwrap();
    // Packet S-7b: the replies served alone went through the overlapped step.
    let ahead = find("om-server: steps enqueued ahead: overlap=on ");
    assert!(!ahead.contains(" used=0 "), "{ahead}");
    writeln!(report, "{ahead}").unwrap();
    // Packet S-7c: the overlapping replies went through shared passes.
    let shared = find("om-server: several sequences in one pass: ");
    assert!(!shared.contains(" passes=0 "), "{shared}");
    writeln!(report, "{shared}").unwrap();
    writeln!(report, "{}", plans(&run_dir.0, &width)).unwrap();
    let verify = |engine: &str, digest: &str| {
        run(&[
            "verify-run",
            "--engine",
            engine,
            "--run-dir",
            run_path,
            "--manifest-digest",
            digest,
            "--model",
            &model,
        ])
    };
    let (code, out, err) = verify("mlx", manifest);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("run verified"), "{out}");
    let counts = out.lines().find(|l| l.contains("plans_rerun=")).unwrap();
    writeln!(report, "verify-run: verified;{counts}").unwrap();

    // The other engine cannot stand in for this one.
    let (code, _, err) = verify("reference", manifest);
    assert_ne!(code, 0, "{err}");

    if let Some(dir) = std::env::var_os("OM_S2_REPORT") {
        for (name, text) in [("report", &report.0), ("raw", &raw)] {
            let path = Path::new(&dir).join(format!("{bits}-{name}.txt"));
            std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
    }
}

/// What the decision log says the steps were, and the properties a reply's
/// independence of the load rests on.
fn plans(run_dir: &Path, width: &str) -> String {
    let manifest = std::fs::read(run_dir.join(om_drive::run::FILE_MANIFEST)).unwrap();
    let manifest = om_drive::run::RunManifest::decode(&manifest).unwrap();
    let raw = std::fs::read(run_dir.join(om_drive::run::FILE_DECISIONS)).unwrap();
    let log = DecisionLog::decode_verified(&raw, manifest.heads.decision).unwrap();
    let (mut steps, mut joint, mut mixed, mut widest, mut largest) = (0, 0, 0, 0, 0);
    for r in log.receipts() {
        match &r.body().decision {
            Decision::Planned {
                entries, tokens, ..
            } => {
                steps += 1;
                joint += usize::from(entries.len() > 1);
                let prefill = entries.iter().any(|e| e.query_len > 1);
                let decode = entries.iter().any(|e| e.query_len == 1);
                mixed += usize::from(prefill && decode);
                widest = widest.max(entries.len());
                largest = largest.max(*tokens);
            }
            Decision::Preempted { .. } | Decision::Skipped { .. } => {
                panic!("a sequence was preempted or left out: {:?}", r.body())
            }
            _ => {}
        }
    }
    assert_eq!(widest.to_string(), width, "the widest step");
    assert!(mixed > 0, "prefill and decode share steps");
    format!("steps {steps}; with two or more sequences {joint}; with both prefill and decode {mixed}; widest {widest} sequences; largest {largest} tokens")
}

#[test]
fn the_8bit_checkpoint_serves_100_overlapping_requests_as_it_serves_each_alone() {
    acceptance("OM_MLX_MODEL_8BIT", "8bit");
}

#[test]
fn the_4bit_checkpoint_serves_100_overlapping_requests_as_it_serves_each_alone() {
    acceptance("OM_MLX_MODEL_4BIT", "4bit");
}

/// The real checkpoint with one byte of one tensor changed, in a copy of the
/// folder: a file-system clone, so the copy takes no room of its own.
#[test]
fn a_checkpoint_without_a_passing_row_is_refused_by_the_hole() {
    let Some(model) = std::env::var_os("OM_MLX_MODEL_4BIT") else {
        println!("not run (OM_MLX_MODEL_4BIT unset)");
        return;
    };
    let copy = Dir::new("s2-unproven");
    for entry in std::fs::read_dir(&model).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            std::fs::copy(entry.path(), copy.file(entry.file_name().to_str().unwrap())).unwrap();
        }
    }
    let shard = std::fs::read_dir(&copy.0)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .unwrap();
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&shard)
        .unwrap();
    let mut last = [0u8; 1];
    f.seek(SeekFrom::End(-1)).unwrap();
    f.read_exact(&mut last).unwrap();
    f.seek(SeekFrom::End(-1)).unwrap();
    f.write_all(&[last[0] ^ 1]).unwrap();
    drop(f);
    let run_dir = Dir::new("s2-unproven-run");
    let (code, _, err) = run(&[
        "--engine",
        "mlx",
        "--model",
        copy.0.to_str().unwrap(),
        "--run-dir",
        run_dir.0.to_str().unwrap(),
        "--listen",
        "127.0.0.1:0",
    ]);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.contains("H-ENGINE-01") && err.contains("no passing PR-MLX-3 row"),
        "{err}"
    );
    assert!(!err.contains("listening on"), "{err}");
}
