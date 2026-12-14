//! Our side of PR-MLX-2 (ONE_MIND.md §6): the MLX executor, reached through
//! the engine, free-running. This mode computes no gate; the judge is
//! `scripts/verify/pr_mlx2.py`, whose head names every file written here.
//!
//! Usage:
//!   parity mlx2 <checkpoint dir> <weights digest hex> <cases file> <out dir>
//!          <label> <gather-sdpa|paged-decode> <commit hex> [--only <case>]
//!          [ignored prefix ...]
//!
//! The ignored prefixes are the tensor name prefixes the executor is told not
//! to load (the checkpoints of PR-MLX-1 and PR-MLX-2 carry a vision tower; the
//! runs state `vision_tower.`). They are written into the text file.
//!
//! Per case: one step over the whole case, then 32 single-token steps. Ours
//! chooses each next id greedily: the id the engine returns, which must attain
//! the maximum of the row it was chosen from. Row 0 is the last position of
//! the case; row j is the position after ours fed the j-th id it chose.
//!
//! Then p1-64 and chat-b02 are stepped together, both in every plan, each on
//! its own ids, and their rows are written as the JOINT files.
//!
//! `--only <case>` runs that one case and no joint run, into a directory the
//! judge refuses (its text file is named `<label>-ours.partial.txt`). It is
//! for proving the path end to end, not for a result.
//!
//! The text file carries one line the judge does not compare, `arch <text>`:
//! MLX's GPU architecture string, which with the shape is all the paged
//! kernel's selection reads (review part 4).
//!
//! Exit status: 0 when every file is written, 2 on any refusal. A refusal
//! writes no `<label>-ours.txt`.

use super::{hex, stop, Runner, FED, PAGE_TOKENS};
use om_discover::{discover, discover_weights};
use om_engine_sys::engine::{AttnRead, Engine, MlxSettings, MoePath, PoolConfig, StepPlan};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// The nine cases, in the order the judge requires.
const CASES: [&str; 9] = [
    "chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c",
];
/// The two cases stepped together, in the order the judge reads them.
const JOINT: [&str; 2] = ["p1-64", "chat-b02"];
const ROWS: usize = FED + 1;

struct Case {
    name: String,
    ids: Vec<u32>,
}

/// The case file as `pr_mlx2.py cases` writes it: a first line, two source
/// digests, then `case <name>` / `ids <n> <id ...>` / `end`, nine times.
fn read_cases(path: &Path) -> (Vec<Case>, String) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        stop(&format!(
            "cannot read the case file ({}: {e})",
            path.display()
        ))
    });
    let sha = hex(&Sha256::digest(&bytes));
    let text = String::from_utf8(bytes).unwrap_or_else(|_| stop("the case file is not UTF-8"));
    let mut lines = text.lines();
    if lines.next() != Some("PR-MLX-2 cases") {
        stop("the case file does not start with `PR-MLX-2 cases`");
    }
    let mut cases: Vec<Case> = Vec::new();
    let mut open: Option<String> = None;
    for line in lines {
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match (head, open.as_deref()) {
            ("case", None) => open = Some(rest.to_string()),
            ("case", Some(name)) => stop(&format!("case file: case {name} has no end")),
            ("ids", Some(name)) => {
                let mut words = rest.split_whitespace();
                let n: usize = words
                    .next()
                    .and_then(|w| w.parse().ok())
                    .unwrap_or_else(|| stop(&format!("case file: case {name} states no id count")));
                let ids: Vec<u32> = words
                    .map(|w| {
                        w.parse().unwrap_or_else(|_| {
                            stop(&format!("case file: case {name} holds a non-number ({w})"))
                        })
                    })
                    .collect();
                if ids.len() != n || n == 0 {
                    stop(&format!(
                        "case file: case {name} states {n} ids and holds {}",
                        ids.len()
                    ));
                }
                if cases.iter().any(|c| c.name == name) {
                    stop(&format!("case file: case {name} is repeated"));
                }
                cases.push(Case {
                    name: name.to_string(),
                    ids,
                });
            }
            ("end", Some(name)) => {
                if cases.last().map(|c| c.name.as_str()) != Some(name) {
                    stop(&format!("case file: case {name} holds no ids"));
                }
                open = None;
            }
            ("end", None) => stop("case file: end without case"),
            _ => {}
        }
    }
    if let Some(name) = open {
        stop(&format!("case file: case {name} has no end"));
    }
    let names: Vec<&str> = cases.iter().map(|c| c.name.as_str()).collect();
    if names != CASES {
        stop(&format!(
            "the case file does not hold the nine cases in order (got={names:?})"
        ));
    }
    (cases, sha)
}

/// The engine's token must attain the maximum of the row it returned, and
/// every logit must be finite.
fn check_row(row: &[f32], token: u32, vocab: usize, site: &str) {
    if let Some(i) = row.iter().position(|v| !v.is_finite()) {
        stop(&format!("a logit is not finite ({site}, id={i})"));
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if token as usize >= vocab || row[token as usize] != max {
        stop(&format!(
            "the engine's greedy token does not attain the maximum of the logits it returned \
             ({site}, token={token})"
        ));
    }
}

extern "C" {
    /// `native/gpu_architecture.cpp`: MLX's GPU architecture string.
    fn om_parity_gpu_architecture(out: *mut std::ffi::c_char, cap: u64) -> i64;
}

/// The string the executor's paged-kernel selection reads, asked of MLX in
/// this process. Refuses when MLX names none.
fn gpu_architecture() -> String {
    let mut buf = [0u8; 256];
    // SAFETY: the callee writes at most `cap` bytes into `buf`, which lives
    // for the call, and reports how many it wrote.
    let n = unsafe { om_parity_gpu_architecture(buf.as_mut_ptr().cast(), buf.len() as u64) };
    let Ok(len) = usize::try_from(n) else {
        stop(&format!(
            "MLX names no GPU architecture string for this process (status={n})"
        ))
    };
    match std::str::from_utf8(&buf[..len]) {
        Ok(text) if !text.is_empty() && !text.contains(char::is_whitespace) => text.to_string(),
        _ => stop("MLX's GPU architecture string is empty, not UTF-8 or holds a space"),
    }
}

fn ids_text(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

fn le_bytes(rows: &[f32]) -> Vec<u8> {
    rows.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// One case alone: 33 rows and the 32 ids ours fed.
fn solo(run: &mut Runner, case: &Case) -> (Vec<f32>, Vec<u32>) {
    let mut seq = run.new_seq(case.ids.len() + FED);
    let mut rows = Vec::with_capacity(ROWS * run.vocab);
    let mut fed = Vec::with_capacity(FED);
    let mut next: Vec<u32> = case.ids.clone();
    for row in 0..ROWS {
        let site = format!("case={}, row={row}", case.name);
        let (logits, token) = run
            .step(&mut seq, &next)
            .unwrap_or_else(|e| stop(&format!("the engine refused a step ({site}): {e}")));
        check_row(&logits, token, run.vocab, &site);
        rows.extend_from_slice(&logits);
        if row < FED {
            fed.push(token);
        }
        next = vec![token];
    }
    seq.free(&mut run.engine);
    (rows, fed)
}

/// Two cases in every plan, each on its own ids: 33 rows and 32 ids for each.
fn joint(run: &mut Runner, a: &Case, b: &Case) -> [(Vec<f32>, Vec<u32>); 2] {
    let vocab = run.vocab;
    let mut seqs = [
        run.new_seq(a.ids.len() + FED),
        run.new_seq(b.ids.len() + FED),
    ];
    let names = [a.name.as_str(), b.name.as_str()];
    let mut next = [a.ids.clone(), b.ids.clone()];
    let mut out = [
        (Vec::with_capacity(ROWS * vocab), Vec::with_capacity(FED)),
        (Vec::with_capacity(ROWS * vocab), Vec::with_capacity(FED)),
    ];
    for row in 0..ROWS {
        run.plan_id += 1;
        let plan = StepPlan {
            plan_id: run.plan_id,
            seqs: vec![seqs[0].plan(&next[0]), seqs[1].plan(&next[1])],
        };
        let step = run
            .engine
            .run(&plan)
            .unwrap_or_else(|e| stop(&format!("the engine refused a joint step (row={row}): {e}")));
        if step.logits.len() != 2 * vocab
            || step.seqs.len() != 2
            || step.seqs.iter().any(|s| s.tokens.len() != 1)
        {
            stop(&format!(
                "a joint step returned another shape (row={row}, logits={}, seqs={})",
                step.logits.len(),
                step.seqs.len()
            ));
        }
        for i in 0..2 {
            let logits = &step.logits[i * vocab..(i + 1) * vocab];
            let token = step.seqs[i].tokens[0];
            check_row(
                logits,
                token,
                vocab,
                &format!("joint case={}, row={row}", names[i]),
            );
            out[i].0.extend_from_slice(logits);
            if row < FED {
                out[i].1.push(token);
            }
            seqs[i].advance(next[i].len());
            next[i] = vec![token];
        }
    }
    let [sa, sb] = seqs;
    sa.free(&mut run.engine);
    sb.free(&mut run.engine);
    out
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes)
        .unwrap_or_else(|e| stop(&format!("cannot write {}: {e}", path.display())));
}

pub fn main(args: &[String]) -> ! {
    const USAGE: &str = "usage: parity mlx2 <checkpoint dir> <weights digest hex> <cases file> \
                         <out dir> <label> <gather-sdpa|paged-decode> <commit hex> [--only <case>] \
                         [ignored prefix ...]";
    if args.len() < 7 || (args.get(7).map(String::as_str) == Some("--only") && args.len() < 9) {
        stop(USAGE);
    }
    let has_only = args.get(7).map(String::as_str) == Some("--only");
    let ignored: Vec<String> = args[if has_only { 9 } else { 7 }..].to_vec();
    if let Some(bad) = ignored
        .iter()
        .find(|p| p.is_empty() || p.starts_with('-') || p.contains(char::is_whitespace))
    {
        stop(&format!(
            "an ignored prefix is empty, starts with `-` or holds a space (got={bad:?})"
        ));
    }
    let dir = PathBuf::from(&args[0]);
    let want_digest = &args[1];
    let (cases, cases_sha) = read_cases(Path::new(&args[2]));
    let out_dir = PathBuf::from(&args[3]);
    let label = &args[4];
    let attn_read = match args[5].as_str() {
        "gather-sdpa" => AttnRead::GatherSdpa,
        "paged-decode" => AttnRead::PagedDecode,
        other => stop(&format!("unknown attention read (got={other})")),
    };
    let commit = &args[6];
    if !(commit.len() == 40 || commit.len() == 64)
        || !commit
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        stop(&format!(
            "the commit is not a full lowercase hex id (got={commit})"
        ));
    }
    let only = args.get(8).filter(|_| has_only).map(|name| {
        if !CASES.contains(&name.as_str()) {
            stop(&format!("--only names no case (got={name})"));
        }
        name.as_str()
    });
    if !out_dir.is_dir() {
        stop(&format!(
            "the out dir does not exist ({})",
            out_dir.display()
        ));
    }
    let text_path = out_dir.join(match only {
        None => format!("{label}-ours.txt"),
        Some(_) => format!("{label}-ours.partial.txt"),
    });
    if text_path.exists() {
        stop(&format!(
            "the out dir already holds a run ({}); a run is written once",
            text_path.display()
        ));
    }

    let ck = discover(&dir).unwrap_or_else(|e| stop(&e.to_string()));
    let weights = discover_weights(&dir).unwrap_or_else(|e| stop(&e.to_string()));
    let digest = ck.weights_digest().unwrap_or_else(|e| stop(&e.to_string()));
    if &hex(&digest) != want_digest {
        stop(&format!(
            "the checkpoint is not the one named (weights_digest={}, named={want_digest})",
            hex(&digest)
        ));
    }
    let vocab = ck.description.vocab_size as usize;
    let arch = gpu_architecture();
    let longest = cases.iter().map(|c| c.ids.len() + FED).max().unwrap_or(0);
    let per_seq = (longest as u32).div_ceil(PAGE_TOKENS);
    let settings = MlxSettings {
        attn_read,
        moe_path: MoePath::DecodeFast,
        profile: false,
        ignored_prefixes: ignored.clone(),
    };
    let engine = Engine::mlx(
        &ck.description,
        &weights,
        &settings,
        &dir,
        digest,
        PoolConfig {
            page_tokens: PAGE_TOKENS,
            page_count: 2 * per_seq,
            snapshot_count: 4,
            max_in_flight: 1,
        },
    )
    .unwrap_or_else(|e| stop(&e.to_string()));
    let mut run = Runner {
        engine,
        vocab,
        plan_id: 0,
        seq_id: 0,
    };

    let mut text = String::new();
    let _ = writeln!(text, "PR-MLX-2 ours");
    let _ = writeln!(text, "checkpoint_label {label}");
    let _ = writeln!(text, "weights_digest {}", hex(&digest));
    let _ = writeln!(text, "setting {}", attn_read.name());
    let _ = writeln!(text, "commit {commit}");
    let _ = writeln!(text, "cases_sha256 {cases_sha}");
    let _ = writeln!(text, "vocab {vocab}");
    let _ = writeln!(text, "arch {arch}");
    let _ = writeln!(
        text,
        "ignored_prefixes {}",
        if ignored.is_empty() {
            "none".to_string()
        } else {
            ignored.join(" ")
        }
    );
    let _ = writeln!(text, "moe_path decode-fast");
    let _ = writeln!(text, "page_tokens {PAGE_TOKENS}");
    for case in cases.iter().filter(|c| only.is_none_or(|n| n == c.name)) {
        let (rows, fed) = solo(&mut run, case);
        let raw = le_bytes(&rows);
        write(
            &out_dir.join(format!("{label}-{}.OURS.f32", case.name)),
            &raw,
        );
        let _ = writeln!(text, "case {}", case.name);
        let _ = writeln!(text, "fed32 {}", ids_text(&fed));
        let _ = writeln!(text, "OURS_sha256 {}", hex(&Sha256::digest(&raw)));
        let _ = writeln!(text, "end");
        eprintln!("parity mlx2: case {} written", case.name);
    }
    if only.is_none() {
        let find = |n: &str| {
            cases
                .iter()
                .find(|c| c.name == n)
                .unwrap_or_else(|| stop("a joint case is missing"))
        };
        let both = joint(&mut run, find(JOINT[0]), find(JOINT[1]));
        for (name, (rows, _)) in JOINT.iter().zip(&both) {
            let raw = le_bytes(rows);
            write(&out_dir.join(format!("{label}-{name}.JOINT.f32")), &raw);
            let _ = writeln!(
                text,
                "joint {name} JOINT_sha256 {}",
                hex(&Sha256::digest(&raw))
            );
        }
        eprintln!("parity mlx2: joint run written");
    }
    write(&text_path, text.as_bytes());
    println!("parity mlx2: wrote {}", text_path.display());
    std::process::exit(0)
}
