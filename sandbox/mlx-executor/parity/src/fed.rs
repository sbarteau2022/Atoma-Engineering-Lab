//! The arms A8 and A4 of PR-IEX-1 (ONE_MIND.md §6): a served checkpoint on
//! our executor, as `om-server` serves it, fed the ids the ground G32 chose.
//! It judges nothing and chooses nothing.
//!
//! Provenance: written in this repository for PR-IEX-1 step 3, 2026-12-16.
//! Consumers: scripts/quant/tests/iex_step3_dev.sh, and the reader of PR-IEX-1.
//!
//! Usage:
//!   parity fed <checkpoint dir> <weights digest hex> <PR-MLX-3 case file>
//!          <judged|development file> <ids file> <out dir> <label>
//!          <commit hex> [ignored prefix ...]
//!
//! The ids file is what `reference.py iex-g32` writes, made from the same
//! case file. With a development file the record says so in its first line,
//! and the file may hold none of the thirteen cases. The word `judged` runs
//! the thirteen.
//!
//! Paged read, the case in pieces of one page (the S-2b path), then one step
//! per fed id. Writes `<label>-<case>.f32` (33 rows, little-endian float32)
//! per case and, last, `<label>-fed.txt`.
//!
//! Exit status: 0 when every file is written, 2 on any refusal.

use super::{hex, mlx2, stop, Runner, PAGE_TOKENS};
use om_discover::discover;
use om_engine_sys::engine::{AttnRead, Engine, MlxSettings, MoePath, PoolConfig, TestArm};
use sandbox_mlx_executor_parity_files::{
    fed_run, le_bytes, read_cases, read_development, read_fed, sha256_hex, FED,
};
use std::fmt::Write as _;
use std::path::Path;

fn joined(ids: &[u32]) -> String {
    let words: Vec<String> = ids.iter().map(u32::to_string).collect();
    words.join(" ")
}

pub fn main(args: &[String]) -> ! {
    if args.len() < 8 {
        stop(
            "usage: parity fed <checkpoint dir> <weights digest hex> <PR-MLX-3 case file> \
             <judged|development file> <ids file> <out dir> <label> <commit hex> \
             [ignored prefix ...]",
        );
    }
    let ignored: Vec<String> = args[8..].to_vec();
    if let Some(bad) = ignored
        .iter()
        .find(|p| p.is_empty() || p.starts_with('-') || p.contains(char::is_whitespace))
    {
        stop(&format!("not a tensor name prefix (got={bad:?})"));
    }
    let read = |p: &String| std::fs::read(p).unwrap_or_else(|e| stop(&format!("{p}: {e}")));
    let dir = Path::new(&args[0]);
    let (criterion, judged, judged_sha) = read_cases(&read(&args[2])).unwrap_or_else(|e| stop(&e));
    if criterion.name != "PR-MLX-3" {
        stop("PR-IEX-1 runs the cases of PR-MLX-3");
    }
    let (kind, cases, cases_sha) = if args[3] == "judged" {
        ("judged", judged, judged_sha)
    } else {
        let (c, sha) = read_development(&read(&args[3]), &judged).unwrap_or_else(|e| stop(&e));
        ("development", c, sha)
    };
    let ids_bytes = read(&args[4]);
    let fed = read_fed(&ids_bytes, &cases, &cases_sha).unwrap_or_else(|e| stop(&e));
    let out_dir = Path::new(&args[5]);
    let (label, commit) = (&args[6], &args[7]);
    if label.is_empty() || !label.bytes().all(|b| b.is_ascii_alphanumeric()) {
        stop(&format!("the label is letters and digits (got={label:?})"));
    }
    if !matches!(commit.len(), 40 | 64) || !commit.bytes().all(|b| b"0123456789abcdef".contains(&b))
    {
        stop(&format!(
            "the commit is not a full lowercase hex id (got={commit})"
        ));
    }
    let record = out_dir.join(format!("{label}-fed.txt"));
    if !out_dir.is_dir() || record.exists() {
        stop(&format!(
            "the out dir is missing or holds a run ({})",
            out_dir.display()
        ));
    }

    let ck = discover(dir).unwrap_or_else(|e| stop(&e.to_string()));
    let weights = ck.weights().unwrap_or_else(|e| stop(&e.to_string()));
    let digest = ck.weights_digest().unwrap_or_else(|e| stop(&e.to_string()));
    if hex(&digest) != args[1] {
        stop(&format!(
            "the checkpoint is not the one named (weights_digest={})",
            hex(&digest)
        ));
    }
    let longest = cases.iter().map(|c| c.ids.len()).max().unwrap_or(0) + FED;
    let engine = Engine::mlx(
        &ck.description,
        &weights,
        &MlxSettings {
            attn_read: AttnRead::PagedDecode,
            moe_path: MoePath::DecodeFast,
            profile: false,
            test_arm: TestArm::Off,
            recurrence: Default::default(),
            math: om_engine_sys::engine::Math::Library,
            ignored_prefixes: ignored.clone(),
        },
        dir,
        digest,
        PoolConfig {
            page_tokens: PAGE_TOKENS,
            page_count: (longest as u32).div_ceil(PAGE_TOKENS),
            snapshot_count: 2,
            max_in_flight: 1,
        },
    )
    .unwrap_or_else(|e| stop(&e.to_string()));
    let answer = engine
        .kernel_answer()
        .unwrap_or_else(|e| stop(&e.to_string()));
    let vocab = ck.description.vocab_size as usize;
    let mut run = Runner {
        engine,
        vocab,
        plan_id: 0,
        seq_id: 0,
    };

    let mut text = format!(
        "PR-IEX-1 arm\nkind {kind}\narm {label} activations as-served\nweights_digest {}\n\
         commit {commit}\ncases_sha256 {cases_sha}\nids_sha256 {}\nvocab {vocab}\narch {}\n\
         attn_read paged-decode-served\nignored_prefixes {}\npage_tokens {PAGE_TOKENS}\n\
         kernel_answer {}\n",
        hex(&digest),
        sha256_hex(&ids_bytes),
        mlx2::gpu_architecture(),
        ignored.join(" "),
        hex(&answer),
    );
    for (case, fed) in cases.iter().zip(&fed) {
        let mut seq = run.new_seq(case.ids.len() + FED);
        let out = fed_run(case, fed, vocab, |tokens| {
            mlx2::feed_then_step(&mut run, &mut seq, tokens, mlx2::Feed::Page)
        });
        run.engine
            .end_sequence(seq.id)
            .unwrap_or_else(|e| stop(&e.to_string()));
        seq.free(&mut run.engine);
        let (rows, chose) = out.unwrap_or_else(|e| stop(&e));
        let bytes = le_bytes(&rows);
        let path = out_dir.join(format!("{label}-{}.f32", case.name));
        if path.exists() {
            stop(&format!("{} exists; a run is written once", path.display()));
        }
        std::fs::write(&path, &bytes).unwrap_or_else(|e| stop(&format!("{}: {e}", path.display())));
        let _ = write!(
            text,
            "case {}\nfed32 {}\nchose33 {}\nrows_sha256 {}\nend\n",
            case.name,
            joined(fed),
            joined(&chose),
            sha256_hex(&bytes)
        );
        eprintln!("parity fed: case {} written", case.name);
    }
    std::fs::write(&record, &text).unwrap_or_else(|e| stop(&format!("{}: {e}", record.display())));
    println!("parity fed: wrote {}", record.display());
    std::process::exit(0)
}
