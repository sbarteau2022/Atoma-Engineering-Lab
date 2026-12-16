//! Third mode, for packets K-10 and K-11 (ONE_MIND.md 8.4.7): one sequence
//! through the MLX executor, prompt then one greedy token at a time.
//! It judges nothing. Provenance: ours, written for batch V3, 2026-12-15.
//! Consumers: evidence/m1/bytes/byte_budget.sh (pages), scripts/bench/bus_share.sh (times).
//!
//! Usage: parity decode <checkpoint dir> <weights digest hex> <u32le ids file>
//!        <prompt tokens> <new tokens> <gather-sdpa|paged-decode>
//!        <pages out file|-> <ignored prefix ...>
//! `,content-check` after the attention read turns the engine's content check
//! on (packet SV-7b). `,token-only` asks for no logits; `,overlap` and
//! `,cpu-head=<percent>` are packet K-11's arms, `,scale-table` and
//! `,scale-port` packet K-10's; they ask for none either.
//! `,logits-fnv` asks for the logits under any arm and prints a hash of their
//! bits after each step: a check of exactness, not a timing.
//!
//! stdout: `ready`, then `step <j> <start ns> <end ns> <token>` (the clock is
//! CLOCK_UPTIME_RAW, the one the bus meter stamps with), then `done`. With an
//! out file: every page of the sequence, then its live recurrent snapshot, as
//! the pools hold them, and `pages <n> page_bytes <b> snapshot_bytes <s>`.

use crate::{hex, stop, Runner, Seq, PAGE_TOKENS};
use om_discover::{discover, discover_weights};
use om_engine_sys::engine::{AttnRead, Engine, MlxSettings, MoePath, PoolConfig, TestArm};
use std::io::Write as _;
use std::path::Path;

/// Prompt tokens per step. The scheduler's own chunk (AI-Q2).
const CHUNK: usize = 512;

extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
}

fn now_ns() -> u64 {
    // SAFETY: a libc call with no pointers; 8 is CLOCK_UPTIME_RAW on macOS.
    unsafe { clock_gettime_nsec_np(8) }
}

pub fn main(args: &[String]) -> ! {
    if args.len() < 7 {
        stop("usage: parity decode <checkpoint dir> <digest> <ids.u32> <prompt tokens> <new tokens> <gather-sdpa|paged-decode> <pages out|-> [ignored prefix ...]");
    }
    let dir = Path::new(&args[0]);
    let raw = std::fs::read(&args[2]).unwrap_or_else(|e| stop(&format!("ids: {e}")));
    let number = |s: &str| -> usize {
        s.parse()
            .unwrap_or_else(|_| stop(&format!("not a count ({s})")))
    };
    let (prompt, new) = (number(&args[3]), number(&args[4]));
    if prompt == 0 || new == 0 || raw.len() < 4 * prompt || raw.len() % 4 != 0 {
        stop(&format!(
            "the ids file does not hold the prompt (bytes={}, prompt={prompt})",
            raw.len()
        ));
    }
    let ids: Vec<u32> = raw.as_chunks::<4>().0[..prompt]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let mut words = args[5].split(',');
    let attn = words.next().unwrap_or_default();
    let (mut content_check, mut token_only, mut test_arm) = (false, false, TestArm::Off);
    let mut overlap = false;
    let mut logits_fnv = false;
    for word in words {
        match (word, word.strip_prefix("cpu-head=")) {
            ("content-check", _) => content_check = true,
            ("token-only", _) => token_only = true,
            ("logits-fnv", _) => logits_fnv = true,
            ("overlap", _) => (token_only, overlap) = (true, true),
            ("scale-table", _) => (token_only, test_arm) = (true, TestArm::ScaleTable),
            ("scale-port", _) => (token_only, test_arm) = (true, TestArm::ScalePort),
            (_, Some(p)) => {
                let p = p
                    .parse()
                    .unwrap_or_else(|_| stop(&format!("not a percentage ({p})")));
                (token_only, test_arm) = (true, TestArm::CpuHead(p));
            }
            _ => stop(&format!("unknown arm (got={word})")),
        }
    }
    let attn_read = match attn {
        "gather-sdpa" => AttnRead::GatherSdpa,
        "paged-decode" => AttnRead::PagedDecode,
        other => stop(&format!("unknown attention read (got={other})")),
    };
    let ck = discover(dir).unwrap_or_else(|e| stop(&e.to_string()));
    let weights = discover_weights(dir).unwrap_or_else(|e| stop(&e.to_string()));
    let digest = ck.weights_digest().unwrap_or_else(|e| stop(&e.to_string()));
    if hex(&digest) != args[1] {
        stop(&format!(
            "the checkpoint is not the one named (weights_digest={})",
            hex(&digest)
        ));
    }
    let settings = MlxSettings {
        attn_read,
        moe_path: MoePath::DecodeFast,
        profile: false,
        test_arm,
        ignored_prefixes: args[7..].to_vec(),
    };
    let pool = PoolConfig {
        page_tokens: PAGE_TOKENS,
        page_count: ((prompt + new) as u32).div_ceil(PAGE_TOKENS),
        snapshot_count: 2,
        max_in_flight: 1,
    };
    let mut engine = Engine::mlx(&ck.description, &weights, &settings, dir, digest, pool)
        .unwrap_or_else(|e| stop(&e.to_string()));
    engine
        .set_overlap(overlap)
        .unwrap_or_else(|e| stop(&e.to_string()));
    if content_check {
        engine
            .set_content_check(true)
            .unwrap_or_else(|e| stop(&e.to_string()));
    }
    let mut run = Runner {
        engine,
        vocab: ck.description.vocab_size as usize,
        plan_id: 0,
        seq_id: 0,
    };
    let mut seq: Seq = run.new_seq(prompt + new);
    let mut token = 0;
    for part in ids.chunks(CHUNK) {
        (_, token) = run.step(&mut seq, part).unwrap_or_else(|e| stop(&e));
    }
    println!("ready");
    let _ = std::io::stdout().flush();
    let mut lines = String::new();
    for j in 0..new {
        let t0 = now_ns();
        let fed = token;
        let mut fnv = 0xcbf2_9ce4_8422_2325_u64;
        token = if token_only && !logits_fnv {
            run.step_token(&mut seq, fed).unwrap_or_else(|e| stop(&e))
        } else {
            let (logits, token) = run.step(&mut seq, &[fed]).unwrap_or_else(|e| stop(&e));
            if logits_fnv {
                for v in &logits {
                    fnv = (fnv ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
                }
            }
            token
        };
        lines.push_str(&format!("step {j} {t0} {} {token}\n", now_ns()));
        if logits_fnv {
            lines.push_str(&format!("logits {j} {fnv:016x}\n"));
        }
    }
    print!("{lines}");
    if args[6] != "-" {
        let mut out = std::fs::File::create_new(&args[6])
            .unwrap_or_else(|e| stop(&format!("pages out: {e}")));
        let mut page_bytes = 0;
        for &p in &seq.pages {
            let b = run
                .engine
                .read_page(p)
                .unwrap_or_else(|e| stop(&e.to_string()));
            page_bytes = b.len();
            out.write_all(&b)
                .unwrap_or_else(|e| stop(&format!("pages out: {e}")));
        }
        let s = run
            .engine
            .read_snapshot(seq.snaps[seq.flip])
            .unwrap_or_else(|e| stop(&e.to_string()));
        out.write_all(&s)
            .unwrap_or_else(|e| stop(&format!("pages out: {e}")));
        println!(
            "pages {} page_bytes {page_bytes} snapshot_bytes {}",
            seq.pages.len(),
            s.len()
        );
    }
    println!("done");
    seq.free(&mut run.engine);
    std::process::exit(0)
}
