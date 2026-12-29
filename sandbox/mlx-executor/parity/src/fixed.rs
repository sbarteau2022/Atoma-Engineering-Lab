//! Mode `parity fixed` (packet FX-5a, ONE_MIND 3.4.5.5): the PR-MLX-3 cases
//! through the engine created with `Math::Fixed`, free-running.
//!
//!   parity fixed <checkpoint dir> <weights digest hex> <cases file> <out file>
//!          <commit hex> [ignored tensor prefix...]
//!
//! For each case: the ids in one plan (the fixed step runs them one token at
//! a time), then 32 steps each fed the token before it. The out file holds,
//! per case, the 33 tokens, an FNV-1a hash of the bytes of every page of the
//! sequence and one of its live snapshot, as the pools hold them (fixed-point
//! words). The file names no device, time or path: two runs of one commit on
//! one checkpoint are equal byte for byte exactly when their tokens, K/V
//! bytes and state bytes are, whatever the hardware. No logits: under
//! `Math::Fixed` they are exact integer rows and `emit_logits` is refused.

use super::{hex, stop, Runner, FED, PAGE_TOKENS};
use om_discover::discover;
use om_engine_sys::engine::{AttnRead, Engine, Math, MlxSettings, MoePath, PoolConfig, TestArm};
use sandbox_mlx_executor_parity_files::read_cases;
use std::fmt::Write as _;
use std::path::PathBuf;

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h = (*h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
    }
}

pub(crate) fn main(args: &[String]) -> ! {
    const USAGE: &str = "usage: parity fixed <checkpoint dir> <weights digest hex> <cases file> \
                         <out file> <commit hex> [ignored tensor prefix...]";
    if args.len() < 5 {
        stop(USAGE);
    }
    let dir = PathBuf::from(&args[0]);
    let case_bytes = std::fs::read(&args[2])
        .unwrap_or_else(|e| stop(&format!("cannot read the case file ({}: {e})", args[2])));
    let (criterion, cases, cases_sha) = read_cases(&case_bytes).unwrap_or_else(|e| stop(&e));
    let out_path = PathBuf::from(&args[3]);
    if out_path.exists() {
        stop(&format!(
            "the out file exists ({}); a run is written once",
            out_path.display()
        ));
    }
    let commit = &args[4];
    if !(commit.len() == 40 || commit.len() == 64)
        || !commit
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        stop(&format!(
            "the commit is not a full lowercase hex id (got={commit})"
        ));
    }
    let ignored: Vec<String> = args[5..].to_vec();
    let ck = discover(&dir).unwrap_or_else(|e| stop(&e.to_string()));
    let weights = ck.weights().unwrap_or_else(|e| stop(&e.to_string()));
    let digest = ck.weights_digest().unwrap_or_else(|e| stop(&e.to_string()));
    if hex(&digest) != args[1] {
        stop(&format!(
            "the checkpoint is not the one named (weights_digest={}, named={})",
            hex(&digest),
            args[1]
        ));
    }
    let longest = cases.iter().map(|c| c.ids.len() + FED).max().unwrap_or(0);
    let settings = MlxSettings {
        attn_read: AttnRead::PagedDecode,
        moe_path: MoePath::DecodeFast,
        profile: false,
        test_arm: TestArm::Off,
        recurrence: Default::default(),
        math: Math::Fixed,
        ignored_prefixes: ignored.clone(),
    };
    let mut engine = Engine::mlx(
        &ck.description,
        &weights,
        &settings,
        &dir,
        digest,
        PoolConfig {
            page_tokens: PAGE_TOKENS,
            page_count: (longest as u32).div_ceil(PAGE_TOKENS),
            snapshot_count: 2,
            max_in_flight: 1,
        },
    )
    .unwrap_or_else(|e| stop(&e.to_string()));
    engine
        .set_overlap(false)
        .unwrap_or_else(|e| stop(&e.to_string()));
    let mut run = Runner {
        engine,
        vocab: ck.description.vocab_size as usize,
        plan_id: 0,
        seq_id: 0,
    };
    let mut text = format!(
        "parity fixed\ncriterion {}\nweights_digest {}\ncommit {commit}\ncases_sha256 {cases_sha}\n\
         page_tokens {PAGE_TOKENS}\nfed {FED}\nignored_prefixes {}\n",
        criterion.name,
        hex(&digest),
        ignored.join(" ")
    );
    for case in &cases {
        let mut seq = run.new_seq(case.ids.len() + FED);
        let mut tokens = Vec::with_capacity(FED + 1);
        let mut token = run
            .step_tokens(&mut seq, &case.ids)
            .unwrap_or_else(|e| stop(&e));
        tokens.push(token);
        for _ in 0..FED {
            token = run.step_token(&mut seq, token).unwrap_or_else(|e| stop(&e));
            tokens.push(token);
        }
        let (mut kv, mut pages_len) = (0xcbf2_9ce4_8422_2325_u64, 0usize);
        for page in &seq.pages {
            let bytes = run
                .engine
                .read_page(*page)
                .unwrap_or_else(|e| stop(&e.to_string()));
            pages_len += bytes.len();
            fnv(&mut kv, &bytes);
        }
        let state = run
            .engine
            .read_snapshot(seq.snaps[seq.flip])
            .unwrap_or_else(|e| stop(&e.to_string()));
        let mut st = 0xcbf2_9ce4_8422_2325_u64;
        fnv(&mut st, &state);
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        let _ = writeln!(
            text,
            "case {}\ntokens {}\nkv_bytes {pages_len} kv_fnv {kv:016x}\nstate_bytes {} state_fnv {st:016x}\nend",
            case.name,
            ids.join(" "),
            state.len()
        );
        seq.free(&mut run.engine);
        eprintln!("parity fixed: case {} done", case.name);
    }
    std::fs::write(&out_path, text)
        .unwrap_or_else(|e| stop(&format!("cannot write {} ({e})", out_path.display())));
    println!("parity fixed: wrote {}", out_path.display());
    std::process::exit(0)
}
