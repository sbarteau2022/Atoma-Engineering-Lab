//! Our side of PR-MLX-2 and PR-MLX-3 (ONE_MIND.md §6): the MLX executor, reached through
//! the engine, free-running. This mode computes no gate. The case file's first
//! line names the criterion; the judges are `scripts/verify/pr_mlx2.py`, whose
//! head names every file written here, and `scripts/verify/pr_mlx3_judge.py`.
//!
//! Usage:
//!   parity mlx2 <checkpoint dir> <weights digest hex> <cases file> <out dir>
//!          <label> <gather-sdpa|paged-decode|paged-decode-served|paged-decode-512|paged-decode-512-turns|paged-decode-256|paged-decode-256-turns|paged-decode-256-one|paged-decode-256-turns-one> <commit hex>
//!          [--only <case>]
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
//! `paged-decode-served` (packet S-2b) is the paged read with the case fed as
//! `om-server` feeds a prompt: om-sched's `take` gives a recurrent model one
//! page of tokens a step, then what is left. Row 0 is still the last position
//! of the case. The pieces before the last ask for no logits.
//!
//! `paged-decode-512` and `paged-decode-512-turns` (packet PIECE-SCHED) feed
//! the case as om-sched would with `piece_tokens` = 512, by its own function
//! (`om_dag::next_turn_cut`): the first with the case as one span, the second
//! with a turn ending at every 300th id, so that pieces of other lengths come
//! up too (a case of 1,024 ids ends its pieces at 256, 512, 576, 896, 1,024).
//!
//! Then p1-64 and chat-b02 are stepped together, both in every plan, each on
//! its own ids, and their rows are written as the JOINT files.
//!
//! `--only <case>` runs that one case and no joint run, into a directory the
//! judge refuses (its text file is named `<label>-ours.partial.txt`). It is
//! for proving the path end to end, not for a result.
//!
//! The text file carries four lines after the judge's seven header lines
//! that the judge reads and compares with nothing: `arch <text>` (MLX's GPU
//! architecture string, which with the shape is all the paged kernel's
//! selection reads, review part 4), `ignored_prefixes`, `moe_path` and
//! `page_tokens`.
//!
//! The case file reader, the two decode loops and every file written live in
//! `files/` (crate `sandbox-mlx-executor-parity-files`), which needs no MLX and
//! is tested on any machine (review part 6). This file joins them to the
//! engine.
//!
//! Exit status: 0 when every file is written, 2 on any refusal. A refusal
//! writes no `<label>-ours.txt`.

use super::{hex, stop, Runner, Seq, PAGE_TOKENS};
use om_dag::{next_turn_cut, turn_edges};
use om_discover::discover;
use om_engine_sys::engine::{
    AttnRead, Engine, MlxSettings, MoePath, PoolConfig, Recurrence, StepPlan,
};
use om_ir::text::{Span, SpanKind};
use sandbox_mlx_executor_parity_files::{
    free_run, joint_run, read_cases, Case, Head, Rows, Run, FED, JOINT,
};
use std::ffi::c_char;
use std::path::PathBuf;

// The PR-MLX-1 mode and this one count the same 32 fed ids.
const _: () = assert!(super::FED == FED);

extern "C" {
    /// `native/gpu_architecture.cpp`: MLX's GPU architecture string.
    fn om_parity_gpu_architecture(out: *mut c_char, cap: u64) -> i64;
    /// `native/gpu_architecture.cpp`: MLX's peak memory and its reset.
    fn om_parity_peak_memory() -> u64;
    fn om_parity_reset_peak_memory();
}

/// MLX's peak memory in bytes since the last reset, in this process (the
/// engine shares the library). Refuses when MLX threw.
pub(crate) fn peak_memory() -> u64 {
    // SAFETY: a call with no arguments that catches every exception.
    let n = unsafe { om_parity_peak_memory() };
    if n == u64::MAX {
        stop("MLX's peak memory call threw");
    }
    n
}

/// Resets MLX's peak memory to the memory in use now.
pub(crate) fn reset_peak_memory() {
    // SAFETY: a call with no arguments that catches every exception.
    unsafe { om_parity_reset_peak_memory() }
}

/// The string the executor's paged-kernel selection reads, asked of MLX in
/// this process. Refuses when MLX names none.
pub(crate) fn gpu_architecture() -> String {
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

fn pieces(piece: u32, turn: usize) -> Feed {
    Feed::Pieces { piece, turn }
}

/// How a case reaches the engine.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Feed {
    /// In one step.
    Whole,
    /// In `om-server`'s pieces of one page.
    Page,
    /// In the pieces of `piece_tokens` = `piece`, a turn ending at every
    /// `turn`-th id and at the end.
    Pieces { piece: u32, turn: usize },
}

impl Feed {
    /// Where the pieces of `total` ids end.
    fn ends(self, total: usize) -> Vec<usize> {
        let n = u32::try_from(total).unwrap_or_else(|_| stop("a case is too long"));
        let (chunk, edges) = match self {
            Feed::Whole => return vec![total],
            Feed::Page => (PAGE_TOKENS, Vec::new()),
            Feed::Pieces { piece, turn } => {
                let spans: Vec<Span> = (0..total)
                    .step_by(turn)
                    .map(|start| Span {
                        kind: SpanKind::UserTurn,
                        start: start as u32,
                        end: start.saturating_add(turn).min(total) as u32,
                    })
                    .collect();
                (piece, turn_edges(&spans, PAGE_TOKENS))
            }
        };
        let (mut at, mut ends) = (0, Vec::new());
        while at < n {
            at = next_turn_cut(at, n, chunk, &edges);
            ends.push(at as usize);
        }
        ends
    }
}

/// The tokens to the engine in the pieces of `feed`: the last piece's logits
/// and token. A decode step is one id, which every plan leaves whole.
pub(crate) fn feed_then_step(
    run: &mut Runner,
    seq: &mut Seq,
    tokens: &[u32],
    feed: Feed,
) -> Result<(Vec<f32>, u32), String> {
    let (mut at, mut ends) = (0, feed.ends(tokens.len()));
    ends.pop();
    for end in ends {
        run.feed(seq, &tokens[at..end])?;
        at = end;
    }
    run.step(seq, &tokens[at..])
}

/// One case alone, free-running through the engine: 33 rows and the 32 ids
/// ours fed (`free_run` holds the loop and its checks).
fn solo(run: &mut Runner, case: &Case, feed: Feed) -> Rows {
    let mut seq = run.new_seq(case.ids.len() + FED);
    let out = free_run(case, run.vocab, |tokens| {
        feed_then_step(run, &mut seq, tokens, feed)
    });
    // The step's own refusal first: a failed run can leave its ticket's pages pinned, and the free would then
    // report the pin instead of the cause.
    let out = out.unwrap_or_else(|e| stop(&e));
    seq.free(&mut run.engine);
    out
}

/// The two cases of gate 7, both in every plan, each on its own ids
/// (`joint_run` holds the loop and its checks).
fn joint(run: &mut Runner, a: &Case, b: &Case) -> [Rows; 2] {
    let vocab = run.vocab;
    let mut seqs = [
        run.new_seq(a.ids.len() + FED),
        run.new_seq(b.ids.len() + FED),
    ];
    let out = joint_run(a, b, vocab, |next| {
        run.plan_id += 1;
        let plan = StepPlan {
            plan_id: run.plan_id,
            seqs: vec![seqs[0].plan(next[0]), seqs[1].plan(next[1])],
        };
        let step = run.engine.run(&plan).map_err(|e| e.to_string())?;
        if step.logits.len() != 2 * vocab
            || step.seqs.len() != 2
            || step.seqs.iter().any(|s| s.tokens.len() != 1)
        {
            return Err(format!(
                "a joint step returned another shape (logits={}, seqs={})",
                step.logits.len(),
                step.seqs.len()
            ));
        }
        seqs[0].advance(next[0].len());
        seqs[1].advance(next[1].len());
        Ok([
            (step.logits[..vocab].to_vec(), step.seqs[0].tokens[0]),
            (step.logits[vocab..].to_vec(), step.seqs[1].tokens[0]),
        ])
    });
    let out = out.unwrap_or_else(|e| stop(&e)); // the cause before the free (as `solo`)
    let [sa, sb] = seqs;
    sa.free(&mut run.engine);
    sb.free(&mut run.engine);
    out
}

pub fn main(args: &[String]) -> ! {
    const USAGE: &str = "usage: parity mlx2 <checkpoint dir> <weights digest hex> <cases file> \
                         <out dir> <label> <gather-sdpa|paged-decode|paged-decode-served|paged-decode-512|paged-decode-512-turns|paged-decode-256|paged-decode-256-turns|paged-decode-256-one|paged-decode-256-turns-one> <commit hex> \
                         [--only <case>] \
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
    let case_bytes = std::fs::read(&args[2])
        .unwrap_or_else(|e| stop(&format!("cannot read the case file ({}: {e})", args[2])));
    let (criterion, cases, cases_sha) = read_cases(&case_bytes).unwrap_or_else(|e| stop(&e));
    let out_dir = PathBuf::from(&args[3]);
    let label = &args[4];
    let (attn_read, feed) = match args[5].as_str() {
        "gather-sdpa" => (AttnRead::GatherSdpa, Feed::Whole),
        "paged-decode" => (AttnRead::PagedDecode, Feed::Whole),
        "paged-decode-served" => (AttnRead::PagedDecode, Feed::Page),
        "paged-decode-512" => (AttnRead::PagedDecode, pieces(512, usize::MAX)),
        "paged-decode-512-turns" => (AttnRead::PagedDecode, pieces(512, 300)),
        // Packet PIECE-256: the same two feeds at the piece the owner named for the default.
        "paged-decode-256" => (AttnRead::PagedDecode, pieces(256, usize::MAX)),
        "paged-decode-256-turns" => (AttnRead::PagedDecode, pieces(256, 300)),
        // Packet GDN-ONE: the served feeds with the one-token recurrence kernel.
        "paged-decode-256-one" => (AttnRead::PagedDecode, pieces(256, usize::MAX)),
        "paged-decode-256-turns-one" => (AttnRead::PagedDecode, pieces(256, 300)),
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
        if !criterion.cases.contains(&name.as_str()) {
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
    let early = out_dir.join(match only {
        None => format!("{label}-ours.txt"),
        Some(_) => format!("{label}-ours.partial.txt"),
    });
    if early.exists() {
        stop(&format!(
            "the out dir already holds a run ({}); a run is written once",
            early.display()
        ));
    }

    let ck = discover(&dir).unwrap_or_else(|e| stop(&e.to_string()));
    let weights = ck.weights().unwrap_or_else(|e| stop(&e.to_string()));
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
        test_arm: om_engine_sys::engine::TestArm::Off,
        recurrence: if args[5].ends_with("-one") {
            Recurrence::OneToken
        } else {
            Recurrence::Library
        },
        math: om_engine_sys::engine::Math::Library,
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
    // What a proof row pins (H-KERNEL-PIN-01).
    let answer = engine
        .kernel_answer()
        .unwrap_or_else(|e| stop(&e.to_string()));
    eprintln!("parity mlx2: kernel_answer={}", hex(&answer));
    let mut run = Runner {
        engine,
        vocab,
        plan_id: 0,
        seq_id: 0,
    };

    let digest_hex = hex(&digest);
    let head = Head {
        criterion,
        label,
        weights_digest: &digest_hex,
        setting: &args[5],
        commit,
        cases_sha256: &cases_sha,
        vocab,
        arch: &arch,
        ignored_prefixes: &ignored,
        moe_path: "decode-fast",
        page_tokens: PAGE_TOKENS,
    };
    let mut out = Run::new(&out_dir, &head, only.is_some()).unwrap_or_else(|e| stop(&e));
    for case in cases.iter().filter(|c| only.is_none_or(|n| n == c.name)) {
        let (rows, fed) = solo(&mut run, case, feed);
        out.case(&case.name, &rows, &fed)
            .unwrap_or_else(|e| stop(&e));
        eprintln!(
            "parity mlx2: case {} written, pieces end at {:?}",
            case.name,
            feed.ends(case.ids.len())
        );
    }
    if only.is_none() {
        let find = |n: &str| {
            cases
                .iter()
                .find(|c| c.name == n)
                .unwrap_or_else(|| stop("a joint case is missing"))
        };
        // Both fit in one page, so the served schedule feeds them whole too.
        let pair = [find(JOINT[0]), find(JOINT[1])];
        if pair.iter().any(|c| feed.ends(c.ids.len()).len() != 1) {
            stop("a joint case is longer than one served piece");
        }
        let both = joint(&mut run, pair[0], pair[1]);
        for (name, (rows, _)) in JOINT.iter().zip(&both) {
            out.joint(name, rows).unwrap_or_else(|e| stop(&e));
        }
        eprintln!("parity mlx2: joint run written");
    }
    let (text_path, same) = out.finish().unwrap_or_else(|e| stop(&e));
    for (name, same) in same {
        eprintln!(
            "parity mlx2: joint {name} {} its solo rows (gate 7 is the judge's)",
            if same {
                "is bit-identical to"
            } else {
                "DIFFERS from"
            }
        );
    }
    println!("parity mlx2: wrote {}", text_path.display());
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::Feed;

    #[test]
    fn a_case_is_cut_as_its_setting_says() {
        let (plain, turns) = (super::pieces(512, usize::MAX), super::pieces(512, 300));
        let (half, half_turns) = (super::pieces(256, usize::MAX), super::pieces(256, 300));
        assert_eq!(half.ends(1024), [256, 512, 768, 1024]);
        assert_eq!(half.ends(1000), [256, 512, 768, 960, 1000]);
        assert_eq!(half_turns.ends(1024), [256, 512, 576, 768, 896, 1024]);
        assert_eq!(Feed::Whole.ends(1024), [1024]);
        assert_eq!(Feed::Page.ends(130), [64, 128, 130]);
        assert_eq!(plain.ends(1024), [512, 1024]);
        assert_eq!(plain.ends(1000), [512, 960, 1000]);
        assert_eq!(turns.ends(1024), [256, 512, 576, 896, 1024]);
        assert_eq!(turns.ends(512), [256, 512]);
        // A decode step, and the two joint cases: one piece.
        for feed in [Feed::Page, plain, turns, half, half_turns] {
            for n in [1, 13, 64] {
                assert_eq!(feed.ends(n), [n]);
            }
        }
    }
}
