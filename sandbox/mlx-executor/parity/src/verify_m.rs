//! The runner of PR-VERIFY-M-1 (ONE_MIND.md §6, packet U-1): M rows of one
//! sequence in one pass beside M single steps, and what a rejected draft
//! leaves behind. One process is one checkpoint and one run (A or B). It
//! judges nothing; `scripts/bench/verify_m_read.py` does, from the files.
//!
//! Provenance: written in this repository for packet U-1, 2026-12-16.
//! Consumers: scripts/bench/verify_m_sitting.sh, scripts/bench/verify_m_dev.sh.
//!
//! Usage:
//!   parity verify-m <checkpoint dir> <weights digest hex> <PR-MLX-3 case file>
//!          <out dir> <label> <A|B> <commit hex> [--dev <development file>]
//!          [ignored prefix ...]
//!
//! With `--dev` the texts come from the development file, which may hold none
//! of the thirteen cases, and the record says so in its first line.
//!
//! The record, `<out dir>/<label>-<run>.txt` (written whole at the end):
//!
//!   <head lines>
//!   text <case> <P>
//!   prefill <mode> <case> pieces <n,..> id <t_P> K <sha> R <sha>
//!   solo <mode> <case> <i> id <id_i> K <sha> R <sha>
//!   verify <mode> <case> <s> <M> <full|k> accepted <n> ids <n,..> K <sha> R <sha>
//!          tail <same|changed> then <ids of the single steps after it, or ->
//!   logits <file name> <rows> <sha256>
//!   overlap enqueued <n> used <n> dropped <n>   (the served engine's)
//!   end <number of verify lines>
//!
//! `mode` is `logits` (logits asked for, no overlap) or `served` (none asked
//! for, the GPU picks the id, the overlapped step on). K is over the K/V bytes
//! of the live positions: page by page, attention layer by attention layer, K
//! rows then V rows. R is over the whole snapshot. `tail` compares every other
//! byte of the sequence's pages before and after the pass; no property of the
//! gate reads it.
//!
//! Logits files, little-endian float32, beside the record:
//!   <case>.solo.f32             the row after the prefill, then L_0 to L_31
//!   <case>.s<s>.M<M>.full.f32   the pass's M rows, then the one step more
//!   <case>.s<s>.M<M>.k<k>.f32   the M - k - 1 single steps after a rejection
//!
//! Exit status: 0 when every file is written, 2 on any refusal.

use super::{hex, mlx2, stop, Runner, Seq, PAGE_TOKENS};
use om_discover::discover;
use om_engine_sys::engine::{
    AttnRead, Engine, MlxSettings, MoePath, PageId, PoolConfig, StepPlan, TestArm,
};
use om_engine_sys::raw::layer_desc;
use om_engine_sys::sha256::sha256_parts;
use sandbox_mlx_executor_parity_files::{
    check_row, le_bytes, read_cases, read_development, Case, FED,
};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const WIDTHS: [usize; 4] = [2, 4, 8, 16];
/// The case with the late start, and the length it has.
const LATE: &str = "held-a";
const LATE_DEV: &str = "dev-late";
const LATE_P: usize = 34;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Logits,
    Served,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Logits => "logits",
            Mode::Served => "served",
        }
    }
}

/// Byte ranges of one page that hold position `t` (0 to 63), K then V of each
/// attention layer. `KvLayout::offset` of `native/rt/rt_internal.h`.
struct PageMap {
    /// Per attention layer: where it starts, and the bytes of one position.
    layers: Vec<(usize, usize)>,
    page_bytes: usize,
}

impl PageMap {
    fn new(ck: &om_engine_ir::model::ModelDescription, page_bytes: u64, elem: usize) -> PageMap {
        let mut layers = Vec::new();
        let mut at = 0;
        for (i, l) in ck.layers.iter().enumerate() {
            let d = layer_desc(i, l).unwrap_or_else(|e| stop(&e.to_string()));
            if d.kv_heads == 0 {
                continue;
            }
            if d.kv_source >= 0 {
                stop(&format!("layer {i} shares another layer's K/V"));
            }
            let row = (d.kv_heads * d.head_dim) as usize * elem;
            layers.push((at, row));
            at += 2 * PAGE_TOKENS as usize * row;
        }
        if at as u64 != page_bytes {
            stop(&format!(
                "the page layout is not the engine's (mine={at}, engine={page_bytes})"
            ));
        }
        PageMap {
            layers,
            page_bytes: at,
        }
    }

    /// Adds the bytes of the first `live` positions of `page` to `live_to`,
    /// the others to `rest_to`.
    fn split<'a>(
        &self,
        page: &'a [u8],
        live: usize,
        live_to: &mut Vec<&'a [u8]>,
        rest_to: &mut Vec<&'a [u8]>,
    ) {
        assert_eq!(page.len(), self.page_bytes);
        let p = PAGE_TOKENS as usize;
        for &(base, row) in &self.layers {
            for block in [base, base + p * row] {
                live_to.push(&page[block..block + live * row]);
                rest_to.push(&page[block + live * row..block + p * row]);
            }
        }
    }
}

/// On the CPU's SHA instructions: a run hashes some 100 GB.
fn sha(parts: &[&[u8]]) -> String {
    let d = sha256_parts(parts).unwrap_or_else(|| stop("no system SHA-256 on this machine"));
    hex(&d)
}

/// What a sequence's live state hashes to.
struct State {
    k: String,
    r: String,
    tail: String,
}

/// The bytes a verify arm starts from.
struct Start {
    ctx: usize,
    pages: Vec<Vec<u8>>,
    snapshot: Vec<u8>,
}

/// What one mode's single steps of one text gave.
struct Solo {
    /// The id the prefill chose, then the 32 ids of the steps.
    chosen: Vec<u32>,
    /// Filled for the steps some verify arm starts after, in `starts` order.
    starts: Vec<(usize, Start)>,
}

struct Out {
    dir: PathBuf,
    text: String,
    verifies: usize,
}

impl Out {
    fn line(&mut self, l: &str) {
        self.text.push_str(l);
        self.text.push('\n');
    }

    fn logits(&mut self, name: &str, rows: &[f32], vocab: usize) {
        let bytes = le_bytes(rows);
        let path = self.dir.join(name);
        if path.exists() {
            stop(&format!("{} exists; a run is written once", path.display()));
        }
        std::fs::write(&path, &bytes).unwrap_or_else(|e| stop(&format!("{}: {e}", path.display())));
        self.line(&format!(
            "logits {name} {} {}",
            rows.len() / vocab,
            sha(&[&bytes])
        ));
    }
}

fn joined(ids: &[u32]) -> String {
    let words: Vec<String> = ids.iter().map(u32::to_string).collect();
    if words.is_empty() {
        "-".into()
    } else {
        words.join(",")
    }
}

struct Bench {
    run: Runner,
    map: PageMap,
    out: Out,
}

impl Bench {
    fn state(&mut self, seq: &Seq) -> State {
        let p = PAGE_TOKENS as usize;
        let pages: Vec<Vec<u8>> = seq.pages.iter().map(|g| self.page(*g)).collect();
        let (mut live, mut rest) = (Vec::new(), Vec::new());
        for (i, page) in pages.iter().enumerate() {
            let n = (seq.ctx as usize).saturating_sub(i * p).min(p);
            self.map.split(page, n, &mut live, &mut rest);
        }
        State {
            k: sha(&live),
            r: sha(&[&self.snapshot(seq)]),
            tail: sha(&rest),
        }
    }

    fn page(&mut self, page: PageId) -> Vec<u8> {
        self.run
            .engine
            .read_page(page)
            .unwrap_or_else(|e| stop(&e.to_string()))
    }

    fn snapshot(&mut self, seq: &Seq) -> Vec<u8> {
        self.run
            .engine
            .read_snapshot(seq.snaps[seq.flip])
            .unwrap_or_else(|e| stop(&e.to_string()))
    }

    fn keep(&mut self, seq: &Seq) -> Start {
        let ctx = seq.ctx as usize;
        let pages = seq.pages[..ctx.div_ceil(PAGE_TOKENS as usize)]
            .iter()
            .map(|p| self.page(*p))
            .collect();
        Start {
            ctx,
            pages,
            snapshot: self.snapshot(seq),
        }
    }

    /// One single step. In `Served` the row is empty.
    fn step(&mut self, seq: &mut Seq, mode: Mode, token: u32) -> (Vec<f32>, u32) {
        match mode {
            Mode::Logits => self.run.step(seq, &[token]),
            Mode::Served => self.run.step_token(seq, token).map(|id| (Vec::new(), id)),
        }
        .unwrap_or_else(|e| stop(&e))
    }

    fn end(&mut self, seq: Seq) {
        self.run
            .engine
            .end_sequence(seq.id)
            .unwrap_or_else(|e| stop(&e.to_string()));
        seq.free(&mut self.run.engine);
    }

    /// The prompt in the server's pieces, then 32 single steps.
    fn solo(&mut self, case: &Case, mode: Mode, starts: &[usize]) -> Solo {
        let vocab = self.run.vocab;
        let mut seq = self.run.new_seq(case.ids.len() + FED);
        let pieces: Vec<&[u32]> = case.ids.chunks(PAGE_TOKENS as usize).collect();
        let (last, before) = pieces
            .split_last()
            .unwrap_or_else(|| stop("a text holds no ids"));
        for piece in before {
            self.run.feed(&mut seq, piece).unwrap_or_else(|e| stop(&e));
        }
        let (mut rows, first) = match mode {
            Mode::Logits => self.run.step(&mut seq, last),
            Mode::Served => self
                .run
                .step_tokens(&mut seq, last)
                .map(|id| (Vec::new(), id)),
        }
        .unwrap_or_else(|e| stop(&e));
        let mut chosen = vec![first];
        let lens: Vec<u32> = pieces.iter().map(|p| p.len() as u32).collect();
        let st = self.state(&seq);
        self.out.line(&format!(
            "prefill {} {} pieces {} id {first} K {} R {}",
            mode.name(),
            case.name,
            joined(&lens),
            st.k,
            st.r
        ));
        let mut kept = Vec::new();
        for i in 0..FED {
            if starts.contains(&i) {
                kept.push((i, self.keep(&seq)));
            }
            let (row, id) = self.step(&mut seq, mode, chosen[i]);
            if mode == Mode::Logits {
                check_row(&row, id, vocab, &format!("{} step {i}", case.name))
                    .unwrap_or_else(|e| stop(&e));
                rows.extend_from_slice(&row);
            }
            chosen.push(id);
            let st = self.state(&seq);
            self.out.line(&format!(
                "solo {} {} {i} id {id} K {} R {}",
                mode.name(),
                case.name,
                st.k,
                st.r
            ));
        }
        self.end(seq);
        if mode == Mode::Logits {
            self.out
                .logits(&format!("{}.solo.f32", case.name), &rows, vocab);
        }
        Solo {
            chosen,
            starts: kept,
        }
    }

    /// A sequence of its own, in fresh pages and a fresh snapshot that hold
    /// the bytes solo had at its start.
    fn restored(&mut self, start: &Start, room: usize) -> Seq {
        let mut seq = self.run.new_seq(start.ctx + room);
        let e = &mut self.run.engine;
        for (page, bytes) in seq.pages.iter().zip(&start.pages) {
            e.write_page(*page, bytes)
                .unwrap_or_else(|e| stop(&e.to_string()));
        }
        e.write_snapshot(seq.snaps[0], &start.snapshot)
            .unwrap_or_else(|e| stop(&e.to_string()));
        seq.ctx = start.ctx as u32;
        seq.has_state = true;
        seq
    }

    /// One verify arm: `k` is the changed draft index, `None` the full accept.
    /// `chosen[j]` is the id step `j` consumes (solo's).
    fn verify(
        &mut self,
        case: &Case,
        mode: Mode,
        (s, start): (usize, &Start),
        chosen: &[u32],
        m: usize,
        k: Option<usize>,
    ) {
        let vocab = self.run.vocab;
        let mut draft = chosen[s + 1..s + m].to_vec();
        if let Some(k) = k {
            draft[k] = (draft[k] + 1) % vocab as u32;
        }
        let mut seq = self.restored(start, m + 1);
        // The tail as it is before the pass, over the positions the pass may
        // commit: a full accept takes m, a rejection at k takes k + 1.
        let ctx = seq.ctx;
        seq.ctx = ctx + k.map_or(m, |k| k + 1) as u32;
        let before = self.state(&seq).tail;
        seq.ctx = ctx;
        self.run.plan_id += 1;
        let mut s_plan = seq.plan(&[chosen[s]]);
        s_plan.pages = seq.pages[..(ctx as usize + m).div_ceil(PAGE_TOKENS as usize)].to_vec();
        s_plan.emit_logits = mode == Mode::Logits;
        let plan = StepPlan {
            plan_id: self.run.plan_id,
            seqs: vec![s_plan],
        };
        let report = self
            .run
            .engine
            .run_drafted(&plan, &draft)
            .unwrap_or_else(|e| stop(&e.to_string()));
        let what = k.map_or("full".to_string(), |k| k.to_string());
        let site = format!("{} {} s={s} M={m} k={what}", mode.name(), case.name);
        if report.status != 0 || report.seqs.len() != 1 {
            stop(&format!(
                "the engine failed a verify pass ({site}, status={}, message={:?})",
                report.status, report.failure
            ));
        }
        let got = &report.seqs[0];
        if got.tokens.len() != got.accepted_drafts as usize + 1 {
            stop(&format!(
                "a verify pass gave {} ids for {} accepted drafts ({site})",
                got.tokens.len(),
                got.accepted_drafts
            ));
        }
        seq.advance(got.tokens.len());
        let st = self.state(&seq);
        // Then single steps, fed solo's ids whatever the pass gave.
        let next = s + k.map_or(m, |k| k + 1);
        let steps = k.map_or(1, |k| m - k - 1);
        let mut rows = if k.is_none() {
            report.logits
        } else {
            Vec::new()
        };
        let mut then = Vec::new();
        for &token in &chosen[next..next + steps] {
            let (row, id) = self.step(&mut seq, mode, token);
            rows.extend_from_slice(&row);
            then.push(id);
        }
        self.out.verifies += 1;
        self.out.line(&format!(
            "verify {} {} {s} {m} {what} accepted {} ids {} K {} R {} tail {} then {}",
            mode.name(),
            case.name,
            got.accepted_drafts,
            joined(&got.tokens),
            st.k,
            st.r,
            if st.tail == before { "same" } else { "changed" },
            joined(&then)
        ));
        if mode == Mode::Logits {
            let part = k.map_or("full".to_string(), |k| format!("k{k}"));
            self.out
                .logits(&format!("{}.s{s}.M{m}.{part}.f32", case.name), &rows, vocab);
        }
        self.end(seq);
    }

    /// Every arm of one text in one mode. The verify arms of both modes start
    /// from, and are fed, what the solo arm with logits gave: `served` is
    /// handed it, the first mode returns it.
    fn case(&mut self, case: &Case, late: bool, mode: Mode, from: Option<&Solo>) -> Solo {
        // (M, s) of every cell of this text.
        let mut cells: Vec<(usize, usize)> = WIDTHS.iter().map(|&m| (m, 0)).collect();
        if late {
            cells.extend(WIDTHS.iter().map(|&m| (m, 31 - m)));
        }
        let starts: Vec<usize> = match mode {
            Mode::Logits => cells.iter().map(|c| c.1).collect(),
            Mode::Served => Vec::new(),
        };
        let own = self.solo(case, mode, &starts);
        let solo = from.unwrap_or(&own);
        for &(m, s) in &cells {
            let (_, start) = solo
                .starts
                .iter()
                .find(|(at, _)| *at == s)
                .unwrap_or_else(|| stop("a start was not kept"));
            for k in std::iter::once(None).chain((0..m - 1).map(Some)) {
                self.verify(case, mode, (s, start), &solo.chosen, m, k);
            }
        }
        eprintln!("parity verify-m: {} {} done", mode.name(), case.name);
        own
    }
}

pub fn main(args: &[String]) -> ! {
    let dev = args.get(7).map(String::as_str) == Some("--dev");
    if args.len() < if dev { 9 } else { 7 } {
        stop(
            "usage: parity verify-m <checkpoint dir> <weights digest hex> <PR-MLX-3 case file> \
             <out dir> <label> <A|B> <commit hex> [--dev <development file>] [ignored prefix ...]",
        );
    }
    let ignored: Vec<String> = args[if dev { 9 } else { 7 }..].to_vec();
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
        stop("PR-VERIFY-M-1 runs the cases of PR-MLX-3");
    }
    let (cases, cases_sha, late) = if dev {
        let (c, sha) = read_development(&read(&args[8]), &judged).unwrap_or_else(|e| stop(&e));
        (c, sha, LATE_DEV)
    } else {
        (judged, judged_sha, LATE)
    };
    if !cases
        .iter()
        .any(|c| c.name == late && c.ids.len() == LATE_P)
    {
        stop(&format!(
            "no text {late} of {LATE_P} ids, which the late start needs"
        ));
    }
    let out_dir = PathBuf::from(&args[3]);
    let (label, run, commit) = (&args[4], &args[5], &args[6]);
    if run != "A" && run != "B" {
        stop(&format!("the run is A or B (got={run})"));
    }
    if !matches!(commit.len(), 40 | 64) || !commit.bytes().all(|b| b"0123456789abcdef".contains(&b))
    {
        stop(&format!(
            "the commit is not a full lowercase hex id (got={commit})"
        ));
    }
    let record = out_dir.join(format!("{label}-{run}.txt"));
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
    let settings = MlxSettings {
        attn_read: AttnRead::PagedDecode,
        moe_path: MoePath::DecodeFast,
        profile: false,
        test_arm: TestArm::Verify,
        recurrence: Default::default(),
        math: om_engine_sys::engine::Math::Library,
        ignored_prefixes: ignored.clone(),
    };
    let pool = PoolConfig {
        page_tokens: PAGE_TOKENS,
        page_count: (longest as u32).div_ceil(PAGE_TOKENS),
        snapshot_count: 2,
        max_in_flight: 1,
    };
    // The overlapped step is fixed at an engine's first plan, so each mode has
    // its own engine, one after the other.
    let make = |overlap: bool| {
        let mut e = Engine::mlx(&ck.description, &weights, &settings, dir, digest, pool)
            .unwrap_or_else(|e| stop(&e.to_string()));
        e.set_overlap(overlap)
            .unwrap_or_else(|e| stop(&e.to_string()));
        let answer = e.kernel_answer().unwrap_or_else(|e| stop(&e.to_string()));
        (e, hex(&answer))
    };
    let (engine, answer) = make(false);
    let caps = engine.caps();
    let elem = match caps.page_dtype {
        om_engine_ir::model::Dtype::F32 => 4,
        om_engine_ir::model::Dtype::Bf16 | om_engine_ir::model::Dtype::F16 => 2,
    };
    let map = PageMap::new(&ck.description, caps.page_bytes, elem);
    let vocab = ck.description.vocab_size as usize;
    let mut text = String::new();
    let _ = write!(
        text,
        "PR-VERIFY-M-1 {}\ncheckpoint_label {label}\nrun {run}\nweights_digest {}\ncommit {commit}\n\
         cases_sha256 {cases_sha}\nvocab {vocab}\narch {}\nattn_read paged-decode\n\
         ignored_prefixes {}\npage_tokens {PAGE_TOKENS}\nfirst_step_tokens {}\nkernel_answer logits {answer}\n",
        if dev { "development" } else { "run" },
        hex(&digest),
        mlx2::gpu_architecture(),
        ignored.join(" "),
        cases[0].ids.len().min(PAGE_TOKENS as usize),
    );
    let mut bench = Bench {
        run: Runner {
            engine,
            vocab,
            plan_id: 0,
            seq_id: 0,
        },
        map,
        out: Out {
            dir: out_dir,
            text,
            verifies: 0,
        },
    };
    for c in &cases {
        bench.out.line(&format!("text {} {}", c.name, c.ids.len()));
    }
    let solos: Vec<Solo> = cases
        .iter()
        .map(|c| bench.case(c, c.name == late, Mode::Logits, None))
        .collect();
    let (engine, answer) = make(true);
    bench.run.engine = engine;
    bench.out.line(&format!("kernel_answer served {answer}"));
    for (c, solo) in cases.iter().zip(&solos) {
        bench.case(c, c.name == late, Mode::Served, Some(solo));
    }
    let o = bench
        .run
        .engine
        .overlap_stats()
        .unwrap_or_else(|e| stop(&e.to_string()));
    bench.out.line(&format!(
        "overlap enqueued {} used {} dropped {}",
        o.enqueued, o.used, o.dropped
    ));
    let n = bench.out.verifies;
    bench.out.line(&format!("end {n}"));
    std::fs::write(&record, &bench.out.text)
        .unwrap_or_else(|e| stop(&format!("{}: {e}", record.display())));
    println!("parity verify-m: wrote {}", record.display());
    std::process::exit(0)
}
