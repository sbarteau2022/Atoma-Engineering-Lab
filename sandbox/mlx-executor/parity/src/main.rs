//! Our side of PR-MLX-1 (ONE_MIND.md §6): the MLX executor, reached through
//! the engine, against the reference's recorded logits.
//!
//! Usage:
//!   parity <checkpoint dir> <weights digest hex> <reference.txt> <f32 dir>
//!          <label> <gather-sdpa|paged-decode> <out file> [--profile]
//!          [ignored prefix ...]
//!
//! `<f32 dir>` holds the reference's `<label>-<case>.S.f32` and `.R32.f32`
//! (their SHA-256 is in `reference.txt`, and is checked here); our logits are
//! written beside them as `<label>-<case>.ours-<setting>.f32`.
//!
//! Per case, 33 positions: position 0 is the last position of the case, run
//! as one step over the whole case; position j is the step that feeds the
//! reference's j-th stepwise greedy id. Ours chooses nothing there.
//!
//! Exit status: 0 when gates 1 to 8 hold at every position, 1 otherwise, 2 on
//! a refusal before the run.
//!
//! Second mode, PR-MLX-2: `parity mlx2 ...`, in `mlx2.rs`. It shares the
//! sequence and step code below and none of the gates.
//!
//! Third mode, K-10 and K-11: `parity decode ...`, in `decode_loop.rs`.
//! PR-VERIFY-M-1's runner is `parity verify-m ...`, in `verify_m.rs`.
//! PR-IEX-1's arms A8 and A4 are `parity fed ...`, in `fed.rs`.
//! PR-SPEC-S1's runner is `parity verify-time ...`, in `verify_time.rs`.

use om_discover::discover;
use om_engine_sys::engine::{
    AttnRead, Engine, MlxSettings, MoePath, PageId, PoolConfig, Sample, SeqPlan, SnapshotId,
    StepPlan,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

mod decode_loop;
mod fed;
mod fixed;
mod history;
mod mlx2;
mod verify_m;
mod verify_time;

const PAGE_TOKENS: u32 = 64;
const FED: usize = 32;

fn stop(what: &str) -> ! {
    eprintln!("parity: {what}");
    std::process::exit(2)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// One compared position as the reference recorded it.
struct RefPos {
    argmax: u32,
    second: u32,
    near_tie: bool,
    top10: Vec<u32>,
    top10_self_ok: bool,
    e_ref: f64,
}

struct Case {
    name: String,
    ids: Vec<u32>,
    fed: Vec<u32>,
    greedy: Vec<u32>,
    greedy_self_agree: bool,
    s_sha: String,
    r32_sha: String,
    pos: Vec<RefPos>,
}

struct Reference {
    cases: Vec<Case>,
    t: f64,
    m4: f64,
}

fn ids_of(text: &str, site: &str) -> Vec<u32> {
    text.split_whitespace()
        .map(|x| {
            x.parse().unwrap_or_else(|_| {
                stop(&format!("reference.txt: {site} holds a non-number ({x})"))
            })
        })
        .collect()
}

fn read_reference(path: &Path) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        stop(&format!(
            "cannot read the reference ({}: {e})",
            path.display()
        ))
    });
    let mut cases = Vec::new();
    let mut cur: Option<Case> = None;
    let (mut t, mut m4) = (None, None);
    for line in text.lines() {
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match head {
            "case" => {
                cur = Some(Case {
                    name: rest.to_string(),
                    ids: vec![],
                    fed: vec![],
                    greedy: vec![],
                    greedy_self_agree: false,
                    s_sha: String::new(),
                    r32_sha: String::new(),
                    pos: vec![],
                });
            }
            "end" => cases.push(
                cur.take()
                    .unwrap_or_else(|| stop("reference.txt: end without case")),
            ),
            "T" => t = rest.parse().ok(),
            "M4" => m4 = rest.parse().ok(),
            _ => {
                let Some(c) = cur.as_mut() else { continue };
                match head {
                    "ids" => {
                        let (n, list) = rest.split_once(' ').unwrap_or((rest, ""));
                        c.ids = ids_of(list, "ids");
                        if n.parse::<usize>().ok() != Some(c.ids.len()) {
                            stop(&format!(
                                "reference.txt: case {} states another id count",
                                c.name
                            ));
                        }
                    }
                    "fed32" => c.fed = ids_of(rest, "fed32"),
                    "greedy32" => c.greedy = ids_of(rest, "greedy32"),
                    "greedy_self_agree" => c.greedy_self_agree = rest == "yes",
                    "S_sha256" => c.s_sha = rest.to_string(),
                    "R32_sha256" => c.r32_sha = rest.to_string(),
                    "pos" => {
                        let words: Vec<&str> = rest.split_whitespace().collect();
                        let kv: BTreeMap<&str, &str> =
                            words[1..].chunks(2).map(|p| (p[0], p[1])).collect();
                        let get = |k: &str| {
                            *kv.get(k).unwrap_or_else(|| {
                                stop(&format!("reference.txt: a pos line lacks {k}"))
                            })
                        };
                        let num = |k: &str| -> f64 {
                            get(k).parse().unwrap_or_else(|_| {
                                stop(&format!("reference.txt: pos field {k} is not a number"))
                            })
                        };
                        c.pos.push(RefPos {
                            argmax: num("argmax") as u32,
                            second: num("second") as u32,
                            near_tie: get("near_tie") == "yes",
                            top10: get("top10")
                                .split(',')
                                .map(|x| x.parse().unwrap_or_else(|_| stop("reference.txt: top10")))
                                .collect(),
                            top10_self_ok: get("top10_self_ok") == "yes",
                            e_ref: num("E_ref"),
                        });
                    }
                    _ => {}
                }
            }
        }
    }
    for c in &cases {
        if c.fed.len() != FED || c.pos.len() != FED + 1 || c.ids.is_empty() {
            stop(&format!("reference.txt: case {} is incomplete", c.name));
        }
    }
    Reference {
        cases,
        t: t.unwrap_or_else(|| stop("reference.txt: no T")),
        m4: m4.unwrap_or_else(|| stop("reference.txt: no M4")),
    }
}

fn read_f32(path: &Path, want_sha: &str, rows: usize, vocab: usize) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        stop(&format!(
            "cannot read reference logits ({}: {e})",
            path.display()
        ))
    });
    let got = hex(&Sha256::digest(&bytes));
    if got != want_sha {
        stop(&format!(
            "reference logits are not the recorded ones (file={}, sha256={got}, recorded={want_sha})",
            path.display()
        ));
    }
    if bytes.len() != rows * vocab * 4 {
        stop(&format!(
            "reference logits have another size (file={})",
            path.display()
        ));
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The ten largest, ties to the lower index (the engine's greedy rule).
fn top10(row: &[f32]) -> Vec<u32> {
    let mut best: Vec<u32> = Vec::with_capacity(11);
    for (i, v) in row.iter().enumerate() {
        let at = best
            .iter()
            .position(|&b| *v > row[b as usize])
            .unwrap_or(best.len());
        if at < 10 {
            best.insert(at, i as u32);
            best.truncate(10);
        }
    }
    best
}

/// One sequence on the engine: its pages, its two snapshots and how far it is.
struct Seq {
    id: u64,
    pages: Vec<PageId>,
    snaps: [SnapshotId; 2],
    ctx: u32,
    has_state: bool,
    flip: usize,
}

impl Seq {
    fn new(engine: &mut Engine, id: u64, tokens: usize) -> Seq {
        let need = (tokens as u32).div_ceil(PAGE_TOKENS);
        let pages = engine
            .alloc_pages(need)
            .unwrap_or_else(|e| stop(&e.to_string()));
        let s = engine
            .alloc_snapshots(2)
            .unwrap_or_else(|e| stop(&e.to_string()));
        Seq {
            id,
            pages,
            snaps: [s[0], s[1]],
            ctx: 0,
            has_state: false,
            flip: 0,
        }
    }

    fn plan(&self, tokens: &[u32]) -> SeqPlan {
        let need = (self.ctx + tokens.len() as u32).div_ceil(PAGE_TOKENS) as usize;
        SeqPlan {
            seq_id: self.id,
            context_len: self.ctx,
            tokens: tokens.to_vec(),
            pages: self.pages[..need].to_vec(),
            snapshot_in: self.has_state.then_some(self.snaps[self.flip]),
            snapshot_out: Some(self.snaps[1 - self.flip]),
            sample: Sample::Greedy,
            emit_logits: true,
        }
    }

    fn advance(&mut self, tokens: usize) {
        self.ctx += tokens as u32;
        self.has_state = true;
        self.flip = 1 - self.flip;
    }

    fn free(self, engine: &mut Engine) {
        engine
            .free_pages(&self.pages)
            .unwrap_or_else(|e| stop(&e.to_string()));
        engine
            .free_snapshots(&self.snaps)
            .unwrap_or_else(|e| stop(&e.to_string()));
    }
}

struct Runner {
    engine: Engine,
    vocab: usize,
    plan_id: u64,
    seq_id: u64,
}

impl Runner {
    /// One step for one sequence: the last row's logits and the engine's token.
    fn step(&mut self, seq: &mut Seq, tokens: &[u32]) -> Result<(Vec<f32>, u32), String> {
        self.plan_id += 1;
        let plan = StepPlan {
            plan_id: self.plan_id,
            seqs: vec![seq.plan(tokens)],
        };
        let out = self.engine.run(&plan).map_err(|e| e.to_string())?;
        if out.logits.len() != self.vocab || out.seqs.len() != 1 || out.seqs[0].tokens.len() != 1 {
            return Err(format!(
                "the engine returned another shape (logits={}, seqs={})",
                out.logits.len(),
                out.seqs.len()
            ));
        }
        seq.advance(tokens.len());
        Ok((out.logits, out.seqs[0].tokens[0]))
    }

    /// One token in, the engine's greedy token out, no logits (packet K-11).
    fn step_token(&mut self, seq: &mut Seq, token: u32) -> Result<u32, String> {
        self.step_tokens(seq, &[token])
    }

    /// The same for the last piece of a prompt, as the server runs it.
    fn step_tokens(&mut self, seq: &mut Seq, tokens: &[u32]) -> Result<u32, String> {
        self.plan_id += 1;
        let mut s = seq.plan(tokens);
        s.emit_logits = false;
        let plan = StepPlan {
            plan_id: self.plan_id,
            seqs: vec![s],
        };
        let out = self.engine.run(&plan).map_err(|e| e.to_string())?;
        if !out.logits.is_empty() || out.seqs.len() != 1 || out.seqs[0].tokens.len() != 1 {
            return Err(format!(
                "the engine returned another shape (logits={}, seqs={})",
                out.logits.len(),
                out.seqs.len()
            ));
        }
        seq.advance(tokens.len());
        Ok(out.seqs[0].tokens[0])
    }

    /// A piece of a prompt that is not its last: no logits, and the token the
    /// engine returns with it is dropped, as om-sched drops it.
    fn feed(&mut self, seq: &mut Seq, tokens: &[u32]) -> Result<(), String> {
        self.plan_id += 1;
        let mut s = seq.plan(tokens);
        s.emit_logits = false;
        let plan = StepPlan {
            plan_id: self.plan_id,
            seqs: vec![s],
        };
        self.engine.run(&plan).map_err(|e| e.to_string())?;
        seq.advance(tokens.len());
        Ok(())
    }

    fn new_seq(&mut self, tokens: usize) -> Seq {
        self.seq_id += 1;
        Seq::new(&mut self.engine, self.seq_id, tokens)
    }

    /// The case as one step, then the fed ids one at a time: 33 rows and the
    /// token the engine chose at each.
    fn teacher_forced(&mut self, case: &Case) -> Result<(Vec<f32>, Vec<u32>), String> {
        let mut seq = self.new_seq(case.ids.len() + FED);
        let out = self.teacher_forced_on(&mut seq, case);
        seq.free(&mut self.engine);
        out
    }

    fn teacher_forced_on(
        &mut self,
        seq: &mut Seq,
        case: &Case,
    ) -> Result<(Vec<f32>, Vec<u32>), String> {
        let mut rows = Vec::with_capacity((FED + 1) * self.vocab);
        let mut chose = Vec::with_capacity(FED + 1);
        let (l, t) = self.step(seq, &case.ids)?;
        rows.extend_from_slice(&l);
        chose.push(t);
        for &id in &case.fed {
            let (l, t) = self.step(seq, &[id])?;
            rows.extend_from_slice(&l);
            chose.push(t);
        }
        Ok((rows, chose))
    }

    /// The case as one step, then our own greedy ids: gate 3.
    fn greedy(&mut self, case: &Case) -> Result<Vec<u32>, String> {
        let mut seq = self.new_seq(case.ids.len() + FED);
        let out = self.greedy_on(&mut seq, case);
        seq.free(&mut self.engine);
        out
    }

    fn greedy_on(&mut self, seq: &mut Seq, case: &Case) -> Result<Vec<u32>, String> {
        let (_, mut t) = self.step(seq, &case.ids)?;
        let mut ids = vec![t];
        while ids.len() < FED {
            (_, t) = self.step(seq, &[t])?;
            ids.push(t);
        }
        Ok(ids)
    }

    /// Gate 9: two cases stepped in the same plans; each one's last-position
    /// logits.
    fn together(&mut self, a: &Case, b: &Case) -> Result<(Vec<f32>, Vec<f32>), String> {
        let sa = self.new_seq(a.ids.len());
        let sb = self.new_seq(b.ids.len());
        self.plan_id += 1;
        let plan = StepPlan {
            plan_id: self.plan_id,
            seqs: vec![sa.plan(&a.ids), sb.plan(&b.ids)],
        };
        let out = self.engine.run(&plan).map_err(|e| e.to_string());
        sa.free(&mut self.engine);
        sb.free(&mut self.engine);
        let out = out?;
        if out.logits.len() != 2 * self.vocab {
            return Err(format!(
                "two sequences returned {} logits",
                out.logits.len()
            ));
        }
        Ok((
            out.logits[..self.vocab].to_vec(),
            out.logits[self.vocab..].to_vec(),
        ))
    }
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // PR-MLX-2 is a second mode with its own arguments; everything below
    // this branch is PR-MLX-1, unchanged.
    if args.get(1).map(String::as_str) == Some("mlx2") {
        mlx2::main(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("fixed") {
        fixed::main(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("decode") {
        decode_loop::main(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("history") {
        history::main(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("fed") {
        fed::main(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("verify-m") {
        verify_m::main(&args[2..]);
    }
    if args.get(1).map(String::as_str) == Some("verify-time") {
        verify_time::main(&args[2..]);
    }
    if args.len() < 8 {
        stop(
            "usage: parity <checkpoint dir> <weights digest hex> <reference.txt> <f32 dir> \
             <label> <gather-sdpa|paged-decode> <out file> [ignored prefix ...]",
        );
    }
    let dir = PathBuf::from(&args[1]);
    let want_digest = &args[2];
    let reference = read_reference(Path::new(&args[3]));
    let f32_dir = PathBuf::from(&args[4]);
    let label = &args[5];
    let attn_read = match args[6].as_str() {
        "gather-sdpa" => AttnRead::GatherSdpa,
        "paged-decode" => AttnRead::PagedDecode,
        other => stop(&format!("unknown attention read (got={other})")),
    };
    let out_path = PathBuf::from(&args[7]);
    // `--profile` asks the executor for its timing line per step on stderr,
    // which also says how many attention layers read through the paged
    // kernel. It changes no number.
    let profile = args.get(8).map(String::as_str) == Some("--profile");
    let ignored: Vec<String> = args[if profile { 9 } else { 8 }..].to_vec();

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
    let longest = reference
        .cases
        .iter()
        .map(|c| c.ids.len() + FED)
        .max()
        .unwrap_or(0);
    let per_seq = (longest as u32).div_ceil(PAGE_TOKENS);
    let settings = MlxSettings {
        attn_read,
        moe_path: MoePath::DecodeFast,
        profile,
        test_arm: om_engine_sys::engine::TestArm::Off,
        recurrence: Default::default(),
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
    let mut run = Runner {
        engine,
        vocab,
        plan_id: 0,
        seq_id: 0,
    };

    let mut report = String::new();
    let _ = writeln!(
        report,
        "PR-MLX-1, our side. setting attn_read={} moe_path=decode-fast",
        attn_read.name()
    );
    let _ = writeln!(report, "checkpoint_label {label}");
    let _ = writeln!(report, "weights_digest {}", hex(&digest));
    let _ = writeln!(
        report,
        "ignored_prefixes {}",
        if ignored.is_empty() {
            "none".to_string()
        } else {
            ignored.join(" ")
        }
    );
    let _ = writeln!(report, "page_tokens {PAGE_TOKENS}");
    let _ = writeln!(report, "T {} M4 {}", reference.t, reference.m4);
    let mut fails = [0u32; 9];
    let mut counted = [0u32; 9];
    let mut solo_last: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for case in &reference.cases {
        let s_ref = read_f32(
            &f32_dir.join(format!("{label}-{}.S.f32", case.name)),
            &case.s_sha,
            FED + 1,
            vocab,
        );
        let r32 = read_f32(
            &f32_dir.join(format!("{label}-{}.R32.f32", case.name)),
            &case.r32_sha,
            FED + 1,
            vocab,
        );
        let _ = writeln!(report, "case {}", case.name);
        let (rows, chose) = match run.teacher_forced(case) {
            Ok(x) => x,
            Err(e) => {
                let _ = writeln!(report, "REFUSED {e}");
                eprintln!("parity: case {} refused: {e}", case.name);
                fails[0] += 1;
                continue;
            }
        };
        let (again, _) = run.teacher_forced(case).unwrap_or_else(|e| stop(&e));
        let same = bits_equal(&rows, &again);
        counted[4] += 1;
        if !same {
            fails[4] += 1;
        }
        let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ours_path = f32_dir.join(format!(
            "{label}-{}.ours-{}.f32",
            case.name,
            attn_read.name()
        ));
        std::fs::write(&ours_path, &raw)
            .unwrap_or_else(|e| stop(&format!("cannot write {}: {e}", ours_path.display())));
        let _ = writeln!(report, "ours_sha256 {}", hex(&Sha256::digest(&raw)));
        let _ = writeln!(
            report,
            "gate4 twice_bit_identical {}",
            if same { "yes" } else { "NO" }
        );
        solo_last.insert(case.name.clone(), rows[..vocab].to_vec());
        for j in 0..=FED {
            let ours = &rows[j * vocab..(j + 1) * vocab];
            let sref = &s_ref[j * vocab..(j + 1) * vocab];
            let r = &r32[j * vocab..(j + 1) * vocab];
            let p = &case.pos[j];
            let (mut max_abs, mut sum_abs, mut sum_r) = (0f64, 0f64, 0f64);
            for i in 0..vocab {
                let d = (f64::from(ours[i]) - f64::from(sref[i])).abs();
                max_abs = max_abs.max(d);
                sum_abs += d;
                sum_r += (f64::from(ours[i]) - f64::from(r[i])).abs();
            }
            let mean_abs = sum_abs / vocab as f64;
            let e_ours = sum_r / vocab as f64;
            let top = top10(ours);
            let argmax = top[0];
            let g1 = if p.near_tie {
                argmax == p.argmax || argmax == p.second
            } else {
                argmax == p.argmax
            };
            let g2 = max_abs <= reference.t;
            let g5 = mean_abs <= reference.m4;
            let common = p.top10.iter().filter(|x| top.contains(x)).count();
            let g6 = !p.top10_self_ok || common >= 9;
            let g8 = e_ours <= 2.0 * p.e_ref;
            for (gate, ok, counts) in [
                (1, g1, true),
                (2, g2, true),
                (5, g5, true),
                (6, g6, p.top10_self_ok),
                (8, g8, true),
            ] {
                if counts {
                    counted[gate] += 1;
                }
                if !ok {
                    fails[gate] += 1;
                }
            }
            if chose[j] != argmax {
                stop(&format!("the engine's greedy token is not the argmax of the logits it returned (case={}, pos={j})", case.name));
            }
            let _ = writeln!(
                report,
                "pos {j} argmax {argmax} ref_argmax {} near_tie {} max_abs {max_abs:.9} mean_abs {mean_abs:.9} top10_common {common} E_ours {e_ours:.9} E_ref {:.9} ratio {:.4} g1 {} g2 {} g5 {} g6 {} g8 {}",
                p.argmax,
                if p.near_tie { "yes" } else { "no" },
                p.e_ref,
                e_ours / p.e_ref,
                ok(g1), ok(g2), ok(g5),
                if p.top10_self_ok { ok(g6) } else { "not-counted" },
                ok(g8),
            );
        }
        let g = run.greedy(case).unwrap_or_else(|e| stop(&e));
        let g3 = g == case.greedy;
        if case.greedy_self_agree {
            counted[3] += 1;
            if !g3 {
                fails[3] += 1;
            }
        }
        let _ = writeln!(
            report,
            "greedy32 {}",
            g.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
        );
        let _ = writeln!(
            report,
            "gate3 greedy_equal {} {}",
            if g3 { "yes" } else { "NO" },
            if case.greedy_self_agree {
                "counted"
            } else {
                "not-counted (the reference disagrees with itself)"
            }
        );
    }
    // Gate 9 does not decide the result.
    let find = |n: &str| {
        reference
            .cases
            .iter()
            .find(|c| c.name == n)
            .unwrap_or_else(|| stop("gate 9: a case is missing"))
    };
    let (a, b) = (find("p1-64"), find("chat-b02"));
    let gate9 = match (
        run.together(a, b),
        solo_last.get("p1-64"),
        solo_last.get("chat-b02"),
    ) {
        (Ok((la, lb)), Some(sa), Some(sb)) => {
            let worst = la
                .iter()
                .zip(sa)
                .chain(lb.iter().zip(sb))
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            let _ = writeln!(
                report,
                "gate9 p1-64 bit_identical {} chat-b02 bit_identical {} max_abs {worst:.9}",
                bits_equal(&la, sa),
                bits_equal(&lb, sb)
            );
            bits_equal(&la, sa) && bits_equal(&lb, sb)
        }
        (Err(e), _, _) => {
            let _ = writeln!(report, "gate9 REFUSED {e}");
            false
        }
        _ => {
            let _ = writeln!(report, "gate9 not run: a solo run is missing");
            false
        }
    };
    for gate in [1usize, 2, 3, 4, 5, 6, 8] {
        let _ = writeln!(
            report,
            "gate {gate} counted {} failed {}",
            counted[gate], fails[gate]
        );
    }
    let _ = writeln!(
        report,
        "gate 7 is gates 1, 2, 5, 6 and 8 at positions 1 to 32, counted above"
    );
    let _ = writeln!(
        report,
        "gate 9 {} (does not decide the result)",
        if gate9 { "pass" } else { "FAIL" }
    );
    let pass = fails.iter().all(|f| *f == 0);
    let _ = writeln!(report, "refused_cases {}", fails[0]);
    let _ = writeln!(report, "RESULT {}", if pass { "PASS" } else { "FAIL" });
    std::fs::write(&out_path, &report)
        .unwrap_or_else(|e| stop(&format!("cannot write {}: {e}", out_path.display())));
    print!(
        "{}",
        report
            .lines()
            .rev()
            .take(11)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|l| format!("{l}\n"))
            .collect::<String>()
    );
    std::process::exit(i32::from(!pass));
}

fn ok(b: bool) -> &'static str {
    if b {
        "ok"
    } else {
        "FAIL"
    }
}
