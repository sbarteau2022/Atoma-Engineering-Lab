// Changed bits of a recorded log (A1), changed logs sealed again and replayed, and whatever is applied reads back (A5).
//
// Provenance: written in this repository (2026-12-28, crate audit of om-sched).
use super::session::Session;
use crate::abi::{PageRef, SeqResult, SnapRef, StepPlan, StepResult};
use crate::determinism::Mode;
use crate::log::{DecisionLog, InputLog};
use crate::machine::Output;
use crate::policy::{FcfsLane, FcfsLazyLru, FcfsReuse, Policy};
use crate::record::{Decision, InputEvent};
use crate::types::Lane;
use crate::types::{PrefixIndex, Request, RequestSampling, SchedulerConfig};
use om_ir::digest::Digest32;
use om_ir::text::{Span, SpanKind};
use sha2::{Digest, Sha256};
use std::panic::{catch_unwind, AssertUnwindSafe};

fn head(b: &[u8]) -> Digest32 {
    Digest32(b[b.len() - 32..].try_into().unwrap())
}

#[test]
fn a1_bit_flips() {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../om-drive/tests/fixtures/run-core-log-v1/"
    );
    for name in ["inputs.log", "decisions.log"] {
        let orig = std::fs::read(format!("{dir}{name}")).unwrap();
        let h = head(&orig);
        let dec = |b: &[u8]| {
            if name == "inputs.log" {
                InputLog::decode_verified(b, h).is_ok()
            } else {
                DecisionLog::decode_verified(b, h).is_ok()
            }
        };
        assert!(dec(&orig));
        let (mut acc, mut pan) = (0u64, 0u64);
        let mut b = orig.clone();
        for i in 0..b.len() * 8 {
            b[i / 8] ^= 1 << (i % 8);
            match catch_unwind(AssertUnwindSafe(|| dec(&b))) {
                Ok(true) => acc += 1,
                Ok(false) => {}
                Err(_) => pan += 1,
            }
            b[i / 8] ^= 1 << (i % 8);
        }
        println!(
            "A1 {name}: bytes={} flips={} accepted={acc} panics={pan}",
            orig.len(),
            orig.len() * 8
        );
        assert_eq!((acc, pan), (0, 0));
    }
}

static INSIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn n(&mut self, k: u64) -> u64 {
        self.next() % k
    }
}

fn policy(i: u64) -> Box<dyn Policy> {
    match i % 3 {
        0 => Box::new(FcfsLazyLru),
        1 => Box::new(FcfsReuse),
        _ => Box::new(FcfsLane),
    }
}

/// A random run with every kind of input a driver gives.
fn corpus(seed: u64) -> (u64, InputLog) {
    let mut r = Rng(seed);
    let rec = r.n(2) == 0;
    let kind = r.n(4); // 0 pages, 1 dag, 2 spill (recurrent), 3 pieces
    let spill = kind == 2;
    let rec = rec || spill || kind == 3;
    let mr = 1 + r.n(4) as u32;
    let c = SchedulerConfig {
        page_tokens: 4,
        page_count: 12 + r.n(20) as u32,
        snapshot_count: 2 * mr + 2 + r.n(6) as u32,
        vocab_size: 512,
        has_recurrent: rec,
        mode: Mode::Deterministic,
        max_running: mr,
        max_seqs_per_step: 8,
        token_budget: if kind == 3 {
            16 + mr
        } else {
            8 + mr + r.n(16) as u32
        },
        piece_tokens: (kind == 3).then_some(8),
        prefill_chunk: 6,
        prefix_cache: true,
        max_waiting: 1 + r.n(12) as u32,

        spill_snapshots: spill,
        checkpoint_stride: rec.then(|| if kind == 3 { 1 } else { 1 + r.n(3) as u32 }),
        prompt_end_states: rec && r.n(5) == 0,
        prefix_index: match kind {
            0 => PrefixIndex::Pages,
            1 | 3 => PrefixIndex::Dag,
            _ => {
                if r.n(2) == 0 {
                    PrefixIndex::Pages
                } else {
                    PrefixIndex::Dag
                }
            }
        },
    };
    let pages = (0..c.page_count)
        .map(|i| PageRef {
            index: i,
            generation: 1,
        })
        .collect();
    let snaps = (0..c.snapshot_count)
        .map(|i| SnapRef {
            index: i,
            generation: 1,
        })
        .collect();
    let p = r.n(3);
    let typed = c.prefix_index == PrefixIndex::Dag;
    let mut s = Session::open(c.clone(), pages, snaps, policy(p))
        .unwrap_or_else(|e| panic!("open {e} {c:?}"));
    if spill && r.n(2) == 0 {
        let _ = s.disk_budget(r.n(200), 3, 10);
    }
    let shared: Vec<u32> = (1..30).collect();
    let mut plans: std::collections::VecDeque<StepPlan> = Default::default();
    let (mut id, mut now) = (0u64, 0u64);
    let mut spilled: Vec<(bool, [u8; 32])> = vec![];
    for _ in 0..80 {
        match r.n(14) {
            0..=3 => {
                id += 1;
                let mut prompt = if r.n(3) > 0 {
                    shared[..1 + r.n(20) as usize].to_vec()
                } else {
                    vec![]
                };
                for _ in 0..1 + r.n(6) {
                    prompt.push(1 + r.n(500) as u32);
                }
                let max = 1 + r.n(10) as u32;
                let sampling = match r.n(8) {
                    0 => RequestSampling::Seeded {
                        seed: r.next(),
                        temperature: 0.7,
                        top_p: 0.9,
                        top_k: 4,
                    },
                    1 => RequestSampling::Forced((0..max).map(|i| 7 + i).collect()),
                    _ => RequestSampling::Greedy,
                };
                let n = prompt.len() as u32;
                let req = Request {
                    id,
                    prompt,
                    max_new_tokens: max,
                    sampling,
                    stop_tokens: if r.n(4) == 0 {
                        vec![1 + r.n(500) as u32]
                    } else {
                        vec![]
                    },
                    cache_salt: b"s".to_vec(),
                    deadline: (r.n(5) == 0).then(|| now + 1 + r.n(4)),
                    lane: Lane::interactive(),
                };
                if typed && r.n(2) == 0 {
                    let mut spans = vec![];
                    let mut a = 0;
                    while a < n {
                        let e = (a + 1 + r.n(7) as u32).min(n);
                        spans.push(Span {
                            kind: SpanKind::UserTurn,
                            start: a,
                            end: e,
                        });
                        a = e;
                    }
                    let _ = s.submit_typed(req, spans);
                } else {
                    let _ = s.submit(req);
                }
            }
            4 => {
                let _ = s.cancel(1 + r.n(id + 1));
            }
            5 => {
                now += r.n(3);
                let _ = s.tick(now);
            }
            6 => {
                if let Ok(Some(p)) = s.next_step_ahead() {
                    plans.push_back(p);
                }
            }
            _ => {
                if let Ok(Some(p)) = s.next_step() {
                    plans.push_back(p);
                }
                for io in s.take_io() {
                    match io {
                        crate::types::IoAction::SpillSnapshot { hash, .. } => {
                            spilled.push((false, hash))
                        }
                        crate::types::IoAction::SpillPage { hash, .. } => {
                            spilled.push((true, hash))
                        }
                        _ => {}
                    }
                }
                while !spilled.is_empty() && r.n(4) > 0 {
                    let (page, h) = spilled.remove(0);
                    let _ = if page {
                        s.page_spilled(h)
                    } else {
                        s.spilled(h)
                    };
                }
                if r.n(5) > 0 {
                    if let Some(p) = plans.pop_front() {
                        if r.n(20) == 0 {
                            let _ = s.fail_step(p.plan_id(), -3);
                        } else {
                            let mut tokens = vec![];
                            let mut seqs = vec![];
                            let mut status = 0;
                            for q in p.seqs() {
                                let st = if r.n(30) == 0 { -2 } else { 0 };
                                if st != 0 && status == 0 {
                                    status = st;
                                }
                                seqs.push(SeqResult {
                                    seq_id: q.seq_id,
                                    token_offset: tokens.len() as u32,
                                    token_count: 1,
                                    accepted_drafts: 0,
                                    status: st,
                                    snapshot_out: q.snapshot_out,
                                });
                                tokens.push(1 + r.n(500) as u32);
                            }
                            let _ = s.complete_step(StepResult {
                                plan_id: p.plan_id(),
                                status,
                                seqs,
                                tokens,
                                encode_ns: r.n(1000),
                                gpu_ns: 1,
                                receipt_sha256: [0; 32],
                            });
                        }
                    }
                }
            }
        }
    }
    (p, s.input_log().clone())
}

fn bodies(file: &[u8]) -> Vec<Vec<u8>> {
    let mut pos = 20;
    let mut out = vec![];
    while pos < file.len() {
        let n = u32::from_le_bytes(file[pos..pos + 4].try_into().unwrap()) as usize;
        out.push(file[pos + 4..pos + 4 + n].to_vec());
        pos += 4 + n + 32;
    }
    out
}

/// Rewrites seq and prev of every body and recomputes the digests.
fn seal(header: &[u8], mut bodies: Vec<Vec<u8>>, seq_at: usize) -> (Vec<u8>, Digest32) {
    let mut out = header.to_vec();
    let mut prev = [0u8; 32];
    for (i, b) in bodies.iter_mut().enumerate() {
        if b.len() >= seq_at + 40 {
            b[seq_at..seq_at + 8].copy_from_slice(&(i as u64).to_le_bytes());
            b[seq_at + 8..seq_at + 40].copy_from_slice(&prev);
        }
        prev = Sha256::digest(&b[..]).into();
        out.extend((b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
        out.extend(prev);
    }
    (out, Digest32(prev))
}

fn mutate(r: &mut Rng, b: &mut Vec<Vec<u8>>, other: &[Vec<u8>], structural: bool) {
    let n = b.len();
    if structural {
        let i = 1 + r.n(n as u64 - 1) as usize;
        match r.n(5) {
            0 => {
                b.remove(i);
            }
            1 => {
                let x = b[i].clone();
                let j = 1 + r.n(n as u64 - 1) as usize;
                b.insert(j, x);
            }
            2 => {
                let j = 1 + r.n(n as u64 - 1) as usize;
                b.swap(i, j);
            }
            3 if other.len() > 1 => {
                let mut x = other[1 + r.n(other.len() as u64 - 1) as usize].clone();
                x[56..88].copy_from_slice(&b[0][56..88]);
                b.insert(i, x);
            }
            _ => b.truncate(i + 1),
        }
        return;
    }
    let i = if r.n(8) == 0 {
        0
    } else {
        r.n(n as u64) as usize
    };
    // event bytes start at 88 (magic 14, version 2, seq 8, prev 32, policy 32)
    let len = b[i].len();
    if len <= 88 {
        return;
    }
    let at = if r.n(20) == 0 {
        r.n(len as u64) as usize
    } else {
        88 + r.n((len - 88) as u64) as usize
    };
    match r.n(5) {
        0 => b[i][at] ^= 1 << r.n(8),
        1 => b[i][at] = [0, 1, 2, 3, 4, 8, 0x10, 0x7f, 0x80, 0xff][r.n(10) as usize],
        2 | 3 => {
            let w = if r.n(2) == 0 { 4 } else { 8 };
            let v: u64 = [
                0,
                1,
                2,
                3,
                4,
                255,
                256,
                257,
                65536,
                1 << 20,
                1 << 22,
                1 << 24,
                1 << 31,
                u32::MAX as u64 - 1,
                u32::MAX as u64,
                u64::MAX - 1,
                u64::MAX,
            ][r.n(17) as usize];
            let end = (at + w).min(len);
            b[i][at..end].copy_from_slice(&v.to_le_bytes()[..end - at]);
        }
        _ => {
            if r.n(2) == 0 {
                b[i].truncate(at);
            } else {
                b[i].insert(at, r.n(256) as u8);
            }
        }
    }
}

#[test]
fn fuzz_resealed_replay() {
    let seeds: u64 = std::env::var("SEEDS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(120);
    let per: u64 = std::env::var("PER")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(400);
    let secs: u64 = std::env::var("SECS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(120);
    let start = std::time::Instant::now();
    let (mut cases, mut decoded, mut replayed, mut refused_replay, mut noncanon, mut ran) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut panics = std::collections::BTreeMap::<String, (u64, u64, u64)>::new();
    let mut faults = std::collections::BTreeMap::<String, (u64, u64, u64, bool)>::new();
    let msg = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let m2 = msg.clone();
    std::panic::set_hook(Box::new(move |i| {
        *m2.lock().unwrap() = i.to_string();
        if INSIDE.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            eprintln!("{i}")
        }
    }));
    let mut prev: Vec<Vec<u8>> = bodies(&corpus(9999).1.encode());
    for seed in 0..seeds {
        if start.elapsed().as_secs() > secs {
            break;
        }
        let (p, log) = corpus(seed);
        ran += 1;
        crate::replay::replay(&log, policy(p)).expect("corpus replays");
        let file = log.encode();
        let base = bodies(&file);
        let mut r = Rng(seed ^ 0xabcdef);
        for case in 0..per {
            let mut b = base.clone();
            let structural = case % 2 == 0;
            for _ in 0..1 + r.n(3) {
                if b.len() > 1 {
                    mutate(&mut r, &mut b, &prev, structural);
                }
            }
            let (f, h) = seal(&file[..20], b, 16);
            cases += 1;
            INSIDE.store(1, std::sync::atomic::Ordering::SeqCst);
            let res = catch_unwind(AssertUnwindSafe(|| {
                let Ok(l) = InputLog::decode_verified(&f, h) else {
                    return (false, false, false, None);
                };
                let canon = l.encode() == f;
                match crate::replay::replay(&l, policy(p)) {
                    Ok(out) => {
                        let fault = out.decisions.receipts().iter().find_map(|d| {
                            match &d.body().decision {
                                Decision::Faulted { refusal } => {
                                    let cause = &l.receipts()[d.body().input as usize].body().event;
                                    let name: String = format!("{cause:?}")
                                        .chars()
                                        .take_while(|c| c.is_alphanumeric())
                                        .collect();
                                    Some(format!(
                                        "{:?} d={:?} on {name}",
                                        refusal.kind, refusal.detail[0]
                                    ))
                                }
                                _ => None,
                            }
                        });
                        (true, true, canon, fault)
                    }
                    Err(_) => (true, false, canon, None),
                }
            }));
            INSIDE.store(0, std::sync::atomic::Ordering::SeqCst);
            match res {
                Ok((d, ok, canon, fault)) => {
                    decoded += d as u64;
                    replayed += ok as u64;
                    refused_replay += (d && !ok) as u64;
                    noncanon += (d && !canon) as u64;
                    if let Some(k) = fault {
                        let e = faults.entry(k).or_insert((0, seed, case, structural));
                        e.0 += 1;
                        if std::env::var("DUMP").is_ok()
                            && seed == std::env::var("DUMP").unwrap().parse::<u64>().unwrap()
                            && e.2 == case
                        {
                            let l = InputLog::decode_verified(&f, h).unwrap();
                            let o = InputLog::decode_verified(&file, head(&file)).unwrap();
                            for (i, (a, b)) in l.receipts().iter().zip(o.receipts()).enumerate() {
                                if a.body().event != b.body().event {
                                    println!(
                                        "DIFF {i}\n  mutated {:?}\n  was {:?}",
                                        a.body().event,
                                        b.body().event
                                    );
                                }
                            }
                        }
                    }
                }
                Err(_) => {
                    let m = msg.lock().unwrap().clone();
                    let e = panics.entry(m).or_insert((0, seed, case));
                    e.0 += 1;
                }
            }
        }
        prev = base;
    }
    let _ = std::panic::take_hook();
    println!("FUZZ corpora={ran} cases={cases} decoded={decoded} replayed={replayed} refused_by_replay={refused_replay} noncanonical={noncanon}");
    for (k, v) in &panics {
        println!("PANIC x{} seed={} case={}: {k}", v.0, v.1, v.2);
    }
    for (k, v) in &faults {
        println!(
            "FAULT x{} seed={} case={} structural={}: {k}",
            v.0, v.1, v.2, v.3
        );
    }
    assert!(panics.is_empty());
    let _ = |e: InputEvent| e;
}

#[test]
fn fuzz_resealed_decisions() {
    let (mut cases, mut decoded, mut noncanon) = (0u64, 0u64, 0u64);
    for seed in 0..100 {
        let (p, log) = corpus(seed);
        let file = crate::replay::replay(&log, policy(p))
            .unwrap()
            .decisions
            .encode();
        // magic is 21 bytes + version 2
        let mut base = vec![];
        let mut pos = 23;
        while pos < file.len() {
            let n = u32::from_le_bytes(file[pos..pos + 4].try_into().unwrap()) as usize;
            base.push(file[pos + 4..pos + 4 + n].to_vec());
            pos += 36 + n;
        }
        let mut r = Rng(seed);
        for _ in 0..1000 {
            let mut b = base.clone();
            // event bytes start at 99 (magic 17, version 2, seq 8, prev 32, policy 32, input 8)
            let i = r.n(b.len() as u64) as usize;
            let len = b[i].len();
            let at = 99 + r.n((len - 99) as u64) as usize;
            match r.n(4) {
                0 => b[i][at] ^= 1 << r.n(8),
                1 => {
                    let end = (at + 4).min(len);
                    b[i][at..end].copy_from_slice(&[0xff; 4][..end - at]);
                }
                2 => b[i].truncate(at),
                _ => b[i].insert(at, r.n(256) as u8),
            }
            let (f, h) = seal(&file[..23], b, 19);
            cases += 1;
            if let Ok(l) = DecisionLog::decode_verified(&f, h) {
                decoded += 1;
                noncanon += u64::from(l.encode() != f);
            }
        }
    }
    println!("DECISIONS cases={cases} decoded={decoded} noncanonical={noncanon}");
    assert_eq!(noncanon, 0);
}

#[test]
fn a5_whatever_is_applied_reads_back() {
    let mut r = Rng(0xa5);
    let mut kinds = std::collections::BTreeMap::<String, u64>::new();
    let (mut n, mut refused, mut logs, mut over) = (0u64, 0u64, 0u64, 0u64);
    while n < 100_000 {
        let (rec, dag) = (r.n(2) == 0, r.n(2) == 0);
        let c = SchedulerConfig {
            page_tokens: 4,
            page_count: 1200,
            snapshot_count: 12,
            vocab_size: 512,
            has_recurrent: rec,
            mode: Mode::Deterministic,
            max_running: 4,
            max_seqs_per_step: 8,
            token_budget: 64,
            piece_tokens: None,
            prefill_chunk: 8,
            prefix_cache: true,
            max_waiting: 8,
            spill_snapshots: rec && r.n(2) == 0,
            checkpoint_stride: rec.then_some(2),
            prompt_end_states: false,
            prefix_index: if dag {
                PrefixIndex::Dag
            } else {
                PrefixIndex::Pages
            },
        };
        let pages = (0..c.page_count)
            .map(|index| PageRef {
                index,
                generation: 1,
            })
            .collect();
        let snaps = (0..c.snapshot_count)
            .map(|index| SnapRef {
                index,
                generation: 1,
            })
            .collect();
        let p = r.n(3);
        let mut s = Session::open(c, pages, snaps, policy(p)).unwrap();
        let mut plan: Option<StepPlan> = None;
        for _ in 0..100 {
            let mut pick = |v: &[usize]| v[r.n(v.len() as u64) as usize];
            let len = pick(&[0, 1, 1, 2, 3, 9, 20, 4799, 4800, 4801, 40_000]);
            let len = if n % 9973 == 0 {
                crate::types::MAX_PROMPT_TOKENS + pick(&[0, 1, 5])
            } else {
                len
            };
            let (stop, salt, rows) = (
                pick(&[0, 0, 1, 63, 64, 65, 5000]),
                pick(&[0, 0, 1, 1023, 1024, 1025, 70_000]),
                pick(&[0, 1, 2, 255, 256, 257, 3000]),
            );
            let (spans, forced) = (pick(&[0, 1, 2, 300, 5000]), pick(&[0, 1, 2, 5, 5000]));
            over += u64::from(stop > 64 || salt > 1024 || rows > 256 || len > 4800);
            let request = Request {
                id: r.n(40),
                prompt: (0..len).map(|i| i as u32 % 300 + r.n(2) as u32).collect(),
                max_new_tokens: match r.n(6) {
                    0 => 0,
                    1 => u32::MAX,
                    2 => forced as u32,
                    _ => 1 + r.n(9) as u32,
                },
                sampling: match r.n(6) {
                    0 => RequestSampling::Seeded {
                        seed: r.next(),
                        temperature: f32::from_bits(r.next() as u32),
                        top_p: f32::from_bits(r.next() as u32),
                        top_k: r.next() as u32,
                    },
                    1 => RequestSampling::Forced(vec![r.n(600) as u32; forced]),
                    _ => RequestSampling::Greedy,
                },
                stop_tokens: vec![r.n(600) as u32; stop],
                cache_salt: vec![7; salt],
                deadline: (r.n(5) == 0).then(|| r.next()),
                lane: Lane::interactive(),
            };
            let h = [r.n(256) as u8; 32];
            let e = match r.n(16) {
                0..=2 => InputEvent::Submit(request),
                3 | 4 => InputEvent::SubmitTyped {
                    spans: (0..spans)
                        .map(|i| Span {
                            kind: SpanKind::UserTurn,
                            start: if spans == 1 { 0 } else { i as u32 },
                            end: if spans == 1 {
                                len as u32
                            } else {
                                r.next() as u32
                            },
                        })
                        .collect(),
                    request,
                },
                5 => InputEvent::Cancel { request: r.n(40) },
                6 => InputEvent::Tick {
                    now: if r.n(9) == 0 { r.next() } else { r.n(50) },
                },
                7 => InputEvent::RequestStepAhead,
                8 => InputEvent::StepFailed {
                    plan_id: r.n(30),
                    status: r.next() as i32,
                },
                9 => InputEvent::Spilled { hash: h },
                10 => InputEvent::PageSpilled { hash: h },
                11 => InputEvent::DiskBudget {
                    bytes: r.next(),
                    page_bytes: r.next(),
                    snapshot_bytes: r.next(),
                },
                12 => InputEvent::StepResult(StepResult {
                    plan_id: r.n(30),
                    status: r.next() as i32,
                    seqs: (0..rows)
                        .map(|_| SeqResult {
                            seq_id: r.n(40),
                            token_offset: r.next() as u32,
                            token_count: r.next() as u32,
                            accepted_drafts: r.next() as u32,
                            status: r.next() as i32,
                            snapshot_out: SnapRef::NONE,
                        })
                        .collect(),
                    tokens: vec![r.next() as u32; rows * 2],
                    encode_ns: r.next(),
                    gpu_ns: r.next(),
                    receipt_sha256: h,
                }),
                13 if plan.is_some() => {
                    let p = plan.take().unwrap();
                    let a: Vec<_> = p.seqs().iter().map(|q| (q.seq_id, 0, vec![1u32])).collect();
                    InputEvent::StepResult(StepResult::from_answers(p.plan_id(), &a))
                }
                _ => InputEvent::RequestStep,
            };
            n += 1;
            *kinds
                .entry(
                    format!("{e:?}")
                        .chars()
                        .take_while(|c| c.is_alphanumeric())
                        .collect(),
                )
                .or_default() += 1;
            match s.apply(e) {
                Output::Refused(_) => refused += 1,
                Output::Plan { plan: p, .. } => plan = Some(p),
                _ => {}
            }
        }
        let b = s.input_log().encode();
        let l = InputLog::decode_verified(&b, s.input_log().head())
            .unwrap_or_else(|e| panic!("log {logs}: {e}"));
        assert_eq!(l.encode(), b);
        crate::replay::verify(&l, s.decision_log(), policy(p)).unwrap();
        logs += 1;
    }
    println!("A5 inputs={n} refused_by_core={refused} with_a_length_over={over} logs={logs} all read back and replay; {kinds:?}");
}
