//! The four read rules of the toroidal recall store, side by side, on real
//! Qwen3.5-0.8B token streams, HOME (leave one stream out) and HELD-OUT.
//! What is measured and why: `evidence/review/toroidal-recall-r22.txt` part 4.
//!
//! Text as its own model: a drafted token is accepted while it equals the
//! next token of the text (the greedy model's own output); each simulated
//! model step emits the accepted tokens plus one. Not M1 acceptance.
//!
//! Usage: recall-store-bench <tokenizer dir> <corpus>=<home list>:<held list> ...
//! where each list file names one stream file per line.
//!
//! Provenance: written in this repository for TORUS-RECALL, 2026-12-19.

mod rel;

use om_torus::recall_store::{Rule, Store, Verdict, CARD_PARAMS};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Default, Clone, Copy)]
struct Tally {
    tokens: u64,
    steps: u64,
    drafted_steps: u64,
    drafted: u64,
    accepted: u64,
    hold: u64,
    miss: u64,
    ns: u128,
}

fn run(store: &Store, streams: &[(Vec<u32>, Option<u32>)], rule: Rule) -> Tally {
    let mut t = Tally::default();
    for (x, exclude) in streams {
        let n = x.len();
        let mut p = 1;
        while p < n {
            let t0 = Instant::now();
            let v = store.read(&x[..p], rule, *exclude);
            t.ns += t0.elapsed().as_nanos();
            let a = match &v {
                Verdict::Recall { tokens, .. } => {
                    t.drafted_steps += 1;
                    t.drafted += tokens.len() as u64;
                    tokens
                        .iter()
                        .zip(&x[p..])
                        .take_while(|(d, y)| d == y)
                        .count()
                }
                Verdict::Hold => {
                    t.hold += 1;
                    0
                }
                Verdict::Miss => {
                    t.miss += 1;
                    0
                }
            };
            t.accepted += a as u64;
            let emit = (a + 1).min(n - p);
            t.tokens += emit as u64;
            t.steps += 1;
            p += emit;
        }
    }
    t
}

/// `rel <tokenizer dir> <home list> <held list>`: arm TORUS-REL (card part 7), CODE only.
fn main_rel(args: &[String]) -> ExitCode {
    let dir = PathBuf::from(&args[0]);
    let program = match om_discover::vocabulary(&dir).and_then(|v| om_transduce::compile(&v)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("tokenizer in {}: {e:?}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_rust::LANGUAGE.into())
        .expect("rust grammar");
    let bytes_of = |id: u32| program.bytes_of(id).map(<[u8]>::to_vec);
    let mut load = |list: &str| -> (Vec<rel::Coded>, usize) {
        let mut out = Vec::new();
        let mut excluded = 0;
        for f in std::fs::read_to_string(list)
            .unwrap_or_else(|e| panic!("{list}: {e}"))
            .lines()
            .filter(|l| !l.is_empty())
        {
            let data = std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"));
            let ids = program
                .ingress(&data)
                .unwrap_or_else(|e| panic!("{f}: {e:?}"))
                .ids;
            match rel::code(&data, ids, &bytes_of, &mut parser) {
                Some(c) => out.push(c),
                None => excluded += 1,
            }
        }
        (out, excluded)
    };
    let (home, home_x) = load(&args[1]);
    let (held, held_x) = load(&args[2]);
    println!(
        "TORUS-REL CODE: home {} streams ({} excluded), held {} streams ({} excluded)",
        home.len(),
        home_x,
        held.len(),
        held_x
    );
    let pieces = om_torus::recall_store::Pieces::from_fn(program.id_count(), |id| {
        program.bytes_of(id)
    })
    .expect("byte table");
    let h = rel::Home::build(&home, pieces);
    let home_q: Vec<(&rel::Coded, Option<u32>)> =
        home.iter().enumerate().map(|(i, c)| (c, Some(i as u32))).collect();
    let held_q: Vec<(&rel::Coded, Option<u32>)> = held.iter().map(|c| (c, None)).collect();
    println!("split arm       T/S     cover   precision fb_steps fb_cover fb_prec  fb_acc/step ns/ask  tokens");
    for (split, qs) in [("HOME", &home_q), ("HELD", &held_q)] {
        let results: Vec<(rel::Arm, rel::Tally)> = std::thread::scope(|sc| {
            let hs: Vec<_> = rel::Arm::ALL
                .into_iter()
                .map(|a| {
                    let h = &h;
                    sc.spawn(move || (a, rel::run(h, qs, a)))
                })
                .collect();
            hs.into_iter().map(|x| x.join().unwrap()).collect()
        });
        let ntok: usize = qs.iter().map(|q| q.0.ids.len()).sum();
        for (a, t) in results {
            let div = |x: u64, y: u64| if y == 0 { 0.0 } else { x as f64 / y as f64 };
            println!(
                "{:<5} {:<9} {:<7.4} {:<7.4} {:<9.4} {:<8} {:<8.4} {:<8.4} {:<11.4} {:<7.0} {}",
                split,
                a.name(),
                div(t.tokens, t.steps),
                div(t.drafted_steps, t.steps),
                div(t.accepted, t.drafted),
                t.fb_steps,
                div(t.fb_drafted_steps, t.fb_steps),
                div(t.fb_accepted, t.fb_drafted),
                div(t.fb_accepted, t.fb_steps),
                t.ns as f64 / t.steps as f64,
                ntok
            );
        }
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("rel") {
        if args.len() != 4 {
            eprintln!("usage: recall-store-bench rel <tokenizer dir> <home list> <held list>");
            return ExitCode::FAILURE;
        }
        return main_rel(&args[1..]);
    }
    if args.len() < 2 {
        eprintln!("usage: recall-store-bench <tokenizer dir> NAME=home.list:held.list ...");
        return ExitCode::FAILURE;
    }
    let dir = PathBuf::from(&args[0]);
    let program = match om_discover::vocabulary(&dir).and_then(|v| om_transduce::compile(&v)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("tokenizer in {}: {e:?}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    let load = |list: &str| -> Vec<Vec<u32>> {
        std::fs::read_to_string(list)
            .unwrap_or_else(|e| panic!("{list}: {e}"))
            .lines()
            .filter(|l| !l.is_empty())
            .map(|f| {
                let data = std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"));
                program
                    .ingress(&data)
                    .unwrap_or_else(|e| panic!("{f}: {e:?}"))
                    .ids
            })
            .collect()
    };
    println!(
        "params: dims {} window {} degree {} cap {} seed {:#x}",
        CARD_PARAMS.dims, CARD_PARAMS.window, CARD_PARAMS.degree, CARD_PARAMS.cap, CARD_PARAMS.seed
    );
    println!("corpus split  rule    T/S     cover   precision acc/draft hold    miss    ns/ask  streams tokens store_tokens");
    for spec in &args[1..] {
        let (name, lists) = spec.split_once('=').expect("NAME=home:held");
        let (home_list, held_list) = lists.split_once(':').expect("home:held");
        let home = load(home_list);
        let held = load(held_list);
        let store = Store::build(CARD_PARAMS, &home).expect("store");
        let home_q: Vec<(Vec<u32>, Option<u32>)> = home
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), Some(i as u32)))
            .collect();
        let held_q: Vec<(Vec<u32>, Option<u32>)> = held.iter().map(|s| (s.clone(), None)).collect();
        for (split, qs) in [("HOME", &home_q), ("HELD", &held_q)] {
            let results: Vec<(Rule, Tally)> = std::thread::scope(|sc| {
                // Part 6's four rules; `scope` needs a byte table (part 7, `rel`).
                let hs: Vec<_> = Rule::ALL
                    .into_iter()
                    .filter(|r| *r != Rule::Scope)
                    .map(|r| {
                        let store = &store;
                        sc.spawn(move || (r, run(store, qs, r)))
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let ntok: usize = qs.iter().map(|q| q.0.len()).sum();
            for (r, t) in results {
                println!(
                    "{:<7} {:<5} {:<7} {:<7.4} {:<7.4} {:<9.4} {:<9.3} {:<7.4} {:<7.4} {:<7.0} {:<7} {:<6} {}",
                    name,
                    split,
                    r.name(),
                    t.tokens as f64 / t.steps as f64,
                    t.drafted_steps as f64 / t.steps as f64,
                    if t.drafted == 0 { 0.0 } else { t.accepted as f64 / t.drafted as f64 },
                    if t.drafted_steps == 0 { 0.0 } else { t.accepted as f64 / t.drafted_steps as f64 },
                    t.hold as f64 / t.steps as f64,
                    t.miss as f64 / t.steps as f64,
                    t.ns as f64 / t.steps as f64,
                    qs.len(),
                    ntok,
                    store.len()
                );
            }
        }
    }
    ExitCode::SUCCESS
}
