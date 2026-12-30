//! Scores the reads of a checkpoint's own feed-forward blocks against a
//! captured [`crate::set`], and applies the decision rule of PR-DECOUPLE-1
//! stage (a).
//!
//! Every read runs through `om_torus::ff_read::read_gated` in `f64` on rows
//! read exactly from the checkpoint (`om_discover::affine`), and its bytes are
//! the rows it touched at the checkpoint's own row cost.
//!
//! Provenance: written in this repository (2026-12-29, packet T-6); no source
//! counterpart. Callers: main.rs, tests/stage_a.rs.

use crate::set::Set;
use om_discover::{discover, Checkpoint};
use om_ir::digest::hex;
use om_torus::ff_read::{read_gated, Gated, RowCost, Select, Touched};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::PathBuf;

/// The rule's numbers, stated in the block.
pub const BOUND: f64 = 0.10;
pub const FULL_STOP: f64 = 0.02;
pub const WIDTHS: [usize; 3] = [1792, 896, 448];

/// What `om-ffread score` is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScoreArgs {
    pub model: PathBuf,
    /// The same model at fewer bits (the precision control).
    pub fewer_bits: PathBuf,
    /// The parts of the captured set.
    pub sets: Vec<PathBuf>,
    pub out: PathBuf,
    pub positions: usize,
    pub seed: u64,
    pub threads: usize,
}

/// The nearest-rank percentile: the `ceil(q * n / 100)`-th smallest value.
pub fn percentile(values: &[f64], q: usize) -> Result<f64, String> {
    if values.is_empty() || q == 0 || q > 100 || values.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "percentile: no finite values or no such rank (values={}, q={q})",
            values.len()
        ));
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Ok(sorted[(q * sorted.len()).div_ceil(100) - 1])
}

/// One read's error over the set, and its bytes a token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub median: f64,
    pub p95: f64,
    pub bytes: u64,
}

/// The scores of one layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub full: Score,
    pub fewer_bits: Score,
    /// Gate-top-K and its random-K control, in the order of [`WIDTHS`].
    pub gate: Vec<Score>,
    pub random: Vec<Score>,
}

impl Layer {
    /// The index in [`WIDTHS`] of the layer's read: of the widths that meet
    /// the bound, read fewer bytes than the block and beat the random
    /// control, the one with the fewest bytes.
    pub fn passes_at(&self) -> Option<usize> {
        (0..self.gate.len())
            .filter(|i| {
                let g = &self.gate[*i];
                g.p95 <= BOUND && g.bytes < self.full.bytes && g.p95 < self.random[*i].p95
            })
            .min_by_key(|i| self.gate[*i].bytes)
    }

    /// Whether the same block at fewer bits is no worse on both counts.
    pub fn dominated(&self, at: usize) -> bool {
        self.fewer_bits.bytes <= self.gate[at].bytes && self.fewer_bits.p95 <= self.gate[at].p95
    }
}

/// The `k` units of a layer's random control, in ascending order: the ones
/// with the smallest seeded keys.
pub fn random_units(seed: u64, layer: usize, units: usize, k: usize) -> Vec<usize> {
    let mut keyed: Vec<([u8; 32], usize)> = (0..units)
        .map(|j| {
            let mut h = Sha256::new();
            h.update(b"om-ffread-random-1\n");
            for v in [seed, layer as u64, j as u64] {
                h.update(v.to_le_bytes());
            }
            (h.finalize().into(), j)
        })
        .collect();
    keyed.sort_unstable();
    let mut out: Vec<usize> = keyed.into_iter().take(k).map(|(_, j)| j).collect();
    out.sort_unstable();
    out
}

struct Block {
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    value: Vec<Vec<f64>>,
    cost: RowCost,
}

impl Block {
    fn load(ck: &Checkpoint, layer: usize) -> Result<Block, String> {
        let at = format!("language_model.model.layers.{layer}.mlp.");
        let name = format!("{at}gate_proj.weight");
        let units = ck
            .shards
            .iter()
            .flat_map(|s| &s.header.tensors)
            .find(|t| t.name == name)
            .and_then(|t| t.shape.first().copied())
            .ok_or(format!("score: the checkpoint has no {name}"))?;
        let d = u64::from(ck.description.hidden_size);
        let read = |m: &str, out, inf| {
            ck.affine_rows(&format!("{at}{m}"), out, inf)
                .map_err(|e| e.to_string())
        };
        let gate = read("gate_proj", units, d)?;
        let up = read("up_proj", units, d)?;
        let down = read("down_proj", d, units)?;
        let format = (gate.bits, gate.group);
        if (up.bits, up.group) != format || (down.bits, down.group) != format {
            return Err(format!(
                "score: layer {layer}'s matrices are stored in different formats"
            ));
        }
        Ok(Block {
            value: down.transposed(),
            gate: gate.rows,
            up: up.rows,
            // A bf16 scale and a bf16 bias a group.
            cost: RowCost {
                bits: u8::try_from(format.0).map_err(|e| e.to_string())?,
                group: u32::try_from(format.1).map_err(|e| e.to_string())?,
                side: 4,
            },
        })
    }

    fn units(&self, kept: &[usize]) -> Block {
        let pick = |m: &[Vec<f64>]| kept.iter().map(|j| m[*j].clone()).collect();
        Block {
            gate: pick(&self.gate),
            up: pick(&self.up),
            value: pick(&self.value),
            cost: self.cost,
        }
    }

    /// The error of one read at every position of the set.
    fn errors(
        &self,
        set: &Set,
        layer: usize,
        select: Select,
        threads: usize,
    ) -> Result<(Vec<f64>, Score), String> {
        let n = set.positions;
        let one = |at: usize| -> Result<(f64, Touched), String> {
            let (h, y) = set.row(layer, at)?;
            let ff = Gated {
                gate: &self.gate,
                up: &self.up,
                value: &self.value,
            };
            let (read, touched) = read_gated(&h, &ff, select)
                .map_err(|e| format!("score: layer {layer} position {at}: {e:?}"))?;
            Ok((relative(&read, &y)?, touched))
        };
        let share = n.div_ceil(threads);
        let parts: Vec<Result<Vec<(f64, Touched)>, String>> = std::thread::scope(|s| {
            let one = &one;
            let workers: Vec<_> = (0..threads)
                .map(|t| s.spawn(move || (t * share..n.min((t + 1) * share)).map(one).collect()))
                .collect();
            workers
                .into_iter()
                .map(|w| {
                    w.join()
                        .map_err(|_| "score: a worker panicked".to_string())?
                })
                .collect()
        });
        let mut all = Vec::with_capacity(n);
        for p in parts {
            all.extend(p?);
        }
        let touched = all.first().ok_or("score: an empty set")?.1;
        if all.iter().any(|(_, t)| *t != touched) {
            return Err(format!(
                "score: layer {layer}: positions read different row counts"
            ));
        }
        let errors: Vec<f64> = all.into_iter().map(|(e, _)| e).collect();
        let score = Score {
            median: percentile(&errors, 50)?,
            p95: percentile(&errors, 95)?,
            bytes: touched
                .bytes(set.width, self.cost, self.cost, 0)
                .map_err(|e| format!("score: {e:?}"))?,
        };
        Ok((errors, score))
    }
}

/// `||read - tapped|| / ||tapped||`.
pub fn relative(read: &[f64], tapped: &[f64]) -> Result<f64, String> {
    let square = |v: f64| v * v;
    let miss: f64 = read.iter().zip(tapped).map(|(a, b)| square(a - b)).sum();
    let size: f64 = tapped.iter().map(|b| square(*b)).sum();
    if read.len() != tapped.len() || size == 0.0 {
        return Err(format!(
            "score: a tapped row is zero or of another width (read={}, tapped={})",
            read.len(),
            tapped.len()
        ));
    }
    Ok((miss / size).sqrt())
}

/// The first layer whose whole-block control is over [`FULL_STOP`], if any:
/// then stage (a) is void and no read is scored.
pub fn void_at(full: &[Score]) -> Option<usize> {
    full.iter().position(|s| s.p95 > FULL_STOP)
}

/// The verdict lines of a scored teacher: a line a layer, then the total.
pub fn verdict(layers: &[Layer]) -> String {
    let mut text = String::new();
    let (mut passed, mut dominated, mut saved) = (0usize, 0usize, 0u64);
    for (l, s) in layers.iter().enumerate() {
        let line = match s.passes_at() {
            Some(i) => {
                passed += 1;
                saved += s.full.bytes - s.gate[i].bytes;
                let over = s.dominated(i);
                dominated += usize::from(over);
                format!("PASS K={} fewer_bits_no_worse={over}", WIDTHS[i])
            }
            None => "NO GAIN".to_string(),
        };
        let _ = writeln!(text, "verdict layer {l} {line}");
    }
    let whole = if passed > 0 { "PASS" } else { "NO GAIN" };
    let _ = writeln!(
        text,
        "stage-a {whole} layers_passed {passed} of {} fewer_bits_no_worse {dominated} bytes_saved_a_token {saved}",
        layers.len()
    );
    text
}

pub fn run(args: &ScoreArgs) -> Result<String, String> {
    if args.threads == 0 {
        return Err("score: --threads is 0".into());
    }
    std::fs::create_dir(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let set = Set::open(&args.sets, args.positions)?;
    let open = |dir: &PathBuf| -> Result<(Checkpoint, String), String> {
        let ck = discover(dir).map_err(|e| e.to_string())?;
        let digest = hex(&ck.weights_digest().map_err(|e| e.to_string())?);
        Ok((ck, digest))
    };
    let (ck, digest) = open(&args.model)?;
    let (small, small_digest) = open(&args.fewer_bits)?;
    if digest != set.weights {
        return Err(format!(
            "score: the set was captured from other weights (set={}, model={digest})",
            set.weights
        ));
    }
    let shape = |c: &Checkpoint| {
        (
            c.description.layers.len(),
            c.description.hidden_size as usize,
        )
    };
    if shape(&ck) != (set.layers, set.width) || shape(&small) != shape(&ck) {
        return Err("score: the set and the two checkpoints are of different shapes".into());
    }
    let mut text = format!(
        "om-ffread-score 1\nweights {digest}\nfewer_bits {small_digest}\n{}positions {}\nseed {}\n\
         bound {BOUND}\nfull_stop {FULL_STOP}\nwidths {WIDTHS:?}\n",
        set.receipts
            .iter()
            .map(|r| format!("set {}\n", hex(r)))
            .collect::<String>(),
        args.positions,
        args.seed
    );
    let mut raw = Sha256::new();
    let mut raw_bytes = Vec::new();
    let mut keep =
        |text: &mut String, l: usize, name: &str, cost: RowCost, got: (Vec<f64>, Score)| {
            for e in &got.0 {
                raw_bytes.extend_from_slice(&e.to_le_bytes());
            }
            let _ = writeln!(
                text,
                "layer {l} {name} median {:.6} p95 {:.6} bytes {} cost {}b/{}/{}",
                got.1.median, got.1.p95, got.1.bytes, cost.bits, cost.group, cost.side
            );
            eprintln!("layer {l} {name} done");
            got.1
        };
    let write = |text: &str| {
        std::fs::write(args.out.join("score.txt"), text)
            .map_err(|e| format!("{}: {e}", args.out.display()))
    };

    // The control first, over every layer, before any read under test runs.
    let mut full = Vec::with_capacity(set.layers);
    for l in 0..set.layers {
        let b = Block::load(&ck, l)?;
        let got = b.errors(&set, l, Select::All, args.threads)?;
        full.push(keep(&mut text, l, "full", b.cost, got));
    }
    if let Some(l) = void_at(&full) {
        let _ = writeln!(text, "stage-a VOID full control over its stop at layer {l}");
        write(&text)?;
        return Ok(text);
    }
    let mut layers = Vec::with_capacity(set.layers);
    for (l, full) in full.into_iter().enumerate() {
        let b = Block::load(&ck, l)?;
        let (mut gate, mut random) = (Vec::new(), Vec::new());
        for k in WIDTHS {
            let got = b.errors(&set, l, Select::GateTopK(k), args.threads)?;
            gate.push(keep(&mut text, l, &format!("gate-{k}"), b.cost, got));
            let some = b.units(&random_units(args.seed, l, b.gate.len(), k));
            let got = some.errors(&set, l, Select::All, args.threads)?;
            random.push(keep(&mut text, l, &format!("random-{k}"), b.cost, got));
        }
        let s = Block::load(&small, l)?;
        let got = s.errors(&set, l, Select::All, args.threads)?;
        let fewer_bits = keep(&mut text, l, "fewer-bits", s.cost, got);
        layers.push(Layer {
            full,
            fewer_bits,
            gate,
            random,
        });
    }
    raw.update(&raw_bytes);
    std::fs::write(args.out.join("errors.f64"), &raw_bytes)
        .map_err(|e| format!("{}: {e}", args.out.display()))?;
    let _ = writeln!(text, "errors {}", hex(&raw.finalize()));
    text.push_str(&verdict(&layers));
    write(&text)?;
    Ok(text)
}
