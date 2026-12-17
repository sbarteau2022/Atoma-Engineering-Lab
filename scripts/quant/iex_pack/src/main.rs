//! Packer of PR-IEX-1 (ONE_MIND.md section 6): the bf16 weights of the linear
//! layers of Qwen3.5-0.8B as `w = beta * m * c`, `c` in +-{0,1,2,3,4,6,8,12},
//! one `m` in 1..=10 per 16 (X16) or 8 (X8) weights of a row, one float32
//! `beta` per row.
//!
//! Provenance: written in this repository (2026-12-16) from the frozen text of
//! PR-IEX-1, whose format and quantizer come from arXiv:2611.00486 v2, section
//! 3.5. Consumer: `scripts/quant/iex_run.py`; `scripts/quant/iex_pack_check.py`
//! derives matrices again without this code.
//!
//! Usage: iex-pack <checkpoint dir> <out dir> [--only <tensor name>]...
//!
//! Writes `X16.safetensors`, `X8.safetensors` and `pack.txt`. With `--only` the
//! files hold the named tensors and `pack.txt` says so; no arm may run them.
//!
//! The search, per row: `beta_j = f32(max|w| / 120 * 2^(-j/8))`, j = 0..7. Per
//! block and m: each |w| goes to the nearest `c * beta_j * m`, a tie to the
//! smaller c (`|w|` is compared with the midpoints, which are exact in
//! float64), and the squared errors are added in float64 in the order of the
//! weights. The least sum wins, a tie to the smaller m. The row's error is the
//! sum of its blocks' least sums in block order; the least wins, a tie to the
//! smaller j. A row of zeros stores beta = 0, m = 1, c = 0.
//!
//! Layout, per tensor `<name>` of N rows and K columns, block width B:
//!   `<name>.codes` U8 [N, K/2]    weight k is nibble k % 2 (0 = low) of byte
//!                                 k / 2: bit 3 the sign, bits 0..2 the index
//!                                 of c in {0,1,2,3,4,6,8,12}; a zero has no sign
//!   `<name>.mults` U8 [N, K/B/2]  m of block b, the same nibble order
//!   `<name>.beta`  F32 [N]

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const LEVELS: [u8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
/// Midpoints between neighbouring levels.
const MIDS: [f64; 7] = [0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0];
/// What each passed midpoint adds to the level.
const STEPS: [f64; 7] = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 4.0];
const MULTS: usize = 10;
const SCALES: usize = 8;
const TOP: f64 = 120.0;
const WIDTHS: [usize; 2] = [16, 8];
const NAMES: [&str; 2] = ["X16", "X8"];

const LANGUAGE: &str = "model.language_model.";
/// Not part of any arm: the vision tower and the multi-token head.
const IGNORED: [&str; 2] = ["model.visual.", "mtp."];
const LINEAR: [&str; 12] = [
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
/// Language tensors that stay float in every arm.
const FLOAT: [&str; 8] = [
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.conv1d.weight",
    "linear_attn.norm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
];
/// 18 * 5 + 6 * 4 + 24 * 3 + the head.
const PACKED: usize = 187;

fn stop(text: &str) -> ! {
    eprintln!("iex-pack: {text}");
    std::process::exit(2)
}

#[derive(PartialEq)]
enum Use {
    Pack,
    Float,
    Ignore,
}

/// What a tensor is for, by name; a name that fits nothing is refused.
fn use_of(name: &str) -> Use {
    if IGNORED.iter().any(|p| name.starts_with(p)) {
        return Use::Ignore;
    }
    let Some(rest) = name.strip_prefix(LANGUAGE) else {
        stop(&format!(
            "a tensor this block does not name (tensor={name})"
        ))
    };
    if rest == "embed_tokens.weight" {
        return Use::Pack;
    }
    if rest == "norm.weight" {
        return Use::Float;
    }
    let tail = rest
        .strip_prefix("layers.")
        .and_then(|r| r.split_once('.'))
        .filter(|(n, _)| n.parse::<u32>().is_ok())
        .map(|(_, t)| t);
    match tail {
        Some(t) if LINEAR.iter().any(|l| t.strip_suffix(".weight") == Some(l)) => Use::Pack,
        Some(t) if FLOAT.contains(&t) => Use::Float,
        _ => stop(&format!(
            "a tensor this block does not name (tensor={name})"
        )),
    }
}

/// One row packed at one width.
#[derive(Clone)]
struct Row {
    beta: f32,
    j: usize,
    err: f64,
    mults: Vec<u8>,
}

/// The errors of every m over every block of `row` at one beta, for both
/// widths: `out[w][block][m - 1]`.
fn block_errors(row: &[f64], beta: f64, out: &mut [Vec<[f64; MULTS]>; 2]) {
    let mut step = [0f64; MULTS];
    for (i, s) in step.iter_mut().enumerate() {
        *s = beta * (i + 1) as f64;
    }
    for (w, o) in out.iter_mut().enumerate() {
        o.clear();
        o.resize(row.len() / WIDTHS[w], [0.0; MULTS]);
    }
    let [wide, narrow] = out;
    for (k, &v) in row.iter().enumerate() {
        let mut e2 = [0f64; MULTS];
        for m in 0..MULTS {
            let mut c = 0.0;
            for i in 0..MIDS.len() {
                c += if v > MIDS[i] * step[m] { STEPS[i] } else { 0.0 };
            }
            let e = v - c * step[m];
            e2[m] = e * e;
        }
        let a = &mut wide[k / WIDTHS[0]];
        let b = &mut narrow[k / WIDTHS[1]];
        for m in 0..MULTS {
            a[m] += e2[m];
            b[m] += e2[m];
        }
    }
}

fn pack_row(row: &[f64], factors: &[f64; SCALES]) -> [Row; 2] {
    let top = row.iter().fold(0f64, |a, &v| a.max(v));
    let zero = |w: usize| Row {
        beta: 0.0,
        j: 0,
        err: 0.0,
        mults: vec![1; row.len() / WIDTHS[w]],
    };
    let mut best = [zero(0), zero(1)];
    if top == 0.0 {
        return best;
    }
    best[0].err = f64::INFINITY;
    best[1].err = f64::INFINITY;
    let mut errors = [Vec::new(), Vec::new()];
    for (j, f) in factors.iter().enumerate() {
        let beta = (top / TOP * f) as f32;
        block_errors(row, f64::from(beta), &mut errors);
        for w in 0..2 {
            let mut err = 0f64;
            let mut mults = Vec::with_capacity(errors[w].len());
            for block in &errors[w] {
                let mut at = 0;
                for m in 1..MULTS {
                    if block[m] < block[at] {
                        at = m;
                    }
                }
                err += block[at];
                mults.push(at as u8 + 1);
            }
            if err < best[w].err {
                best[w] = Row {
                    beta,
                    j,
                    err,
                    mults,
                };
            }
        }
    }
    best
}

fn nibbles(values: &[u8]) -> Vec<u8> {
    values.chunks(2).map(|p| p[0] | (p[1] << 4)).collect()
}

/// The codes of a row whose beta and multipliers are chosen.
fn codes(row: &[f64], negative: &[bool], r: &Row, width: usize) -> Vec<u8> {
    let beta = f64::from(r.beta);
    row.iter()
        .enumerate()
        .map(|(k, &v)| {
            let step = beta * f64::from(r.mults[k / width]);
            let i = MIDS.iter().filter(|&&mid| v > mid * step).count() as u8;
            if i > 0 && negative[k] {
                i | 8
            } else {
                i
            }
        })
        .collect()
}

#[derive(Default)]
struct Packed {
    codes: Vec<u8>,
    mults: Vec<u8>,
    beta: Vec<u8>,
    err: f64,
    energy: f64,
    scales: [u64; SCALES],
}

fn bf16(b: &[u8]) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
    ))
}

fn pack(raw: &[u8], rows: usize, cols: usize, factors: &[f64; SCALES]) -> [Packed; 2] {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    // Small pieces, taken in turn: this machine's cores are of two speeds.
    let piece = rows.div_ceil(threads * 8).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = |_: usize| {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let first = i * piece;
            if first >= rows {
                return done;
            }
            let mut out = [Packed::default(), Packed::default()];
            for n in first..(first + piece).min(rows) {
                let bytes = &raw[n * cols * 2..(n + 1) * cols * 2];
                let signed: Vec<f64> = bytes.chunks(2).map(bf16).collect();
                if signed.iter().any(|v| !v.is_finite()) {
                    stop(&format!("a weight that is not finite (row={n})"));
                }
                let negative: Vec<bool> = signed.iter().map(|v| *v < 0.0).collect();
                let row: Vec<f64> = signed.iter().map(|v| v.abs()).collect();
                let best = pack_row(&row, factors);
                let energy: f64 = row.iter().map(|v| v * v).sum();
                for w in 0..2 {
                    let r = &best[w];
                    out[w]
                        .codes
                        .extend(nibbles(&codes(&row, &negative, r, WIDTHS[w])));
                    out[w].mults.extend(nibbles(&r.mults));
                    out[w].beta.extend(r.beta.to_le_bytes());
                    out[w].err += r.err;
                    out[w].energy += energy;
                    out[w].scales[r.j] += 1;
                }
            }
            done.push((i, out));
        }
    };
    let mut parts: Vec<(usize, [Packed; 2])> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| s.spawn(move || work(t))).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    parts.sort_by_key(|p| p.0);
    let mut all = [Packed::default(), Packed::default()];
    for (_, part) in parts {
        for (a, p) in all.iter_mut().zip(part) {
            a.codes.extend(p.codes);
            a.mults.extend(p.mults);
            a.beta.extend(p.beta);
            a.err += p.err;
            a.energy += p.energy;
            for (x, y) in a.scales.iter_mut().zip(p.scales) {
                *x += y;
            }
        }
    }
    all
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

fn sha_file(path: &Path) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 22];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(hex(&h.finalize()));
        }
        h.update(&buf[..n]);
    }
}

struct Entry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: u64,
}

/// A safetensors file: the header's length, the header, the bytes in order.
fn write_safetensors(path: &Path, entries: &[Entry], body: &Path) -> std::io::Result<()> {
    let mut at = 0u64;
    let mut head = String::from("{");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            head.push(',');
        }
        head.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{},{}]}}",
            e.name,
            e.dtype,
            e.shape,
            at,
            at + e.bytes
        ));
        at += e.bytes;
    }
    head.push('}');
    while head.len() % 8 != 0 {
        head.push(' ');
    }
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&(head.len() as u64).to_le_bytes())?;
    f.write_all(head.as_bytes())?;
    std::io::copy(&mut File::open(body)?, &mut f)?;
    f.flush()
}

fn main() {
    if let Err(e) = run() {
        stop(&e.to_string());
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || !args.len().is_multiple_of(2) {
        stop("usage: iex-pack <checkpoint dir> <out dir> [--only <tensor name>]...");
    }
    let (dir, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let mut only = Vec::new();
    for p in args[2..].chunks(2) {
        if p[0] != "--only" {
            stop(&format!("unknown argument {}", p[0]));
        }
        only.push(p[1].clone());
    }
    if out.exists() {
        stop(&format!(
            "the output folder exists (path={})",
            out.display()
        ));
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
    files.sort();
    if files.is_empty() {
        stop("no safetensors file in the checkpoint folder");
    }
    std::fs::create_dir_all(&out)?;

    let mut factors = [0f64; SCALES];
    for (j, f) in factors.iter_mut().enumerate() {
        *f = 2f64.powf(-(j as f64) / 8.0);
    }
    let mut text = String::from("PR-IEX-1 packer\n");
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        text.push_str(&format!("source {name} sha256 {}\n", sha_file(f)?));
    }
    let bits: Vec<String> = factors
        .iter()
        .map(|f| format!("{:016x}", f.to_bits()))
        .collect();
    text.push_str(&format!("scale_factors {}\n", bits.join(" ")));
    if !only.is_empty() {
        text.push_str(&format!("partial {}\n", only.join(" ")));
    }

    let bodies = [out.join("X16.body"), out.join("X8.body")];
    let mut sinks = [
        BufWriter::new(File::create(&bodies[0])?),
        BufWriter::new(File::create(&bodies[1])?),
    ];
    let mut entries: [Vec<Entry>; 2] = [Vec::new(), Vec::new()];
    let (mut packed, mut ignored, mut float) = (0, 0, 0);
    for path in &files {
        let header = om_discover::safetensors::read_header(path)?;
        let mut f = File::open(path)?;
        // In the order of the file, so two runs write the same bytes.
        let mut tensors: Vec<_> = header.tensors.iter().collect();
        tensors.sort_by_key(|t| t.offset);
        for t in tensors {
            match use_of(&t.name) {
                Use::Ignore => {
                    ignored += 1;
                    continue;
                }
                Use::Float => {
                    float += 1;
                    continue;
                }
                Use::Pack => {}
            }
            if !only.is_empty() && !only.contains(&t.name) {
                continue;
            }
            let [rows, cols] = t.shape[..] else {
                stop(&format!(
                    "a linear layer that is no matrix (tensor={})",
                    t.name
                ))
            };
            let (rows, cols) = (rows as usize, cols as usize);
            if t.dtype != "BF16" || cols % 32 != 0 {
                stop(&format!(
                    "need bf16 and a multiple of 32 columns (tensor={}, dtype={}, columns={cols})",
                    t.name, t.dtype
                ));
            }
            let mut raw = vec![0u8; rows * cols * 2];
            f.seek(SeekFrom::Start(8 + header.header_bytes + t.offset))?;
            f.read_exact(&mut raw)?;
            let both = pack(&raw, rows, cols, &factors);
            for (w, p) in both.iter().enumerate() {
                let parts = [
                    ("codes", "U8", vec![rows, cols / 2], &p.codes),
                    ("mults", "U8", vec![rows, cols / WIDTHS[w] / 2], &p.mults),
                    ("beta", "F32", vec![rows], &p.beta),
                ];
                let mut line = format!("{} {} {rows} {cols}", NAMES[w], t.name);
                for (part, dtype, shape, bytes) in parts {
                    sinks[w].write_all(bytes)?;
                    line.push_str(&format!(" {part} {}", sha(bytes)));
                    entries[w].push(Entry {
                        name: format!("{}.{part}", t.name),
                        dtype,
                        shape,
                        bytes: bytes.len() as u64,
                    });
                }
                text.push_str(&format!(
                    "{line} relative_error {:.6e} scales {:?}\n",
                    p.err / p.energy,
                    p.scales
                ));
            }
            packed += 1;
        }
    }
    let want = if only.is_empty() { PACKED } else { only.len() };
    if packed != want {
        stop(&format!("linear layers packed (got={packed}, need={want})"));
    }
    text.push_str(&format!(
        "tensors packed {packed} float {float} ignored {ignored}\n"
    ));
    for w in 0..2 {
        sinks[w].flush()?;
        let path = out.join(format!("{}.safetensors", NAMES[w]));
        write_safetensors(&path, &entries[w], &bodies[w])?;
        std::fs::remove_file(&bodies[w])?;
        text.push_str(&format!(
            "{}.safetensors sha256 {}\n",
            NAMES[w],
            sha_file(&path)?
        ));
    }
    std::fs::write(out.join("pack.txt"), &text)?;
    println!("iex-pack: {packed} matrices packed");
    Ok(())
}

// `LEVELS` is what the steps add up to: the codes are its indices.
const _: () = {
    let mut sum = 0;
    let mut i = 0;
    while i < STEPS.len() {
        sum += STEPS[i] as u8;
        assert!(sum == LEVELS[i + 1]);
        // A midpoint is halfway between its neighbours.
        assert!((MIDS[i] * 2.0) as u8 == LEVELS[i] + LEVELS[i + 1]);
        i += 1;
    }
};
