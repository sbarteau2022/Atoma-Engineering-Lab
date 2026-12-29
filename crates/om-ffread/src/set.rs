//! A seeded uniform sample of positions, and its rows on disk.
//!
//! Every candidate `(window, step)` has a key, the SHA-256 of a tag, the seed,
//! the window and the step. The sample is the `positions` candidates with the
//! smallest keys: a uniform draw without replacement that does not depend on
//! how many candidates there will be. A candidate that is in the sample so
//! far takes a slot; one that a later candidate pushes out gives its slot up.
//!
//! On disk: `inputs.bf16` and `outputs.bf16`, each slot's rows in layer order,
//! `width` bf16 values little-endian a row; `index.txt`, one line a position
//! in `(window, step)` order naming its slot; `receipt.txt`.
//!
//! Provenance: written in this repository (2026-12-29, packet T-6); no source
//! counterpart. Callers: main.rs, tests/stage_a.rs.

use om_ir::digest::hex;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

type Key = [u8; 32];

/// The key of one candidate.
pub fn key(seed: u64, window: u64, step: u64) -> Key {
    let mut h = Sha256::new();
    h.update(b"om-ffread-sample-1\n");
    for v in [seed, window, step] {
        h.update(v.to_le_bytes());
    }
    h.finalize().into()
}

/// The candidates with the smallest keys so far, each with its slot.
pub struct Sample {
    seed: u64,
    positions: usize,
    kept: BTreeMap<Key, (u64, u64, usize)>,
    pub seen: u64,
}

impl Sample {
    pub fn new(seed: u64, positions: usize) -> Result<Sample, String> {
        if positions == 0 {
            return Err("sample: zero positions asked for".into());
        }
        Ok(Sample {
            seed,
            positions,
            kept: BTreeMap::new(),
            seen: 0,
        })
    }

    /// The slot this candidate's rows go to, or `None` when it is not among
    /// the smallest so far.
    pub fn offer(&mut self, window: u64, step: u64) -> Option<usize> {
        self.seen += 1;
        let k = key(self.seed, window, step);
        let slot = if self.kept.len() < self.positions {
            self.kept.len()
        } else {
            let largest = *self.kept.keys().next_back()?;
            if k >= largest {
                return None;
            }
            self.kept.remove(&largest)?.2
        };
        self.kept.insert(k, (window, step, slot));
        Some(slot)
    }

    /// `(window, step, slot)` in `(window, step)` order; refused short of the
    /// count asked for.
    pub fn finish(self) -> Result<Vec<(u64, u64, usize)>, String> {
        if self.kept.len() != self.positions {
            return Err(format!(
                "sample: the source gave fewer candidates than positions (candidates={}, positions={})",
                self.seen, self.positions
            ));
        }
        let mut out: Vec<_> = self.kept.into_values().collect();
        out.sort_unstable();
        Ok(out)
    }
}

/// A float32 row that holds bf16 values, as their bytes. A value bf16 does
/// not hold is refused: the file would not be what the engine computed.
pub fn to_bf16(row: &[f32]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(2 * row.len());
    for (i, v) in row.iter().enumerate() {
        let bits = v.to_bits();
        if bits & 0xffff != 0 || !v.is_finite() {
            return Err(format!(
                "capture: a tapped value is not a finite bf16 (at={i}, bits={bits:08x})"
            ));
        }
        out.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
    Ok(out)
}

fn from_bf16(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)))
        .collect()
}

pub fn file_sha256(path: &Path) -> Result<[u8; 32], String> {
    let named = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = File::open(path).map_err(named)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(named)?;
        if n == 0 {
            return Ok(h.finalize().into());
        }
        h.update(&buf[..n]);
    }
}

/// The two row files of a set being written.
pub struct Writer {
    inputs: File,
    outputs: File,
    layers: usize,
    width: usize,
}

impl Writer {
    /// `dir` must not exist: a set is not written over.
    pub fn create(dir: &Path, layers: usize, width: usize) -> Result<Writer, String> {
        let named = |e: std::io::Error| format!("{}: {e}", dir.display());
        std::fs::create_dir(dir).map_err(named)?;
        Ok(Writer {
            inputs: File::create_new(dir.join("inputs.bf16")).map_err(named)?,
            outputs: File::create_new(dir.join("outputs.bf16")).map_err(named)?,
            layers,
            width,
        })
    }

    /// One position's `(input, output)` rows, one pair a layer.
    pub fn put<'a>(
        &self,
        slot: usize,
        rows: impl ExactSizeIterator<Item = (&'a [f32], &'a [f32])>,
    ) -> Result<(), String> {
        if rows.len() != self.layers {
            return Err(format!(
                "capture: another number of layers than the set's (got={}, expected={})",
                rows.len(),
                self.layers
            ));
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (input, output) in rows {
            if input.len() != self.width || output.len() != self.width {
                return Err(format!(
                    "capture: a row of another width (input={}, output={}, expected={})",
                    input.len(),
                    output.len(),
                    self.width
                ));
            }
            a.extend(to_bf16(input)?);
            b.extend(to_bf16(output)?);
        }
        let at = (slot * a.len()) as u64;
        let io = |e: std::io::Error| format!("capture: writing slot {slot}: {e}");
        self.inputs.write_all_at(&a, at).map_err(io)?;
        self.outputs.write_all_at(&b, at).map_err(io)
    }

    /// Writes the index and the receipt: `head`, then the set's own facts.
    pub fn finish(
        self,
        dir: &Path,
        head: &str,
        sample: Sample,
        tokens: &BTreeMap<(u64, u64), u32>,
    ) -> Result<String, String> {
        let named = |e: std::io::Error| format!("{}: {e}", dir.display());
        self.inputs.sync_all().map_err(named)?;
        self.outputs.sync_all().map_err(named)?;
        let seen = sample.seen;
        let picked = sample.finish()?;
        let mut index = String::new();
        for (w, s, slot) in &picked {
            let token = tokens
                .get(&(*w, *s))
                .ok_or(format!("capture: no token for window {w} step {s}"))?;
            let _ = writeln!(index, "{w} {s} {slot} {token}");
        }
        std::fs::write(dir.join("index.txt"), &index).map_err(named)?;
        let mut text = String::from(head);
        let _ = writeln!(
            text,
            "candidates {seen}\npositions {}\nlayers {}\nwidth {}\ninputs {}\noutputs {}\nindex {}",
            picked.len(),
            self.layers,
            self.width,
            hex(&file_sha256(&dir.join("inputs.bf16"))?),
            hex(&file_sha256(&dir.join("outputs.bf16"))?),
            hex(&file_sha256(&dir.join("index.txt"))?),
        );
        std::fs::write(dir.join("receipt.txt"), &text).map_err(named)?;
        Ok(text)
    }
}

/// One part of a set, held to its receipt.
#[derive(Debug)]
struct Part {
    inputs: File,
    outputs: File,
    slots: Vec<usize>,
    layers: usize,
    width: usize,
    /// The receipt without the lines that differ from part to part.
    shared: String,
    windows: std::ops::Range<usize>,
    weights: String,
    receipt_sha256: [u8; 32],
}

impl Part {
    fn open(dir: &Path) -> Result<Part, String> {
        let named = |e: std::io::Error| format!("{}: {e}", dir.display());
        let text = std::fs::read_to_string(dir.join("receipt.txt")).map_err(named)?;
        let field = |name: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
                .ok_or(format!("{}: the receipt has no {name}", dir.display()))
        };
        let count = |name: &str| {
            field(name)?
                .parse::<usize>()
                .map_err(|e| format!("{}: {name}: {e}", dir.display()))
        };
        let (n, layers, width) = (count("positions")?, count("layers")?, count("width")?);
        for (name, file) in [
            ("inputs", "inputs.bf16"),
            ("outputs", "outputs.bf16"),
            ("index", "index.txt"),
        ] {
            let found = hex(&file_sha256(&dir.join(file))?);
            if found != field(name)? {
                return Err(format!(
                    "score: {file} is not the file its receipt names (found={found}, receipt={})",
                    field(name)?
                ));
            }
        }
        let index = std::fs::read_to_string(dir.join("index.txt")).map_err(named)?;
        let slots = index
            .lines()
            .map(|l| {
                l.split(' ')
                    .nth(2)
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(format!("score: an index line without a slot: {l:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let distinct: BTreeSet<_> = slots.iter().filter(|s| **s < n).collect();
        if slots.len() != n || distinct.len() != n {
            return Err(format!(
                "score: the index does not name every slot once (lines={}, slots={}, positions={n})",
                slots.len(),
                distinct.len()
            ));
        }
        let expected = (n * layers * width * 2) as u64;
        let open = |file: &str| -> Result<File, String> {
            let f = File::open(dir.join(file)).map_err(named)?;
            let got = f.metadata().map_err(named)?.len();
            if got != expected {
                return Err(format!(
                    "score: {file} is of another size (bytes={got}, expected={expected})"
                ));
            }
            Ok(f)
        };
        let own = ["first", "candidates", "inputs", "outputs", "index"];
        let shared = text
            .lines()
            .filter(|l| !own.contains(&l.split(' ').next().unwrap_or_default()))
            .collect::<Vec<_>>()
            .join("\n");
        let first = count("first")?;
        Ok(Part {
            inputs: open("inputs.bf16")?,
            outputs: open("outputs.bf16")?,
            slots,
            layers,
            width,
            shared,
            windows: first..first + count("count")?,
            weights: field("weights")?.to_string(),
            receipt_sha256: Sha256::digest(text.as_bytes()).into(),
        })
    }
}

/// A set read back: its parts in window order.
#[derive(Debug)]
pub struct Set {
    parts: Vec<Part>,
    pub positions: usize,
    pub layers: usize,
    pub width: usize,
    /// The teacher's weights digest, in hex, as the receipts state it.
    pub weights: String,
    /// The SHA-256 of each part's receipt.
    pub receipts: Vec<[u8; 32]>,
}

impl Set {
    /// The parts must be of one capture (every receipt line that is not a
    /// part's own is the same), overlap in no window, and hold `positions`
    /// between them.
    pub fn open(dirs: &[PathBuf], positions: usize) -> Result<Set, String> {
        let mut parts = dirs
            .iter()
            .map(|d| Part::open(d))
            .collect::<Result<Vec<_>, _>>()?;
        parts.sort_by_key(|p| p.windows.start);
        let first = parts.first().ok_or("score: a set of no parts")?;
        if let Some(p) = parts.iter().find(|p| p.shared != first.shared) {
            return Err(format!(
                "score: two parts are of different captures (windows={:?} and {:?})",
                first.windows, p.windows
            ));
        }
        if let Some(w) = parts
            .windows(2)
            .find(|w| w[0].windows.end > w[1].windows.start)
        {
            return Err(format!(
                "score: two parts share windows ({:?} and {:?})",
                w[0].windows, w[1].windows
            ));
        }
        let n: usize = parts.iter().map(|p| p.slots.len()).sum();
        if n != positions {
            return Err(format!(
                "score: the set holds another number of positions (set={n}, asked={positions})"
            ));
        }
        Ok(Set {
            positions,
            layers: first.layers,
            width: first.width,
            weights: first.weights.clone(),
            receipts: parts.iter().map(|p| p.receipt_sha256).collect(),
            parts,
        })
    }

    /// The tapped `(input, output)` of `layer` at the `at`-th position.
    pub fn row(&self, layer: usize, at: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
        // The parts of one capture hold the same number of positions.
        let each = self.positions / self.parts.len();
        let part = &self.parts[at / each];
        let row = 2 * self.width;
        let offset = ((part.slots[at % each] * self.layers + layer) * row) as u64;
        let read = |f: &File| {
            let mut buf = vec![0u8; row];
            f.read_exact_at(&mut buf, offset)
                .map_err(|e| format!("score: layer {layer} position {at}: {e}"))?;
            Ok::<_, String>(from_bf16(&buf))
        };
        Ok((read(&part.inputs)?, read(&part.outputs)?))
    }
}
