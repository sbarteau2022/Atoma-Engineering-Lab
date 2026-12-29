//! The PR-MEM-3 run and the reader.
//!
//! Called by the `om-bench` binary (`mem3 run`, `mem3 read`) and by the crate
//! tests (packet P8-05, ONE_MIND.md §6, §8.4.4).
//!
//! Provenance: PR-MEM-3 blocks "Reading", "Decision" and "Procedure", and
//! Amendment 1 (a realisation with no matched control is UNDETERMINED and
//! counts in the K-CODE denominator, not the numerator). The `h` values are
//! the ones [`crate::run_mem3_measure`] prints; this module parses them and
//! does not recompute four-point arithmetic. A component under 64 nodes is
//! excluded by rule. The flat control decides nothing. K-TRACE is not in this
//! run. Nothing here trains or measures quality.
//!
//! The ten K-CODE repositories are the block's list. The gate is applied only
//! when all ten are present. One FLATTER graph closes K-CODE. K-MIND absent
//! is undetermined.

use crate::controls::{self, ControlFail};
use crate::graph::{largest_component_size, parse_edge_file};
use crate::run_mem3_measure;
use crate::sha256_hex;
use std::fs;
use std::io;
use std::path::Path;

/// PR-MEM-3: a largest component of fewer than 64 nodes is excluded by rule.
pub const MIN_ADMITTED_NODES: usize = 64;

/// The ten K-CODE repositories, in the block's order. The stem is the edge-file
/// name without `.edges`.
pub const K_CODE_REPOS: &[(&str, &str)] = &[
    ("code-elle", "Elle"),
    ("code-metahackathon", "MetaHackathon"),
    ("code-ple-harness", "PLE-Harness"),
    ("code-rust-ts-tokio-inference-engine", "engine repository"),
    ("code-semdag-ir-bm25", "SemDag-IR-BM25"),
    ("code-atoma-rust-runtime", "atoma-rust-runtime"),
    ("code-elle-worker", "elle-worker"),
    ("code-atoma-vite", "Vite application"),
    (
        "code-dynanic-hyperbolic-neural-graph",
        "Dynanic-Hyperbolic-Neural-Graph",
    ),
    ("code-atoma-engineering-lab", "this repository"),
];

const PREDICTION: &str = "\
prediction mixed_curvature
statement hyperbolic-with-euclidean-inner beats hyperbolic-alone
owner 2026-12-15
status NOT-MEASURED
reason this run measures graph hyperbolicity; it trains nothing and measures no quality
pr-mem-3s NOT-RUN k-mind export is packet P8-04
";

/// Why `mem3 run` stopped before writing a graph.
#[derive(Debug)]
pub enum RunFail {
    Io(io::Error),
    Control(ControlFail),
    /// The output directory holds a file `mem3 run` does not write (only
    /// `*.edges` and `*.raw`). The run refuses rather than delete it.
    ForeignFile(std::path::PathBuf),
}

impl std::fmt::Display for RunFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunFail::Io(e) => write!(f, "mem3 run: {e}"),
            RunFail::Control(e) => write!(f, "mem3 run: {e}"),
            RunFail::ForeignFile(p) => write!(
                f,
                "mem3 run: output directory holds a file mem3 run does not write, refusing to replace it: {}",
                p.display()
            ),
        }
    }
}

impl std::error::Error for RunFail {}

/// Why `mem3 read` refused the raw lines. The name is the cause.
#[derive(Debug)]
pub enum ReadFail {
    /// The bytes on disk are not the digest the raw lines record.
    EdgeDigest {
        graph: String,
        which: String,
    },
    /// The tree control's twenty batch values are not all exactly 0.
    TreeNotZero {
        graph: String,
    },
    /// A measured block does not have twenty batch lines.
    BatchCount {
        graph: String,
        which: String,
        found: usize,
    },
    /// A measured graph does not have twenty matched-random realisations.
    RealisationCount {
        graph: String,
        found: usize,
    },
    /// The raw file is not the layout `mem3 run` writes.
    Malformed {
        graph: String,
        detail: String,
    },
    Io(io::Error),
}

impl std::fmt::Display for ReadFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadFail::EdgeDigest { graph, which } => write!(
                f,
                "edge-file digest is not the digest recorded in the raw lines ({graph} {which})"
            ),
            ReadFail::TreeNotZero { graph } => {
                write!(f, "tree control h is not exactly 0 ({graph})")
            }
            ReadFail::BatchCount {
                graph,
                which,
                found,
            } => write!(f, "other than twenty batches ({graph} {which} has {found})"),
            ReadFail::RealisationCount { graph, found } => {
                write!(f, "other than twenty realisations ({graph} has {found})")
            }
            ReadFail::Malformed { graph, detail } => {
                write!(f, "malformed raw lines ({graph}: {detail})")
            }
            ReadFail::Io(e) => write!(f, "mem3 read: {e}"),
        }
    }
}

impl std::error::Error for ReadFail {}

/// Measure every `*.edges` file in `graphs_dir` and the controls that can be
/// built, and write one raw file per graph under `out_dir`.
///
/// A component the measurer refuses (over 8,192 nodes, malformed, too small
/// for a quadruple) is written as that refusal. The graph is not shrunk.
///
/// The output directory is built in a sibling staging directory and swapped
/// in whole, so a failed run leaves an earlier output as it was and a
/// finished run carries no stale files. An output directory holding anything
/// but `*.edges` and `*.raw` files is refused with [`RunFail::ForeignFile`].
pub fn run_dir(graphs_dir: &Path, out_dir: &Path) -> Result<(), RunFail> {
    // The output directory is replaced whole, so stale files from an earlier
    // run never mix with this one. It may only hold what `mem3 run` writes;
    // anything else (a receipt, a reader output) is refused by name, never
    // deleted.
    if out_dir.exists() {
        for ent in fs::read_dir(out_dir).map_err(RunFail::Io)? {
            let path = ent.map_err(RunFail::Io)?.path();
            let ext = path.extension().and_then(|s| s.to_str());
            if !path.is_file() || !matches!(ext, Some("edges") | Some("raw")) {
                return Err(RunFail::ForeignFile(path));
            }
        }
    }
    let parent = match out_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => Path::new(".").to_path_buf(),
    };
    fs::create_dir_all(&parent).map_err(RunFail::Io)?;
    let base = out_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("out");
    // Stage every output in a sibling directory so a refusal (or any other
    // failure) leaves the requested output directory untouched.
    let stage = parent.join(format!(".{base}-staging"));
    let previous = parent.join(format!(".{base}-previous"));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(RunFail::Io)?;

    let mut names = Vec::new();
    for ent in fs::read_dir(graphs_dir).map_err(RunFail::Io)? {
        let ent = ent.map_err(RunFail::Io)?;
        let path = ent.path();
        if path.extension().and_then(|s| s.to_str()) != Some("edges") {
            continue;
        }
        if !path.is_file() {
            continue;
        }
        names.push(path);
    }
    names.sort();
    for path in names {
        if let Err(e) = run_one(&path, &stage) {
            let _ = fs::remove_dir_all(&stage);
            return Err(e);
        }
    }
    // Swap: the old output is set aside, the stage moved in, and the old
    // output put back if the move fails. It is removed only once the new
    // output is in place.
    let had_previous = out_dir.exists();
    if had_previous {
        let _ = fs::remove_dir_all(&previous);
        fs::rename(out_dir, &previous).map_err(RunFail::Io)?;
    }
    if let Err(e) = fs::rename(&stage, out_dir) {
        if had_previous {
            let _ = fs::rename(&previous, out_dir);
        }
        let _ = fs::remove_dir_all(&stage);
        return Err(RunFail::Io(e));
    }
    if had_previous {
        fs::remove_dir_all(&previous).map_err(RunFail::Io)?;
    }
    Ok(())
}

fn run_one(path: &Path, out_dir: &Path) -> Result<(), RunFail> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("graph")
        .to_string();
    let bytes = fs::read(path).map_err(RunFail::Io)?;
    fs::write(out_dir.join(format!("{stem}.edges")), &bytes).map_err(RunFail::Io)?;
    let mut raw = String::new();
    raw.push_str("om-bench mem3 raw 1\n");
    raw.push_str(&format!("graph {stem}\n"));
    raw.push_str(&format!("kind {}\n", kind_of(&stem)));
    match run_mem3_measure(&bytes) {
        Err(refuse) => {
            raw.push_str("corpus\n");
            raw.push_str(&format!("refused {refuse}\n"));
        }
        Ok(measured) => {
            raw.push_str("corpus\n");
            raw.push_str(&measured);
            let built = controls::build_controls(
                &bytes,
                controls::ACCEPTED_SWAPS_PER_EDGE,
                controls::ATTEMPT_CAP_PER_EDGE,
                controls::REALISATIONS,
            )
            .map_err(RunFail::Control)?;
            fs::write(out_dir.join(format!("{stem}.tree.edges")), &built.tree)
                .map_err(RunFail::Io)?;
            raw.push_str("tree\n");
            match run_mem3_measure(&built.tree) {
                Ok(text) => raw.push_str(&text),
                Err(refuse) => raw.push_str(&format!("refused {refuse}\n")),
            }
            for real in &built.random {
                raw.push_str(&format!("random {}\n", real.r));
                if let Some(edge) = &real.bytes {
                    let name = format!("{stem}.random-{:02}.edges", real.r);
                    fs::write(out_dir.join(name), edge).map_err(RunFail::Io)?;
                    match run_mem3_measure(edge) {
                        Ok(text) => raw.push_str(&text),
                        Err(refuse) => raw.push_str(&format!("refused {refuse}\n")),
                    }
                } else {
                    raw.push_str(&format!("no-matched-control attempts {}\n", real.attempts));
                }
            }
            for real in &built.flat {
                let name = format!("{stem}.flat-{:02}.edges", real.r);
                fs::write(out_dir.join(name), &real.bytes).map_err(RunFail::Io)?;
                raw.push_str(&format!("flat {}\n", real.r));
                match run_mem3_measure(&real.bytes) {
                    Ok(text) => raw.push_str(&text),
                    Err(refuse) => raw.push_str(&format!("refused {refuse}\n")),
                }
            }
        }
    }
    fs::write(out_dir.join(format!("{stem}.raw")), raw).map_err(RunFail::Io)?;
    Ok(())
}

fn kind_of(stem: &str) -> &'static str {
    if K_CODE_REPOS.iter().any(|(s, _)| *s == stem) {
        "K-CODE"
    } else if stem == "mind-content" {
        "K-MIND"
    } else if stem == "mind-semantic" {
        "K-MIND-SEMANTIC"
    } else {
        "OTHER"
    }
}

/// Print the reading of each graph and the decision of each kind.
///
/// Refuses, by name, raw lines whose edge-file digest is not the digest
/// recorded in those lines, a tree control whose `h` is not exactly 0, and a
/// graph with other than twenty batches or twenty realisations.
pub fn read_dir(raw_dir: &Path) -> Result<String, ReadFail> {
    let mut raws = Vec::new();
    for ent in fs::read_dir(raw_dir).map_err(ReadFail::Io)? {
        let ent = ent.map_err(ReadFail::Io)?;
        let path = ent.path();
        if path.extension().and_then(|s| s.to_str()) == Some("raw") {
            raws.push(path);
        }
    }
    raws.sort();
    let mut graphs = Vec::new();
    for path in raws {
        graphs.push(read_one(raw_dir, &path)?);
    }
    Ok(render(&graphs))
}

struct GraphRead {
    name: String,
    line: String,
    class: Class,
}

enum Class {
    /// Not a K-CODE or K-MIND input to the gate (semantic, other).
    Reported,
    Refused,
    Excluded,
    /// Admitted: has a reading. `tree_like` / `flatter` are the gate's inputs.
    Admitted {
        tree_like: bool,
        flatter: bool,
    },
}

fn parse_raw_file(raw_path: &Path) -> Result<(String, Parsed), ReadFail> {
    let stem = raw_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("graph")
        .to_string();
    let text = fs::read_to_string(raw_path).map_err(ReadFail::Io)?;
    let parsed = parse_raw(&stem, &text)?;
    if parsed.name != stem {
        return Err(ReadFail::Malformed {
            graph: stem,
            detail: "graph line does not match the raw file name".to_string(),
        });
    }
    Ok((stem, parsed))
}

fn read_tree_measure(dir: &Path, stem: &str, tree: &SectionBody) -> Result<Measure, ReadFail> {
    let tree_m = match tree {
        SectionBody::Measured(m) => m.clone(),
        SectionBody::Refused(reason) => {
            return Err(ReadFail::Malformed {
                graph: stem.to_string(),
                detail: format!("tree control was refused: {reason}"),
            });
        }
        SectionBody::NoMatch { .. } => {
            return Err(ReadFail::Malformed {
                graph: stem.to_string(),
                detail: "tree control is not a measurement".to_string(),
            });
        }
    };
    check_measure(dir, stem, "tree", &format!("{stem}.tree.edges"), &tree_m)?;
    if tree_m.batches.len() != 20 || tree_m.batches.iter().any(|h| *h != 0.0) {
        // Batch count is reported first when it is the thing that is wrong.
        if tree_m.batches.len() != 20 {
            return Err(ReadFail::BatchCount {
                graph: stem.to_string(),
                which: "tree".to_string(),
                found: tree_m.batches.len(),
            });
        }
        return Err(ReadFail::TreeNotZero {
            graph: stem.to_string(),
        });
    }
    Ok(tree_m)
}

fn collect_random_measures(
    dir: &Path,
    stem: &str,
    randoms: &[SectionBody],
) -> Result<(bool, Vec<f64>), ReadFail> {
    if randoms.len() != 20 {
        return Err(ReadFail::RealisationCount {
            graph: stem.to_string(),
            found: randoms.len(),
        });
    }
    let mut undetermined = false;
    let mut hs: Vec<f64> = Vec::new();
    for (idx, body) in randoms.iter().enumerate() {
        let r = idx as u64 + 1;
        let which = format!("random {r}");
        match body {
            SectionBody::NoMatch { attempts } => {
                let _ = attempts;
                undetermined = true;
            }
            SectionBody::Refused(_) => undetermined = true,
            SectionBody::Measured(m) => {
                check_measure(dir, stem, &which, &format!("{stem}.random-{r:02}.edges"), m)?;
                if m.batches.len() != 20 {
                    return Err(ReadFail::BatchCount {
                        graph: stem.to_string(),
                        which,
                        found: m.batches.len(),
                    });
                }
                let mean = m.batches.iter().sum::<f64>() / (m.batches.len() as f64);
                hs.push(mean);
            }
        }
    }
    Ok((undetermined, hs))
}

fn check_flat_measures(dir: &Path, stem: &str, flats: &[SectionBody]) -> Result<(), ReadFail> {
    for (idx, body) in flats.iter().enumerate() {
        let r = idx as u64 + 1;
        if let SectionBody::Measured(m) = body {
            check_measure(
                dir,
                stem,
                &format!("flat {r}"),
                &format!("{stem}.flat-{r:02}.edges"),
                m,
            )?;
            if m.batches.len() != 20 {
                return Err(ReadFail::BatchCount {
                    graph: stem.to_string(),
                    which: format!("flat {r}"),
                    found: m.batches.len(),
                });
            }
        }
    }
    Ok(())
}

fn determine_reading(
    undetermined: bool,
    hs: &[f64],
    corpus: &Measure,
) -> (&'static str, bool, bool) {
    if undetermined {
        return ("UNDETERMINED", false, false);
    }
    let band_lo = hs.iter().copied().fold(f64::INFINITY, f64::min);
    let band_hi = hs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let below = corpus.batches.iter().all(|h| *h < band_lo);
    let above = corpus.batches.iter().all(|h| *h > band_hi);
    if below {
        ("TREE-LIKE", true, false)
    } else if above {
        ("FLATTER", false, true)
    } else {
        ("AS-RANDOM", false, false)
    }
}

fn is_semantic_graph(stem: &str) -> bool {
    stem == "mind-semantic" || kind_of(stem) == "OTHER"
}

fn read_one(dir: &Path, raw_path: &Path) -> Result<GraphRead, ReadFail> {
    let (stem, parsed) = parse_raw_file(raw_path)?;
    if let Corpus::Refused(reason) = &parsed.corpus {
        return Ok(GraphRead {
            name: stem.clone(),
            line: format!("graph {stem} refused {reason}"),
            class: Class::Refused,
        });
    }
    let corpus = match &parsed.corpus {
        Corpus::Measured(m) => m,
        Corpus::Refused(_) => unreachable!(),
    };
    check_measure(dir, &stem, "corpus", &format!("{stem}.edges"), corpus)?;
    let tree = parsed.tree.as_ref().ok_or_else(|| ReadFail::Malformed {
        graph: stem.clone(),
        detail: "tree control is absent".to_string(),
    })?;
    read_tree_measure(dir, &stem, tree)?;
    let (undetermined, hs) = collect_random_measures(dir, &stem, &parsed.random)?;
    check_flat_measures(dir, &stem, &parsed.flat)?;
    if corpus.batches.len() != 20 {
        return Err(ReadFail::BatchCount {
            graph: stem.clone(),
            which: "corpus".to_string(),
            found: corpus.batches.len(),
        });
    }
    let n = corpus.component_nodes;
    if n < MIN_ADMITTED_NODES {
        return Ok(GraphRead {
            name: stem.clone(),
            line: format!("graph {stem} excluded component_nodes {n}"),
            class: Class::Excluded,
        });
    }
    let (reading, tree_like, flatter) = determine_reading(undetermined, &hs, corpus);
    let semantic = is_semantic_graph(&stem);
    Ok(GraphRead {
        name: stem.clone(),
        line: format!("graph {stem} component_nodes {n} reading {reading}"),
        class: if semantic {
            Class::Reported
        } else {
            Class::Admitted { tree_like, flatter }
        },
    })
}

fn check_measure(
    dir: &Path,
    graph: &str,
    which: &str,
    file_name: &str,
    measured: &Measure,
) -> Result<(), ReadFail> {
    let path = dir.join(file_name);
    let bytes = fs::read(&path).map_err(|_| ReadFail::EdgeDigest {
        graph: graph.to_string(),
        which: which.to_string(),
    })?;
    if sha256_hex(&bytes) != measured.sha {
        return Err(ReadFail::EdgeDigest {
            graph: graph.to_string(),
            which: which.to_string(),
        });
    }
    // The count is what the edge file holds, not what the raw lines say.
    let refuse = |why: String| ReadFail::Malformed {
        graph: graph.to_string(),
        detail: format!("{which}: {why}"),
    };
    let n = measured.component_nodes;
    let held = parse_edge_file(&bytes).map(|g| largest_component_size(&g));
    if held != Ok(n) {
        return Err(refuse(format!(
            "component_nodes {n} is not the largest component of {file_name}"
        )));
    }
    // Distances are under the node count, and so is the largest four-point
    // value. `h` is a mean of such values over a mean distance of 1 or more.
    let largest = measured
        .largest_four_point
        .filter(|l| (0.0..=n as f64).contains(l))
        .ok_or_else(|| refuse("no largest_four_point it could have".to_string()))?;
    if let Some(h) = measured
        .batches
        .iter()
        .find(|h| !(0.0..=largest).contains(*h))
    {
        return Err(refuse(format!(
            "h {h} is not between 0 and largest_four_point {largest}"
        )));
    }
    Ok(())
}

struct Parsed {
    name: String,
    corpus: Corpus,
    tree: Option<SectionBody>,
    random: Vec<SectionBody>,
    flat: Vec<SectionBody>,
}

enum Corpus {
    Measured(Measure),
    Refused(String),
}

enum SectionBody {
    Measured(Measure),
    NoMatch { attempts: u64 },
    Refused(String),
}

#[derive(Clone)]
struct Measure {
    sha: String,
    component_nodes: usize,
    largest_four_point: Option<f64>,
    batches: Vec<f64>,
}

fn parse_raw(stem: &str, text: &str) -> Result<Parsed, ReadFail> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    let malformed = |detail: String| ReadFail::Malformed {
        graph: stem.to_string(),
        detail,
    };
    if lines.first().copied() != Some("om-bench mem3 raw 1") {
        return Err(malformed("line 1 is not `om-bench mem3 raw 1`".to_string()));
    }
    i += 1;
    let name = lines
        .get(i)
        .and_then(|l| l.strip_prefix("graph "))
        .ok_or_else(|| malformed("missing graph line".to_string()))?
        .to_string();
    i += 1;
    if lines.get(i).and_then(|l| l.strip_prefix("kind ")).is_none() {
        return Err(malformed("missing kind line".to_string()));
    }
    i += 1;
    let mut corpus: Option<Corpus> = None;
    let mut tree: Option<SectionBody> = None;
    let mut random: Vec<SectionBody> = Vec::new();
    let mut flat: Vec<SectionBody> = Vec::new();
    while i < lines.len() {
        let header = lines[i];
        i += 1;
        let (body, next) = take_body(&lines, i).map_err(malformed)?;
        i = next;
        if (header == "corpus" && corpus.is_some()) || (header == "tree" && tree.is_some()) {
            return Err(malformed(format!("section `{header}` appears twice")));
        }
        if header == "corpus" {
            corpus = Some(match body {
                SectionBody::Refused(s) => Corpus::Refused(s),
                SectionBody::Measured(m) => Corpus::Measured(m),
                SectionBody::NoMatch { .. } => {
                    return Err(malformed("corpus is not a measurement".to_string()));
                }
            });
        } else if header == "tree" {
            tree = Some(body);
        } else if let Some(rest) = header.strip_prefix("random ") {
            let r: u64 = rest
                .parse()
                .map_err(|_| malformed(format!("bad random header `{header}`")))?;
            if r as usize != random.len() + 1 {
                return Err(malformed(format!("random {r} is out of order")));
            }
            random.push(body);
        } else if let Some(rest) = header.strip_prefix("flat ") {
            let r: u64 = rest
                .parse()
                .map_err(|_| malformed(format!("bad flat header `{header}`")))?;
            if r as usize != flat.len() + 1 {
                return Err(malformed(format!("flat {r} is out of order")));
            }
            flat.push(body);
        } else {
            return Err(malformed(format!("unknown section `{header}`")));
        }
    }
    let corpus = corpus.ok_or_else(|| malformed("corpus section is absent".to_string()))?;
    Ok(Parsed {
        name,
        corpus,
        tree,
        random,
        flat,
    })
}

fn take_body(lines: &[&str], start: usize) -> Result<(SectionBody, usize), String> {
    if start >= lines.len() {
        return Err("section has no body".to_string());
    }
    let first = lines[start];
    if let Some(rest) = first.strip_prefix("refused ") {
        return Ok((SectionBody::Refused(rest.to_string()), start + 1));
    }
    if let Some(rest) = first.strip_prefix("no-matched-control attempts ") {
        let attempts: u64 = rest
            .parse()
            .map_err(|_| format!("bad attempt count `{rest}`"))?;
        return Ok((SectionBody::NoMatch { attempts }, start + 1));
    }
    let mut end = start;
    while end < lines.len() && !is_header(lines[end]) {
        end += 1;
    }
    // The first line was not a header (we already handled refused / no-match).
    // A following header stops the block. `start` itself is part of the body,
    // so a header at `start` cannot happen here.
    let block = lines[start..end].join("\n") + "\n";
    let measured = parse_measure(&block)?;
    Ok((SectionBody::Measured(measured), end))
}

fn is_header(line: &str) -> bool {
    line == "corpus" || line == "tree" || line.starts_with("random ") || line.starts_with("flat ")
}

fn parse_measure(block: &str) -> Result<Measure, String> {
    let mut sha = None;
    let mut nodes = None;
    let mut largest = None;
    let mut batches = vec![None; 20];
    let mut found = 0usize;
    for line in block.lines() {
        let key = line.split(' ').next().unwrap_or_default();
        let repeated = match key {
            "edge_file_sha256" => sha.is_some(),
            "component_nodes" => nodes.is_some(),
            "largest_four_point" => largest.is_some(),
            _ => false,
        };
        if repeated {
            return Err(format!("{key} repeated"));
        }
        if let Some(rest) = line.strip_prefix("edge_file_sha256 ") {
            sha = Some(rest.to_string());
        } else if let Some(rest) = line.strip_prefix("component_nodes ") {
            nodes = Some(
                rest.parse::<usize>()
                    .map_err(|_| format!("bad component_nodes `{rest}`"))?,
            );
        } else if let Some(rest) = line.strip_prefix("largest_four_point ") {
            largest = Some(
                rest.parse::<f64>()
                    .map_err(|_| format!("bad largest_four_point `{rest}`"))?,
            );
        } else if let Some(rest) = line.strip_prefix("batch ") {
            let mut parts = rest.split_whitespace();
            let n = parts
                .next()
                .ok_or_else(|| format!("bad batch line `{line}`"))?;
            let h_word = parts
                .next()
                .ok_or_else(|| format!("bad batch line `{line}`"))?;
            let h_txt = parts
                .next()
                .ok_or_else(|| format!("bad batch line `{line}`"))?;
            if h_word != "h" {
                return Err(format!("bad batch line `{line}`"));
            }
            let n: usize = n.parse().map_err(|_| format!("bad batch line `{line}`"))?;
            let h: f64 = h_txt
                .parse()
                .map_err(|_| format!("bad batch line `{line}`"))?;
            // `min` and `max` skip a NaN, which would empty the random band.
            if !h.is_finite() {
                return Err(format!("batch line `{line}` has an h that is not finite"));
            }
            if !(1..=20).contains(&n) {
                found += 1;
                continue;
            }
            if batches[n - 1].is_some() {
                return Err(format!("batch {n} repeated"));
            }
            batches[n - 1] = Some(h);
            found += 1;
        }
    }
    let sha = sha.ok_or_else(|| "measure block has no edge_file_sha256".to_string())?;
    let component_nodes =
        nodes.ok_or_else(|| "measure block has no component_nodes".to_string())?;
    if found != 20 || batches.iter().any(|b| b.is_none()) {
        // Keep the found count so the caller can name "other than twenty batches".
        // A short block still parses; the check lives with the caller, which
        // needs the count. Stash a short vector when the twenty are not all there.
        let present: Vec<f64> = batches.iter().filter_map(|b| *b).collect();
        if present.len() != 20 || found != 20 {
            return Ok(Measure {
                sha,
                component_nodes,
                largest_four_point: largest,
                batches: present,
            });
        }
    }
    Ok(Measure {
        sha,
        component_nodes,
        largest_four_point: largest,
        batches: batches.into_iter().map(|b| b.unwrap_or(0.0)).collect(),
    })
}

fn render(graphs: &[GraphRead]) -> String {
    let mut out = String::new();
    for g in graphs {
        out.push_str(&g.line);
        out.push('\n');
    }
    let present = K_CODE_REPOS
        .iter()
        .filter(|(stem, _)| graphs.iter().any(|g| g.name == *stem))
        .count();
    if present != K_CODE_REPOS.len() {
        out.push_str(&format!(
            "K-CODE undetermined present {present} of {}\n",
            K_CODE_REPOS.len()
        ));
    } else {
        let mut admitted = 0usize;
        let mut tree_like = 0usize;
        let mut flatter = false;
        for (stem, _) in K_CODE_REPOS {
            let Some(g) = graphs.iter().find(|g| g.name == *stem) else {
                continue;
            };
            if let Class::Admitted {
                tree_like: tl,
                flatter: fl,
            } = &g.class
            {
                admitted += 1;
                if *tl {
                    tree_like += 1;
                }
                if *fl {
                    flatter = true;
                }
            }
        }
        // At least two thirds, integer comparison. One FLATTER closes the gate.
        // An undetermined graph is admitted and is not in the numerator.
        if flatter {
            out.push_str("K-CODE closed\n");
        } else if admitted > 0 && tree_like * 3 >= admitted * 2 {
            out.push_str("K-CODE open\n");
        } else {
            out.push_str("K-CODE closed\n");
        }
    }
    out.push_str(&k_mind_line(graphs));
    out.push_str("K-TRACE not-in-this-run\n");
    out.push_str(PREDICTION);
    out
}

fn k_mind_line(graphs: &[GraphRead]) -> String {
    let Some(g) = graphs.iter().find(|g| g.name == "mind-content") else {
        return "K-MIND undetermined\n".to_string();
    };
    match &g.class {
        Class::Admitted {
            tree_like: true, ..
        } => "K-MIND open\n".to_string(),
        Class::Admitted { .. } => {
            // UNDETERMINED keeps the gate closed as undetermined. AS-RANDOM
            // and FLATTER keep it closed.
            if g.line.contains("reading UNDETERMINED") {
                "K-MIND undetermined\n".to_string()
            } else {
                "K-MIND closed\n".to_string()
            }
        }
        Class::Refused | Class::Excluded | Class::Reported => "K-MIND undetermined\n".to_string(),
    }
}
