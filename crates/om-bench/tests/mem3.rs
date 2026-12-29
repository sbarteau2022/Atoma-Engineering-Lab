//! Tests for the PR-MEM-3 reader (packet P8-05).
//!
//! Called by `cargo test -p om-bench --test mem3`.
//! Provenance: ONE_MIND.md §6 PR-MEM-3 and Amendment 1; §8.4.4 packet P8-05.
//! Readings are constructed raw lines, not the corpus. One test runs the
//! command on a 6-cycle, which the 64-node rule excludes.

use om_bench::mem3::{read_dir, run_dir, K_CODE_REPOS};
use om_bench::sha256_hex;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-bench-mem3-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn batches(h: &str, n: usize) -> String {
    let mut s = String::new();
    for i in 1..=n {
        s.push_str(&format!("batch {i} h {h}\n"));
    }
    s
}

/// An edge file of one path through `nodes` nodes, its own for each `of`.
fn edges(nodes: usize, of: &str) -> Vec<u8> {
    let tag = of
        .bytes()
        .fold(0usize, |t, b| (t * 31 + b as usize) % 100_000);
    let mut s = format!("om-edges 1\nnodes {}\n", nodes + tag);
    for u in 1..nodes {
        s.push_str(&format!("{} {u}\n", u - 1));
    }
    s.into_bytes()
}

fn measure_block(bytes: &[u8], nodes: usize, batch_text: &str) -> String {
    format!(
        "\
om-bench mem3 measure 1
edge_file_sha256 {}
nodes {nodes}
edges 1
component_nodes {nodes}
component_edges 1
diameter 1
mean_distance 1
largest_four_point {}
batches 20 per_batch 1 mode enumeration
{batch_text}",
        sha256_hex(bytes),
        nodes / 2
    )
}

enum RandomSpec {
    H(String),
    NoMatch,
}

fn write_graph(dir: &Path, name: &str, nodes: usize, corpus_h: &str, randoms: &[RandomSpec]) {
    write_graph_batches(dir, name, nodes, &batches(corpus_h, 20), "0", randoms);
}

fn write_graph_batches(
    dir: &Path,
    name: &str,
    nodes: usize,
    corpus_batches: &str,
    tree_h: &str,
    randoms: &[RandomSpec],
) {
    let corpus = edges(nodes, &format!("corpus-{name}"));
    std::fs::write(dir.join(format!("{name}.edges")), &corpus).unwrap();
    let tree = edges(nodes, &format!("tree-{name}"));
    std::fs::write(dir.join(format!("{name}.tree.edges")), &tree).unwrap();
    let mut raw = format!("om-bench mem3 raw 1\ngraph {name}\nkind K-CODE\ncorpus\n");
    raw.push_str(&measure_block(&corpus, nodes, corpus_batches));
    raw.push_str("tree\n");
    raw.push_str(&measure_block(&tree, nodes, &batches(tree_h, 20)));
    for (i, spec) in randoms.iter().enumerate() {
        let r = i + 1;
        raw.push_str(&format!("random {r}\n"));
        match spec {
            RandomSpec::NoMatch => raw.push_str("no-matched-control attempts 10\n"),
            RandomSpec::H(h) => {
                let bytes = edges(nodes, &format!("random-{name}-{r}"));
                std::fs::write(dir.join(format!("{name}.random-{r:02}.edges")), &bytes).unwrap();
                raw.push_str(&measure_block(&bytes, nodes, &batches(h, 20)));
            }
        }
    }
    std::fs::write(dir.join(format!("{name}.raw")), raw).unwrap();
}

fn twenty(h: &str) -> Vec<RandomSpec> {
    (0..20).map(|_| RandomSpec::H(h.to_string())).collect()
}

fn read(dir: &Path) -> String {
    read_dir(dir).unwrap_or_else(|e| panic!("reader refused: {e}"))
}

/// The lines the reader prints after the decisions. Not a reading and not a
/// decision.
const PREDICTION: &str = "\
prediction mixed_curvature
statement hyperbolic-with-euclidean-inner beats hyperbolic-alone
owner 2026-12-15
status NOT-MEASURED
reason this run measures graph hyperbolicity; it trains nothing and measures no quality
pr-mem-3s NOT-RUN k-mind export is packet P8-04
";

fn ends_with_prediction(text: &str) {
    assert!(
        text.ends_with(PREDICTION),
        "prediction block missing or altered:\n{text}"
    );
    assert_eq!(text.matches("prediction mixed_curvature").count(), 1);
    assert_eq!(text.matches("NOT-MEASURED").count(), 1);
}

#[test]
fn reading_tree_like() {
    let dir = scratch("tree-like");
    write_graph(
        &dir,
        "code-atoma-engineering-lab",
        80,
        "0.1",
        &twenty("0.5"),
    );
    let out = read(&dir);
    assert!(
        out.contains("graph code-atoma-engineering-lab component_nodes 80 reading TREE-LIKE"),
        "{out}"
    );
    assert!(out.contains("K-MIND undetermined"), "{out}");
    assert!(out.contains("K-CODE undetermined present 1 of 10"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reading_as_random() {
    let dir = scratch("as-random");
    write_graph(
        &dir,
        "code-atoma-engineering-lab",
        80,
        "0.5",
        &twenty("0.5"),
    );
    let out = read(&dir);
    assert!(out.contains("reading AS-RANDOM"), "{out}");
    assert!(!out.contains("reading TREE-LIKE"), "{out}");
    assert!(!out.contains("reading FLATTER"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reading_flatter() {
    let dir = scratch("flatter");
    write_graph(
        &dir,
        "code-atoma-engineering-lab",
        80,
        "0.9",
        &twenty("0.5"),
    );
    let out = read(&dir);
    assert!(out.contains("reading FLATTER"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_missing_matched_control_is_undetermined_not_tree_like() {
    let dir = scratch("undetermined");
    let mut randoms = twenty("0.5");
    randoms[3] = RandomSpec::NoMatch;
    write_graph(&dir, "code-atoma-engineering-lab", 80, "0.1", &randoms);
    let out = read(&dir);
    assert!(out.contains("reading UNDETERMINED"), "{out}");
    assert!(!out.contains("reading TREE-LIKE"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `name` is the test's own: the tests of this file run at the same time in one
/// process, and two in one folder delete and overwrite each other's files.
fn ten(name: &str, readings: &[(&str, &str)]) -> PathBuf {
    let dir = scratch(name);
    let names: Vec<&str> = K_CODE_REPOS.iter().map(|(s, _)| *s).collect();
    for (i, name) in names.iter().enumerate() {
        if i < names.len() - readings.len() {
            let raw = format!(
                "om-bench mem3 raw 1\ngraph {name}\nkind K-CODE\ncorpus\nrefused largest component has 9000 nodes, above the ceiling 8192\n"
            );
            std::fs::write(dir.join(format!("{name}.raw")), raw).unwrap();
        }
    }
    for (i, (h_corpus, h_random)) in readings.iter().enumerate() {
        let name = names[names.len() - readings.len() + i];
        write_graph(&dir, name, 80, h_corpus, &twenty(h_random));
    }
    dir
}

#[test]
fn two_thirds_at_the_boundary_opens_and_one_below_does_not() {
    let open = ten("open", &[("0.1", "0.5"), ("0.1", "0.5"), ("0.5", "0.5")]);
    let out = read(&open);
    assert!(out.contains("K-CODE open\n"), "{out}");
    assert!(out.contains("K-MIND undetermined\n"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&open);

    let closed = ten("closed", &[("0.1", "0.5"), ("0.5", "0.5"), ("0.5", "0.5")]);
    let out = read(&closed);
    assert!(out.contains("K-CODE closed\n"), "{out}");
    assert!(!out.contains("K-CODE open"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&closed);
}

#[test]
fn one_flatter_graph_closes_k_code() {
    let dir = ten(
        "one-flatter",
        &[("0.1", "0.5"), ("0.1", "0.5"), ("0.9", "0.5")],
    );
    let out = read(&dir);
    assert!(out.contains("reading FLATTER"), "{out}");
    assert!(out.contains("K-CODE closed\n"), "{out}");
    assert!(!out.contains("K-CODE open"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_partial_set_is_not_judged_by_two_thirds() {
    let dir = scratch("partial");
    let names: Vec<&str> = K_CODE_REPOS.iter().map(|(s, _)| *s).take(3).collect();
    for name in names {
        write_graph(&dir, name, 80, "0.1", &twenty("0.5"));
    }
    let out = read(&dir);
    assert!(out.contains("K-CODE undetermined present 3 of 10"), "{out}");
    assert!(!out.contains("K-CODE open"), "{out}");
    assert!(out.contains("K-MIND undetermined"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn k_mind_absent_is_undetermined() {
    let dir = scratch("no-mind");
    write_graph(&dir, "code-elle", 80, "0.1", &twenty("0.5"));
    let out = read(&dir);
    assert!(out.contains("K-MIND undetermined\n"), "{out}");
    assert!(!out.contains("K-MIND open"), "{out}");
    assert!(!out.contains("K-MIND closed"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_digest_that_is_not_the_recorded_one_is_refused_by_name() {
    let dir = scratch("digest");
    write_graph(&dir, "code-elle", 80, "0.1", &twenty("0.5"));
    std::fs::write(dir.join("code-elle.edges"), b"tampered").unwrap();
    let err = read_dir(&dir).expect_err("digest");
    let text = err.to_string();
    assert!(
        text.contains("edge-file digest is not the digest recorded in the raw lines"),
        "{text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_tree_control_that_is_not_exactly_zero_is_refused_by_name() {
    let dir = scratch("tree-h");
    write_graph_batches(
        &dir,
        "code-elle",
        80,
        &batches("0.1", 20),
        "1",
        &twenty("0.5"),
    );
    let err = read_dir(&dir).expect_err("tree");
    let text = err.to_string();
    assert!(text.contains("tree control h is not exactly 0"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn other_than_twenty_batches_is_refused_by_name() {
    for (n, says) in [
        (19, "other than twenty batches"),
        (21, "batch 21 is not one of the twenty"),
    ] {
        let dir = scratch("batches");
        let batches = batches("0.1", n);
        write_graph_batches(&dir, "code-elle", 80, &batches, "0", &twenty("0.5"));
        let text = read_dir(&dir).expect_err("batches").to_string();
        assert!(text.contains(says), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn other_than_twenty_realisations_is_refused_by_name() {
    let dir = scratch("realisations");
    write_graph(&dir, "code-elle", 80, "0.1", &twenty("0.5")[..19]);
    let err = read_dir(&dir).expect_err("realisations");
    let text = err.to_string();
    assert!(text.contains("other than twenty realisations"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_component_under_64_is_excluded_and_the_kind_stays_undetermined() {
    let dir = scratch("cycle");
    let graphs = dir.join("graphs");
    std::fs::create_dir_all(&graphs).unwrap();
    std::fs::write(
        graphs.join("code-atoma-engineering-lab.edges"),
        b"om-edges 1\nnodes 6\n0 1\n0 5\n1 2\n2 3\n3 4\n4 5\n",
    )
    .unwrap();
    let raw = dir.join("raw");
    run_dir(&graphs, &raw).expect("run");
    let out = read(&raw);
    assert!(out.contains("excluded component_nodes 6"), "{out}");
    assert!(out.contains("K-CODE undetermined present 1 of 10"), "{out}");
    assert!(out.contains("K-MIND undetermined"), "{out}");
    assert!(out.contains("K-TRACE not-in-this-run"), "{out}");
    ends_with_prediction(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

fn cycle_graphs(dir: &Path) -> PathBuf {
    let graphs = dir.join("graphs");
    std::fs::create_dir_all(&graphs).unwrap();
    std::fs::write(
        graphs.join("code-atoma-engineering-lab.edges"),
        b"om-edges 1\nnodes 6\n0 1\n0 5\n1 2\n2 3\n3 4\n4 5\n",
    )
    .unwrap();
    graphs
}

/// A file `mem3 run` does not write (a receipt, a reader output) in the
/// output directory is refused by name and left in place, never deleted.
#[test]
fn run_refuses_an_output_directory_holding_a_foreign_file() {
    let dir = scratch("foreign");
    let graphs = cycle_graphs(&dir);
    let raw = dir.join("raw");
    std::fs::create_dir_all(&raw).unwrap();
    std::fs::write(raw.join("receipt.txt"), b"keep me").unwrap();
    let err = run_dir(&graphs, &raw).expect_err("foreign file");
    assert!(err.to_string().contains("receipt.txt"), "{err}");
    assert_eq!(std::fs::read(raw.join("receipt.txt")).unwrap(), b"keep me");
    assert!(!dir.join(".raw-staging").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A second run replaces the output whole: a stale raw file from a graph no
/// longer present is gone, the new output is byte-identical to the first
/// run's, and no staging or set-aside directory is left behind.
#[test]
fn run_replaces_the_output_whole_and_leaves_no_staging() {
    let dir = scratch("replace");
    let graphs = cycle_graphs(&dir);
    let raw = dir.join("raw");
    run_dir(&graphs, &raw).expect("first run");
    let first = std::fs::read(raw.join("code-atoma-engineering-lab.raw")).unwrap();
    std::fs::write(raw.join("code-gone.raw"), b"stale").unwrap();
    std::fs::create_dir_all(dir.join(".raw-staging")).unwrap();
    run_dir(&graphs, &raw).expect("second run");
    assert!(!raw.join("code-gone.raw").exists());
    assert_eq!(
        std::fs::read(raw.join("code-atoma-engineering-lab.raw")).unwrap(),
        first
    );
    assert!(!dir.join(".raw-staging").exists());
    assert!(!dir.join(".raw-previous").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_value_that_is_not_finite_is_refused() {
    for h in ["NaN", "inf", "-inf"] {
        let dir = scratch(&format!("not-finite-{h}"));
        write_graph(&dir, "code-atoma-engineering-lab", 80, "999", &twenty(h));
        let e = read_dir(&dir).expect_err("read a value that is not finite");
        assert!(e.to_string().contains("finite"), "{e}");
    }
}

#[test]
fn a_second_corpus_or_tree_section_is_refused() {
    for name in ["corpus", "tree"] {
        let dir = scratch(&format!("twice-{name}"));
        write_graph(
            &dir,
            "code-atoma-engineering-lab",
            80,
            "0.1",
            &twenty("0.5"),
        );
        let raw = dir.join("code-atoma-engineering-lab.raw");
        let mut text = std::fs::read_to_string(&raw).unwrap();
        let bytes = std::fs::read(dir.join("code-atoma-engineering-lab.edges")).unwrap();
        text.push_str(&format!("{name}\n"));
        text.push_str(&measure_block(&bytes, 80, &batches("999", 20)));
        std::fs::write(&raw, text).unwrap();
        let e = read_dir(&dir).expect_err("read the second section");
        assert!(e.to_string().contains("twice"), "{e}");
    }
}

/// One graph of 80 nodes, read after `edit` changed its raw text.
fn read_edited(name: &str, edit: impl Fn(String) -> String) -> Result<String, String> {
    let dir = scratch(name);
    write_graph(&dir, "code-elle", 80, "0.1", &twenty("0.5"));
    let raw = dir.join("code-elle.raw");
    let text = std::fs::read_to_string(&raw).unwrap();
    std::fs::write(&raw, edit(text)).unwrap();
    let read = read_dir(&dir).map_err(|e| e.to_string());
    let _ = std::fs::remove_dir_all(&dir);
    read
}

#[test]
fn a_number_no_graph_can_give_is_refused() {
    read_edited("possible", |t| t).unwrap();
    for (name, from, to) in [
        ("negative", "h 0.1\n", "h -5\n"),
        ("above", "h 0.5\n", "h 1e308\n"),
        (
            "largest",
            "largest_four_point 40",
            "largest_four_point 1e308",
        ),
        ("no-largest", "largest_four_point 40\n", ""),
    ] {
        let read = read_edited(name, |t| t.replace(from, to));
        assert!(read.is_err(), "{name}: {read:?}");
    }
}

#[test]
fn a_component_count_is_stated_once_and_is_the_edge_files() {
    for (name, to) in [
        ("twice", "component_nodes 5\ncomponent_nodes 80\n"),
        ("other", "component_nodes 5\n"),
    ] {
        let read = read_edited(name, |t| t.replace("component_nodes 80\n", to));
        assert!(read.is_err(), "{name}: {read:?}");
    }
}

#[test]
fn a_graph_of_each_kind_is_marked_with_it() {
    let dir = scratch("kinds");
    let graphs = dir.join("graphs");
    std::fs::create_dir_all(&graphs).unwrap();
    let of = [
        ("code-elle", "K-CODE"),
        ("mind-content", "K-MIND"),
        ("mind-semantic", "K-MIND-SEMANTIC"),
        ("something", "OTHER"),
    ];
    for (name, _) in of {
        std::fs::write(
            graphs.join(format!("{name}.edges")),
            b"om-edges 1\nnodes 4\n0 1\n1 2\n2 3\n",
        )
        .unwrap();
    }
    let raw = dir.join("raw");
    run_dir(&graphs, &raw).expect("run");
    for (name, kind) in of {
        let text = std::fs::read_to_string(raw.join(format!("{name}.raw"))).unwrap();
        assert!(text.contains(&format!("kind {kind}\n")), "{name}: {text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_component_of_64_is_admitted() {
    let dir = scratch("sixty-four");
    write_graph(&dir, "mind-content", 64, "0.1", &twenty("0.5"));
    let out = read(&dir);
    assert!(
        out.contains("component_nodes 64 reading TREE-LIKE"),
        "{out}"
    );
    assert!(out.contains("K-MIND open"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ten_graphs_with_none_admitted_leave_k_code_closed() {
    let dir = ten("none-admitted", &[]);
    let out = read(&dir);
    assert!(out.contains("K-CODE closed"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_flat_control_is_checked_like_the_others_and_a_digest_is_stated_once() {
    let dir = scratch("flat-section");
    write_graph(&dir, "code-elle", 80, "0.1", &twenty("0.5"));
    let flat = edges(80, "flat-code-elle");
    std::fs::write(dir.join("code-elle.flat-01.edges"), &flat).unwrap();
    let raw = dir.join("code-elle.raw");
    let without = std::fs::read_to_string(&raw).unwrap();
    let with = |n: usize| {
        format!(
            "{without}flat 1\n{}",
            measure_block(&flat, 80, &batches("0.5", n))
        )
    };
    std::fs::write(&raw, with(20)).unwrap();
    read(&dir);
    std::fs::write(&raw, with(19)).unwrap();
    let said = read_dir(&dir).expect_err("19 batches").to_string();
    assert!(said.contains("other than twenty batches"), "{said}");
    let sha = format!("edge_file_sha256 {}\n", sha256_hex(&flat));
    std::fs::write(&raw, with(20).replace(&sha, &format!("{sha}{sha}"))).unwrap();
    let said = read_dir(&dir).expect_err("digest twice").to_string();
    assert!(said.contains("edge_file_sha256 repeated"), "{said}");
    let once = with(20);
    let line = once
        .lines()
        .rfind(|l| l.starts_with("largest_four_point "))
        .expect("a largest value");
    let twice = once.replace(&format!("{line}\n"), &format!("{line}\n{line}\n"));
    std::fs::write(&raw, twice).unwrap();
    let said = read_dir(&dir).expect_err("largest twice").to_string();
    assert!(said.contains("largest_four_point repeated"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}
