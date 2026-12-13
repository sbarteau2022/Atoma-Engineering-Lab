//! Intake IR-A-ADAPT-01, stage I8: the parity proof (ours, not a source file).
//!
//! Every input in `cases` is run through the unchanged source and through
//! the refactor. A case passes when the two answers are the same rows, or
//! when the difference is exactly the one `DIVERGENCES` declares for it. A
//! declared difference that does not occur fails too, so the list cannot go
//! stale. With `OM_PARITY_OUT=<dir>` the trace is written there.

use sandbox_discover_parity::cases::{config_cases, weights_cases, QWEN36};
use sandbox_discover_parity::trace::{
    refactor_config, refactor_directory, refactor_weights, source_config, source_directory,
    source_weights, Answer,
};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

/// How a case is allowed to differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Differs {
    /// The source accepts and the refactor refuses.
    RefactorRefuses,
    /// The source panics and the refactor refuses.
    SourcePanics,
    /// Both accept; exactly these rows differ (by the text before `=`).
    Rows(&'static [&'static str]),
}

/// (case, audit finding, how it differs). See `DIVERGENCES.txt` beside the
/// trace for the reason behind each.
const DIVERGENCES: &[(&str, &str, Differs)] = &[
    ("real/muse_glimmer", "D5", Differs::Rows(&["model.dtype"])),
    (
        "probe/d1_expert_count_as_string",
        "D1",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d2_mlp_only_layers_as_string",
        "D2",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d2_mlp_only_layer_past_the_end",
        "D2",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d3_block_list_as_string",
        "D3",
        Differs::RefactorRefuses,
    ),
    ("probe/d4_k_eq_v_as_string", "D4", Differs::RefactorRefuses),
    (
        "probe/d4_encoder_decoder_as_number",
        "D4",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d5_no_element_type",
        "D5",
        Differs::Rows(&["model.dtype"]),
    ),
    (
        "probe/d5_element_type_as_number",
        "D5",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d6_rope_type_as_number",
        "D6",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d7_no_rope_layers_float_zero",
        "D7",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d7_no_rope_layers_string_zero",
        "D7",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d7_no_rope_layers_null",
        "D7",
        Differs::RefactorRefuses,
    ),
    ("probe/d9_learned_positions", "D9", Differs::RefactorRefuses),
    ("probe/d9_rotary_pct", "D9", Differs::RefactorRefuses),
    ("probe/d9_alibi", "D9", Differs::RefactorRefuses),
    ("probe/d21_no_model_type", "D21", Differs::RefactorRefuses),
    (
        "probe/d22_layer_rope_theta_differs",
        "D22",
        Differs::RefactorRefuses,
    ),
    (
        "probe/d23_gated_delta_state_overflow",
        "D23",
        Differs::SourcePanics,
    ),
    (
        "probe/d23_mamba2_state_overflow",
        "D23",
        Differs::SourcePanics,
    ),
    (
        "probe/d10_weight_geometry_missing",
        "D10",
        Differs::RefactorRefuses,
    ),
    (
        "dir/d24_weight_file_behind_a_link",
        "D24",
        Differs::Rows(&["directory.fingerprint"]),
    ),
];

fn key(row: &str) -> &str {
    row.split(['=', ' ']).next().unwrap_or(row)
}

fn observed(source: &Answer, refactor: &Answer) -> Option<String> {
    if source.rows == refactor.rows {
        return None;
    }
    let outcome = |a: &Answer| a.rows[0].clone();
    if outcome(source) != outcome(refactor) {
        return Some(format!("{} / {}", outcome(source), outcome(refactor)));
    }
    let mut keys = BTreeSet::new();
    for i in 0..source.rows.len().max(refactor.rows.len()) {
        let (a, b) = (source.rows.get(i), refactor.rows.get(i));
        if a != b {
            keys.insert(key(a.or(b).unwrap()).to_string());
        }
    }
    Some(format!(
        "rows: {}",
        keys.into_iter().collect::<Vec<_>>().join(", ")
    ))
}

fn declared(how: Differs) -> String {
    match how {
        Differs::RefactorRefuses => "outcome=accepted / outcome=refused".into(),
        Differs::SourcePanics => "outcome=panicked / outcome=refused".into(),
        Differs::Rows(rows) => format!("rows: {}", rows.join(", ")),
    }
}

/// A checkpoint directory under the system's temporary directory.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path =
            std::env::temp_dir().join(format!("om-discover-parity-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Dir(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The smallest well-formed safetensors file with `pad` spaces of header
/// padding: an empty header and no data. The source reads only the size.
fn weight_file(pad: usize) -> Vec<u8> {
    let header = format!("{{}}{}", " ".repeat(pad));
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out
}

/// Fails unless every sandbox copy is byte for byte the file the intake
/// manifest names. The comparison means nothing against an edited source.
fn check_source_copies() {
    use sha2::{Digest, Sha256};
    let sandbox = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let manifest = fs::read_to_string(sandbox.join("MANIFEST.sha256")).unwrap();
    let mut checked = 0;
    for line in manifest
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let (want, file) = line.split_once("  ").expect("`<sha256>  <path>`");
        let bytes = fs::read(sandbox.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let got: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(got, want, "{file} is not the manifest's file");
        checked += 1;
    }
    assert_eq!(checked, 8, "the manifest lists 8 files");
}

#[test]
fn the_refactor_answers_as_the_source_does_except_where_declared() {
    check_source_copies();
    let mut results: Vec<(String, Answer, Answer)> = Vec::new();
    for c in config_cases() {
        results.push((
            c.id.to_string(),
            source_config(&c.json),
            refactor_config(&c.json),
        ));
    }
    for c in weights_cases() {
        results.push((
            c.id.to_string(),
            source_weights(&c.json, &c.names, c.shards),
            refactor_weights(&c.json, &c.names, c.shards),
        ));
    }

    // Three directories: regular files, no weight file, and the Hugging
    // Face cache layout (links into another directory).
    let regular = Dir::new("regular");
    fs::write(regular.0.join("config.json"), QWEN36).unwrap();
    fs::write(
        regular.0.join("model-00002-of-00002.safetensors"),
        weight_file(3),
    )
    .unwrap();
    fs::write(
        regular.0.join("model-00001-of-00002.safetensors"),
        weight_file(0),
    )
    .unwrap();
    results.push((
        "dir/regular_files".into(),
        source_directory(&regular.0),
        refactor_directory(&regular.0),
    ));
    let empty = Dir::new("empty");
    fs::write(empty.0.join("config.json"), QWEN36).unwrap();
    results.push((
        "dir/no_weight_file".into(),
        source_directory(&empty.0),
        refactor_directory(&empty.0),
    ));
    #[cfg(unix)]
    {
        let blobs = Dir::new("blobs");
        fs::write(blobs.0.join("3f9a"), weight_file(0)).unwrap();
        let linked = Dir::new("linked");
        fs::write(linked.0.join("config.json"), QWEN36).unwrap();
        std::os::unix::fs::symlink(blobs.0.join("3f9a"), linked.0.join("model.safetensors"))
            .unwrap();
        results.push((
            "dir/d24_weight_file_behind_a_link".into(),
            source_directory(&linked.0),
            refactor_directory(&linked.0),
        ));
    }

    let mut trace = String::new();
    let mut failures = Vec::new();
    let mut seen = BTreeSet::new();
    let (mut same, mut differing) = (0, 0);
    for (id, source, refactor) in &results {
        let diff = observed(source, refactor);
        let entry = DIVERGENCES.iter().find(|(case, _, _)| case == id);
        if let Some((case, _, _)) = entry {
            seen.insert(*case);
        }
        let verdict = match (&diff, entry) {
            (None, None) => {
                same += 1;
                "SAME".to_string()
            }
            (Some(d), Some((_, finding, how))) if *d == declared(*how) => {
                differing += 1;
                format!("DECLARED {finding}: {d}")
            }
            (Some(d), Some((_, finding, how))) => {
                failures.push(format!(
                    "{id}: declared {finding} as {}, observed {d}",
                    declared(*how)
                ));
                format!("FAIL: {d}")
            }
            (Some(d), None) => {
                failures.push(format!("{id}: undeclared difference: {d}"));
                format!("FAIL: {d}")
            }
            (None, Some((_, finding, _))) => {
                failures.push(format!(
                    "{id}: declared {finding} and the answers are the same"
                ));
                "FAIL: declared and not observed".to_string()
            }
        };
        writeln!(trace, "case {id}\n  verdict  {verdict}").unwrap();
        if diff.is_none() {
            for row in &source.rows {
                writeln!(trace, "  both     {row}").unwrap();
            }
        } else {
            for i in 0..source.rows.len().max(refactor.rows.len()) {
                match (source.rows.get(i), refactor.rows.get(i)) {
                    (Some(a), Some(b)) if a == b => writeln!(trace, "  both     {a}").unwrap(),
                    (a, b) => {
                        if let Some(a) = a {
                            writeln!(trace, "  source   {a}").unwrap();
                        }
                        if let Some(b) = b {
                            writeln!(trace, "  refactor {b}").unwrap();
                        }
                    }
                }
            }
        }
        if let Some(text) = &source.text {
            writeln!(trace, "  source says   {text}").unwrap();
        }
        if let Some(text) = &refactor.text {
            writeln!(trace, "  refactor says {text}").unwrap();
        }
    }
    for (case, finding, _) in DIVERGENCES {
        if !seen.contains(case) {
            failures.push(format!("{case}: declared {finding} and no such case ran"));
        }
    }
    writeln!(
        trace,
        "total {} cases: {same} same, {differing} different as declared, {} failed",
        results.len(),
        failures.len()
    )
    .unwrap();

    if let Ok(out) = std::env::var("OM_PARITY_OUT") {
        fs::create_dir_all(&out).unwrap();
        fs::write(PathBuf::from(out).join("trace.txt"), &trace).unwrap();
    }
    assert!(failures.is_empty(), "{}\n", failures.join("\n"));
}
