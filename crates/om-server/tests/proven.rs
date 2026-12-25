//! What a checkpoint must be to get a PR-MLX-3 row (fix DIS-1 of
//! `evidence/crate-audit/om-discover/PREREG-FIX.txt`): the row's weights, the
//! row's configuration and the row's tokenizer, each refused by name when it
//! is another. `proven` is the one way to a row, for serving, `intel`, the tap
//! and a replay alike.
//!
//! `OM_MLX_MODEL_8BIT` names the 8-bit folder of R-030; with it unset the last
//! test prints `not run` and checks nothing.
//!
//! Provenance: written in this repository (2026-12-25, crate audit 5).

use om_discover::{identity_bytes, Checkpoint};
use om_ir::digest::hex;
use om_ir::text::{ModelKind, Vocabulary, VocabularyParts};
use om_server::mlx::{proven, Proven, PROVEN};
use std::path::{Path, PathBuf};

/// A small checkpoint of its own, removed when dropped. It stands in for a
/// proven one by stating that one's fingerprint.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("proven-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }

    fn checkpoint(&self) -> Checkpoint {
        std::fs::write(
            self.0.join("config.json"),
            include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json"),
        )
        .unwrap();
        om_discover::discover(&self.0).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bytes(digest: &str) -> [u8; 32] {
    identity_bytes(digest).unwrap()
}

fn vocabulary(digest: [u8; 32]) -> Vocabulary {
    let parts = VocabularyParts {
        piece_bytes: b"a".to_vec(),
        piece_ends: vec![1],
        merges: vec![],
        normalizer: vec![],
        pre_tokenizer: vec![],
        model: ModelKind::BytePairOverBytes,
        added: vec![],
        bos: None,
        eos: None,
        pad: None,
    };
    Vocabulary::new(parts, digest).unwrap()
}

/// The value of `key` in a recorded `intel` report, up to the first space.
fn recorded(report: &str, key: &str) -> String {
    let start = format!("  {key}=");
    let lines: Vec<&str> = report
        .lines()
        .filter_map(|l| l.strip_prefix(&start))
        .collect();
    assert_eq!(lines.len(), 1, "{key}");
    lines[0].split(' ').next().unwrap().to_string()
}

#[test]
fn the_pins_are_what_the_m1_read_from_the_proven_folders() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/v1-audit");
    for (row, width) in PROVEN.iter().zip(["8bit", "4bit"]) {
        assert!(
            row.name.ends_with(&width.replace("bit", "-bit")),
            "{}",
            row.name
        );
        let report = std::fs::read_to_string(root.join(format!("intel-{width}.txt"))).unwrap();
        assert!(recorded(&report, "dir").ends_with(&format!("Qwen3.5-0.8B-{width}")));
        assert_eq!(
            recorded(&report, "manifest_fingerprint"),
            row.manifest_fingerprint
        );
        assert_eq!(
            recorded(&report, "vocabulary_digest"),
            row.vocabulary_digest
        );
    }
}

#[test]
fn a_row_is_given_to_its_weights_configuration_and_tokenizer_together_only() {
    let folder = Folder::new("pins");
    let mut checkpoint = folder.checkpoint();
    let flip = |digest: &str| {
        let mut other = bytes(digest);
        other[31] ^= 1;
        other
    };
    for p in PROVEN {
        let Proven { name, row, .. } = p;
        let weights = bytes(p.weights_digest);
        let vocab = vocabulary(bytes(p.vocabulary_digest));
        checkpoint.manifest_fingerprint = bytes(p.manifest_fingerprint);
        assert_eq!(proven(&checkpoint, &weights, &vocab).unwrap(), p);

        let other = flip(p.weights_digest);
        assert_eq!(
            proven(&checkpoint, &other, &vocab).unwrap_err().to_string(),
            format!(
                "server.mlx: H-ENGINE-01: this checkpoint has no passing PR-MLX-3 row, so it is \
                 not served (weights_digest={})",
                hex(&other)
            )
        );
        let other = flip(p.vocabulary_digest);
        assert_eq!(
            proven(&checkpoint, &weights, &vocabulary(other))
                .unwrap_err()
                .to_string(),
            format!(
                "server.mlx: H-ENGINE-01: the weights are a proven checkpoint's, but not its \
                 tokenizer (checkpoint={name}, row={row}, vocabulary_digest={}, proven={})",
                hex(&other),
                p.vocabulary_digest
            )
        );
        let other = flip(p.manifest_fingerprint);
        checkpoint.manifest_fingerprint = other;
        assert_eq!(
            proven(&checkpoint, &weights, &vocab)
                .unwrap_err()
                .to_string(),
            format!(
                "server.mlx: H-ENGINE-01: the weights are a proven checkpoint's, but not its \
                 configuration, or a weight file's name or size (checkpoint={name}, row={row}, \
                 manifest_fingerprint={}, proven={})",
                hex(&other),
                p.manifest_fingerprint
            )
        );
    }
}

/// The real folder is the row's; the same weights beside a configuration with
/// one other number in it are not. The weights are links and are not hashed.
#[test]
fn the_8bit_folder_is_the_rows_and_one_edited_number_is_not() {
    let Some(from) = std::env::var_os("OM_MLX_MODEL_8BIT").map(PathBuf::from) else {
        println!("not run (OM_MLX_MODEL_8BIT unset)");
        return;
    };
    let weights = bytes(PROVEN[0].weights_digest);
    let vocab = om_discover::vocabulary(&from).unwrap();
    let real = om_discover::discover(&from).unwrap();
    assert_eq!(proven(&real, &weights, &vocab).unwrap(), &PROVEN[0]);

    let folder = Folder::new("edited");
    let config = std::fs::read_to_string(from.join("config.json")).unwrap();
    for name in ["model.safetensors", "model.safetensors.index.json"] {
        std::os::unix::fs::symlink(from.join(name), folder.0.join(name)).unwrap();
    }
    let at = "\"rms_norm_eps\": 1e-06";
    assert_eq!(config.matches(at).count(), 1);
    let edited = config.replace(at, "\"rms_norm_eps\": 2e-06");
    std::fs::write(folder.0.join("config.json"), edited).unwrap();
    let checkpoint = om_discover::discover(&folder.0).unwrap();
    let e = proven(&checkpoint, &weights, &vocab)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("manifest_fingerprint=") && e.contains(PROVEN[0].manifest_fingerprint),
        "{e}"
    );
}
