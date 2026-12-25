//! Reading a checkpoint directory: configuration, weight files, headers and
//! the manifest fingerprint.
//!
//! `config.json` is the real Qwen3.6 extract in `testdata/`. The weight
//! files are a few hundred bytes each, written here by the format's
//! published layout (`FRONTIER.md` LIT-A-ADAPT-02). They are cases of the
//! file format, not checkpoints: no real weight file is in the repository,
//! since one is gigabytes. Reading a real checkpoint is the run on the M1,
//! which is owed (ONE_MIND.md, packet P2-16).
//!
//! The findings named (D12, D13, D24) are those of
//! `evidence/intake/discover/AUDIT.txt`.
//!
//! Provenance: written in this repository (first added in commit 8208df2,
//! 2026-12-13, "Rebuild model discovery in the workspace (intake
//! IR-A-ADAPT-01, stage I7)").

use om_discover::safetensors::{read_header, Header, Tensor};
use om_discover::{
    discover, family_of, from_config_json, identity_bytes, manifest_fingerprint, DtypeTotal,
};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Convention, Dtype, WeightFormat};
use om_engine_sys::weights::{ConvLayout, WeightsDesc};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");

const NORM: &str = "language_model.model.layers.0.input_layernorm.weight";
const EMBED: &str = "language_model.model.embed_tokens.weight";
const SCALES: &str = "language_model.model.embed_tokens.scales";
const BIASES: &str = "language_model.model.embed_tokens.biases";
const CONV: &str = "language_model.model.layers.0.linear_attn.conv1d.weight";

/// A directory in cargo's scratch space for tests, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-discover-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Dir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A file with this header text followed by `data_bytes` bytes of `fill`.
fn file(header: &str, data_bytes: usize, fill: u8) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.resize(out.len() + data_bytes, fill);
    out
}

/// A well-formed safetensors file: each tensor is `(name, dtype, shape,
/// bytes)` and the ranges are laid end to end.
fn safetensors(tensors: &[(&str, &str, &[u64], u64)], fill: u8) -> Vec<u8> {
    let mut header = Map::new();
    let mut at = 0u64;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}),
        );
        at += bytes;
    }
    file(&Value::Object(header).to_string(), at as usize, fill)
}

fn first_shard(fill: u8) -> Vec<u8> {
    safetensors(
        &[
            (EMBED, "U32", &[2, 8], 64),
            (SCALES, "BF16", &[2, 1], 4),
            (BIASES, "BF16", &[2, 1], 4),
        ],
        fill,
    )
}

fn second_shard() -> Vec<u8> {
    safetensors(&[(NORM, "BF16", &[4], 8)], 0)
}

/// The second shard with a gated-delta conv1d tensor in the layout `mlx_lm`
/// writes (`[channels, kernel, 1]`, the extract's kernel 4): the weights
/// descriptor reads its conventions from that shape (packet MC-1).
fn second_shard_with_conv(conv_shape: &[u64]) -> Vec<u8> {
    let bytes = conv_shape.iter().product::<u64>() * 2;
    safetensors(
        &[(NORM, "BF16", &[4], 8), (CONV, "BF16", conv_shape, bytes)],
        0,
    )
}

/// The real configuration with the quantization block of the source's own
/// test (see `tests/weights.rs`), which the weights descriptor needs and
/// which the shard layout below agrees with: a `[2, 8]` packed word matrix
/// is 2 rows of 256 bits, one group of 64 values at 4 bits.
fn quantized_config() -> String {
    let mut v: Value = serde_json::from_str(QWEN36).unwrap();
    v["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    v.to_string()
}

fn weights(dir: &Dir) -> Result<WeightsDesc, om_ir::OmError> {
    discover(dir.path())?.weights()
}

fn refusal<T>(r: Result<T, om_ir::OmError>) -> String {
    match r {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_directory_reads_as_description_weight_files_and_fingerprint() {
    let dir = Dir::new("whole");
    let config = quantized_config();
    dir.write("config.json", config.as_bytes());
    let (a, b) = (first_shard(0), second_shard());
    // Written out of name order, with a file that is not a weight file.
    dir.write("model-00002-of-00002.safetensors", &b);
    dir.write("model-00001-of-00002.safetensors", &a);
    dir.write("tokenizer_config.json", b"{}");

    let ck = discover(dir.path()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ck.dir, dir.path());
    // The headers add exactly the weight format and the tying (no tensor is
    // named `lm_head.weight`, so the output head is the embedding).
    let mut expected = from_config_json(&config).unwrap();
    assert_eq!(expected.numerics.weights, Fact::Unknown);
    expected.numerics.weights = Fact::Known(WeightFormat::Affine {
        bits: 4,
        group_size: 64,
        scale: Dtype::Bf16,
        bias: Dtype::Bf16,
    });
    expected.numerics.tied_embeddings = Fact::Known(true);
    expected
        .conventions
        .retain(|c| *c != Convention::TiedEmbeddingsFamilyDefault);
    expected
        .conventions
        .push(Convention::TiedEmbeddingsFromWeightNames);
    assert_eq!(ck.description, expected);
    assert_eq!(ck.family, family_of(&config).unwrap());

    let names: Vec<&str> = ck.shards.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors"
        ]
    );
    assert_eq!(ck.shards[0].seen.bytes, a.len() as u64);
    assert_eq!(ck.shards[1].seen.bytes, b.len() as u64);
    assert_eq!(
        ck.shards[0].header,
        Header {
            header_bytes: a.len() as u64 - 8 - 72,
            data_bytes: 72,
            // In name order.
            tensors: vec![
                Tensor {
                    name: BIASES.into(),
                    dtype: "BF16".into(),
                    shape: vec![2, 1],
                    offset: 68,
                    bytes: 4
                },
                Tensor {
                    name: SCALES.into(),
                    dtype: "BF16".into(),
                    shape: vec![2, 1],
                    offset: 64,
                    bytes: 4
                },
                Tensor {
                    name: EMBED.into(),
                    dtype: "U32".into(),
                    shape: vec![2, 8],
                    offset: 0,
                    bytes: 64
                },
            ],
        }
    );
    assert_eq!(ck.tensor_bytes(), 80);
    let totals: Vec<(&str, DtypeTotal)> = ck.tensor_dtypes().into_iter().collect();
    assert_eq!(
        totals,
        [
            (
                "BF16",
                DtypeTotal {
                    tensors: 3,
                    bytes: 16
                }
            ),
            (
                "U32",
                DtypeTotal {
                    tensors: 1,
                    bytes: 64
                }
            ),
        ]
    );

    // The fingerprint is the source's formula, computed here independently.
    let mut hasher = Sha256::new();
    hasher.update(config.as_bytes());
    for (name, bytes) in [
        ("model-00001-of-00002.safetensors", &a),
        ("model-00002-of-00002.safetensors", &b),
    ] {
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        hasher.update((bytes.len() as u64).to_le_bytes());
    }
    let expected: [u8; 32] = hasher.finalize().into();
    assert_eq!(ck.manifest_fingerprint, expected);
}

/// AIN-9: the bytes the executor reads leave out exactly the tensors it skips:
/// those whose name starts with a prefix it was told to ignore
/// (`rt_mlx_model_executor.cpp`, S8). With no tower they are every tensor.
#[test]
fn the_bytes_read_leave_out_the_towers_and_nothing_else() {
    let text = "language_model.";
    let dir = Dir::new("read-bytes");
    let mut config: Value = serde_json::from_str(&quantized_config()).unwrap();
    config["vision_config"] = json!({});
    dir.write("config.json", config.to_string().as_bytes());
    dir.write("model-00001.safetensors", &first_shard(0));
    let towers = discover(dir.path()).unwrap().towers(text).unwrap();
    assert!(towers.prefixes.is_empty());
    let ck = discover(dir.path()).unwrap();
    assert_eq!(ck.read_bytes(&towers.prefixes), ck.tensor_bytes());
    assert_eq!(ck.tensor_bytes(), 72);
    // A tower in a file of its own and one beside text tensors; the text
    // tensor that names the tower further in is read.
    dir.write(
        "model-00002.safetensors",
        &safetensors(
            &[
                ("vision_tower.patch_embed.weight", "BF16", &[16], 32),
                ("language_model.vision_tower.norm.weight", "BF16", &[4], 8),
            ],
            0,
        ),
    );
    dir.write(
        "model-00003.safetensors",
        &safetensors(&[("vision_tower.norm.weight", "BF16", &[8], 16)], 0),
    );
    let towers = discover(dir.path()).unwrap().towers(text).unwrap();
    assert_eq!(towers.prefixes, ["vision_tower."]);
    let ck = discover(dir.path()).unwrap();
    assert_eq!(ck.tensor_bytes(), 72 + 32 + 8 + 16);
    assert_eq!(ck.read_bytes(&towers.prefixes), 72 + 8);
    // Of two towers both are left out, in whichever order they are named.
    dir.write(
        "model-00004.safetensors",
        &safetensors(&[("audio_tower.norm.weight", "BF16", &[2], 4)], 0),
    );
    let ck = discover(dir.path()).unwrap();
    assert_eq!(ck.read_bytes(&towers.prefixes), 72 + 8 + 4);
    let mut both = ["audio_tower.", "vision_tower."].map(str::to_string);
    assert_eq!(ck.read_bytes(&both), 72 + 8);
    both.reverse();
    assert_eq!(ck.read_bytes(&both), 72 + 8);
}

#[test]
fn d13_the_fingerprint_is_of_the_manifest_and_not_of_the_weights() {
    let dir = Dir::new("fingerprint");
    let config = quantized_config();
    dir.write("config.json", config.as_bytes());
    dir.write("model.safetensors", &first_shard(0));
    let before = discover(dir.path()).unwrap().manifest_fingerprint;

    // Weight bytes changed in place, same size: the fingerprint does not move.
    dir.write("model.safetensors", &first_shard(0xA5));
    assert_eq!(discover(dir.path()).unwrap().manifest_fingerprint, before);

    // A renamed weight file moves it.
    fs::rename(
        dir.path().join("model.safetensors"),
        dir.path().join("weights.safetensors"),
    )
    .unwrap();
    let renamed = discover(dir.path()).unwrap().manifest_fingerprint;
    assert_ne!(renamed, before);

    // A resized weight file moves it (the first shard and the norm vector).
    let larger = safetensors(
        &[
            (EMBED, "U32", &[2, 8], 64),
            (SCALES, "BF16", &[2, 1], 4),
            (BIASES, "BF16", &[2, 1], 4),
            (NORM, "BF16", &[4], 8),
        ],
        0,
    );
    dir.write("weights.safetensors", &larger);
    let resized = discover(dir.path()).unwrap().manifest_fingerprint;
    assert_ne!(resized, renamed);

    // One byte of configuration moves it, though the description is the same.
    let before_byte = discover(dir.path()).unwrap().description;
    dir.write("config.json", format!("{config}\n").as_bytes());
    let ck = discover(dir.path()).unwrap();
    assert_ne!(ck.manifest_fingerprint, resized);
    assert_eq!(ck.description, before_byte);
}

#[test]
fn a_directory_with_no_weight_file_describes_the_model_and_has_no_weights() {
    let dir = Dir::new("no-weights");
    dir.write("config.json", QWEN36.as_bytes());
    let ck = discover(dir.path()).unwrap();
    assert!(ck.shards.is_empty());
    assert_eq!(ck.tensor_bytes(), 0);
    assert!(ck.tensor_dtypes().is_empty());
    let config_only: [u8; 32] = Sha256::digest(QWEN36.as_bytes()).into();
    assert_eq!(ck.manifest_fingerprint, config_only);
    assert_eq!(
        ck.manifest_fingerprint,
        manifest_fingerprint(QWEN36.as_bytes(), &[])
    );

    dir.write("config.json", quantized_config().as_bytes());
    assert_eq!(
        refusal(weights(&dir)),
        "discover.tensor_names: the names follow neither \"language_model.model.\" nor \
         \"model.layers.\" (names=0, first=\"\")"
    );
}

#[cfg(unix)]
#[test]
fn d24_a_weight_file_reached_through_a_symbolic_link_is_counted() {
    use std::os::unix::fs::symlink;
    // The layout of the Hugging Face cache: the snapshot directory holds
    // links, the bytes live elsewhere. The source skipped such entries.
    let blobs = Dir::new("link-blobs");
    let blob = blobs.write("3f9a", &first_shard(0));
    let dir = Dir::new("link-snapshot");
    let config = quantized_config();
    dir.write("config.json", config.as_bytes());
    symlink(&blob, dir.path().join("model.safetensors")).unwrap();

    let ck = discover(dir.path()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ck.shards.len(), 1);
    assert_eq!(ck.shards[0].name, "model.safetensors");
    assert_eq!(ck.shards[0].seen.bytes, first_shard(0).len() as u64);
    assert_eq!(ck.tensor_bytes(), 72);
    // The link's own name and the target's size enter the fingerprint.
    assert_eq!(
        ck.manifest_fingerprint,
        manifest_fingerprint(
            config.as_bytes(),
            &[("model.safetensors".to_string(), first_shard(0).len() as u64)]
        )
    );

    // A link whose target is gone is refused, not skipped.
    fs::remove_file(&blob).unwrap();
    let link = dir.path().join("model.safetensors");
    let e = refusal(discover(dir.path()));
    assert!(
        e.starts_with(&format!(
            "discover.safetensors: cannot be read (path={}, error=",
            link.display()
        )),
        "{e}"
    );
}

#[test]
fn an_entry_named_as_a_weight_file_that_is_not_a_file_is_refused() {
    let dir = Dir::new("not-a-file");
    dir.write("config.json", QWEN36.as_bytes());
    let entry = dir.path().join("model.safetensors");
    fs::create_dir(&entry).unwrap();
    let e = refusal(discover(dir.path()));
    assert!(
        e.starts_with(&format!(
            "discover.safetensors: is not a regular file (path={}, found=directory)",
            entry.display()
        )),
        "{e}"
    );
}

#[test]
fn a_configuration_that_cannot_be_read_is_refused_with_its_path() {
    let dir = Dir::new("no-config");
    let config = dir.path().join("config.json");
    let e = refusal(discover(dir.path()));
    assert!(
        e.starts_with(&format!(
            "discover.config.json: cannot be read (path={}, error=",
            config.display()
        )),
        "{e}"
    );
    dir.write("config.json", &[b'{', 0xFF, b'}']);
    assert_eq!(
        refusal(discover(dir.path())),
        format!(
            "discover.config.json: is not UTF-8 (path={}, valid_up_to_byte=1)",
            config.display()
        )
    );
    dir.write("config.json", b"{\"model_type\": ");
    let e = refusal(discover(dir.path()));
    assert!(
        e.starts_with("discover.config: not valid JSON (error=\"EOF while parsing"),
        "{e}"
    );
}

#[test]
fn d12_a_header_is_checked_before_a_tensor_name_is_trusted() {
    let dir = Dir::new("headers");
    let case = |bytes: &[u8]| {
        let path = dir.write("case.safetensors", bytes);
        (refusal(read_header(&path)), path.display().to_string())
    };

    let (e, path) = case(&[1, 2, 3]);
    assert!(
        e.starts_with(&format!(
            "discover.safetensors: the file is shorter than the 8-byte header length every \
             safetensors file begins with (path={path}, file_bytes=3, error=\""
        )),
        "{e}"
    );

    // A stated length past the end of the file.
    let mut bytes = 64u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    let (e, path) = case(&bytes);
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header: the stated header length is above the format's limit \
             or runs past the end of the file (path={path}, header_bytes=64, limit=100000000, \
             file_bytes=10)"
        )
    );

    // A header that is not an object. The source answered "no tensors".
    let (e, path) = case(&file("[1, 2]", 0, 0));
    assert_eq!(
        e,
        format!("discover.safetensors.header: must begin with `{{` (path={path}, first_byte=0x5b)")
    );
    let (e, path) = case(&file("", 0, 0));
    assert_eq!(
        e,
        format!("discover.safetensors.header: must begin with `{{` (path={path}, first_byte=none)")
    );
    let (e, path) = case(&file("{\"a\": ", 0, 0));
    assert!(
        e.starts_with(&format!(
            "discover.safetensors.header: is not the JSON object the format describes \
             (path={path}, error=\""
        )),
        "{e}"
    );

    // A name twice. A plain JSON map would keep the second and say nothing.
    let twice = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\
                 \"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
    let (e, path) = case(&file(twice, 8, 0));
    assert_eq!(
        e,
        format!("discover.safetensors.header: a name occurs twice (path={path}, name=\"w\")")
    );

    // An entry without its element type.
    let (e, path) = case(&file(
        "{\"w\":{\"shape\":[1],\"data_offsets\":[0,4]}}",
        4,
        0,
    ));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header: is not the JSON object the format describes \
             (path={path}, error=\"\"w\": missing field `dtype` at line 1 column 39\")"
        )
    );
    let (e, _) = case(&file(
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}",
        4,
        0,
    ));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header: is not the JSON object the format describes \
             (path={path}, error=\"\"w\": data_offsets: invalid length 1, expected a tuple of size 2 at line 1 column 50\")"
        )
    );
    let (e, _) = case(&file(
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}",
        4,
        0,
    ));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header: is not the JSON object the format describes \
             (path={path}, error=\"\"w\": shape: invalid value: integer `-1`, expected u64 at line 1 column 31\")"
        )
    );

    // A range that runs past the data, or backwards.
    let one = |begin: u64, end: u64| {
        format!("{{\"w\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{begin},{end}]}}}}")
    };
    let (e, path) = case(&file(&one(0, 8), 4, 0));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header[\"w\"].data_offsets: the tensor's byte range must lie \
             inside the data that follows the header (path={path}, begin=0, end=8, data_bytes=4)"
        )
    );
    let (e, path) = case(&file(&one(4, 0), 4, 0));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header[\"w\"].data_offsets: the tensor's byte range must lie \
             inside the data that follows the header (path={path}, begin=4, end=0, data_bytes=4)"
        )
    );

    // The ranges must cover the data exactly: no hole, no overlap, nothing left over.
    let two = |a: (u64, u64), b: (u64, u64)| {
        format!(
            "{{\"a\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{},{}]}},\
             \"b\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{},{}]}}}}",
            a.1 - a.0,
            a.0,
            a.1,
            b.1 - b.0,
            b.0,
            b.1
        )
    };
    let (e, path) = case(&file(&two((0, 4), (6, 8)), 8, 0));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header[\"b\"].data_offsets: the tensors must cover the data in \
             order, with no hole and no overlap (path={path}, begin=6, expected_begin=4)"
        )
    );
    let (e, path) = case(&file(&two((0, 6), (4, 8)), 8, 0));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header[\"b\"].data_offsets: the tensors must cover the data in \
             order, with no hole and no overlap (path={path}, begin=4, expected_begin=6)"
        )
    );
    let (e, path) = case(&file(&two((0, 4), (4, 8)), 12, 0));
    assert_eq!(
        e,
        format!(
            "discover.safetensors.header: the tensors do not cover all the data that follows the \
             header (path={path}, covered_bytes=8, data_bytes=12)"
        )
    );

    // The same two tensors over exactly their data read, with the metadata
    // entry, an empty tensor and trailing spaces in the header (all allowed).
    let padded = format!(
        "{}  ",
        "{\"__metadata__\":{\"format\":\"mlx\"},\
         \"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\
         \"empty\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[4,4]},\
         \"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[4,8]}}"
    );
    let path = dir.write("case.safetensors", &file(&padded, 8, 0));
    let header = read_header(&path).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(header.header_bytes, padded.len() as u64);
    assert_eq!(header.data_bytes, 8);
    let names: Vec<&str> = header.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a", "b", "empty"]);
}

/// Outside audit 2026-12-19 (ONE_MIND.md §8.4.21). A tensor's byte range is
/// the size its shape and element type give, by the reference
/// implementation's table and rule (FRONTIER.md LIT-A-ADAPT-24). Before the
/// check every header below was accepted: a shape of a billion elements over
/// four bytes, a product that wraps 64 bits, an element type the format does
/// not have.
#[test]
fn a_tensor_whose_bytes_do_not_match_its_shape_and_dtype_is_refused_by_name() {
    let dir = Dir::new("dtype-size");
    let one = |dtype: &str, shape: &str, end: u64| {
        format!("{{\"w\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[0,{end}]}}}}")
    };
    let case = |dtype: &str, shape: &str, end: u64| {
        let path = dir.write(
            "case.safetensors",
            &file(&one(dtype, shape, end), end as usize, 0),
        );
        (read_header(&path), path.display().to_string())
    };

    // Every element type of the format, at the width the reference gives it.
    for (dtype, bits) in [
        ("BOOL", 8u64),
        ("U8", 8),
        ("I8", 8),
        ("F8_E5M2", 8),
        ("F8_E4M3", 8),
        ("F8_E8M0", 8),
        ("F8_E4M3FNUZ", 8),
        ("F8_E5M2FNUZ", 8),
        ("I16", 16),
        ("U16", 16),
        ("F16", 16),
        ("BF16", 16),
        ("I32", 32),
        ("U32", 32),
        ("F32", 32),
        ("I64", 64),
        ("U64", 64),
        ("F64", 64),
        ("C64", 64),
        ("F4", 4),
        ("F6_E2M3", 6),
        ("F6_E3M2", 6),
    ] {
        assert_eq!(
            om_discover::safetensors::dtype_bits(dtype),
            Some(bits),
            "{dtype}"
        );
        // 2 x 12 elements: a whole number of bytes at every width.
        let bytes = 24 * bits / 8;
        let (r, _) = case(dtype, "[2,12]", bytes);
        let header = r.unwrap_or_else(|e| panic!("{dtype}: {e}"));
        assert_eq!(header.tensors[0].bytes, bytes);
        let (r, path) = case(dtype, "[2,12]", bytes + 1);
        assert_eq!(
            refusal(r),
            format!(
                "discover.safetensors.header[\"w\"].data_offsets: the tensor's byte range is not \
                 the size its shape and element type give (path={path}, dtype={dtype}, \
                 shape=[2, 12], range_bytes={}, expected_bytes={bytes})",
                bytes + 1
            )
        );
    }
    assert_eq!(om_discover::safetensors::dtype_bits("F128"), None);

    // The audit's case: a shape far larger than its bytes.
    let (r, path) = case("F32", "[1000000000]", 4);
    assert_eq!(
        refusal(r),
        format!(
            "discover.safetensors.header[\"w\"].data_offsets: the tensor's byte range is not the \
             size its shape and element type give (path={path}, dtype=F32, shape=[1000000000], \
             range_bytes=4, expected_bytes=4000000000)"
        )
    );
    // A product that wraps 64 bits to a small number is refused, not wrapped.
    let (r, path) = case("U8", "[4294967296,4294967296]", 0);
    assert_eq!(
        refusal(r),
        format!(
            "discover.safetensors.header[\"w\"].shape: the tensor's size in bits does not fit in \
             64 bits (path={path}, dtype=U8, shape=[4294967296, 4294967296])"
        )
    );
    let (r, _) = case("F64", "[2305843009213693952]", 0); // 2^61 elements, 2^67 bits
    assert!(refusal(r).contains("does not fit in 64 bits"));
    // An element type the format does not have.
    let (r, path) = case("F128", "[1]", 16);
    assert_eq!(
        refusal(r),
        format!(
            "discover.safetensors.header[\"w\"].dtype: is not an element type of the safetensors \
             format (path={path}, dtype=\"F128\")"
        )
    );
    // Sub-byte types: 3 elements of 4 bits are not a whole number of bytes.
    let (r, path) = case("F4", "[3]", 2);
    assert_eq!(
        refusal(r),
        format!(
            "discover.safetensors.header[\"w\"].shape: the tensor's size is not a whole number \
             of bytes (path={path}, dtype=F4, shape=[3], bits=12)"
        )
    );
    // A scalar is one element; a zero dimension is zero bytes.
    assert_eq!(case("F32", "[]", 4).0.unwrap().tensors[0].bytes, 4);
    assert_eq!(case("F32", "[0,7]", 0).0.unwrap().tensors[0].bytes, 0);
    assert!(refusal(case("F32", "[0,7]", 4).0).contains("expected_bytes=0"));
}

#[test]
fn the_weights_descriptor_of_a_directory_without_an_index_reads_every_header() {
    let dir = Dir::new("weights-headers");
    dir.write("config.json", quantized_config().as_bytes());
    dir.write(
        "model-00002-of-00002.safetensors",
        &second_shard_with_conv(&[8, 4, 1]),
    );
    dir.write("model-00001-of-00002.safetensors", &first_shard(0));
    let w = weights(&dir).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(w.prefix, "language_model.");
    assert_eq!(
        w.shards,
        [
            dir.path().join("model-00001-of-00002.safetensors"),
            dir.path().join("model-00002-of-00002.safetensors")
        ]
    );
    assert_eq!((w.quant_group_size, w.quant_bits), (64, 4));
    assert!(w.quant_rules.is_empty());
    let gd = w.conventions.gated_delta.unwrap();
    assert_eq!(gd.conv_layout, ConvLayout::ChannelKernel);
    assert_eq!(w.conventions.norm_offsets.input, 0.0);

    // The same shard in the layout of a checkpoint `mlx_lm` has not
    // rewritten: the axes are moved and the zero-centred norms take +1.
    dir.write(
        "model-00002-of-00002.safetensors",
        &second_shard_with_conv(&[8, 1, 4]),
    );
    let w = weights(&dir).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        w.conventions.gated_delta.unwrap().conv_layout,
        ConvLayout::ChannelOneKernel
    );
    assert_eq!(w.conventions.norm_offsets.input, 1.0);
    assert_eq!(w.conventions.norm_offsets.gated, 0.0);
}

#[test]
fn the_weights_descriptor_of_a_directory_with_an_index_follows_the_index() {
    let dir = Dir::new("weights-index");
    dir.write("config.json", quantized_config().as_bytes());
    dir.write("model-00001-of-00002.safetensors", &first_shard(0));
    dir.write(
        "model-00002-of-00002.safetensors",
        &second_shard_with_conv(&[8, 4, 1]),
    );
    let index = dir.path().join("model.safetensors.index.json");
    let write_index = |v: Value| fs::write(&index, v.to_string()).unwrap();

    write_index(json!({
        "metadata": {"format": "mlx"},
        "weight_map": {
            NORM: "model-00002-of-00002.safetensors",
            CONV: "model-00002-of-00002.safetensors",
            EMBED: "model-00001-of-00002.safetensors",
            SCALES: "model-00001-of-00002.safetensors",
            BIASES: "model-00001-of-00002.safetensors"
        }
    }));
    let w = weights(&dir).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(w.prefix, "language_model.");
    // Each file once, in name order.
    assert_eq!(
        w.shards,
        [
            dir.path().join("model-00001-of-00002.safetensors"),
            dir.path().join("model-00002-of-00002.safetensors")
        ]
    );

    // The shapes are read from the headers, so the index must agree with
    // them: a tensor it leaves out, or files under the wrong shard, is refused.
    write_index(json!({
        "weight_map": {
            NORM: "model-00002-of-00002.safetensors",
            CONV: "model-00002-of-00002.safetensors",
            EMBED: "model-00001-of-00002.safetensors",
            SCALES: "model-00001-of-00002.safetensors"
        }
    }));
    assert_eq!(
        refusal(weights(&dir)),
        format!(
            "discover.index.weight_map: the index and the shard headers disagree on which tensor \
             is in which file (path={}, indexed_not_held=none, \
             held_not_indexed=\"{BIASES}\" in \"model-00001-of-00002.safetensors\")",
            index.display()
        )
    );
    write_index(json!({
        "weight_map": {
            NORM: "model-00001-of-00002.safetensors",
            CONV: "model-00002-of-00002.safetensors",
            EMBED: "model-00001-of-00002.safetensors",
            SCALES: "model-00001-of-00002.safetensors",
            BIASES: "model-00001-of-00002.safetensors"
        }
    }));
    assert_eq!(
        refusal(weights(&dir)),
        format!(
            "discover.index.weight_map: the index and the shard headers disagree on which tensor \
             is in which file (path={}, \
             indexed_not_held=\"{NORM}\" in \"model-00001-of-00002.safetensors\", \
             held_not_indexed=\"{NORM}\" in \"model-00002-of-00002.safetensors\")",
            index.display()
        )
    );
    write_index(json!({"weight_map": {NORM: "model-00003-of-00003.safetensors"}}));
    assert_eq!(
        refusal(weights(&dir)),
        format!(
            "discover.index.weight_map: a weight file the index names is missing from the folder \
             (path={}, file=\"model-00003-of-00003.safetensors\")",
            index.display()
        )
    );
    write_index(json!({"weight_map": {NORM: "../elsewhere/model.safetensors"}}));
    assert_eq!(
        refusal(weights(&dir)),
        format!(
            "discover.index.weight_map: a weight file the index names is missing from the folder \
             (path={}, file=\"../elsewhere/model.safetensors\")",
            index.display()
        )
    );
    write_index(json!({"weight_map": {NORM: 2}}));
    assert_eq!(
        refusal(weights(&dir)),
        format!("discover.index.weight_map[{NORM:?}]: must be a string (got=2)")
    );
    write_index(json!({"metadata": {}}));
    assert_eq!(
        refusal(weights(&dir)),
        format!(
            "discover.index.weight_map: required, and the index does not state it (path={})",
            index.display()
        )
    );
    fs::write(&index, "{\"weight_map\": ").unwrap();
    let e = refusal(weights(&dir));
    assert!(
        e.starts_with("discover.model.safetensors.index.json: not valid JSON (error=\""),
        "{e}"
    );
}

#[test]
fn an_identity_is_64_hexadecimal_characters() {
    let hex = "509cc92543203798f2db08b6fb6cbb38a80942fc0437ae81a3ef9ff27720915b";
    let bytes = identity_bytes(hex).unwrap();
    assert_eq!((bytes[0], bytes[31]), (0x50, 0x5b));
    let back: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(back, hex);
    assert_eq!(identity_bytes(&hex.to_uppercase()).unwrap(), bytes);
    assert_eq!(
        refusal(identity_bytes(&hex[..62])),
        "discover.identity: must be 64 hexadecimal characters (characters=62)"
    );
    assert_eq!(
        refusal(identity_bytes(&format!("{}zz", &hex[..62]))),
        "discover.identity: holds a byte that is not a hexadecimal digit (byte=0x7a, at=62)"
    );
}
