//! What the weight files' headers give, and what happens without them.
//!
//! **No real weight file is in this repository** (one is gigabytes), and none
//! was on the machine this was written on. Every file here is a few hundred
//! bytes written by the safetensors layout (8-byte little-endian header
//! length, JSON header, data), with tensor names, element types and shapes
//! chosen to follow what `mlx-lm` writes for an affine-quantized model:
//! `<module>.weight` packed in `U32`, `<module>.scales` and
//! `<module>.biases` in the model's float type, shaped `[rows, words]` and
//! `[rows, groups]`. They are cases of the format, not checkpoints. Reading a
//! real quantized checkpoint is the run on the M1 that is owed.
//!
//! Provenance: written in this repository (first added in commit 5235e16,
//! 2026-12-13, "Carry numeric, geometry and element-type facts from real
//! files into the model identity").

use om_discover::{discover, overrides_digest, QUANT_OVERRIDES_SCHEME};
use om_engine_ir::fact::Fact::{Known, Unknown};
use om_engine_ir::model::{Convention, Dtype, WeightFormat};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const QWQ: &str = include_str!("../testdata/qwq_32b_qwen2.json");
const GEMMA4: &str = include_str!("../testdata/gemma4_e4b.json");

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str, config: &str) -> Dir {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-discover-headers-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("config.json"), config).unwrap();
        Dir(path)
    }

    fn weights(self, tensors: &[(&str, &str, &[u64])]) -> Dir {
        let mut header = Map::new();
        let mut at = 0u64;
        for (name, dtype, shape) in tensors {
            let elem = match *dtype {
                "U32" | "F32" => 4,
                "BF16" | "F16" => 2,
                "I8" | "U8" => 1,
                other => panic!("{other}"),
            };
            let bytes = shape.iter().product::<u64>() * elem;
            header.insert(
                name.to_string(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}),
            );
            at += bytes;
        }
        let text = Value::Object(header).to_string();
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(text.as_bytes());
        file.resize(file.len() + at as usize, 0);
        fs::write(self.0.join("model.safetensors"), file).unwrap();
        self
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn with_quantization(config: &str, block: Value) -> String {
    let mut v: Value = serde_json::from_str(config).unwrap();
    v["quantization"] = block;
    v.to_string()
}

fn with_key(config: &str, key: &str, value: Value) -> String {
    let mut v: Value = serde_json::from_str(config).unwrap();
    v[key] = value;
    v.to_string()
}

fn refusal(dir: &Dir) -> String {
    match discover(&dir.0) {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

/// Name, configuration text, tensors, and the start of the refusal.
type Case = (&'static str, String, Vec<Tensor>, &'static str);
/// Name, element type, shape.
type Tensor = (String, &'static str, Vec<u64>);

const BLOCK_4_64: fn() -> Value = || json!({"group_size": 64, "bits": 4});

/// A module quantized at `bits` over groups of 64, `rows` rows and one group
/// per row: the packed row is `bits * 64 / 32` words.
fn quantized<'a>(
    module: &'a str,
    bits: u64,
    scale: &'a str,
    bias: &'a str,
) -> [(String, &'a str, Vec<u64>); 3] {
    [
        (format!("{module}.weight"), "U32", vec![4, bits * 2]),
        (format!("{module}.scales"), scale, vec![4, 1]),
        (format!("{module}.biases"), bias, vec![4, 1]),
    ]
}

fn write(dir: Dir, tensors: &[(String, &str, Vec<u64>)]) -> Dir {
    let borrowed: Vec<(&str, &str, &[u64])> = tensors
        .iter()
        .map(|(n, d, s)| (n.as_str(), *d, s.as_slice()))
        .collect();
    dir.weights(&borrowed)
}

fn affine(bits: u8, scale: Dtype, bias: Dtype) -> WeightFormat {
    WeightFormat::Affine {
        bits,
        group_size: 64,
        scale,
        bias,
    }
}

#[test]
fn without_a_weight_file_the_format_and_the_tying_are_not_known() {
    // A quantization block states bits and group size; the scale and bias
    // element types are in the headers only.
    let dir = Dir::new("none", &with_quantization(QWEN36, BLOCK_4_64()));
    let ck = discover(&dir.0).unwrap();
    assert!(ck.shards.is_empty());
    assert_eq!(ck.description.numerics.weights, Unknown);
    // Tying came from the family's rule, since no file can say.
    assert_eq!(ck.description.numerics.tied_embeddings, Known(false));
    assert!(ck
        .description
        .conventions
        .contains(&Convention::TiedEmbeddingsFamilyDefault));
    // And without a quantization block: still unknown.
    let dir = Dir::new("none-dense", QWEN36);
    assert_eq!(
        discover(&dir.0).unwrap().description.numerics.weights,
        Unknown
    );
}

#[test]
fn an_affine_checkpoint_reads_its_bits_group_and_the_element_types_of_its_scales_and_biases() {
    let mut t = vec![];
    for m in ["model.embed_tokens", "model.layers.0.mlp.up_proj"] {
        t.extend(quantized(m, 4, "BF16", "BF16"));
    }
    let dir = write(
        Dir::new("affine-bf16", &with_quantization(QWEN36, BLOCK_4_64())),
        &t,
    );
    let d = discover(&dir.0).unwrap().description;
    assert_eq!(
        d.numerics.weights,
        Known(affine(4, Dtype::Bf16, Dtype::Bf16))
    );

    // The same shapes with float16 scales and biases: another format.
    let mut t = vec![];
    for m in ["model.embed_tokens", "model.layers.0.mlp.up_proj"] {
        t.extend(quantized(m, 4, "F16", "F16"));
    }
    let dir = write(
        Dir::new("affine-f16", &with_quantization(QWEN36, BLOCK_4_64())),
        &t,
    );
    let d = discover(&dir.0).unwrap().description;
    assert_eq!(d.numerics.weights, Known(affine(4, Dtype::F16, Dtype::F16)));

    // Scales and biases are separate facts.
    let t = quantized("model.embed_tokens", 4, "F32", "BF16");
    let dir = write(
        Dir::new("affine-split", &with_quantization(QWEN36, BLOCK_4_64())),
        &t,
    );
    let d = discover(&dir.0).unwrap().description;
    assert_eq!(
        d.numerics.weights,
        Known(affine(4, Dtype::F32, Dtype::Bf16))
    );

    // 8 bits, from the block.
    let block = json!({"group_size": 64, "bits": 8});
    let t = quantized("model.embed_tokens", 8, "BF16", "BF16");
    let dir = write(Dir::new("affine-8", &with_quantization(QWEN36, block)), &t);
    let d = discover(&dir.0).unwrap().description;
    assert_eq!(
        d.numerics.weights,
        Known(affine(8, Dtype::Bf16, Dtype::Bf16))
    );
}

#[test]
fn a_mode_absent_from_the_block_is_affine_and_says_so() {
    let t = quantized("model.embed_tokens", 4, "BF16", "BF16");
    let dir = write(
        Dir::new("mode-absent", &with_quantization(QWEN36, BLOCK_4_64())),
        &t,
    );
    let d = discover(&dir.0).unwrap().description;
    assert!(d
        .conventions
        .contains(&Convention::QuantizationModeFormatDefault));
    let block = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    let dir = write(
        Dir::new("mode-stated", &with_quantization(QWEN36, block)),
        &quantized("model.embed_tokens", 4, "BF16", "BF16"),
    );
    let d = discover(&dir.0).unwrap().description;
    assert!(!d
        .conventions
        .contains(&Convention::QuantizationModeFormatDefault));
}

#[test]
fn modules_that_state_their_own_bits_make_an_overridden_format_with_a_named_digest() {
    let block = json!({
        "group_size": 64, "bits": 4,
        "language_model.lm_head": {"group_size": 64, "bits": 8},
    });
    let mut t = quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec();
    t.extend(quantized("language_model.lm_head", 8, "BF16", "BF16"));
    let dir = write(
        Dir::new("overridden", &with_quantization(QWEN36, block)),
        &t,
    );
    let d = discover(&dir.0).unwrap().description;
    // The digest of the one module that differs, computed outside this
    // program (python hashlib over the layout in `overrides_digest`).
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    match d.numerics.weights {
        Known(WeightFormat::AffineOverridden {
            bits,
            group_size,
            scale,
            bias,
            overrides,
        }) => {
            assert_eq!(
                (bits, group_size, scale, bias),
                (4, 64, Dtype::Bf16, Dtype::Bf16)
            );
            assert_eq!(
                hex(overrides),
                "a0e684d1e9f874564bd43aad7a7bb39bbdecc41b4a9dca155380dc4ff59c8cce"
            );
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(QUANT_OVERRIDES_SCHEME, "om-quant-overrides-v1");
}

#[test]
fn the_overrides_digest_matches_an_independent_statement_of_its_layout() {
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let mut m = BTreeMap::new();
    assert_eq!(
        hex(overrides_digest(&m)),
        "abfc0803fd3e5d61942b5737b60bbcdab3b27d81ea4ccf418061a70ab2fd4c92"
    );
    m.insert("b".to_string(), (2, 32));
    m.insert("a".to_string(), (8, 64));
    assert_eq!(
        hex(overrides_digest(&m)),
        "ada459d7ce40114c03daf0568711b14ef14fa062a81a53b563131629bd41a3ed"
    );
    // One bit of any input moves it.
    for (name, bits, group) in [("a", 8, 64), ("b", 2, 32)] {
        let mut other = m.clone();
        other.insert(name.to_string(), (bits + 1, group));
        assert_ne!(overrides_digest(&other), overrides_digest(&m));
        let mut other = m.clone();
        other.insert(name.to_string(), (bits, group + 1));
        assert_ne!(overrides_digest(&other), overrides_digest(&m));
        let mut other = m.clone();
        let v = other.remove(name).unwrap();
        other.insert(format!("{name}x"), v);
        assert_ne!(overrides_digest(&other), overrides_digest(&m));
    }
}

#[test]
fn a_module_that_states_the_blocks_own_values_is_not_an_override() {
    let block = json!({
        "group_size": 64, "bits": 4,
        "model.embed_tokens": {"group_size": 64, "bits": 4},
        "model.layers.0.mlp.gate": false,
    });
    let t = quantized("model.embed_tokens", 4, "BF16", "BF16");
    let dir = write(
        Dir::new("same-values", &with_quantization(QWEN36, block)),
        &t,
    );
    let d = discover(&dir.0).unwrap().description;
    assert_eq!(
        d.numerics.weights,
        Known(affine(4, Dtype::Bf16, Dtype::Bf16))
    );
}

#[test]
fn headers_that_disagree_with_the_quantization_block_are_refused_naming_what_disagrees() {
    let cfg = || with_quantization(QWEN36, BLOCK_4_64());
    let cases: Vec<Case> = vec![
        // 8-bit shapes under a 4-bit block
        (
            "shape",
            cfg(),
            quantized("model.embed_tokens", 8, "BF16", "BF16").to_vec(),
            "discover.safetensors.shape: the tensor shapes of a quantized module do not agree with the bits and group size the configuration states for it (module=\"model.embed_tokens\", bits=4, group_size=64",
        ),
        // the module states 8 bits and its tensors are 4-bit shaped
        (
            "module-shape",
            with_quantization(
                QWEN36,
                json!({"group_size": 64, "bits": 4, "model.embed_tokens": {"bits": 8, "group_size": 64}}),
            ),
            quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec(),
            "discover.safetensors.shape: the tensor shapes of a quantized module do not agree with the bits and group size the configuration states for it (module=\"model.embed_tokens\", bits=8",
        ),
        // scales of two element types
        (
            "mixed-scales",
            cfg(),
            {
                let mut t = quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec();
                t.extend(quantized("model.layers.0.mlp.up_proj", 4, "F16", "BF16"));
                t
            },
            "discover.safetensors.dtype: the quantization scales are not all one element type",
        ),
        // a module the block names and no tensor quantizes
        (
            "dangling",
            with_quantization(
                QWEN36,
                json!({"group_size": 64, "bits": 4, "model.nothing": {"bits": 8, "group_size": 64}}),
            ),
            quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec(),
            "discover.quantization[\"model.nothing\"]: the configuration names a quantized module and no weight tensor of it has scales",
        ),
        // `false` says unquantized and the files hold its scales
        (
            "false-with-scales",
            with_quantization(
                QWEN36,
                json!({"group_size": 64, "bits": 4, "model.embed_tokens": false}),
            ),
            quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec(),
            "discover.quantization[\"model.embed_tokens\"]: the configuration says the module is not quantized",
        ),
        // a block and no scales anywhere
        (
            "no-scales",
            cfg(),
            vec![("model.embed_tokens.weight".to_string(), "BF16", vec![4, 8])],
            "discover.quantization: the configuration states quantization and no weight tensor has scales",
        ),
        // scales and no block
        (
            "no-block",
            QWEN36.to_string(),
            quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec(),
            "discover.quantization: the weight files hold quantization scales and the configuration states no quantization",
        ),
        // a packed weight with no scales
        (
            "packed-alone",
            cfg(),
            {
                let mut t = quantized("model.embed_tokens", 4, "BF16", "BF16").to_vec();
                t.push(("model.other.weight".to_string(), "U32", vec![4, 8]));
                t
            },
            "discover.safetensors.tensors: a packed U32 weight has no scales tensor",
        ),
        // scales with no biases (an affine module has both)
        (
            "no-biases",
            cfg(),
            vec![
                ("model.embed_tokens.weight".to_string(), "U32", vec![4, 8]),
                ("model.embed_tokens.scales".to_string(), "BF16", vec![4, 1]),
            ],
            "discover.safetensors.tensors: an affine quantized module has scales and no biases tensor",
        ),
        // scales of an element type this build has no name for
        (
            "scale-dtype",
            cfg(),
            quantized("model.embed_tokens", 4, "I8", "BF16").to_vec(),
            "discover.safetensors.dtype: quantization scales of an element type this build cannot record",
        ),
    ];
    for (name, config, tensors, want) in cases {
        let dir = write(Dir::new(&format!("refuse-{name}"), &config), &tensors);
        let text = refusal(&dir);
        assert!(text.starts_with(want), "{name}: {text}");
    }
}

#[test]
fn an_unquantized_checkpoint_reads_the_one_element_type_of_its_matrices() {
    let t = vec![
        ("model.embed_tokens.weight".to_string(), "BF16", vec![4, 8]),
        (
            "model.layers.0.input_layernorm.weight".to_string(),
            "F32",
            vec![8],
        ),
    ];
    let dir = write(Dir::new("dense", QWEN36), &t);
    let d = discover(&dir.0).unwrap().description;
    // The one-dimensional norm weight is not a matrix and is not counted.
    assert_eq!(d.numerics.weights, Known(WeightFormat::Dense(Dtype::Bf16)));

    let t = vec![
        ("model.embed_tokens.weight".to_string(), "BF16", vec![4, 8]),
        ("model.layers.0.mlp.weight".to_string(), "F16", vec![4, 8]),
    ];
    let text = refusal(&write(Dir::new("dense-mixed", QWEN36), &t));
    assert!(
        text.starts_with(
            "discover.safetensors.dtype: the weight matrices are not all one element type"
        ),
        "{text}"
    );

    let t = vec![("model.embed_tokens.weight".to_string(), "I8", vec![4, 8])];
    let text = refusal(&write(Dir::new("dense-i8", QWEN36), &t));
    assert!(
        text.starts_with("discover.safetensors.dtype: a weight matrix of an element type this build cannot record"),
        "{text}"
    );

    // Only vectors: nothing to say.
    let t = vec![("model.norm.weight".to_string(), "BF16", vec![8])];
    let d = discover(&write(Dir::new("dense-vectors", QWEN36), &t).0)
        .unwrap()
        .description;
    assert_eq!(d.numerics.weights, Unknown);
}

#[test]
fn tying_follows_the_configuration_then_the_headers_then_the_family_rule() {
    let matrix = |name: &str| (name.to_string(), "BF16", vec![4u64, 8]);
    let embed = || matrix("model.embed_tokens.weight");
    let head = || matrix("lm_head.weight");
    let tied = |d: &om_engine_ir::model::ModelDescription| d.numerics.tied_embeddings;
    let llama = |extra: Option<bool>| {
        let c = with_key(QWQ, "model_type", json!("llama"));
        match extra {
            None => c,
            Some(t) => with_key(&c, "tie_word_embeddings", json!(t)),
        }
    };

    // A family with no rule and a configuration that is silent: unknown,
    // until a header says.
    let d = discover(&Dir::new("tie-none", &llama(None)).0)
        .unwrap()
        .description;
    assert_eq!(tied(&d), Unknown);
    // No head tensor: tied.
    let ck = discover(&write(Dir::new("tie-nohead", &llama(None)), &[embed()]).0).unwrap();
    assert_eq!(tied(&ck.description), Known(true));
    assert!(ck
        .description
        .conventions
        .contains(&Convention::TiedEmbeddingsFromWeightNames));
    // A head tensor: not tied.
    let ck = discover(&write(Dir::new("tie-head", &llama(None)), &[embed(), head()]).0).unwrap();
    assert_eq!(tied(&ck.description), Known(false));

    // A family whose rule says tied (gemma4): the headers win over the rule,
    // and the record says which.
    let ck = discover(&write(Dir::new("tie-rule-vs-head", GEMMA4), &[embed(), head()]).0).unwrap();
    assert_eq!(tied(&ck.description), Known(false));
    assert!(!ck
        .description
        .conventions
        .contains(&Convention::TiedEmbeddingsFamilyDefault));
    assert!(ck
        .description
        .conventions
        .contains(&Convention::TiedEmbeddingsFromWeightNames));

    // Stated true: kept, whatever the files hold.
    let ck = discover(
        &write(
            Dir::new("tie-stated-true", &llama(Some(true))),
            &[embed(), head()],
        )
        .0,
    )
    .unwrap();
    assert_eq!(tied(&ck.description), Known(true));
    // Stated false with no head tensor: the loader would find none.
    let dir = write(
        Dir::new("tie-stated-false", &llama(Some(false))),
        &[embed()],
    );
    let text = refusal(&dir);
    assert!(
        text.starts_with("discover.tie_word_embeddings: the configuration states a separate output head and the weight files hold none"),
        "{text}"
    );
}

#[test]
fn a_quantization_block_this_build_cannot_read_is_refused_when_the_configuration_is_read() {
    let cases: Vec<(Value, &str)> = vec![
        (json!({"group_size": 64, "bits": 4, "mode": "mxfp4"}), "discover.quantization.mode: a quantization mode this build cannot read (mode=\"mxfp4\", known=affine)"),
        (json!({"group_size": 64, "mode": "affine"}), "discover.quantization.bits: required, and the configuration does not state it"),
        (json!({"bits": 4}), "discover.quantization.group_size: required, and the configuration does not state it"),
        (json!({"group_size": 64, "bits": "4"}), "discover.quantization.bits: must be a non-negative integer"),
        (json!({"group_size": 64, "bits": 4, "quant_method": "gptq"}), "discover.quantization.quant_method: a quantization method other than the affine blocks of mlx-lm is not readable"),
        (json!({"group_size": 64, "bits": 4, "m": {"bits": 4, "mystery": 1}}), "discover.quantization[\"m\"].mystery: a quantization key this build cannot read"),
        (json!({"group_size": 64, "bits": 4, "m": 5}), "discover.quantization[\"m\"]: must be an object, true or false"),
        (json!({"group_size": 64, "bits": 4, "m": {"mode": "nvfp4"}}), "discover.quantization[\"m\"].mode: a quantization mode this build cannot read"),
        (json!("4bit"), "discover.quantization: must be an object"),
    ];
    for (block, want) in cases {
        let dir = Dir::new("bad-block", &with_quantization(QWEN36, block.clone()));
        let text = refusal(&dir);
        assert!(text.starts_with(want), "{block}: {text}");
    }
}
