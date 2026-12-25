//! The engine runs only the MLX files it was built with (audit fix ESY-20).
//!
//! This program runs itself again with the loader pointed at a copy of the
//! MLX library in use: once unchanged, then with one byte more at the end of
//! the library, then at the end of a library it brings along, then with such
//! a library where the loader looks first, then with a shader file the build
//! did not have.
//!
//! Provenance: written in this repository (2026-12-25).
#![cfg(all(feature = "mlx", target_os = "linux"))]

use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Attention, FamilyStatus, FfnKind, LayerDescription, Mixer, ModelDescription, ModelNumerics,
    Origin, Position, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span, Supplied,
};
use om_engine_sys::engine::{AttnRead, Engine, Math, MlxSettings, MoePath, PoolConfig, TestArm};
use om_engine_sys::weights::*;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

const AGAIN: &str = "OM_TEST_MLX_FILES";

/// One attention layer, dense, of 32 floats.
fn model() -> ModelDescription {
    let layer = LayerDescription {
        mixer: Mixer::Attention(Attention {
            span: Span::Global,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 8,
            scale: 1.0 / (8.0f32).sqrt(),
            position: Position::Rope {
                kind: RopeKind::Default,
                fraction: 1.0,
                pairs: RotaryPairs {
                    dims: 8,
                    freq_dims: 8,
                    layout: RopeLayout::HalfSplit { partner_offset: 4 },
                },
                theta: 10000.0,
                origin: RopeOrigin {
                    scheme: Origin::Stated,
                    theta: Origin::Stated,
                    fraction: Origin::Stated,
                },
            },
            kv_source: None,
        }),
        ffn: FfnKind::Dense,
    };
    ModelDescription {
        layers: vec![layer],
        hidden_size: 32,
        vocab_size: 256,
        dtype: None,
        family: FamilyStatus::Unlisted,
        conventions: vec![],
        tppe: None,
        injections: vec![],
        feature_levels: 0,
        numerics: ModelNumerics::UNKNOWN,
        experts: Fact::NotApplicable,
    }
}

/// What creating an engine over a shard that is not there answers.
fn refusal() -> String {
    let weights = WeightsDesc {
        naming: TensorNaming::SafetensorsV1,
        shards: vec![PathBuf::from("/no-such-shard.safetensors")],
        prefix: "language_model.".into(),
        quant_group_size: 64,
        quant_bits: 4,
        quant_rules: vec![],
        norm_eps: Supplied::stated(1e-6),
        attn_output_gate: Supplied::stated(false),
        attn_qk_norm: Supplied::stated(true),
        moe: None,
        gated_delta: None,
        tie_embeddings: Supplied::stated(false),
        conventions: WeightConventions {
            ffn_activation: Activation::Silu,
            norm_offsets: NormOffsets::default(),
            gated_delta: None,
            source: "test".into(),
        },
    };
    let settings = MlxSettings {
        attn_read: AttnRead::GatherSdpa,
        moe_path: MoePath::General,
        profile: false,
        test_arm: TestArm::Off,
        math: Math::Library,
        ignored_prefixes: vec![],
    };
    let pool = PoolConfig {
        page_tokens: 4,
        page_count: 8,
        snapshot_count: 4,
        max_in_flight: 1,
    };
    match Engine::mlx(&model(), &weights, &settings, Path::new("/"), [7; 32], pool) {
        Ok(_) => "an engine".into(),
        Err(e) => e.to_string(),
    }
}

/// The directory of the MLX library this process runs.
fn in_use() -> PathBuf {
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    let line = maps.lines().find(|l| l.ends_with("/libmlx.so")).unwrap();
    let path = Path::new(&line[line.find('/').unwrap()..]);
    path.parent().unwrap().to_path_buf()
}

fn copy(from: &Path, to: &Path) -> Vec<PathBuf> {
    fs::create_dir_all(to).unwrap();
    let files = fs::read_dir(from).unwrap().map(|f| f.unwrap().path());
    let mut to: Vec<PathBuf> = files
        .map(|f| {
            let copy = to.join(f.file_name().unwrap());
            fs::copy(&f, &copy).unwrap();
            copy
        })
        .collect();
    to.sort();
    to
}

#[test]
fn a_changed_library_file_is_refused_by_name() {
    let here = refusal();
    if std::env::var_os(AGAIN).is_some() {
        println!("answer {} {here}", in_use().display());
        return;
    }
    let dir = std::env::temp_dir().join(format!("om-mlx-files-{}", std::process::id()));
    let (lib, from) = (dir.join("mlx/lib"), in_use());
    let library = copy(&from, &lib);
    let beside = copy(&from.join("../../mlx_cpu.libs"), &dir.join("mlx_cpu.libs"));
    let again = || {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--nocapture", "--test-threads=1"])
            .env(AGAIN, "1")
            .env("LD_LIBRARY_PATH", &lib)
            .output()
            .unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        let used = format!("answer {} ", lib.display());
        let at = text.find(&used).unwrap_or_else(|| panic!("{text}")) + used.len();
        text[at..].lines().next().unwrap().to_string()
    };
    assert!(here.contains("no-such-shard"), "{here}");
    assert_eq!(again(), here, "the same bytes elsewhere");
    for file in [&library[0], &beside[0]] {
        let size = fs::metadata(file).unwrap().len();
        let mut open = OpenOptions::new().append(true).open(file).unwrap();
        open.write_all(&[0]).unwrap();
        let answer = again();
        let name = file.file_name().unwrap().to_str().unwrap();
        assert!(answer.contains("is not the one this build"), "{answer}");
        // The engine cuts a long value.
        assert!(answer.contains(&name[..6]), "{answer}");
        open.set_len(size).unwrap();
    }
    // The loader prefers a directory for this kind of processor; nobody tells it to.
    let nearer = beside[0].parent().unwrap().join("glibc-hwcaps/x86-64-v2");
    fs::create_dir_all(&nearer).unwrap();
    let mut bytes = fs::read(&beside[0]).unwrap();
    bytes.push(0);
    fs::write(nearer.join(beside[0].file_name().unwrap()), bytes).unwrap();
    if cfg!(target_arch = "x86_64") {
        let answer = again();
        assert!(answer.contains("is not the one this build"), "{answer}");
    }
    fs::remove_dir_all(nearer).unwrap();
    fs::write(lib.join("mlx.metallib"), b"").unwrap();
    let answer = again();
    assert!(answer.contains("this build was not made with"), "{answer}");
    fs::remove_dir_all(dir).unwrap();
}
