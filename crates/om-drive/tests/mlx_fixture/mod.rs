//! The checkpoint as the driver's MLX tests attach it, and the committed
//! texts they read. No kernels are bound, so it runs off the real M1 too,
//! where the server's own attach is refused.
//!
//! Provenance: written in this repository (2026-12-22, packet RES; moved here
//! unchanged 2026-12-28, packet PIECE-SERVE, for a second test file).
#![allow(dead_code)]

use om_core::ir::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_drive::{EngineSpec, Executor, MlxSource};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::Dtype;
use om_engine_sys::engine::{
    AttnRead, Math, MlxSettings, MoePath, Recurrence, TestArm, PAGED_DECODE_BUILT,
};
use std::path::Path;

/// `n` ids of a committed PR-MLX-3 text.
pub fn held(name: &str, at: usize, n: usize) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/m1/mlx3/held-out")
        .join(name);
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>().0[at..at + n]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// The kernel `om-server` serves by default: packet GDN-ONE's on Metal, MLX's
/// elsewhere. `OM_RECURRENCE=library|one-token` runs a test with the other.
fn recurrence() -> Recurrence {
    match std::env::var("OM_RECURRENCE").as_deref() {
        Err(_) if PAGED_DECODE_BUILT => Recurrence::OneToken,
        Err(_) | Ok("library") => Recurrence::Library,
        Ok("one-token") => Recurrence::OneToken,
        Ok(v) => panic!("OM_RECURRENCE={v}: need library or one-token"),
    }
}

pub fn attach(dir: &Path) -> (EngineSpec, Identity) {
    let checkpoint = om_discover::discover(dir).unwrap();
    let weights_digest = checkpoint.weights_digest().unwrap();
    let weights = checkpoint.weights().unwrap();
    let kernels = KernelTypes {
        store: Dtype::Bf16,
        activation: Dtype::Bf16,
        accumulation: Dtype::F32,
    };
    // The pages are bfloat16, the recurrent state float32, as the server's
    // attach states them.
    let mut elements = ElementTypes::for_model(&checkpoint.description.facts(), kernels);
    elements.state = Fact::Known(Dtype::F32);
    let identity = Identity::attach(Attach {
        weights_digest,
        vocabulary: &om_discover::vocabulary(dir).unwrap(),
        template: &om_discover::template(dir).unwrap(),
        model: ModelSource::Description(&checkpoint.description),
        extras: GeometryExtras::UNKNOWN,
        elements,
        profile: NumericProfile {
            kernel_family: KernelFamily::MlxGeneric,
            math_class: MathClass::MlxLazyGraph,
        },
        adapter: AdapterDigest::NONE,
    })
    .unwrap();
    let spec = EngineSpec {
        model: checkpoint.description.clone(),
        kv_dtype: Dtype::Bf16,
        executor: Executor::Mlx(Box::new(MlxSource {
            dir: checkpoint.dir.clone(),
            files: checkpoint.files.clone(),
            stated_conventions: weights.conventions.clone(),
            weights,
            weights_digest,
            kernel_answer: None,
            settings: MlxSettings {
                attn_read: if PAGED_DECODE_BUILT {
                    AttnRead::PagedDecode
                } else {
                    AttnRead::GatherSdpa
                },
                moe_path: MoePath::DecodeFast,
                profile: false,
                test_arm: TestArm::Off,
                recurrence: recurrence(),
                math: Math::Library,
                ignored_prefixes: vec!["vision_tower.".to_string()],
            },
            overlap: false,
            step_program: Default::default(),
            math: Default::default(),
            state_residency: false,
            cache_limit_bytes: None,
        })),
        kernels: None,
        draft: None,
    };
    (spec, identity)
}
