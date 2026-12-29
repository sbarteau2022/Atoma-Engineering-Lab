//! What the real-model test binaries share: a checkpoint folder named by a
//! variable, read and attached, and the settings the engine is built with.
//!
//! Provenance: written in this repository (first added in commit 7d1fa82,
//! 2026-12-13, in `mlx_real_model.rs`; moved here on 2026-12-22 when
//! `mlx_cache.rs` became a binary of its own).
#![allow(dead_code)]

use om_core::ir::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_core::mlx::MlxCheckpoint;
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, Checkpoint};
use om_engine_ir::model::Dtype;
use om_engine_sys::engine::{AttnRead, MlxSettings, MoePath, PAGED_DECODE_BUILT};
use om_engine_sys::weights::WeightsDesc;
use std::path::{Path, PathBuf};

const PROFILE: NumericProfile = NumericProfile {
    kernel_family: KernelFamily::MlxGeneric,
    math_class: MathClass::MlxLazyGraph,
};

const KERNELS: KernelTypes = KernelTypes {
    store: Dtype::Bf16,
    activation: Dtype::Bf16,
    accumulation: Dtype::F32,
};

/// The towers of these checkpoints the text executor does not run.
pub fn settings(attn_read: AttnRead) -> MlxSettings {
    MlxSettings {
        attn_read,
        moe_path: MoePath::DecodeFast,
        profile: false,
        test_arm: om_engine_sys::engine::TestArm::Off,
        recurrence: Default::default(),
        math: om_engine_sys::engine::Math::Library,
        ignored_prefixes: vec!["vision_tower.".to_string()],
    }
}

pub struct Real {
    pub ck: Checkpoint,
    pub weights: WeightsDesc,
    pub digest: [u8; 32],
    pub identity: Identity,
}

/// The folder a variable names, read and attached; `None` when it is unset.
pub fn real(variable: &str) -> Option<Real> {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return None;
    };
    Some(attached(variable, &dir))
}

/// The folder `dir`, read and attached.
pub fn attached(variable: &str, dir: &Path) -> Real {
    let fail = |what: &str, e: &dyn std::fmt::Display| -> ! {
        panic!(
            "{variable}={} is not a usable checkpoint: {what}: {e}",
            dir.display()
        )
    };
    let ck = discover(dir).unwrap_or_else(|e| fail("discovery", &e));
    let weights = ck
        .weights()
        .unwrap_or_else(|e| fail("the weights descriptor", &e));
    let digest = ck
        .weights_digest()
        .unwrap_or_else(|e| fail("the weights digest", &e));
    let vocabulary = om_discover::vocabulary(dir).unwrap_or_else(|e| fail("the vocabulary", &e));
    let template = om_discover::template(dir).unwrap_or_else(|e| fail("the template", &e));
    let facts = ck.description.facts();
    let identity = Identity::attach(Attach {
        weights_digest: digest,
        vocabulary: &vocabulary,
        template: &template,
        model: ModelSource::Description(&ck.description),
        extras: GeometryExtras::UNKNOWN,
        elements: ElementTypes::for_model(&facts, KERNELS),
        profile: PROFILE,
        adapter: AdapterDigest::NONE,
    })
    .unwrap_or_else(|e| fail("the identity", &e));
    Real {
        ck,
        weights,
        digest,
        identity,
    }
}

impl Real {
    pub fn checkpoint(&self) -> MlxCheckpoint<'_> {
        MlxCheckpoint {
            dir: &self.ck.dir,
            files: &self.ck.files,
            description: &self.ck.description,
            weights: &self.weights,
            stated_conventions: &self.weights.conventions,
            weights_digest: self.digest,
            kernel_answer: None,
        }
    }
}

/// The read a test that needs one of them takes: the paged kernel where the
/// build holds it (Metal), else the gather read (packet PORT-0).
pub fn served_read() -> AttnRead {
    if PAGED_DECODE_BUILT {
        AttnRead::PagedDecode
    } else {
        AttnRead::GatherSdpa
    }
}
