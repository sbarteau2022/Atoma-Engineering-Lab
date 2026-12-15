//! The kernel sets this source tree contains, and what each one is proven on.
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried.
//!
//! A row is added only when the kernels are in this repository and hold a
//! parity receipt in ONE_MIND.md §9 for the substrate class named. Kernels
//! that exist only in a source repository are not rows here: selecting
//! something that cannot be linked would be a guess.

use om_ir::model::{Dtype, FfnKind, LayerKind, ModelFacts};
use om_ir::substrate::{Arch, Backend, Os, Substrate};
use om_ir::HoleId;
use std::fmt;

/// Operating system and CPU architecture: the key certification is recorded
/// under (rule AI-S1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubstrateClass {
    pub os: Os,
    pub arch: Arch,
}

impl SubstrateClass {
    pub const fn of(s: &Substrate) -> Self {
        Self {
            os: s.os,
            arch: s.arch,
        }
    }
}

impl fmt::Display for SubstrateClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.os.name(), self.arch.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelSetId {
    /// `native/rt/rt_reference_executor.cpp`: deterministic, scalar, CPU.
    ReferenceOracle,
}

impl KernelSetId {
    pub const fn name(self) -> &'static str {
        match self {
            KernelSetId::ReferenceOracle => "reference-oracle",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelClass {
    /// Computes the true answer slowly. A correctness host, never a server.
    Oracle,
    /// Built to serve. None is registered yet.
    Throughput,
}

impl KernelClass {
    pub const fn name(self) -> &'static str {
        match self {
            KernelClass::Oracle => "oracle",
            KernelClass::Throughput => "throughput",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSet {
    pub id: KernelSetId,
    pub backend: Backend,
    pub class: KernelClass,
    pub layer_kinds: &'static [LayerKind],
    pub ffn_kinds: &'static [FfnKind],
    /// Element type the set stores K/V pages and recurrent state in.
    pub storage: Dtype,
    /// Substrate classes with a parity receipt, and the §9 ledger row.
    pub certified: &'static [(SubstrateClass, &'static str)],
}

/// Why a set cannot be used for a model on a machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ineligible {
    BackendNotCompiled(Backend),
    LayerKind(LayerKind),
    FfnKind(FfnKind),
    NotCertified(SubstrateClass),
    /// An attention layer does not state a fact the kernel is handed. The
    /// ABI's layer record (`rt_layer_desc`) has a field for it and no value
    /// for "unknown", so a kernel would be given a guess.
    Unstated {
        layer: usize,
        fact: &'static str,
    },
}

impl fmt::Display for Ineligible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ineligible::BackendNotCompiled(b) => {
                write!(f, "backend {} is not compiled into this build", b.name())
            }
            Ineligible::LayerKind(k) => write!(f, "it has no kernel for layer kind {}", k.name()),
            Ineligible::FfnKind(k) => {
                write!(f, "it has no kernel for feed-forward kind {}", k.name())
            }
            Ineligible::NotCertified(c) => {
                write!(f, "it holds no parity receipt for substrate class {c}")
            }
            Ineligible::Unstated { layer, fact } => write!(
                f,
                "layer {layer} does not state its {fact}, which the kernel is handed and the \
                 ABI cannot leave open ({})",
                HoleId::Discover01
            ),
        }
    }
}

impl KernelSet {
    /// The ledger row that certifies this set on `class`, if any.
    pub fn receipt(&self, class: SubstrateClass) -> Option<&'static str> {
        self.certified
            .iter()
            .find(|(c, _)| *c == class)
            .map(|(_, row)| *row)
    }

    /// The machine half of rule AI-K1: the backend is compiled in and the set
    /// is certified for this substrate class. `Ok` carries the ledger row.
    pub fn usable_on(&self, substrate: &Substrate) -> Result<&'static str, Ineligible> {
        if !substrate.backends.has(self.backend) {
            return Err(Ineligible::BackendNotCompiled(self.backend));
        }
        let class = SubstrateClass::of(substrate);
        self.receipt(class).ok_or(Ineligible::NotCertified(class))
    }

    /// Rule AI-K1. `Ok` carries the certifying ledger row.
    ///
    /// Beyond the layer and feed-forward kinds the set implements, every
    /// attention layer must state the three facts the kernel is handed in
    /// `rt_layer_desc`: query heads, attention scale and position scheme.
    /// Anything but a stated value (`Unknown`, or `NotApplicable`, which an
    /// attention layer cannot have) is a refusal that names the layer and the fact, and nothing
    /// stands in for it. (Experts, the epsilon, the logit cap, tying and the
    /// weight format are not handed to a kernel by ABI v3 and decide nothing
    /// here.)
    pub fn eligible(
        &self,
        substrate: &Substrate,
        model: &ModelFacts,
    ) -> Result<&'static str, Ineligible> {
        let receipt = self.usable_on(substrate)?;
        for l in &model.layers {
            if !self.layer_kinds.contains(&l.kind) {
                return Err(Ineligible::LayerKind(l.kind));
            }
            if !self.ffn_kinds.contains(&l.ffn) {
                return Err(Ineligible::FfnKind(l.ffn));
            }
        }
        for (i, l) in model.layers.iter().enumerate() {
            if !l.kind.is_attention() {
                continue;
            }
            for (fact, unknown) in [
                ("query heads", !l.q_heads.is_known()),
                ("attention scale", !l.attn_scale.is_known()),
                ("position scheme", !l.position.is_known()),
            ] {
                if unknown {
                    return Err(Ineligible::Unstated { layer: i, fact });
                }
            }
        }
        Ok(receipt)
    }
}

/// Every kernel set in this source tree, best first within a class.
pub const REGISTRY: &[KernelSet] = &[KernelSet {
    id: KernelSetId::ReferenceOracle,
    backend: Backend::Reference,
    class: KernelClass::Oracle,
    layer_kinds: LayerKind::ALL,
    ffn_kinds: &[FfnKind::None, FfnKind::Dense, FfnKind::Moe],
    // Without the MLX backend the page pool and snapshot store hold float32
    // and refuse bf16 (`rt_page_pool.cpp`, `rt_snapshot_store.cpp`).
    storage: Dtype::F32,
    certified: &[
        (
            SubstrateClass {
                os: Os::Linux,
                arch: Arch::X86_64,
            },
            "R-001",
        ),
        (
            SubstrateClass {
                os: Os::Macos,
                arch: Arch::Arm64,
            },
            "R-003",
        ),
    ],
}];
