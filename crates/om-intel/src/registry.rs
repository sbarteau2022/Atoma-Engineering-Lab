//! The kernel sets this source tree contains, and what each one is proven on.
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried.
//!
//! A row is added only when the kernels are in this repository and hold a
//! parity receipt in ONE_MIND.md §9 for the substrate class named. Kernels
//! that exist only in a source repository are not rows here: selecting
//! something that cannot be linked would be a guess.

use crate::calibration::EngineDigest;
use crate::kernels::BoundBands;
use om_engine_ir::model::{Dtype, FfnKind, LayerKind, ModelFacts};
use om_engine_ir::substrate::{
    AcceleratorArch, AcceleratorKind, Arch, ArchId, Backend, CertKey, Os, Substrate,
};
use om_ir::HoleId;
use om_ir::OmError;
use std::collections::BTreeSet;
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
    /// The MLX kernels the kernel network binds per operation and band
    /// (`crate::kernels::VARIANTS`). Not a [`REGISTRY`] row: what it holds is
    /// read from the network's entries.
    MlxNetwork,
}

impl KernelSetId {
    pub const fn name(self) -> &'static str {
        match self {
            KernelSetId::ReferenceOracle => "reference-oracle",
            KernelSetId::MlxNetwork => "mlx-network",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelClass {
    /// Computes the true answer slowly. A correctness host, never a server.
    Oracle,
    /// Built to serve.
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

/// The element types kernels keep in the two pools. They are two facts: the
/// MLX kernels keep pages in bfloat16 and state in float32. `None`: they keep
/// nothing of that kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Storage {
    /// K/V pages.
    pub kv: Option<Dtype>,
    /// Recurrent state.
    pub state: Option<Dtype>,
}

impl Storage {
    pub const NONE: Storage = Storage {
        kv: None,
        state: None,
    };
}

impl fmt::Display for Storage {
    /// One name where both pools have one type, else each with its own.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = |t: Option<Dtype>| t.map_or("none", Dtype::name);
        if self.kv == self.state {
            f.write_str(name(self.kv))
        } else {
            write!(f, "kv:{} state:{}", name(self.kv), name(self.state))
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
    /// Element types the set keeps K/V pages and recurrent state in.
    pub storage: Storage,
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
    /// weight format are not fields of `rt_layer_desc` and decide nothing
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
    storage: Storage {
        kv: Some(Dtype::F32),
        state: Some(Dtype::F32),
    },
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

// ---------------------------------------------------------------------------
// Rule AI-S2 (packet SV-1, 2026-12-15): the certification key is
// (backend, arch id). Added beside AI-S1 (ONE_MIND.md §3.4.4
// "Hardware-agnostic identification", item 1). Serving reads this key over
// the network's binding (`certify_bound`), in `select_kernels` and at the
// server's attach; the oracle's selection (`usable_on`, AI-K1) and the network's own
// fit (`Entry::fit`) still read the substrate class.
// ---------------------------------------------------------------------------

/// A parity receipt recorded under a certification key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchReceipt {
    pub set: KernelSetId,
    /// The arch id as `ArchId` prints it (`cpu:<os>-<isa>` for the oracle).
    pub arch_id: &'static str,
    /// The §9 ledger row.
    pub row: &'static str,
    /// The native sources the row was read on ([`native_sources`]), in hex:
    /// `scripts/verify/native_sources.py` gives them for the commit the row's
    /// run files name, and its `--rows` holds these pins to it. `None`: not
    /// pinned (the oracle's rows).
    pub sources: Option<&'static str>,
}

/// Every receipt under rule AI-S2. The reference oracle's two rows are its
/// AI-S1 receipts under the oracle key: R-001 was read on Linux x86_64 and
/// R-003 on macOS arm64. The key keeps the operating system because the
/// oracle's float32 traces differ by platform (see `ArchId`).
///
/// The network's entries name their ledger rows themselves; its receipts here
/// say which arch id a row was read on, and only for rows whose run recorded
/// it: R-030 (`evidence/m1/mlx3/run/`) and R-036 (`evidence/m1/verify-m/`).
/// R-052, PR-MLX-3 on the MLX CPU build (`mlx-cpu:x86_64`), failed gate 2,
/// so that key holds no receipt and the device is refused by name.
pub const ARCH_RECEIPTS: &[ArchReceipt] = &[
    ArchReceipt {
        set: KernelSetId::ReferenceOracle,
        arch_id: "cpu:linux-x86_64",
        row: "R-001",
        sources: None,
    },
    ArchReceipt {
        set: KernelSetId::ReferenceOracle,
        arch_id: "cpu:macos-arm64",
        row: "R-003",
        sources: None,
    },
    ArchReceipt {
        set: KernelSetId::MlxNetwork,
        arch_id: "applegpu_g13g",
        row: "R-030",
        // Read at commit eadef0cf.
        sources: Some("98151202243cf154882b67f12ee0694b1b1ea5b71e7554c954c600fce430d480"),
    },
    ArchReceipt {
        set: KernelSetId::MlxNetwork,
        arch_id: "applegpu_g13g",
        row: "R-036",
        // Read at commit d2c3cec8.
        sources: Some("48d357a2e4fabb375bbd77c66849fc37db00aa9485498b2107afa28d3391e6be"),
    },
];

/// The native sources of a build: [`EngineDigest::of`] over the parts of
/// `om_engine_sys::ENGINE_BUILD` under `native/rt/`. The compiler, its
/// switches and MLX's files are left out, since a row's commit does not state
/// them (the server checks MLX's version apart), and so is the torus kernel,
/// which no served step runs.
pub fn native_sources(build: &[(&str, &[u8])]) -> Result<EngineDigest, OmError> {
    let native: Vec<(&str, &[u8])> = build
        .iter()
        .filter(|(name, _)| {
            name.starts_with("native/rt/") && !name.starts_with("native/rt/rt_torus_kernel")
        })
        .copied()
        .collect();
    EngineDigest::of(&native)
}

/// Rows of the network on one key, parted by whether they were read on the
/// native sources of the build that asks. Only `current` rows prove that
/// build. The server still runs on `older` ones, and says so: a changed
/// comment gives another digest, so refusing would stop it at every edit, and
/// its known answer and joint-step checks at start stay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Standing {
    pub current: Vec<&'static str>,
    pub older: Vec<&'static str>,
}

impl Standing {
    /// `rows` against the build's `sources`. A row with no pin is older.
    pub fn of(rows: &[&'static str], sources: &EngineDigest) -> Standing {
        let here = sources.to_string();
        let (current, older) = rows.iter().partition(|row| {
            ARCH_RECEIPTS.iter().any(|r| {
                r.set == KernelSetId::MlxNetwork
                    && r.row == **row
                    && r.sources == Some(here.as_str())
            })
        });
        Standing { current, older }
    }
}

impl std::fmt::Display for Standing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let current = if self.current.is_empty() {
            "none for this engine".to_owned()
        } else {
            self.current.join("|")
        };
        f.write_str(&current)?;
        if !self.older.is_empty() {
            write!(
                f,
                " (read on older native sources: {})",
                self.older.join("|")
            )?;
        }
        Ok(())
    }
}

/// How every Apple GPU's architecture string starts.
const APPLE_GPU: &str = "applegpu_";

/// Rule AI-S2: the certification key of `backend` on this machine.
///
/// The reference oracle runs on the CPU, so its key is `cpu:<os>-<isa>` from
/// the substrate record. A device backend (MLX) is keyed by the accelerator's
/// own architecture string; a probe that was not run, a platform that
/// reported no device, or a device that stated no arch id gives no key, and
/// the refusal says which. Nor does a Metal device whose string names no Apple
/// GPU: a virtual Mac answers `air64_v27`, a format of compiled shader code
/// that Macs with other chips can share, so a row under it would cover them.
pub fn cert_key(
    backend: Backend,
    substrate: &Substrate,
    arch: &Result<Option<AcceleratorArch>, OmError>,
) -> Result<CertKey, OmError> {
    let arch_id = match backend {
        Backend::Reference => ArchId::cpu(substrate.os, substrate.arch),
        Backend::Mlx => match arch {
            Err(e) => return Err(e.clone()),
            Ok(None) => {
                return Err(OmError::Refused(format!(
                    "cert_key: backend {} runs on the accelerator and the platform reported no \
                     device",
                    backend.name()
                )))
            }
            Ok(Some(a)) => match &a.arch_id {
                Some(id)
                    if a.kind == AcceleratorKind::Metal && !id.as_str().starts_with(APPLE_GPU) =>
                {
                    return Err(OmError::Refused(format!(
                        "cert_key: backend {} needs the name of the GPU and the {} device \
                         answered {id}, which names none ({APPLE_GPU}...), so no parity row can \
                         be read on it",
                        backend.name(),
                        a.kind.name()
                    )))
                }
                Some(id) => id.clone(),
                None => {
                    return Err(OmError::Refused(format!(
                        "cert_key: backend {} needs the accelerator's arch id and the {} device \
                         did not report one (Metal reports it from macOS 14)",
                        backend.name(),
                        a.kind.name()
                    )))
                }
            },
        },
    };
    Ok(CertKey { backend, arch_id })
}

impl KernelSet {
    /// The machine half of rule AI-S2: the ledger row certifying this set
    /// under `key`, or a refusal naming the key and the receipts it has.
    pub fn arch_receipt(&self, key: &CertKey) -> Result<&'static str, OmError> {
        rows_under(self.id, self.backend, key).map(|rows| rows[0])
    }
}

/// The network's ledger rows read on `key`, or the AI-S2 refusal.
pub fn network_rows(key: &CertKey) -> Result<Vec<&'static str>, OmError> {
    rows_under(KernelSetId::MlxNetwork, Backend::Mlx, key)
}

/// The rows of `set` under `key`, never empty.
fn rows_under(
    set: KernelSetId,
    backend: Backend,
    key: &CertKey,
) -> Result<Vec<&'static str>, OmError> {
    if key.backend != backend {
        return Err(OmError::Refused(format!(
            "kernel set {}: key {key} names backend {}, the set runs on {}",
            set.name(),
            key.backend.name(),
            backend.name()
        )));
    }
    let mine: Vec<&ArchReceipt> = ARCH_RECEIPTS.iter().filter(|r| r.set == set).collect();
    let rows: Vec<&'static str> = mine
        .iter()
        .filter(|r| r.arch_id == key.arch_id.as_str())
        .map(|r| r.row)
        .collect();
    if rows.is_empty() {
        return Err(OmError::Refused(format!(
            "kernel set {}: no parity receipt for {key} (receipts: {})",
            set.name(),
            if mine.is_empty() {
                "none".to_owned()
            } else {
                mine.iter()
                    .map(|r| format!("{}@{} {}", backend.name(), r.arch_id, r.row))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        )));
    }
    Ok(rows)
}

/// What rule AI-S2 found for a network binding: the machine's key and the
/// ledger rows, read on it, that the bound entries name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certified {
    pub key: CertKey,
    pub receipts: Vec<&'static str>,
}

/// Rule AI-S2 over a network binding, the one rule serving is refused by in
/// `select_kernels` and at the server's attach: the machine has a certification
/// key, a network row was read on it, and every bound entry itself names such a
/// row. The substrate class is not asked again here: the binding already
/// took only entries certified for it.
pub fn certify_bound(
    substrate: &Substrate,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    bound: &BoundBands<'_>,
) -> Result<Certified, OmError> {
    let key = cert_key(Backend::Mlx, substrate, arch)?;
    let read_here = network_rows(&key)?;
    let mut receipts = BTreeSet::new();
    for (band, chosen) in bound {
        for (operation, entry) in chosen {
            let mut mine = entry.certified.iter().map(|(_, row)| *row);
            let row = mine.find(|row| read_here.contains(row)).ok_or_else(|| {
                let named: Vec<&str> = entry.certified.iter().map(|(_, row)| *row).collect();
                OmError::Refused(format!(
                    "kernel set {}: {} has no parity receipt for {key} (operation={operation}, \
                     band=[{band}], its rows: {})",
                    KernelSetId::MlxNetwork.name(),
                    entry.variant,
                    named.join(", ")
                ))
            })?;
            receipts.insert(row);
        }
    }
    Ok(Certified {
        key,
        receipts: receipts.into_iter().collect(),
    })
}

#[cfg(test)]
mod arch_key_tests {
    use super::*;
    use crate::kernels::{Entry, VARIANTS};
    use om_engine_ir::ids::Phase;
    use om_engine_ir::kernel::{Band, Operation};
    use om_engine_ir::substrate::Backends;
    use om_ir::HoleId;

    fn machine(os: Os, arch: Arch) -> Substrate {
        Substrate {
            os,
            arch,
            logical_cores: 8,
            perf_cores: Some(4),
            memory_bytes: 8 << 30,
            page_bytes: 16_384,
            backends: Backends::of(&[Backend::Reference]),
            cpu_name: None,
        }
    }

    fn metal(id: Option<&str>) -> Result<Option<AcceleratorArch>, OmError> {
        AcceleratorArch::from_masks(
            AcceleratorKind::Metal,
            id.map(|t| ArchId::new(t).unwrap()),
            0,
            0,
            0,
            0,
            None,
        )
        .map(Some)
    }

    #[test]
    fn every_arch_receipt_names_a_registered_set_and_a_valid_id() {
        let oracle_keys: Vec<ArchId> = [Os::Linux, Os::Macos]
            .iter()
            .flat_map(|os| [Arch::X86_64, Arch::Arm64].map(|a| ArchId::cpu(*os, a)))
            .collect();
        for r in ARCH_RECEIPTS {
            // A receipt of the network names a row one of its entries holds.
            let held = match r.set {
                KernelSetId::MlxNetwork => VARIANTS
                    .iter()
                    .any(|e| e.certified.iter().any(|(_, row)| *row == r.row)),
                set => REGISTRY.iter().any(|s| s.id == set),
            };
            assert!(held, "{r:?}");
            if r.arch_id.starts_with("cpu:") {
                assert!(oracle_keys.iter().any(|k| k.as_str() == r.arch_id), "{r:?}");
            } else {
                // Every row the server runs on says which engine it was read on.
                let pin = r.sources.unwrap_or_else(|| panic!("{r:?} has no pin"));
                assert!(om_ir::digest::unhex::<32>(pin).is_some(), "{r:?}");
                assert_eq!(ArchId::new(r.arch_id).unwrap().as_str(), r.arch_id);
            }
        }
    }

    #[test]
    fn the_reference_oracle_is_keyed_by_cpu_isa_and_keeps_its_rows() {
        let oracle = &REGISTRY[0];
        for (os, arch, row) in [
            (Os::Linux, Arch::X86_64, "R-001"),
            (Os::Macos, Arch::Arm64, "R-003"),
        ] {
            let key = cert_key(Backend::Reference, &machine(os, arch), &metal(None)).unwrap();
            assert_eq!(key.arch_id, ArchId::cpu(os, arch));
            assert_eq!(oracle.arch_receipt(&key), Ok(row));
        }
        // Certifier (SV-1 audit): the same ISA on another OS, and the other
        // way round, are not certified by either row. Each key is the same
        // length as a certified one, so a receipt lookup that compared
        // anything less than the whole string would pass them.
        for (os, arch) in [(Os::Linux, Arch::Arm64), (Os::Macos, Arch::X86_64)] {
            let key = cert_key(Backend::Reference, &machine(os, arch), &metal(None)).unwrap();
            let e = oracle.arch_receipt(&key).unwrap_err().to_string();
            assert!(e.contains("no parity receipt for reference@cpu:"), "{e}");
        }
    }

    #[test]
    fn an_arch_id_with_no_receipt_is_refused_naming_it() {
        let oracle = &REGISTRY[0];
        let key = CertKey {
            backend: Backend::Reference,
            arch_id: ArchId::cpu(Os::Linux, Arch::Arm64),
        };
        assert_eq!(
            oracle.arch_receipt(&key).unwrap_err().to_string(),
            "kernel set reference-oracle: no parity receipt for reference@cpu:linux-arm64 \
             (receipts: reference@cpu:linux-x86_64 R-001, reference@cpu:macos-arm64 R-003)"
        );
        let mlx = cert_key(
            Backend::Mlx,
            &machine(Os::Macos, Arch::Arm64),
            &metal(Some("applegpu_g13s")),
        )
        .unwrap();
        assert_eq!(mlx.to_string(), "mlx@applegpu_g13s");
        assert_eq!(
            oracle.arch_receipt(&mlx).unwrap_err().to_string(),
            "kernel set reference-oracle: key mlx@applegpu_g13s names backend mlx, the set runs \
             on reference"
        );
    }

    /// A virtual Mac's answer names a code format and not a chip.
    #[test]
    fn a_metal_device_that_names_no_gpu_gives_no_key() {
        let e = cert_key(
            Backend::Mlx,
            &machine(Os::Macos, Arch::Arm64),
            &metal(Some("air64_v27")),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("answered air64_v27, which names none"), "{e}");
    }

    /// The digest is `scripts/verify/native_sources.py`'s for the same files,
    /// and nothing outside `native/rt` moves it.
    #[test]
    fn the_native_sources_are_the_scripts_digest_and_nothing_else() {
        use sha2::{Digest, Sha256};
        let (one, two) = (Sha256::digest(b"one"), Sha256::digest(b"two"));
        let native: [(&str, &[u8]); 2] = [("native/rt/b.h", &two), ("native/rt/a.cpp", &one)];
        let digest = native_sources(&native).unwrap();
        assert_eq!(
            digest.to_string(),
            "d9eae4f981f6e48cb0373876cfeaeac233df0320537bd28ae1a082eb7c8377f1"
        );
        let mut more = native.to_vec();
        more.push(("switch/compiler", b"another"));
        more.push(("mlx/library", &one));
        more.push(("native/rt/rt_torus_kernel.mm", &one));
        more.push(("crates/om-engine-sys/build.rs", &two));
        assert_eq!(native_sources(&more).unwrap(), digest);
        let changed: [(&str, &[u8]); 2] = [("native/rt/b.h", &one), ("native/rt/a.cpp", &one)];
        assert_ne!(native_sources(&changed).unwrap(), digest);
        assert!(native_sources(&more[2..4]).is_err(), "nothing native");
    }

    /// A row counts for the sources it was read on and for no others.
    #[test]
    fn a_row_counts_only_for_the_engine_it_was_read_on() {
        let one = |name: &str| native_sources(&[(name, b"x")]).unwrap();
        let other = Standing::of(&["R-030", "R-036"], &one("native/rt/a.cpp"));
        assert_eq!(other.current, Vec::<&str>::new());
        assert_eq!(
            other.to_string(),
            "none for this engine (read on older native sources: R-030|R-036)"
        );
        let pin = |row: &str| ARCH_RECEIPTS.iter().find(|r| r.row == row).unwrap().sources;
        let at = EngineDigest::from_hex(pin("R-036").unwrap()).unwrap();
        let then = Standing::of(&["R-030", "R-036"], &at);
        assert_eq!(
            then.to_string(),
            "R-036 (read on older native sources: R-030)"
        );
        assert_eq!(Standing::of(&["R-036"], &at).to_string(), "R-036");
    }

    #[test]
    fn a_device_backend_without_an_arch_id_gives_no_key() {
        let m = machine(Os::Macos, Arch::Arm64);
        assert_eq!(
            cert_key(Backend::Mlx, &m, &Err(OmError::hole(HoleId::Accel01))),
            Err(OmError::hole(HoleId::Accel01))
        );
        assert_eq!(
            cert_key(Backend::Mlx, &m, &Ok(None))
                .unwrap_err()
                .to_string(),
            "cert_key: backend mlx runs on the accelerator and the platform reported no device"
        );
        assert_eq!(
            cert_key(Backend::Mlx, &m, &metal(None))
                .unwrap_err()
                .to_string(),
            "cert_key: backend mlx needs the accelerator's arch id and the metal device did not \
             report one (Metal reports it from macOS 14)"
        );
    }

    /// A key some rows were read on is not enough: each bound entry must hold
    /// one of those rows itself.
    #[test]
    fn a_bound_entry_with_no_row_read_on_the_key_is_refused_naming_it() {
        const PLANTED: Entry = Entry {
            certified: &[(
                SubstrateClass {
                    os: Os::Macos,
                    arch: Arch::Arm64,
                },
                "R-034",
            )],
            ..VARIANTS[2]
        };
        static ENTRY: Entry = PLANTED;
        let band = Band::of(Phase::Decode, 1, 2).unwrap();
        let bound = vec![(band, vec![(Operation::Embed, &ENTRY)])];
        let substrate = Substrate {
            os: Os::Macos,
            arch: Arch::Arm64,
            logical_cores: 8,
            perf_cores: Some(4),
            memory_bytes: 8_589_934_592,
            page_bytes: 16_384,
            backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
            cpu_name: None,
        };
        let arch = AcceleratorArch::from_masks(
            AcceleratorKind::Metal,
            Some(ArchId::new("applegpu_g13g").unwrap()),
            0,
            0,
            0,
            0,
            None,
        )
        .map(Some);
        let e = certify_bound(&substrate, &arch, &bound)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("has no parity receipt for mlx@applegpu_g13g (operation=embed"),
            "{e}"
        );
        assert!(e.ends_with("its rows: R-034)"), "{e}");
    }
}
