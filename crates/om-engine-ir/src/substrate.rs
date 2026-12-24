//! The hardware record: what the engine is attached to (ONE_MIND.md §3.4.3).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.3 and §3.4.4). The fields are what the hardware probe of
//! `native/rt` reports, as typed data. No source file is carried.
//!
//! It is read once at attach by `om-engine-sys` from the native probe
//! (`rt_substrate_describe`) and is the first input of AtomaIntelligence
//! (§3.4.4). A value the platform does not report is `None`, never a guess.

use om_ir::OmError;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Os {
    Linux,
    Macos,
}

impl Os {
    pub const fn name(self) -> &'static str {
        match self {
            Os::Linux => "linux",
            Os::Macos => "macos",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Arch {
    X86_64,
    Arm64,
}

impl Arch {
    pub const fn name(self) -> &'static str {
        match self {
            Arch::X86_64 => "x86_64",
            Arch::Arm64 => "arm64",
        }
    }
}

listed! {
    /// An executor that can be compiled into the native engine.
    Backend {
        /// The deterministic CPU reference oracle. Not a serving kernel.
        Reference = 1, "reference";
        /// The MLX executor (`native/rt/rt_mlx_model_executor.cpp`), compiled with
        /// the `mlx` feature of `om-engine-sys`.
        Mlx = 2, "mlx";
    }
}

impl Backend {
    /// The `RT_BACKEND_*` bit in `rt_abi.h`.
    pub const fn bit(self) -> u32 {
        self as u32
    }
}

/// The set of executors compiled into this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Backends(u32);

impl Backends {
    /// From the probe's bit mask. A bit this crate does not know is refused:
    /// selecting kernels against a backend nobody can name would be a guess.
    pub fn from_bits(bits: u32) -> Result<Self, OmError> {
        let known = Backends::of(Backend::ALL).0;
        if bits & !known != 0 {
            return Err(OmError::Refused(format!(
                "substrate.backends: unknown backend bit (got={bits:#x}, known={known:#x})"
            )));
        }
        Ok(Backends(bits))
    }

    pub fn of(list: &[Backend]) -> Self {
        Backends(list.iter().fold(0, |m, b| m | b.bit()))
    }

    pub const fn has(self, b: Backend) -> bool {
        self.0 & b.bit() != 0
    }

    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Backends {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for b in Backend::ALL {
            if self.has(*b) {
                if !first {
                    f.write_str("+")?;
                }
                f.write_str(b.name())?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// One machine, as its operating system describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Substrate {
    pub os: Os,
    pub arch: Arch,
    /// At least 1.
    pub logical_cores: u32,
    /// Performance cores, where the platform distinguishes them.
    pub perf_cores: Option<u32>,
    /// Physical memory.
    pub memory_bytes: u64,
    /// Virtual-memory page size.
    pub page_bytes: u32,
    pub backends: Backends,
    /// Display label only. Never an identifier and never matched on.
    pub cpu_name: Option<String>,
}

impl fmt::Display for Substrate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "os={} arch={} logical_cores={}",
            self.os.name(),
            self.arch.name(),
            self.logical_cores
        )?;
        match self.perf_cores {
            Some(n) => write!(f, " perf_cores={n}")?,
            None => f.write_str(" perf_cores=not-reported")?,
        }
        write!(
            f,
            " memory_bytes={} page_bytes={} backends={}",
            self.memory_bytes, self.page_bytes, self.backends
        )?;
        match &self.cpu_name {
            Some(n) => write!(f, " cpu={n:?}"),
            None => f.write_str(" cpu=not-reported"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AcceleratorKind {
    /// The platform's default Metal device.
    Metal,
    /// MLX's CPU backend, in a non-Apple build compiled for it
    /// (`OM_MLX_DEVICE=cpu`, `native/rt/rt_accel_mlx.cpp`, packet PORT-1): the
    /// host's cores run MLX's CPU kernels on arrays in host memory.
    MlxCpu,
    /// MLX's CUDA backend, in a non-Apple build compiled for it
    /// (`OM_MLX_DEVICE=cuda`, packet PORT-2).
    Cuda,
}

impl AcceleratorKind {
    pub const fn name(self) -> &'static str {
        match self {
            AcceleratorKind::Metal => "metal",
            AcceleratorKind::MlxCpu => "mlx-cpu",
            AcceleratorKind::Cuda => "cuda",
        }
    }
}

/// The accelerator half of the hardware record, as the platform states it
/// (`rt_accel_describe`). The device budget (AI-M0, ONE_MIND.md §3.4.4) reads
/// its working set and largest buffer, and a kernel entry its kind and whether
/// memory is shared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accelerator {
    pub kind: AcceleratorKind,
    /// The device shares memory with the CPU.
    pub unified_memory: bool,
    /// Bytes the platform recommends the process keep resident on the device.
    pub working_set_bytes: Option<u64>,
    /// The largest single buffer the device allocates.
    pub max_buffer_bytes: Option<u64>,
    /// Display label only. Never an identifier and never matched on.
    pub name: Option<String>,
}

impl fmt::Display for Accelerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bytes = |v: Option<u64>| match v {
            Some(n) => n.to_string(),
            None => "not-reported".into(),
        };
        write!(
            f,
            "kind={} unified_memory={} working_set_bytes={} max_buffer_bytes={}",
            self.kind.name(),
            if self.unified_memory { "yes" } else { "no" },
            bytes(self.working_set_bytes),
            bytes(self.max_buffer_bytes)
        )?;
        match &self.name {
            Some(n) => write!(f, " name={n:?}"),
            None => f.write_str(" name=not-reported"),
        }
    }
}

// ---------------------------------------------------------------------------
// The certification key (packet SV-1, record IR-A-SRVF-01, ONE_MIND.md §3.4.4
// "Hardware-agnostic identification").
//
// The frontier keys kernels on the platform's own architecture string (MLX:
// `applegpu_gNN`, CUDA: `sm_XX[a]`, ROCm: `gfxNNNN`), not on the operating
// system and CPU. `ArchId` is that string (after `mlx-cpu:` or `mlx-cuda:` in
// a non-Apple build, `rt_accel_mlx.cpp`), `AcceleratorArch` is what the
// native probe `rt_accel_arch_describe` stated, and `CertKey` is the pair a
// parity receipt is recorded under (rule AI-S2 in om-intel).
// ---------------------------------------------------------------------------

/// An architecture identifier as the platform states it, or
/// `cpu:<os>-<isa>` for the CPU reference oracle. Printable ASCII letters,
/// digits and `_ . : -`, 1 to 63 bytes (the C record holds 64 with its NUL).
/// Never derived from a display name.
///
/// The `cpu:` prefix is reserved for [`ArchId::cpu`]: a device-reported
/// string that starts with it is refused, so a device can never claim the
/// oracle's receipts. The oracle's key keeps the operating system: its float32
/// output differs between platforms (the R-001 and R-003 traces have different
/// digests), so a receipt read on macOS arm64 does not certify Linux arm64.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchId(String);

impl ArchId {
    pub const MAX_BYTES: usize = 63;

    pub fn new(text: &str) -> Result<Self, OmError> {
        let ok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-');
        if text.is_empty()
            || text.len() > Self::MAX_BYTES
            || !text.chars().all(ok)
            || text.starts_with("cpu:")
        {
            return Err(OmError::Refused(format!(
                "arch_id: not an architecture identifier (got={text:?}; want 1 to {} bytes of \
                 ASCII letters, digits and _ . : -, not starting with the oracle's cpu:)",
                Self::MAX_BYTES
            )));
        }
        Ok(ArchId(text.to_owned()))
    }

    /// The CPU reference oracle's key: `cpu:<os>-<isa>`.
    pub fn cpu(os: Os, arch: Arch) -> Self {
        ArchId(format!("cpu:{}-{}", os.name(), arch.name()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ArchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

listed! {
    /// A GPU family the native probe asks about (`RT_GPU_FAMILY_*`).
    GpuFamily {
        Apple7 = 1, "apple7";
        Apple8 = 2, "apple8";
        Apple9 = 4, "apple9";
        Apple10 = 8, "apple10";
        Metal3 = 16, "metal3";
        Metal4 = 32, "metal4";
    }
}

impl GpuFamily {
    pub const fn bit(self) -> u32 {
        self as u32
    }
}

listed! {
    /// A capability the native probe establishes by compiling a kernel that uses
    /// it into a pipeline (`RT_ACCEL_FEATURE_*`).
    AccelFeature {
        SimdgroupMatrix = 1, "simdgroup_matrix";
        Bf16 = 2, "bf16";
        TensorOps = 4, "tensor_ops";
    }
}

impl AccelFeature {
    pub const fn bit(self) -> u32 {
        self as u32
    }
}

/// The answer to one question the probe may or may not have asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Probed {
    Yes,
    No,
    /// The question was not asked (an older SDK, or a precondition failed).
    /// Neither present nor absent.
    NotAsked,
}

impl Probed {
    pub const fn name(self) -> &'static str {
        match self {
            Probed::Yes => "yes",
            Probed::No => "no",
            Probed::NotAsked => "not-probed",
        }
    }
}

/// What `rt_accel_arch_describe` stated about the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceleratorArch {
    pub kind: AcceleratorKind,
    /// `None`: the platform did not report one (Metal before macOS 14).
    pub arch_id: Option<ArchId>,
    families_asked: u32,
    families: u32,
    features_probed: u32,
    features: u32,
    /// The first probe failure as the compiler stated it.
    pub note: Option<String>,
}

impl AcceleratorArch {
    /// From the probe's masks. A bit this crate does not know, or an answer
    /// outside what was asked, is refused: it would be read as a guess.
    pub fn from_masks(
        kind: AcceleratorKind,
        arch_id: Option<ArchId>,
        families_asked: u32,
        families: u32,
        features_probed: u32,
        features: u32,
        note: Option<String>,
    ) -> Result<Self, OmError> {
        let family_bits = GpuFamily::ALL.iter().fold(0, |m, f| m | f.bit());
        let feature_bits = AccelFeature::ALL.iter().fold(0, |m, f| m | f.bit());
        let refuse = |what: &str| {
            OmError::Refused(format!(
                "accelerator_arch: {what} (families_asked={families_asked:#x}, \
                 families={families:#x}, features_probed={features_probed:#x}, \
                 features={features:#x}, known_families={family_bits:#x}, \
                 known_features={feature_bits:#x})"
            ))
        };
        if (families_asked | families) & !family_bits != 0 {
            return Err(refuse("unknown GPU family bit"));
        }
        if (features_probed | features) & !feature_bits != 0 {
            return Err(refuse("unknown feature bit"));
        }
        if families & !families_asked != 0 {
            return Err(refuse("a family answered that was not asked"));
        }
        if features & !features_probed != 0 {
            return Err(refuse("a feature passed that was not probed"));
        }
        // The id alone keys the certificates (om-intel `cert_key`), so it has
        // to say which backend the device is on, as rt_accel_mlx.cpp states it.
        if let Some(id) = &arch_id {
            let stated = match id.as_str().split_once(':') {
                Some(("mlx-cpu", _)) => AcceleratorKind::MlxCpu,
                Some(("mlx-cuda", _)) => AcceleratorKind::Cuda,
                _ => AcceleratorKind::Metal,
            };
            if stated != kind {
                return Err(refuse(&format!(
                    "{id} is an id of a {} device and this one is {}",
                    stated.name(),
                    kind.name()
                )));
            }
        }
        // GPU families and shader features are Metal's questions; off Metal
        // the probe asks none (rt_accel_mlx.cpp), so an answer is refused.
        if kind != AcceleratorKind::Metal && (families_asked | features_probed) != 0 {
            return Err(refuse(&format!(
                "a {} device answered Metal's family or feature questions",
                kind.name()
            )));
        }
        Ok(Self {
            kind,
            arch_id,
            families_asked,
            families,
            features_probed,
            features,
            note,
        })
    }

    pub const fn family(&self, f: GpuFamily) -> Probed {
        if self.families_asked & f.bit() == 0 {
            Probed::NotAsked
        } else if self.families & f.bit() != 0 {
            Probed::Yes
        } else {
            Probed::No
        }
    }

    pub const fn feature(&self, f: AccelFeature) -> Probed {
        if self.features_probed & f.bit() == 0 {
            Probed::NotAsked
        } else if self.features & f.bit() != 0 {
            Probed::Yes
        } else {
            Probed::No
        }
    }
}

impl fmt::Display for AcceleratorArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kind={}", self.kind.name())?;
        match &self.arch_id {
            Some(a) => write!(f, " arch_id={a}")?,
            None => f.write_str(" arch_id=not-reported")?,
        }
        f.write_str(" families=[")?;
        for (i, fam) in GpuFamily::ALL.iter().enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{}={}", fam.name(), self.family(*fam).name())?;
        }
        f.write_str("] features=[")?;
        for (i, feat) in AccelFeature::ALL.iter().enumerate() {
            let sep = if i == 0 { "" } else { " " };
            write!(f, "{sep}{}={}", feat.name(), self.feature(*feat).name())?;
        }
        f.write_str("]")?;
        if let Some(n) = &self.note {
            write!(f, " note={n:?}")?;
        }
        Ok(())
    }
}

/// The key a parity receipt is recorded under: which backend, on which
/// architecture (rule AI-S2).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CertKey {
    pub backend: Backend,
    pub arch_id: ArchId,
}

impl fmt::Display for CertKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.backend.name(), self.arch_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Device fingerprints and registry digests hold these names, and the
    /// probe answers in these bits: `rt_abi.h` is read for them.
    #[test]
    fn every_bit_is_the_probes_and_every_name_is_kept() {
        const ABI: &str = include_str!("../../../native/rt/rt_abi.h");
        let mut rows = Vec::new();
        let mut row = |prefix: &str, v: &dyn fmt::Debug, bit: u32, name: &str| {
            let define = format!("#define {prefix}_{} {bit}u", name.to_uppercase());
            assert!(ABI.contains(&define), "{define}");
            rows.push(format!("{bit} {v:?} {name}"));
        };
        for b in Backend::ALL {
            row("RT_BACKEND", b, b.bit(), b.name());
        }
        for f in GpuFamily::ALL {
            row("RT_GPU_FAMILY", f, f.bit(), f.name());
        }
        for f in AccelFeature::ALL {
            row("RT_ACCEL_FEATURE", f, f.bit(), f.name());
        }
        assert_eq!(
            rows,
            [
                "1 Reference reference",
                "2 Mlx mlx",
                "1 Apple7 apple7",
                "2 Apple8 apple8",
                "4 Apple9 apple9",
                "8 Apple10 apple10",
                "16 Metal3 metal3",
                "32 Metal4 metal4",
                "1 SimdgroupMatrix simdgroup_matrix",
                "2 Bf16 bf16",
                "4 TensorOps tensor_ops"
            ]
        );
        let names = [
            Os::Linux.name(),
            Os::Macos.name(),
            Arch::X86_64.name(),
            Arch::Arm64.name(),
            AcceleratorKind::Metal.name(),
            AcceleratorKind::MlxCpu.name(),
            AcceleratorKind::Cuda.name(),
        ];
        assert_eq!(
            names,
            ["linux", "macos", "x86_64", "arm64", "metal", "mlx-cpu", "cuda"]
        );
    }

    #[test]
    fn an_unknown_backend_bit_is_refused_with_its_value() {
        let e = Backends::from_bits(0b101).unwrap_err();
        assert_eq!(
            e.to_string(),
            "substrate.backends: unknown backend bit (got=0x5, known=0x3)"
        );
    }

    #[test]
    fn a_backend_mask_is_kept_as_it_was_given() {
        for bits in 0..=3 {
            let b = Backends::from_bits(bits).unwrap();
            assert_eq!(b.bits(), bits);
            assert_eq!(b.has(Backend::Reference), bits & 1 != 0);
            assert_eq!(b.has(Backend::Mlx), bits & 2 != 0);
        }
        assert_eq!(Backends::of(&[Backend::Mlx, Backend::Mlx]).bits(), 2);
        assert_eq!(Backends::of(Backend::ALL).to_string(), "reference+mlx");
    }

    #[test]
    fn an_arch_id_is_validated_and_the_cpu_key_is_named_by_isa() {
        assert_eq!(
            ArchId::new("applegpu_g13s").unwrap().as_str(),
            "applegpu_g13s"
        );
        assert_eq!(ArchId::new("sm_90a").unwrap().as_str(), "sm_90a");
        assert_eq!(
            ArchId::cpu(Os::Macos, Arch::Arm64).as_str(),
            "cpu:macos-arm64"
        );
        // A device cannot name itself the oracle.
        for bad in ["", "Apple M1", "a/b", &"x".repeat(64), "cpu:macos-arm64"] {
            let e = ArchId::new(bad).unwrap_err().to_string();
            assert!(
                e.starts_with("arch_id: not an architecture identifier"),
                "{e}"
            );
        }
    }

    #[test]
    fn an_arch_record_separates_no_from_not_probed_and_refuses_inconsistent_masks() {
        let a = AcceleratorArch::from_masks(
            AcceleratorKind::Metal,
            Some(ArchId::new("applegpu_g13s").unwrap()),
            0b111111,
            GpuFamily::Apple7.bit() | GpuFamily::Metal3.bit(),
            AccelFeature::SimdgroupMatrix.bit() | AccelFeature::Bf16.bit(),
            AccelFeature::SimdgroupMatrix.bit(),
            Some("bf16: example".into()),
        )
        .unwrap();
        assert_eq!(a.family(GpuFamily::Apple7), Probed::Yes);
        assert_eq!(a.family(GpuFamily::Apple9), Probed::No);
        assert_eq!(a.feature(AccelFeature::Bf16), Probed::No);
        assert_eq!(a.feature(AccelFeature::TensorOps), Probed::NotAsked);
        assert_eq!(
            a.to_string(),
            "kind=metal arch_id=applegpu_g13s families=[apple7=yes apple8=no apple9=no \
             apple10=no metal3=yes metal4=no] features=[simdgroup_matrix=yes bf16=no \
             tensor_ops=not-probed] note=\"bf16: example\""
        );
        let few = AcceleratorArch::from_masks(AcceleratorKind::Metal, None, 1, 1, 0, 0, None);
        let few = few.unwrap();
        assert_eq!(few.family(GpuFamily::Apple7), Probed::Yes);
        assert_eq!(few.family(GpuFamily::Apple8), Probed::NotAsked);
        let metal = AcceleratorKind::Metal;
        let off = "a cuda device answered Metal's family or feature questions";
        for (kind, masks, what) in [
            (metal, [64, 0, 0, 0], "unknown GPU family bit"),
            (metal, [64, 64, 0, 0], "unknown GPU family bit"),
            (metal, [0, 0, 8, 0], "unknown feature bit"),
            (metal, [0, 0, 8, 8], "unknown feature bit"),
            (metal, [1, 3, 0, 0], "a family answered that was not asked"),
            (metal, [0, 0, 1, 3], "a feature passed that was not probed"),
            (AcceleratorKind::Cuda, [1, 0, 0, 0], off),
            (AcceleratorKind::Cuda, [0, 0, 1, 0], off),
            (AcceleratorKind::Cuda, [1, 0, 1, 0], off),
        ] {
            let [asked, families, probed, features] = masks;
            let e =
                AcceleratorArch::from_masks(kind, None, asked, families, probed, features, None)
                    .unwrap_err()
                    .to_string();
            assert!(e.starts_with(&format!("accelerator_arch: {what} (")), "{e}");
        }
    }

    /// One device cannot take the certificates of another kind by its id.
    #[test]
    fn an_arch_id_belongs_to_one_kind_of_device() {
        let kinds = [
            AcceleratorKind::Metal,
            AcceleratorKind::MlxCpu,
            AcceleratorKind::Cuda,
        ];
        let ids = ["applegpu_g13g", "mlx-cpu:x86_64", "mlx-cuda:sm_75"];
        for (i, kind) in kinds.into_iter().enumerate() {
            for (j, id) in ids.into_iter().enumerate() {
                let id = Some(ArchId::new(id).unwrap());
                let made = AcceleratorArch::from_masks(kind, id, 0, 0, 0, 0, None);
                assert_eq!(made.is_ok(), i == j, "{made:?}");
            }
            // Nor by an id that only begins like one.
            let near = Some(ArchId::new(&format!("{}2:x", kind.name())).unwrap());
            let made = AcceleratorArch::from_masks(kind, near, 0, 0, 0, 0, None);
            assert_eq!(made.is_ok(), kind == AcceleratorKind::Metal, "{made:?}");
        }
    }

    /// A label is the driver's text. Its quotes and line ends are escaped, so it
    /// cannot write a field or a line of the record.
    #[test]
    fn a_label_cannot_forge_a_field_or_a_line_of_a_record() {
        let label = || Some("x\" kind=cuda\nos=linux".to_owned());
        let mut machine = Substrate {
            os: Os::Linux,
            arch: Arch::X86_64,
            logical_cores: 1,
            perf_cores: None,
            memory_bytes: 1,
            page_bytes: 1,
            backends: Backends::of(&[]),
            cpu_name: label(),
        };
        let mut device = Accelerator {
            kind: AcceleratorKind::Metal,
            unified_memory: true,
            working_set_bytes: Some(2),
            max_buffer_bytes: None,
            name: label(),
        };
        let arch = |note| {
            AcceleratorArch::from_masks(AcceleratorKind::Metal, None, 0, 0, 0, 0, note).unwrap()
        };
        let forged = r#""x\" kind=cuda\nos=linux""#;
        for text in [
            machine.to_string(),
            device.to_string(),
            arch(label()).to_string(),
        ] {
            assert!(text.ends_with(&format!("={forged}")), "{text}");
        }
        (machine.cpu_name, device.name) = (None, None);
        assert_eq!(
            machine.to_string(),
            "os=linux arch=x86_64 logical_cores=1 perf_cores=not-reported memory_bytes=1 \
             page_bytes=1 backends=none cpu=not-reported"
        );
        assert_eq!(
            device.to_string(),
            "kind=metal unified_memory=yes working_set_bytes=2 max_buffer_bytes=not-reported \
             name=not-reported"
        );
        let none = "apple7=not-probed apple8=not-probed apple9=not-probed apple10=not-probed \
                    metal3=not-probed metal4=not-probed";
        assert_eq!(
            arch(None).to_string(),
            format!(
                "kind=metal arch_id=not-reported families=[{none}] \
                 features=[simdgroup_matrix=not-probed bf16=not-probed tensor_ops=not-probed]"
            )
        );
    }

    #[test]
    fn a_cert_key_prints_as_backend_at_arch() {
        let k = CertKey {
            backend: Backend::Reference,
            arch_id: ArchId::cpu(Os::Linux, Arch::X86_64),
        };
        assert_eq!(k.to_string(), "reference@cpu:linux-x86_64");
    }

    #[test]
    fn the_record_prints_on_one_line() {
        let s = Substrate {
            os: Os::Macos,
            arch: Arch::Arm64,
            logical_cores: 8,
            perf_cores: Some(4),
            memory_bytes: 8_589_934_592,
            page_bytes: 16_384,
            backends: Backends::of(&[Backend::Reference]),
            cpu_name: Some("Apple M1".into()),
        };
        assert_eq!(
            s.to_string(),
            "os=macos arch=arm64 logical_cores=8 perf_cores=4 memory_bytes=8589934592 \
             page_bytes=16384 backends=reference cpu=\"Apple M1\""
        );
    }
}
