//! C ABI bindings to `native/rt` (ONE_MIND.md §3.3).
//!
//! Provenance: written in this repository: the hardware probe binding of
//! ONE_MIND.md §3.4.3 and §3.4.4, added with AtomaIntelligence (2026-12-12)
//! and extended by packets P2-15 and P2-37. It binds the C ABI of
//! `native/rt`, which is carried under record IR-A-ENG-01 (§4.6) and has its
//! own provenance there. No Rust source file is carried.
//!
//! Two slices are here.
//!
//! The hardware probe (§3.4.3): `rt_substrate_describe` and
//! `rt_accel_describe`. [`describe`] and [`describe_accelerator`] run them on
//! the machine the process is on and return the typed records
//! AtomaIntelligence reads (§3.4.4). [`describe_accelerator_arch`] binds
//! `rt_accel_arch_describe` (packet SV-1, 2026-12-15): the architecture
//! string, GPU families and compile probes a certification key is built from.
//!
//! The descriptors a model is attached with: [`abi`] mirrors the header's
//! model and weights structs, [`raw`] builds the C model descriptor from a
//! typed [`om_engine_ir::model::ModelDescription`], and [`weights`] holds the
//! weights descriptor and its C form.
//!
//! The engine shell: [`engine`] binds `rt_engine_create` with the CPU
//! reference executor, step submission and collection, and the page and
//! snapshot calls (packet P2-37). The real-weight executor is not bound.
//!
//! The toroidal kernel (packet T-K1, ONE_MIND.md §8.4.12) is behind the
//! `torus-kernel` feature, off by default. That build declares the C entry
//! points of `native/rt/rt_torus_kernel.h`. A default build does not compile
//! the shader.
//!
//! Nothing is guessed on the way through: an operating system or CPU
//! architecture the probe cannot name, or a missing core count or memory
//! size, is refused with the probe's own values in the message.

pub mod abi;
pub mod engine;
pub mod file_cache;
pub mod raw;
pub mod sha256;
pub mod sha256_lanes;
#[cfg(feature = "torus-kernel")]
pub mod torus_kernel;
pub mod weights;

use om_engine_ir::substrate::{
    Accelerator, AcceleratorArch, AcceleratorKind, Arch, ArchId, Backends, Os, Substrate,
};
use om_ir::{HoleId, OmError};

/// What `build.rs` compiled the native engine from, as named byte strings:
/// the SHA-256 of every compiled file and header (paths from the repository
/// root) and of MLX's version header when MLX is linked, and the text of the
/// compile switches (`switch/`).
/// The calibration store is filed under a digest of it
/// (`om_intel::EngineDigest::of`; packet INT-3).
pub const ENGINE_BUILD: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/engine_build.rs"));

/// `RT_SUBSTRATE_KNOWN_*` in `rt_abi.h`.
const KNOWN_CORES: u32 = 1;
const KNOWN_PERF_CORES: u32 = 2;
const KNOWN_MEMORY: u32 = 4;
const KNOWN_CPU_NAME: u32 = 8;

/// The probe's record with its text already copied out of the C buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Raw {
    os: u32,
    arch: u32,
    logical_cores: u32,
    perf_cores: u32,
    memory_bytes: u64,
    page_bytes: u32,
    backends: u32,
    known: u32,
    cpu_name: String,
}

/// `RT_UNSUPPORTED` in `rt_abi.h`.
const RT_UNSUPPORTED: i32 = 6;
/// `RT_ACCEL_KNOWN_*` in `rt_abi.h`.
const ACCEL_KNOWN_NAME: u32 = 1;
const ACCEL_KNOWN_WORKING_SET: u32 = 2;
const ACCEL_KNOWN_MAX_BUFFER: u32 = 4;

/// `RT_ACCEL_ARCH_KNOWN_ID` in `rt_abi.h`.
const ACCEL_ARCH_KNOWN_ID: u32 = 1;

/// The architecture probe's record with its text copied out of the C buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RawAccelArch {
    kind: u32,
    known: u32,
    families_asked: u32,
    families: u32,
    features_probed: u32,
    features: u32,
    arch_id: String,
    note: String,
}

/// The accelerator probe's record with its text copied out of the C buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RawAccel {
    kind: u32,
    unified_memory: u32,
    working_set_bytes: u64,
    max_buffer_bytes: u64,
    known: u32,
    name: String,
}

mod ffi {
    #![allow(unsafe_code)]

    use super::{Raw, RawAccel, RawAccelArch};
    use std::ffi::{c_char, CStr};

    /// `rt_error`, 260 bytes.
    #[repr(C)]
    struct RtError {
        status: i32,
        message: [c_char; 256],
    }

    /// `rt_substrate` and `rt_accel` are the checked mirrors in `crate::abi`
    /// (their offsets are compared with the header's by
    /// `abi::verify_layout`; outside audit 2026-12-19, ONE_MIND.md 8.4.21).
    use crate::abi::rt_accel as RtAccel;
    use crate::abi::rt_substrate as RtSubstrate;

    /// `rt_accel_arch` is the checked mirror in `crate::abi` (its offsets are
    /// compared with the header's by `abi::verify_layout`).
    use crate::abi::rt_accel_arch as RtAccelArch;

    // The header pins the same sizes with static assertions.
    const _: () = assert!(std::mem::size_of::<RtError>() == 260);
    const _: () = assert!(std::mem::size_of::<RtSubstrate>() == 136);
    const _: () = assert!(std::mem::size_of::<RtAccel>() == 128);

    extern "C" {
        fn rt_substrate_describe(out: *mut RtSubstrate, err: *mut RtError) -> i32;
        fn rt_accel_describe(out: *mut RtAccel, err: *mut RtError) -> i32;
        fn rt_accel_arch_describe(out: *mut RtAccelArch, err: *mut RtError) -> i32;
        /// `native/abi_layout.cpp`.
        fn om_abi_layout(out: *mut u32, capacity: u32, version: *mut u32) -> u32;
    }

    /// The header's ABI version and its layout list (field offsets and
    /// struct sizes) as the C++ compiler produced them.
    pub(crate) fn abi_layout() -> (u32, Vec<u32>) {
        let mut version = 0u32;
        // SAFETY: a null `out` with capacity 0 is the documented way to ask
        // for the count alone; `version` is a live, writable u32.
        let count = unsafe { om_abi_layout(std::ptr::null_mut(), 0, &mut version) };
        let mut out = vec![0u32; count as usize];
        // SAFETY: `out` holds exactly `count` writable u32 values and the
        // callee writes at most `capacity` of them; it keeps no pointer.
        let again = unsafe { om_abi_layout(out.as_mut_ptr(), count, &mut version) };
        out.truncate(again.min(count) as usize);
        (version, out)
    }

    /// Text of a C buffer up to its first NUL, or all of it if none is there.
    fn text(buf: &[c_char]) -> String {
        // SAFETY: `c_char` and `u8` have the same size and alignment, and the
        // slice covers exactly the bytes of `buf`.
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
        match CStr::from_bytes_until_nul(bytes) {
            Ok(s) => s.to_string_lossy().into_owned(),
            Err(_) => String::from_utf8_lossy(bytes).into_owned(),
        }
    }

    /// Runs the native probe. On failure returns the native status and text.
    pub(super) fn describe() -> Result<Raw, (i32, String)> {
        let mut out = RtSubstrate {
            os: 0,
            arch: 0,
            logical_cores: 0,
            perf_cores: 0,
            memory_bytes: 0,
            page_bytes: 0,
            backends: 0,
            known: 0,
            reserved: 0,
            cpu_name: [0; 96],
        };
        let mut err = RtError {
            status: 0,
            message: [0; 256],
        };
        // SAFETY: both pointers are to live, writable, correctly sized and
        // aligned structs that outlive the call; the callee writes at most
        // `sizeof` bytes into each and keeps neither pointer.
        let status = unsafe { rt_substrate_describe(&mut out, &mut err) };
        if status != 0 {
            return Err((status, text(&err.message)));
        }
        Ok(Raw {
            os: out.os,
            arch: out.arch,
            logical_cores: out.logical_cores,
            perf_cores: out.perf_cores,
            memory_bytes: out.memory_bytes,
            page_bytes: out.page_bytes,
            backends: out.backends,
            known: out.known,
            cpu_name: text(&out.cpu_name),
        })
    }

    /// Runs the native accelerator probe. On failure returns the native
    /// status and text.
    pub(super) fn describe_accelerator() -> Result<RawAccel, (i32, String)> {
        let mut out = RtAccel {
            kind: 0,
            unified_memory: 0,
            working_set_bytes: 0,
            max_buffer_bytes: 0,
            known: 0,
            reserved: 0,
            name: [0; 96],
        };
        let mut err = RtError {
            status: 0,
            message: [0; 256],
        };
        // SAFETY: as in `describe`: two live, writable, correctly sized and
        // aligned structs; the callee writes within them and keeps neither.
        let status = unsafe { rt_accel_describe(&mut out, &mut err) };
        if status != 0 {
            return Err((status, text(&err.message)));
        }
        Ok(RawAccel {
            kind: out.kind,
            unified_memory: out.unified_memory,
            working_set_bytes: out.working_set_bytes,
            max_buffer_bytes: out.max_buffer_bytes,
            known: out.known,
            name: text(&out.name),
        })
    }

    /// Runs the native architecture probe. On failure returns the native
    /// status and text.
    pub(super) fn describe_accelerator_arch() -> Result<RawAccelArch, (i32, String)> {
        let mut out = RtAccelArch {
            kind: 0,
            known: 0,
            families_asked: 0,
            families: 0,
            features_probed: 0,
            features: 0,
            arch_id: [0; 64],
            note: [0; 128],
        };
        let mut err = RtError {
            status: 0,
            message: [0; 256],
        };
        // SAFETY: as in `describe`: two live, writable, correctly sized and
        // aligned structs; the callee writes within them and keeps neither.
        let status = unsafe { rt_accel_arch_describe(&mut out, &mut err) };
        if status != 0 {
            return Err((status, text(&err.message)));
        }
        Ok(RawAccelArch {
            kind: out.kind,
            known: out.known,
            families_asked: out.families_asked,
            families: out.families,
            features_probed: out.features_probed,
            features: out.features,
            arch_id: text(&out.arch_id),
            note: text(&out.note),
        })
    }
}

/// `RT_ACCEL_*` in `rt_abi.h`, 0 (`RT_ACCEL_NONE`) excepted.
fn accel_kind(kind: u32) -> Option<AcceleratorKind> {
    match kind {
        1 => Some(AcceleratorKind::Metal),
        2 => Some(AcceleratorKind::MlxCpu),
        3 => Some(AcceleratorKind::Cuda),
        _ => None,
    }
}

fn typed_accel(raw: &RawAccel) -> Result<Option<Accelerator>, OmError> {
    let kind = match raw.kind {
        0 => return Ok(None),
        other => accel_kind(other).ok_or_else(|| {
            OmError::Refused(format!(
                "accelerator: the probe named a kind this crate does not know (kind={other}, known={:#x})",
                raw.known
            ))
        })?,
    };
    Ok(Some(Accelerator {
        kind,
        unified_memory: raw.unified_memory != 0,
        working_set_bytes: (raw.known & ACCEL_KNOWN_WORKING_SET != 0)
            .then_some(raw.working_set_bytes),
        max_buffer_bytes: (raw.known & ACCEL_KNOWN_MAX_BUFFER != 0).then_some(raw.max_buffer_bytes),
        name: (raw.known & ACCEL_KNOWN_NAME != 0).then(|| raw.name.clone()),
    }))
}

/// Identify the accelerator of the machine this process is running on.
/// `Ok(None)`: the platform was asked and reported no device. On a platform
/// with no accelerator probe the answer is hole `H-ACCEL-01`, because "not
/// looked" is not "none".
pub fn describe_accelerator() -> Result<Option<Accelerator>, OmError> {
    match ffi::describe_accelerator() {
        Ok(raw) => typed_accel(&raw),
        Err((RT_UNSUPPORTED, _)) => Err(OmError::hole(HoleId::Accel01)),
        Err((status, text)) => Err(OmError::Refused(format!("{text} (native_status={status})"))),
    }
}

fn typed_accel_arch(raw: &RawAccelArch) -> Result<Option<AcceleratorArch>, OmError> {
    // Certifier (SV-1 audit): a record the probe filled in a way the header
    // does not allow is refused with its values, never read past.
    if raw.known & !ACCEL_ARCH_KNOWN_ID != 0 {
        return Err(OmError::Refused(format!(
            "accelerator_arch: the probe set a known bit this crate does not know (known={:#x})",
            raw.known
        )));
    }
    let kind = match raw.kind {
        0 => {
            let empty = raw.known == 0
                && raw.families_asked == 0
                && raw.families == 0
                && raw.features_probed == 0
                && raw.features == 0
                && raw.arch_id.is_empty()
                && raw.note.is_empty();
            if !empty {
                return Err(OmError::Refused(format!(
                    "accelerator_arch: the probe said no device and filled the record anyway \
                     ({raw:?})"
                )));
            }
            return Ok(None);
        }
        other => accel_kind(other).ok_or_else(|| {
            OmError::Refused(format!(
                "accelerator_arch: the probe named a kind this crate does not know (kind={other})"
            ))
        })?,
    };
    let arch_id = if raw.known & ACCEL_ARCH_KNOWN_ID != 0 {
        // The probe said it read one; text that is not an identifier is
        // refused with the text, never dropped.
        Some(ArchId::new(&raw.arch_id)?)
    } else {
        None
    };
    let note = (!raw.note.is_empty()).then(|| raw.note.clone());
    AcceleratorArch::from_masks(
        kind,
        arch_id,
        raw.families_asked,
        raw.families,
        raw.features_probed,
        raw.features,
        note,
    )
    .map(Some)
}

/// The accelerator's architecture string, GPU families and compile probes
/// (packet SV-1). `Ok(None)`: the platform was asked and reported no device.
/// A platform with no probe answers hole `H-ACCEL-01`.
pub fn describe_accelerator_arch() -> Result<Option<AcceleratorArch>, OmError> {
    // The layout check covers `rt_accel_arch`; it runs before the struct
    // crosses, so a mirror that drifted from the header is refused by field.
    abi::verify_layout()?;
    match ffi::describe_accelerator_arch() {
        Ok(raw) => typed_accel_arch(&raw),
        Err((RT_UNSUPPORTED, _)) => Err(OmError::hole(HoleId::Accel01)),
        Err((status, text)) => Err(OmError::Refused(format!("{text} (native_status={status})"))),
    }
}

fn typed(raw: &Raw) -> Result<Substrate, OmError> {
    let refuse = |what: &str| {
        OmError::Refused(format!(
            "substrate: {what} (os={}, arch={}, known={:#x})",
            raw.os, raw.arch, raw.known
        ))
    };
    let os = match raw.os {
        1 => Os::Linux,
        2 => Os::Macos,
        _ => return Err(refuse("the probe did not name the operating system")),
    };
    let arch = match raw.arch {
        1 => Arch::X86_64,
        2 => Arch::Arm64,
        _ => return Err(refuse("the probe did not name the CPU architecture")),
    };
    if raw.known & KNOWN_CORES == 0 || raw.logical_cores == 0 {
        return Err(refuse("the platform did not report its core count"));
    }
    if raw.known & KNOWN_MEMORY == 0 || raw.memory_bytes == 0 {
        return Err(refuse("the platform did not report its memory size"));
    }
    if raw.page_bytes == 0 {
        return Err(refuse("the platform did not report its page size"));
    }
    Ok(Substrate {
        os,
        arch,
        logical_cores: raw.logical_cores,
        perf_cores: (raw.known & KNOWN_PERF_CORES != 0).then_some(raw.perf_cores),
        memory_bytes: raw.memory_bytes,
        page_bytes: raw.page_bytes,
        backends: Backends::from_bits(raw.backends)?,
        cpu_name: (raw.known & KNOWN_CPU_NAME != 0).then(|| raw.cpu_name.clone()),
    })
}

/// Identify the machine this process is running on.
pub fn describe() -> Result<Substrate, OmError> {
    let raw = ffi::describe()
        .map_err(|(status, text)| OmError::Refused(format!("{text} (native_status={status})")))?;
    typed(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_engine_ir::substrate::Backend;

    /// The record the owner's M1 printed on 2026-12-12 (ONE_MIND.md §9 R-003):
    /// `os=2 arch=2 logical_cores=8 perf_cores=4 memory_bytes=8589934592
    /// page_bytes=16384 backends=1 known=15 cpu="Apple M1"`.
    fn m1() -> Raw {
        Raw {
            os: 2,
            arch: 2,
            logical_cores: 8,
            perf_cores: 4,
            memory_bytes: 8_589_934_592,
            page_bytes: 16_384,
            backends: 1,
            known: 15,
            cpu_name: "Apple M1".into(),
        }
    }

    #[test]
    fn this_machine_is_identified() {
        let s = describe().expect("the probe runs on Linux and macOS");
        println!("  substrate {s}");
        #[cfg(target_os = "linux")]
        assert_eq!(s.os, Os::Linux);
        #[cfg(target_os = "macos")]
        assert_eq!(s.os, Os::Macos);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(s.arch, Arch::X86_64);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(s.arch, Arch::Arm64);
        assert!(s.logical_cores >= 1);
        assert!(s.memory_bytes >= 1 << 28);
        assert!(s.page_bytes.is_power_of_two() && s.page_bytes >= 4096);
        assert!(s.backends.has(Backend::Reference));
        // The probe names the MLX backend exactly when this build holds the
        // MLX executor: a build with the executor whose probe says
        // reference-only cannot serve on MLX (om-intel refuses the backend).
        assert_eq!(s.backends.has(Backend::Mlx), cfg!(feature = "mlx"));
        if let Some(p) = s.perf_cores {
            assert!(p >= 1 && p <= s.logical_cores);
        }
        assert_eq!(describe().unwrap(), s, "two probes of one machine agree");
    }

    #[test]
    fn this_machine_s_accelerator_is_reported_or_named_as_unprobed() {
        let found = describe_accelerator();
        match &found {
            Ok(Some(a)) => println!("  accelerator {a}"),
            Ok(None) => println!("  accelerator: the platform reported no device"),
            Err(e) => println!("  accelerator: {e}"),
        }
        #[cfg(target_os = "macos")]
        {
            let found = found.expect("macOS has an accelerator probe");
            if let Some(a) = found {
                assert_eq!(a.kind, AcceleratorKind::Metal);
                if let Some(w) = a.working_set_bytes {
                    assert!(w >= 1 << 28);
                }
            }
        }
        // PORT-1: a build with the MLX executor off macOS states the device
        // it was compiled for, its working set the bound MLX holds it to.
        #[cfg(any(om_mlx_cpu, om_mlx_cuda))]
        {
            let a = found
                .expect("an MLX build states its device")
                .expect("an MLX build has its device");
            #[cfg(om_mlx_cpu)]
            {
                assert_eq!(a.kind, AcceleratorKind::MlxCpu);
                assert!(a.unified_memory, "MLX's CPU arrays are host memory");
            }
            #[cfg(om_mlx_cuda)]
            assert_eq!(a.kind, AcceleratorKind::Cuda);
            assert!(a.working_set_bytes.is_some_and(|w| w >= 1 << 28), "{a}");
            assert_eq!(
                a.max_buffer_bytes, None,
                "MLX reports no buffer bound off Metal"
            );
        }
        #[cfg(not(any(target_os = "macos", om_mlx_cpu, om_mlx_cuda)))]
        assert_eq!(found, Err(OmError::hole(HoleId::Accel01)));
    }

    #[test]
    fn an_accelerator_record_keeps_unreported_values_as_none() {
        let none = RawAccel {
            kind: 0,
            unified_memory: 0,
            working_set_bytes: 0,
            max_buffer_bytes: 0,
            known: 0,
            name: String::new(),
        };
        assert_eq!(typed_accel(&none), Ok(None), "kind 0 is no device");

        // A Metal device that reported nothing else.
        let bare = RawAccel {
            kind: 1,
            ..none.clone()
        };
        let a = typed_accel(&bare).unwrap().unwrap();
        assert_eq!(
            a.to_string(),
            "kind=metal unified_memory=no working_set_bytes=not-reported \
             max_buffer_bytes=not-reported name=not-reported"
        );

        let unknown = RawAccel { kind: 7, ..none };
        assert_eq!(
            typed_accel(&unknown).unwrap_err().to_string(),
            "accelerator: the probe named a kind this crate does not know (kind=7, known=0x0)"
        );
    }

    #[test]
    fn this_machine_s_accelerator_arch_is_reported_or_named_as_unprobed() {
        let found = describe_accelerator_arch();
        match &found {
            Ok(Some(a)) => println!("  accelerator_arch {a}"),
            Ok(None) => println!("  accelerator_arch: the platform reported no device"),
            Err(e) => println!("  accelerator_arch: {e}"),
        }
        #[cfg(target_os = "macos")]
        {
            let found = found.expect("macOS has an architecture probe");
            #[cfg(target_arch = "aarch64")]
            {
                let a = found.expect("every Apple Silicon Mac has a Metal device");
                assert_eq!(
                    a.family(om_engine_ir::substrate::GpuFamily::Apple7),
                    om_engine_ir::substrate::Probed::Yes,
                    "every Apple Silicon GPU is Apple7 or later"
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = found;
        }
        // PORT-1: the key is the MLX device and the architecture MLX states.
        #[cfg(om_mlx_cpu)]
        {
            let a = found
                .expect("an MLX build states its device")
                .expect("has one");
            assert_eq!(a.kind, AcceleratorKind::MlxCpu);
            assert_eq!(
                a.arch_id.as_ref().map(|id| id.as_str().to_owned()),
                Some(format!("mlx-cpu:{}", std::env::consts::ARCH))
            );
        }
        #[cfg(om_mlx_cuda)]
        {
            let a = found
                .expect("an MLX build states its device")
                .expect("has one");
            assert_eq!(a.kind, AcceleratorKind::Cuda);
            assert!(a
                .arch_id
                .as_ref()
                .is_some_and(|id| id.as_str().starts_with("mlx-cuda:")));
        }
        #[cfg(not(any(target_os = "macos", om_mlx_cpu, om_mlx_cuda)))]
        assert_eq!(found, Err(OmError::hole(HoleId::Accel01)));
    }

    #[test]
    fn an_arch_record_with_a_bad_id_or_unknown_kind_is_refused_by_value() {
        let none = RawAccelArch {
            kind: 0,
            known: 0,
            families_asked: 0,
            families: 0,
            features_probed: 0,
            features: 0,
            arch_id: String::new(),
            note: String::new(),
        };
        assert_eq!(typed_accel_arch(&none), Ok(None));
        let unread_id = RawAccelArch {
            kind: 1,
            families_asked: 0b111111,
            families: 1,
            ..none.clone()
        };
        let a = typed_accel_arch(&unread_id).unwrap().unwrap();
        assert_eq!(a.arch_id, None, "known bit clear: no id, never a guess");
        let bad_id = RawAccelArch {
            known: ACCEL_ARCH_KNOWN_ID,
            arch_id: "Apple M1".into(),
            ..unread_id.clone()
        };
        assert!(typed_accel_arch(&bad_id)
            .unwrap_err()
            .to_string()
            .starts_with("arch_id: not an architecture identifier (got=\"Apple M1\""));
        let good = RawAccelArch {
            known: ACCEL_ARCH_KNOWN_ID,
            arch_id: "applegpu_g13s".into(),
            ..unread_id.clone()
        };
        assert_eq!(
            typed_accel_arch(&good)
                .unwrap()
                .unwrap()
                .arch_id
                .unwrap()
                .as_str(),
            "applegpu_g13s"
        );
        let unknown_bit = RawAccelArch {
            known: 2,
            ..unread_id.clone()
        };
        assert_eq!(
            typed_accel_arch(&unknown_bit).unwrap_err().to_string(),
            "accelerator_arch: the probe set a known bit this crate does not know (known=0x2)"
        );
        let filled_no_device = RawAccelArch {
            families_asked: 1,
            ..none.clone()
        };
        assert!(typed_accel_arch(&filled_no_device)
            .unwrap_err()
            .to_string()
            .starts_with(
                "accelerator_arch: the probe said no device and filled the record anyway"
            ));
        let device_claims_oracle = RawAccelArch {
            known: ACCEL_ARCH_KNOWN_ID,
            arch_id: "cpu:macos-arm64".into(),
            ..unread_id.clone()
        };
        assert!(typed_accel_arch(&device_claims_oracle)
            .unwrap_err()
            .to_string()
            .starts_with("arch_id: not an architecture identifier (got=\"cpu:macos-arm64\""));
        let unknown = RawAccelArch { kind: 9, ..none };
        assert_eq!(
            typed_accel_arch(&unknown).unwrap_err().to_string(),
            "accelerator_arch: the probe named a kind this crate does not know (kind=9)"
        );
    }

    #[test]
    fn the_m1_record_becomes_the_typed_record() {
        let s = typed(&m1()).unwrap();
        assert_eq!(
            s.to_string(),
            "os=macos arch=arm64 logical_cores=8 perf_cores=4 memory_bytes=8589934592 \
             page_bytes=16384 backends=reference cpu=\"Apple M1\""
        );
    }

    #[test]
    fn a_value_the_platform_did_not_report_is_none_not_zero() {
        let mut raw = m1();
        raw.known = KNOWN_CORES | KNOWN_MEMORY;
        raw.perf_cores = 0;
        raw.cpu_name.clear();
        let s = typed(&raw).unwrap();
        assert_eq!(s.perf_cores, None);
        assert_eq!(s.cpu_name, None);
    }

    #[test]
    fn a_record_that_cannot_drive_selection_is_refused_with_its_values() {
        let mut raw = m1();
        raw.arch = 0;
        assert_eq!(
            typed(&raw).unwrap_err().to_string(),
            "substrate: the probe did not name the CPU architecture (os=2, arch=0, known=0xf)"
        );
        let mut raw = m1();
        raw.known &= !KNOWN_MEMORY;
        assert_eq!(
            typed(&raw).unwrap_err().to_string(),
            "substrate: the platform did not report its memory size (os=2, arch=2, known=0xb)"
        );
        let mut raw = m1();
        raw.backends = 9;
        assert_eq!(
            typed(&raw).unwrap_err().to_string(),
            "substrate.backends: unknown backend bit (got=0x9, known=0x3)"
        );
    }
}

#[cfg(test)]
mod engine_build_tests {
    use super::ENGINE_BUILD;
    use sha2::{Digest, Sha256};
    use std::path::Path;

    fn part(name: &str) -> Option<&'static [u8]> {
        ENGINE_BUILD.iter().find(|(n, _)| *n == name).map(|p| p.1)
    }

    fn text(name: &str) -> &'static str {
        std::str::from_utf8(part(name).unwrap_or_else(|| panic!("no part {name}"))).unwrap()
    }

    /// Every file of the manifest holds the digest of the bytes on disk, every
    /// source `build.rs` lists for the engine is listed, and so is every file
    /// a listed file includes by quotes, so none can change the engine and
    /// keep its digest.
    #[test]
    fn the_engine_build_holds_every_file_it_compiles_and_every_header_of_them() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let files = ENGINE_BUILD
            .iter()
            .filter(|(n, _)| n.starts_with("native/") || n.starts_with("crates/"));
        for (name, digest) in files {
            let bytes = std::fs::read(repo.join(name)).unwrap();
            assert_eq!(Sha256::digest(&bytes).as_slice(), *digest, "{name}");
            let dir = name.rsplit_once('/').unwrap().0;
            for line in std::str::from_utf8(&bytes).unwrap().lines() {
                if !name.ends_with(".rs") && line.starts_with("#include \"rt_") {
                    let header = line.split('"').nth(1).unwrap();
                    assert!(
                        part(&format!("{dir}/{header}")).is_some()
                            || part(&format!("native/rt/{header}")).is_some(),
                        "{name} includes {header}, which the manifest does not hold"
                    );
                }
            }
        }
        // The engine's sources, as `build.rs` lists them.
        let build = std::str::from_utf8(include_bytes!("../build.rs")).unwrap();
        let (_, list) = build.split_once("const ENGINE: &[&str] = &[").unwrap();
        let (list, _) = list.split_once("];").unwrap();
        let engine: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
        assert!(engine.contains(&"rt_engine.cpp"), "{engine:?}");
        for source in engine.iter().chain(&["rt_substrate.cpp"]) {
            let name = format!("native/rt/{source}");
            assert!(part(&name).is_some(), "{name}");
        }
        for compiled in [
            "crates/om-engine-sys/build.rs",
            "crates/om-engine-sys/native/abi_layout.cpp",
        ] {
            assert!(part(compiled).is_some(), "{compiled}");
        }
        assert_eq!(
            part("native/rt/rt_mlx_model_executor.cpp").is_some(),
            cfg!(feature = "mlx")
        );
    }

    /// The switches: what was compiled for, by which compiler, with which
    /// arguments, and no path of this checkout among them.
    #[test]
    fn the_engine_build_holds_its_switches_without_this_checkouts_path() {
        assert!(!text("switch/target").is_empty());
        assert!(!text("switch/compiler").is_empty());
        let args = text("switch/compiler-args");
        assert!(args.lines().any(|a| a.starts_with("-O")), "{args}");
        assert!(args.lines().any(|a| a == "-std=c++20"), "{args}");
        assert!(!args.contains(env!("CARGO_MANIFEST_DIR")), "{args}");
        // A debug build checks libstdc++'s bounds whatever its opt-level; a release build does not.
        assert_eq!(
            args.contains("-D_GLIBCXX_ASSERTIONS"),
            cfg!(debug_assertions),
            "{args}"
        );
        assert_eq!(args.contains("RT_HAVE_MLX_EXECUTOR"), cfg!(feature = "mlx"));
        assert_eq!(part("mlx/version.h").is_some(), cfg!(feature = "mlx"));
    }
}
