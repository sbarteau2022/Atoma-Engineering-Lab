//! C ABI bindings to `native/rt` (ONE_MIND.md §3.3).
//!
//! This slice binds one call: `rt_substrate_describe`, the hardware probe
//! (§3.4.3). [`describe`] runs it on the machine the process is on and
//! returns the typed record AtomaIntelligence reads (§3.4.4). The engine
//! shell is not bound yet (packets P2-04 and P2-06).
//!
//! Nothing is guessed on the way through: an operating system or CPU
//! architecture the probe cannot name, or a missing core count or memory
//! size, is refused with the probe's own values in the message.

use om_ir::substrate::{Arch, Backends, Os, Substrate};
use om_ir::OmError;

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

mod ffi {
    #![allow(unsafe_code)]

    use super::Raw;
    use std::ffi::{c_char, CStr};

    /// `rt_error`, 260 bytes.
    #[repr(C)]
    struct RtError {
        status: i32,
        message: [c_char; 256],
    }

    /// `rt_substrate`, 136 bytes.
    #[repr(C)]
    struct RtSubstrate {
        os: u32,
        arch: u32,
        logical_cores: u32,
        perf_cores: u32,
        memory_bytes: u64,
        page_bytes: u32,
        backends: u32,
        known: u32,
        reserved: u32,
        cpu_name: [c_char; 96],
    }

    // The header pins the same sizes with static assertions.
    const _: () = assert!(std::mem::size_of::<RtError>() == 260);
    const _: () = assert!(std::mem::size_of::<RtSubstrate>() == 136);

    extern "C" {
        fn rt_substrate_describe(out: *mut RtSubstrate, err: *mut RtError) -> i32;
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
    use om_ir::substrate::Backend;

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
        if let Some(p) = s.perf_cores {
            assert!(p >= 1 && p <= s.logical_cores);
        }
        assert_eq!(describe().unwrap(), s, "two probes of one machine agree");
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
