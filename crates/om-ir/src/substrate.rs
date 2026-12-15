//! The hardware record: what the engine is attached to (ONE_MIND.md §3.4.3).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.3 and §3.4.4). The fields are what the hardware probe of
//! `native/rt` reports, as typed data. No source file is carried.
//!
//! It is read once at attach by `om-engine-sys` from the native probe
//! (`rt_substrate_describe`) and is the first input of AtomaIntelligence
//! (§3.4.4). A value the platform does not report is `None`, never a guess.

use crate::OmError;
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

/// An executor that can be compiled into the native engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Backend {
    /// The deterministic CPU reference oracle. Not a serving kernel.
    Reference,
    /// The MLX executor (not in this repository yet, §3.4.3).
    Mlx,
}

impl Backend {
    pub const ALL: &'static [Backend] = &[Backend::Reference, Backend::Mlx];

    /// The `RT_BACKEND_*` bit in `rt_abi.h`.
    pub const fn bit(self) -> u32 {
        match self {
            Backend::Reference => 1,
            Backend::Mlx => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Backend::Reference => "reference",
            Backend::Mlx => "mlx",
        }
    }
}

/// The set of executors compiled into this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Backends(u32);

impl Backends {
    /// From the probe's bit mask. A bit this crate does not know is refused:
    /// selecting kernels against a backend nobody can name would be a guess.
    pub fn from_bits(bits: u32) -> Result<Self, OmError> {
        let known = Backend::ALL.iter().fold(0, |m, b| m | b.bit());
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
            Some(n) => write!(f, " cpu=\"{n}\""),
            None => f.write_str(" cpu=not-reported"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AcceleratorKind {
    /// The platform's default Metal device.
    Metal,
}

impl AcceleratorKind {
    pub const fn name(self) -> &'static str {
        match self {
            AcceleratorKind::Metal => "metal",
        }
    }
}

/// The accelerator half of the hardware record, as the platform states it
/// (`rt_accel_describe`). No rule reads it yet: the device-budget rule that
/// will (AI-M0, ONE_MIND.md §3.4.4) waits for a kernel set that runs on it.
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
            Some(n) => write!(f, " name=\"{n}\""),
            None => f.write_str(" name=not-reported"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_backend_bit_is_refused_with_its_value() {
        let e = Backends::from_bits(0b101).unwrap_err();
        assert_eq!(
            e.to_string(),
            "substrate.backends: unknown backend bit (got=0x5, known=0x3)"
        );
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
