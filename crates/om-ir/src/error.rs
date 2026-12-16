//! Errors and holes.
//!
//! Provenance: written in this repository (2026-12-12, with `om-server`;
//! ONE_MIND.md §0.4 and the hole registry of §8.6). No source file is
//! carried.
//!
//! A hole is functionality that ONE_MIND.md specifies and nobody has built
//! yet. It is never a stub: code that reaches a hole returns
//! [`OmError::Hole`], which names the hole and the section that specifies it,
//! so the failure points at the missing piece (ONE_MIND.md §0.4).

use std::fmt;

/// Every unbuilt capability that code can reach. One variant per row of the
/// hole registry in ONE_MIND.md §8.6; gate G-HOLE keeps the two in step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HoleId {
    /// No execution engine is linked into the process.
    Engine01,
    /// Text in, text out: tokenizer and chat template at the server edge.
    Tokenizer01,
    /// Model facts read from a checkpoint directory (model discovery).
    Discover01,
    /// No throughput kernel set is registered for this build and machine.
    Kernel01,
    /// The accelerator half of the hardware record (GPU device, memory budget).
    Accel01,
    /// Measured calibration at attach (working memory, step costs).
    Calib01,
    /// No executor is attached to the harness engine, so no packet can run.
    Harness01,
    /// The drift estimator of Amendment A1.5 (the only widening of the
    /// regulator's admissible set) has no formula in any available text.
    Regulator01,
    /// Surprise retired on a committed, checked outcome. The regulator does
    /// not emit it, so the ledger has no gain from a source.
    Ledger01,
    /// A recurrent kernel of MLX other than the one a parity row judged.
    KernelPin01,
}

impl HoleId {
    /// Every hole, in registry order.
    pub const ALL: &'static [HoleId] = &[
        HoleId::Engine01,
        HoleId::Tokenizer01,
        HoleId::Discover01,
        HoleId::Kernel01,
        HoleId::Accel01,
        HoleId::Calib01,
        HoleId::Harness01,
        HoleId::Regulator01,
        HoleId::Ledger01,
        HoleId::KernelPin01,
    ];

    /// Registry id, as written in ONE_MIND.md §8.6.
    pub const fn code(self) -> &'static str {
        match self {
            HoleId::Engine01 => "H-ENGINE-01",
            HoleId::Tokenizer01 => "H-TOKENIZER-01",
            HoleId::Discover01 => "H-DISCOVER-01",
            HoleId::Kernel01 => "H-KERNEL-01",
            HoleId::Accel01 => "H-ACCEL-01",
            HoleId::Calib01 => "H-CALIB-01",
            HoleId::Harness01 => "H-HARNESS-01",
            HoleId::Regulator01 => "H-REGULATOR-01",
            HoleId::Ledger01 => "H-LEDGER-01",
            HoleId::KernelPin01 => "H-KERNEL-PIN-01",
        }
    }

    /// The ONE_MIND.md section that specifies the missing capability.
    pub const fn section(self) -> &'static str {
        match self {
            HoleId::Engine01 | HoleId::KernelPin01 => "3.4",
            HoleId::Tokenizer01 => "3.4.2",
            HoleId::Discover01 | HoleId::Kernel01 | HoleId::Accel01 | HoleId::Calib01 => "3.4.4",
            HoleId::Harness01 | HoleId::Regulator01 => "3.6",
            HoleId::Ledger01 => "3.7.4",
        }
    }
}

impl fmt::Display for HoleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// The error type every crate returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OmError {
    /// Specified in ONE_MIND.md, not built. Fails loud at the call site.
    Hole { id: HoleId, section: &'static str },
    /// The receiver is at capacity. The caller may retry later.
    Busy,
    /// The engine side of a channel has gone away.
    EngineGone,
    /// The caller's input broke a stated rule.
    Invalid(String),
    /// The machine, the build or a stated limit cannot honour what was asked.
    /// The text has the shape `<site>: <what is wrong> (<key>=<value>, ...)`.
    Refused(String),
}

impl OmError {
    pub const fn hole(id: HoleId) -> Self {
        OmError::Hole {
            id,
            section: id.section(),
        }
    }
}

impl fmt::Display for OmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OmError::Hole { id, section } => {
                write!(
                    f,
                    "hole {id}: specified in ONE_MIND.md section {section}, not built"
                )
            }
            OmError::Busy => f.write_str("busy: the engine queue is full"),
            OmError::EngineGone => f.write_str("the engine has stopped"),
            OmError::Invalid(why) => write!(f, "invalid request: {why}"),
            OmError::Refused(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for OmError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn hole_codes_are_unique_and_well_formed() {
        let codes: BTreeSet<_> = HoleId::ALL.iter().map(|h| h.code()).collect();
        assert_eq!(codes.len(), HoleId::ALL.len());
        for h in HoleId::ALL {
            assert!(h.code().starts_with("H-"));
            assert!(!h.section().is_empty());
        }
    }

    #[test]
    fn the_harness_hole_is_registered_under_section_3_6() {
        assert!(HoleId::ALL.contains(&HoleId::Harness01));
        assert_eq!(HoleId::Harness01.code(), "H-HARNESS-01");
        assert_eq!(HoleId::Harness01.section(), "3.6");
        assert_eq!(
            OmError::hole(HoleId::Harness01).to_string(),
            "hole H-HARNESS-01: specified in ONE_MIND.md section 3.6, not built"
        );
    }

    #[test]
    fn the_regulator_hole_is_registered_under_section_3_6() {
        assert!(HoleId::ALL.contains(&HoleId::Regulator01));
        assert_eq!(HoleId::Regulator01.code(), "H-REGULATOR-01");
        assert_eq!(HoleId::Regulator01.section(), "3.6");
    }

    #[test]
    fn the_ledger_hole_is_registered_under_section_3_7_4() {
        assert!(HoleId::ALL.contains(&HoleId::Ledger01));
        assert_eq!(HoleId::Ledger01.code(), "H-LEDGER-01");
        assert_eq!(HoleId::Ledger01.section(), "3.7.4");
        assert_eq!(
            OmError::hole(HoleId::Ledger01).to_string(),
            "hole H-LEDGER-01: specified in ONE_MIND.md section 3.7.4, not built"
        );
    }

    #[test]
    fn a_hole_names_its_id_and_section() {
        let e = OmError::hole(HoleId::Engine01);
        assert_eq!(
            e,
            OmError::Hole {
                id: HoleId::Engine01,
                section: "3.4"
            }
        );
        let text = e.to_string();
        assert!(
            text.contains("H-ENGINE-01") && text.contains("3.4"),
            "{text}"
        );
    }
}
