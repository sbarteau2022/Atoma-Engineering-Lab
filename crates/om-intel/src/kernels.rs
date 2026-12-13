//! The kernel network: the variants registered in this build and the rule
//! that picks one per operation per band (ONE_MIND.md §3.4.5, K-R1 to K-R3,
//! K-R6, K-R7; packet P2-34).
//!
//! Provenance: ours. The vocabulary is `om_ir::kernel`.
//!
//! # What is registered
//!
//! A row of [`VARIANTS`] is a kernel that is in `native/` and holds a parity
//! receipt in ONE_MIND.md §9. Today that is two rows, both scalar CPU
//! references: paged attention and the position transform. They are the
//! only operations of a real model this build can compute. The CPU oracle's
//! recurrences and logits (`rt_reference_executor.cpp`) are a hash-generated
//! toy for scheduling and paging tests and are not rows: they are not the
//! layer's arithmetic. The MLX and Metal kernels of the source are not rows
//! either: they are under `sandbox/`, read and not run.
//!
//! # The rule ([`select`])
//!
//! Pure: it reads its arguments and nothing else. For one operation in one
//! band it keeps the entries that
//!
//! 1. implement the operation,
//! 2. are of the class the purpose asks for (verifying uses an oracle,
//!    serving needs a throughput kernel; AI-K2),
//! 3. run on this machine: backend compiled in, device present, a parity
//!    receipt for the substrate class (AI-K1),
//! 4. serve the band: its phase, its whole row range and its whole context
//!    octave,
//! 5. can read the weights as stored, when the operation reads weights,
//! 6. are row-invariant by a named test, when the band is a decode pass of
//!    at most 32 rows or a verify pass of any width (K-R2;
//!    `Band::needs_row_invariance`).
//!
//! No entry left: the answer is [`NoVariant`], which names the operation,
//! the band, hole `H-KERNEL-01` and why each registered entry for the
//! operation was set aside (K-R6). There is no generic kernel to fall into.
//!
//! One entry left: it is chosen.
//!
//! Several left: the one with the lowest measured cost for this substrate
//! class in this band is chosen (time per row, then bytes read per row). A
//! cost counts only where it was measured: on this substrate class, in the
//! band's phase, over spans that hold the band. An entry among the fits with
//! no such cost cannot be ranked, and the answer is [`NoVariant`] naming
//! hole `H-CALIB-01` and the unmeasured entries: a variant is kept only
//! where it is measured to win, and an unmeasured one is not assumed to.
//!
//! Equal cost: a tie on both measured time and bytes per row is not a win.
//! Neither is measured to beat the other, so [`select`] refuses with
//! [`NoVariant`] naming hole `H-CALIB-01` and the tied variants (ordered by
//! variant id so the refusal does not depend on registry order).
//!
//! # Precondition: a checked registry
//!
//! [`select`] takes a [`Registry`], which can only be made by
//! [`Registry::new`] and holds only entries [`check`] accepted. On such a
//! registry the answer does not depend on the order of the entries (tested
//! over every ordering), on the clock, or on any shape beyond the band. A
//! list that `check` refuses (two entries of one variant that overlap, two
//! cost rows that overlap) has no single answer, and it cannot reach
//! `select`.

use crate::registry::{KernelClass, SubstrateClass};
use crate::resolve::Purpose;
use om_ir::core::{Fact, Phase};
use om_ir::kernel::{
    Band, ContextSpan, Device, Family, KernelVariant, Operation, RowInvariance, RowSpan,
    WeightAccept,
};
use om_ir::model::{
    Dtype, FfnKind, LayerKind, ModelFacts, ModelNumerics, PositionFacts, WeightFormat,
};
use om_ir::substrate::{Accelerator, Arch, Backend, Os, Substrate};
use om_ir::{HoleId, OmError};
use std::collections::BTreeMap;
use std::fmt;

/// A measured cost of one entry on one substrate class in one phase (K-R1).
/// Every row names the §9 ledger row it was read from. It ranks a band only
/// of its own class and phase whose rows and context its spans hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub class: SubstrateClass,
    /// The phase the measurement was taken in.
    pub phase: Phase,
    pub rows: RowSpan,
    pub context: ContextSpan,
    /// Nanoseconds per row of the pass.
    pub ns_per_row: u64,
    /// Bytes of weights, K/V and state read per row of the pass (K-R8).
    pub bytes_per_row: u64,
    pub ledger: &'static str,
}

/// One registry entry (K-R1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub variant: KernelVariant,
    /// The row-invariant family of the variant (K-R2). Read by the
    /// speculation enumerator: a verify pass stands for decode steps only
    /// within one family.
    pub family: Family,
    pub class: KernelClass,
    pub backend: Backend,
    pub device: Device,
    pub operations: &'static [Operation],
    /// The phases the variant's executor runs it in.
    pub phases: &'static [Phase],
    pub rows: RowSpan,
    pub context: ContextSpan,
    pub weights: WeightAccept,
    /// Element types of the rows, pages and state it reads and writes.
    pub elements: &'static [Dtype],
    pub row_invariance: RowInvariance,
    /// Substrate classes with a parity receipt, and the §9 ledger row.
    pub certified: &'static [(SubstrateClass, &'static str)],
    /// Measured costs. Empty until a measurement is in the ledger.
    pub costs: &'static [Cost],
}

const LINUX_X86_64: SubstrateClass = SubstrateClass {
    os: Os::Linux,
    arch: Arch::X86_64,
};
const MACOS_ARM64: SubstrateClass = SubstrateClass {
    os: Os::Macos,
    arch: Arch::Arm64,
};

/// Every kernel variant in this source tree.
///
/// The two references run inside the oracle's executor, which refuses a
/// plan with drafts (`rt_reference_executor.cpp`: "speculative drafts are
/// not implemented by the CPU oracle"), so neither serves the verify phase.
/// Their suites are among those of ledger rows R-001 (Linux) and R-003
/// (the M1).
pub const VARIANTS: &[Entry] = &[
    Entry {
        variant: KernelVariant::ReferenceAttention,
        family: Family::Own,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        operations: &[Operation::AttentionPaged, Operation::AttentionSliding],
        phases: &[Phase::PrefillChunk, Phase::Decode],
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        weights: WeightAccept::ReadsNone,
        elements: &[Dtype::F32],
        row_invariance: RowInvariance::Proven {
            evidence: "native/rt/tests/test_attention.cpp batch_invariance_bitwise (a sequence's \
                       rows are bit-equal alone and inside a three-sequence plan, full and \
                       sliding); test_reference_executor.cpp chunked_prefill_continuity (a \
                       prefill split at 1, 4, 5, 8 and N-1 gives the logits of the unsplit one)",
        },
        certified: &[(LINUX_X86_64, "R-001"), (MACOS_ARM64, "R-003")],
        costs: &[],
    },
    Entry {
        variant: KernelVariant::ReferencePosition,
        family: Family::Own,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        operations: &[Operation::Position],
        phases: &[Phase::PrefillChunk, Phase::Decode],
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        weights: WeightAccept::ReadsNone,
        elements: &[Dtype::F32],
        row_invariance: RowInvariance::Proven {
            evidence: "native/rt/rt_position.cpp apply_position takes one head vector and its \
                       absolute position and nothing of any other row; \
                       native/rt/tests/test_position.cpp",
        },
        certified: &[(LINUX_X86_64, "R-001"), (MACOS_ARM64, "R-003")],
        costs: &[],
    },
];

/// The machine a choice is made for: the two halves of the hardware record.
#[derive(Clone, Copy, Debug)]
pub struct Machine<'a> {
    pub substrate: &'a Substrate,
    /// `None`: the probe found no device, or there is no probe here.
    pub accelerator: Option<&'a Accelerator>,
}

/// What is asked of the network for one operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub operation: Operation,
    pub band: Band,
    pub purpose: Purpose,
    /// How the weights this operation reads are stored ([`stored_as`]).
    /// Read only for an operation that reads weights.
    pub weights: Fact<WeightFormat>,
}

/// Why one entry cannot answer one ask. Ordered, so that a refusal lists its
/// reasons the same way whatever the order of the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Unfit {
    Class {
        is: KernelClass,
        wanted: KernelClass,
    },
    BackendNotCompiled(Backend),
    NoDevice(Device),
    NotCertified(SubstrateClass),
    Phase(Phase),
    Rows {
        serves: RowSpan,
    },
    Context {
        serves: ContextSpan,
    },
    /// The format the operation's weights are stored in is not one the
    /// entry reads.
    Weights,
    /// The operation reads weights and the model facts state no format for
    /// them (no weight file was read, or the facts do not cover this kind
    /// of tensor).
    WeightsUnknown,
    /// K-R2: the band is a decode pass of at most 32 rows or a verify pass,
    /// and the entry is not shown to be row-invariant.
    NotRowInvariant,
}

fn phase_name(p: Phase) -> &'static str {
    match p {
        Phase::PrefillChunk => "prefill",
        Phase::Decode => "decode",
        Phase::Verify => "verify",
    }
}

impl fmt::Display for Unfit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unfit::Class { is, wanted } => write!(
                f,
                "it is of class {}, and the purpose needs class {}",
                is.name(),
                wanted.name()
            ),
            Unfit::BackendNotCompiled(b) => {
                write!(f, "backend {} is not compiled into this build", b.name())
            }
            Unfit::NoDevice(d) => write!(
                f,
                "it runs on device {} and the hardware record holds none",
                d.name()
            ),
            Unfit::NotCertified(c) => {
                write!(f, "it holds no parity receipt for substrate class {c}")
            }
            Unfit::Phase(p) => write!(f, "it does not run in the {} phase", phase_name(*p)),
            Unfit::Rows { serves } => write!(
                f,
                "it serves rows {}..={}, which do not hold the band's rows",
                serves.min, serves.max
            ),
            Unfit::Context { serves } => write!(
                f,
                "it serves contexts {}..={}, which do not hold the band's octave",
                serves.min, serves.max
            ),
            Unfit::Weights => f.write_str("it does not read weights stored in this format"),
            Unfit::WeightsUnknown => write!(
                f,
                "the model facts state no format for the weights this operation reads ({})",
                HoleId::Discover01
            ),
            Unfit::NotRowInvariant => f.write_str(
                "it is not shown to be row-invariant, which a decode pass of at most 32 rows and \
                 every verify pass require (K-R2)",
            ),
        }
    }
}

const fn wanted_class(purpose: Purpose) -> KernelClass {
    match purpose {
        Purpose::Verify => KernelClass::Oracle,
        Purpose::Serve => KernelClass::Throughput,
    }
}

impl Entry {
    /// The variant that names this entry's family.
    pub const fn family_name(&self) -> KernelVariant {
        self.family.name_for(self.variant)
    }

    /// The cost measured for `class` in the band's phase whose spans hold
    /// `band`, if one is recorded. In a checked registry at most one is
    /// (`check` refuses overlapping cost rows of one class and phase).
    pub fn cost(&self, class: SubstrateClass, band: Band) -> Option<&Cost> {
        self.costs.iter().find(|c| {
            c.class == class
                && c.phase == band.phase()
                && c.rows.holds(band.rows())
                && c.context.holds(band.context())
        })
    }

    /// Conditions 2 to 6 of the module's rule, in that order; the first that
    /// fails is the answer.
    pub fn fit(&self, machine: &Machine<'_>, ask: &Ask) -> Result<(), Unfit> {
        let wanted = wanted_class(ask.purpose);
        if self.class != wanted {
            return Err(Unfit::Class {
                is: self.class,
                wanted,
            });
        }
        if !machine.substrate.backends.has(self.backend) {
            return Err(Unfit::BackendNotCompiled(self.backend));
        }
        if let Device::Accelerator(kind) = self.device {
            if machine.accelerator.map(|a| a.kind) != Some(kind) {
                return Err(Unfit::NoDevice(self.device));
            }
        }
        let class = SubstrateClass::of(machine.substrate);
        if !self.certified.iter().any(|(c, _)| *c == class) {
            return Err(Unfit::NotCertified(class));
        }
        if !self.phases.contains(&ask.band.phase()) {
            return Err(Unfit::Phase(ask.band.phase()));
        }
        if !self.rows.holds(ask.band.rows()) {
            return Err(Unfit::Rows { serves: self.rows });
        }
        if !self.context.holds(ask.band.context()) {
            return Err(Unfit::Context {
                serves: self.context,
            });
        }
        if ask.operation.reads_weights() {
            match &ask.weights {
                Fact::Known(format) => {
                    if !self.weights.accepts(format) {
                        return Err(Unfit::Weights);
                    }
                }
                Fact::Unknown | Fact::NotApplicable => return Err(Unfit::WeightsUnknown),
            }
        }
        if ask.band.needs_row_invariance() && !self.row_invariance.is_proven() {
            return Err(Unfit::NotRowInvariant);
        }
        Ok(())
    }
}

/// No variant answers an ask (K-R6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoVariant {
    pub operation: Operation,
    pub band: Band,
    pub purpose: Purpose,
    /// Every registered entry for the operation and why it was set aside,
    /// by variant id. Empty when none is registered for the operation.
    pub set_aside: Vec<(KernelVariant, Unfit)>,
    /// Entries that fit and could not be ranked, by variant id: at least
    /// two fit, and these have no cost measured on this substrate class in
    /// this band's phase.
    pub unranked: Vec<KernelVariant>,
    /// Entries that fit and tied on the lowest measured cost (time and bytes
    /// per row), by variant id: a tie is not a win, so selection refuses with
    /// `H-CALIB-01`.
    pub tied: Vec<KernelVariant>,
    /// The substrate class the ask was made for.
    pub class: SubstrateClass,
}

impl NoVariant {
    /// The hole to close for this ask to be answered.
    ///
    /// `H-CALIB-01` when entries fit and could not be ranked or tied on
    /// measured cost. `H-DISCOVER-01` when entries are registered for the
    /// operation and the only thing each lacks is a stated format for the
    /// weights it reads. Else `H-KERNEL-01`: no registered variant does this
    /// here.
    pub fn hole(&self) -> HoleId {
        if !self.unranked.is_empty() || !self.tied.is_empty() {
            HoleId::Calib01
        } else if !self.set_aside.is_empty()
            && self
                .set_aside
                .iter()
                .all(|(_, why)| *why == Unfit::WeightsUnknown)
        {
            HoleId::Discover01
        } else {
            HoleId::Kernel01
        }
    }
}

impl fmt::Display for NoVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let class = wanted_class(self.purpose).name();
        if !self.unranked.is_empty() {
            write!(
                f,
                "intel.kernel: several {class} variants fit {} in band [{}] and cannot be ranked \
                 (hole={}, class={}, no measured cost for: ",
                self.operation,
                self.band,
                self.hole(),
                self.class
            )?;
            for (i, v) in self.unranked.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{v}")?;
            }
            return f.write_str(")");
        }
        if !self.tied.is_empty() {
            write!(
                f,
                "intel.kernel: several {class} variants fit {} in band [{}] and tied on measured \
                 cost (hole={}, class={}, tied: ",
                self.operation,
                self.band,
                self.hole(),
                self.class
            )?;
            for (i, v) in self.tied.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{v}")?;
            }
            return f.write_str(")");
        }
        write!(
            f,
            "intel.kernel: no {class} variant for {} in band [{}] (hole={}, ",
            self.operation,
            self.band,
            self.hole()
        )?;
        if self.set_aside.is_empty() {
            f.write_str("registered for the operation: none)")
        } else {
            for (i, (v, why)) in self.set_aside.iter().enumerate() {
                if i > 0 {
                    f.write_str("; ")?;
                }
                write!(f, "{v}: {why}")?;
            }
            f.write_str(")")
        }
    }
}

/// A list of entries [`check`] accepted. The only way to hand entries to
/// [`select`], so that its answer is one answer.
#[derive(Clone, Copy, Debug)]
pub struct Registry<'r> {
    entries: &'r [Entry],
}

impl<'r> Registry<'r> {
    /// Refuses what [`check`] refuses.
    pub fn new(entries: &'r [Entry]) -> Result<Registry<'r>, OmError> {
        check(entries)?;
        Ok(Registry { entries })
    }

    /// The registry of this build: [`VARIANTS`], checked.
    pub fn shipped() -> Result<Registry<'static>, OmError> {
        Registry::new(VARIANTS)
    }

    pub const fn entries(&self) -> &'r [Entry] {
        self.entries
    }
}

/// The module's rule. See the module text.
///
/// Precondition, held by the type: `registry` passed [`check`].
///
/// Equal cost: a tie on both measured time and bytes per row is not a win and
/// is refused with `H-CALIB-01`, listing the tied variants by variant id.
pub fn select<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    ask: &Ask,
) -> Result<&'r Entry, NoVariant> {
    let class = SubstrateClass::of(machine.substrate);
    let mut fits: Vec<&'r Entry> = Vec::new();
    let mut set_aside: Vec<(KernelVariant, Unfit)> = Vec::new();
    for entry in registry
        .entries
        .iter()
        .filter(|e| e.operations.contains(&ask.operation))
    {
        match entry.fit(machine, ask) {
            Ok(()) => fits.push(entry),
            Err(why) => set_aside.push((entry.variant, why)),
        }
    }
    set_aside.sort_by_key(|(v, why)| (v.id(), *why));
    let none = |set_aside, unranked, tied| NoVariant {
        operation: ask.operation,
        band: ask.band,
        purpose: ask.purpose,
        set_aside,
        unranked,
        tied,
        class,
    };
    match fits.len() {
        0 => Err(none(set_aside, Vec::new(), Vec::new())),
        1 => Ok(fits[0]),
        _ => {
            let mut unranked: Vec<KernelVariant> = fits
                .iter()
                .filter(|e| e.cost(class, ask.band).is_none())
                .map(|e| e.variant)
                .collect();
            if !unranked.is_empty() {
                // No variant is listed twice: two entries of one variant that
                // both fit one ask overlap, and `check` refused that.
                unranked.sort_by_key(|v| v.id());
                return Err(none(set_aside, unranked, Vec::new()));
            }
            // Every fit has a cost here (checked just above). Order by
            // measured (time, bytes); a tie on both is not a win.
            let cost_key = |e: &Entry| {
                let c = e.cost(class, ask.band).expect("checked above");
                (c.ns_per_row, c.bytes_per_row)
            };
            fits.sort_by_key(|e| (cost_key(e), e.variant.id()));
            let best = cost_key(fits[0]);
            if cost_key(fits[1]) == best {
                let mut tied: Vec<KernelVariant> = fits
                    .iter()
                    .take_while(|e| cost_key(e) == best)
                    .map(|e| e.variant)
                    .collect();
                tied.sort_by_key(|v| v.id());
                return Err(none(set_aside, Vec::new(), tied));
            }
            Ok(fits[0])
        }
    }
}

const fn rows_overlap(a: RowSpan, b: RowSpan) -> bool {
    a.min <= b.max && b.min <= a.max
}

const fn contexts_overlap(a: ContextSpan, b: ContextSpan) -> bool {
    a.min <= b.max && b.min <= a.max
}

/// Whether a list of entries is one [`select`] can answer from without
/// ambiguity.
///
/// Refuses: an entry with no operation, no phase or no certified class; an
/// empty span; an entry that lists a weight-reading operation and reads no
/// weights, or the reverse; a family stated equal to the entry's own
/// variant, with no evidence, or to a variant no entry registers as a
/// family of its own; two entries of one variant that state two families; a
/// cost row with no ledger row, in a phase the entry does not run in, or
/// with a span outside the entry's own; two cost rows of one entry for one
/// substrate class and phase whose spans overlap (which of the two is the
/// cost would depend on their order); and two entries of one variant that
/// serve one operation in overlapping phases, rows and contexts (the tie
/// between them would have no rule).
pub fn check(registry: &[Entry]) -> Result<(), OmError> {
    let bad = |e: &Entry, what: &str| {
        OmError::Refused(format!(
            "intel.kernel.registry: {what} (variant={})",
            e.variant
        ))
    };
    for (i, e) in registry.iter().enumerate() {
        if e.operations.is_empty() {
            return Err(bad(e, "an entry implements no operation"));
        }
        if e.phases.is_empty() {
            return Err(bad(e, "an entry runs in no phase"));
        }
        if e.certified.is_empty() {
            return Err(bad(e, "an entry holds no parity receipt"));
        }
        if e.rows.min == 0 || e.rows.min > e.rows.max || e.context.min > e.context.max {
            return Err(bad(e, "an entry's row or context span is empty"));
        }
        let reads = e.weights != WeightAccept::ReadsNone;
        if e.operations.iter().any(|o| o.reads_weights() != reads) {
            return Err(bad(
                e,
                "an entry's weight acceptance disagrees with an operation it lists",
            ));
        }
        if let Family::EqualTo { variant, evidence } = e.family {
            if variant == e.variant {
                return Err(bad(
                    e,
                    "an entry's family is stated equal to its own variant",
                ));
            }
            if evidence.is_empty() {
                return Err(bad(e, "an entry's family names no evidence"));
            }
            let named = registry
                .iter()
                .any(|r| r.variant == variant && r.family == Family::Own);
            if !named {
                return Err(bad(
                    e,
                    "an entry's family names a variant no entry registers as a family of its own",
                ));
            }
        }
        for (k, c) in e.costs.iter().enumerate() {
            if c.ledger.is_empty() {
                return Err(bad(e, "a cost names no ledger row"));
            }
            if !e.phases.contains(&c.phase) {
                return Err(bad(
                    e,
                    "a cost is measured in a phase the entry does not run in",
                ));
            }
            if c.rows.min < e.rows.min
                || c.rows.max > e.rows.max
                || c.context.min < e.context.min
                || c.context.max > e.context.max
            {
                return Err(bad(e, "a cost is measured outside the entry's own spans"));
            }
            let twice = e.costs[..k].iter().any(|o| {
                o.class == c.class
                    && o.phase == c.phase
                    && rows_overlap(o.rows, c.rows)
                    && contexts_overlap(o.context, c.context)
            });
            if twice {
                return Err(bad(
                    e,
                    "two cost rows of one substrate class and phase overlap",
                ));
            }
        }
        for other in registry[..i].iter().filter(|o| o.variant == e.variant) {
            if other.family != e.family {
                return Err(bad(e, "two entries of one variant state two families"));
            }
            let overlap = other.operations.iter().any(|o| e.operations.contains(o))
                && other.phases.iter().any(|p| e.phases.contains(p))
                && rows_overlap(other.rows, e.rows)
                && contexts_overlap(other.context, e.context);
            if overlap {
                return Err(bad(e, "two entries of one variant overlap"));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- coverage

/// How the model facts say the weights `operation` reads are stored, per
/// kind of tensor (the facts carry no single answer for a checkpoint).
///
/// - An operation that reads no weights: not applicable.
/// - The weight matrices (embedding table, projections, router, experts,
///   output head): the checkpoint's stated format. `Dense` is discovery's
///   reading of every tensor of two or more dimensions; `Affine` is its
///   reading of every module that has quantization scales.
/// - A normalisation's weights: not stated. They are vectors; discovery
///   reads the element type of tensors of two or more dimensions and of
///   quantization scales and biases only, and an affine checkpoint keeps
///   them unquantized in a type no fact carries. Until discovery states it
///   (`H-DISCOVER-01`), no variant is chosen for a normalisation: a format
///   is not assumed for it.
pub fn stored_as(operation: Operation, numerics: &ModelNumerics) -> Fact<WeightFormat> {
    match operation {
        Operation::Position
        | Operation::AttentionPaged
        | Operation::AttentionSliding
        | Operation::GatedDeltaUpdate
        | Operation::Mamba2Update => Fact::NotApplicable,
        Operation::Norm => Fact::Unknown,
        Operation::Embed
        | Operation::Linear
        | Operation::MoeRoute
        | Operation::MoeExperts
        | Operation::Head => numerics.weights,
    }
}

/// One operation a model needs, and the layers that need it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Need {
    pub operation: Operation,
    /// Layers that need it, ascending. Empty for an operation only the
    /// model as a whole needs.
    pub layers: Vec<u16>,
    /// The model as a whole needs it once more (the embedding, the final
    /// normalisation, the output head).
    pub model_level: bool,
    /// How the weights it reads are stored, as far as the facts state it
    /// ([`stored_as`]).
    pub weights: Fact<WeightFormat>,
}

/// Why a model's needs cannot be read off its facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeedsRefusal {
    /// A launch names a layer in 16 bits and the model has more layers.
    TooManyLayers { layer: usize },
    /// An attention layer does not state its position scheme, so whether it
    /// needs the position transform is not known.
    PositionNotStated { layer: u16 },
}

impl NeedsRefusal {
    /// The hole behind the refusal, when there is one.
    pub const fn hole(&self) -> Option<HoleId> {
        match self {
            NeedsRefusal::TooManyLayers { .. } => None,
            NeedsRefusal::PositionNotStated { .. } => Some(HoleId::Discover01),
        }
    }
}

impl fmt::Display for NeedsRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NeedsRefusal::TooManyLayers { layer } => write!(
                f,
                "intel.kernel.needs: the model has more layers than a launch can name \
                 (layer={layer}, max={})",
                u16::MAX
            ),
            NeedsRefusal::PositionNotStated { layer } => write!(
                f,
                "intel.kernel.needs: layer {layer} does not state its position scheme, so \
                 whether it needs the position transform is not known ({})",
                HoleId::Discover01
            ),
        }
    }
}

/// The operations a model's forward pass needs (K-R7), in
/// `Operation::ALL` order, each with the format its weights are stored in.
///
/// DESIGNED decomposition, at the registry's grain: the embedding, a final
/// normalisation and the output head for the model; per layer a
/// normalisation, the mixer's projections (`linear`) with its mixer
/// operation, the position transform when the layer's scheme is rotary, and
/// the feed-forward part (`linear` when dense; router and experts when
/// sparse).
///
/// Refuses an attention layer whose position scheme is not stated: whether
/// the layer needs the position transform cannot be read off it.
pub fn needs(model: &ModelFacts) -> Result<Vec<Need>, NeedsRefusal> {
    let mut layers: BTreeMap<Operation, Vec<u16>> = BTreeMap::new();
    for (i, l) in model.layers.iter().enumerate() {
        let index = u16::try_from(i).map_err(|_| NeedsRefusal::TooManyLayers { layer: i })?;
        let mut ops: Vec<Operation> = vec![Operation::Norm];
        match l.kind {
            LayerKind::FullAttention | LayerKind::SlidingAttention => {
                ops.push(Operation::Linear);
                match l.position {
                    Fact::Known(PositionFacts::Rope(_)) => ops.push(Operation::Position),
                    Fact::Known(PositionFacts::None) => {}
                    Fact::Unknown | Fact::NotApplicable => {
                        return Err(NeedsRefusal::PositionNotStated { layer: index });
                    }
                }
                ops.push(if l.kind == LayerKind::FullAttention {
                    Operation::AttentionPaged
                } else {
                    Operation::AttentionSliding
                });
            }
            LayerKind::GatedDelta => ops.extend([Operation::Linear, Operation::GatedDeltaUpdate]),
            LayerKind::Mamba2 => ops.extend([Operation::Linear, Operation::Mamba2Update]),
            LayerKind::MlpOnly => {}
        }
        match l.ffn {
            FfnKind::None => {}
            FfnKind::Dense => ops.push(Operation::Linear),
            FfnKind::Moe => ops.extend([Operation::MoeRoute, Operation::MoeExperts]),
        }
        for o in ops {
            let list = layers.entry(o).or_default();
            if list.last() != Some(&index) {
                list.push(index);
            }
        }
    }
    let model_level = [Operation::Embed, Operation::Norm, Operation::Head];
    let mut out = Vec::new();
    for o in Operation::ALL {
        let at_model = model_level.contains(o);
        let weights = stored_as(*o, &model.numerics);
        match layers.remove(o) {
            Some(layers) => out.push(Need {
                operation: *o,
                layers,
                model_level: at_model,
                weights,
            }),
            // No layer needs it, and the model as a whole does.
            None if at_model => out.push(Need {
                operation: *o,
                layers: Vec::new(),
                model_level: true,
                weights,
            }),
            None => {}
        }
    }
    Ok(out)
}

/// One row of a model's coverage in one band.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Covered<'r> {
    pub need: Need,
    pub answer: Result<&'r Entry, NoVariant>,
}

/// For each need, the entry chosen in `band` or why there is none (K-R7).
pub fn coverage<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    needs: &[Need],
    purpose: Purpose,
    band: Band,
) -> Vec<Covered<'r>> {
    needs
        .iter()
        .map(|need| {
            let ask = Ask {
                operation: need.operation,
                band,
                purpose,
                weights: need.weights,
            };
            Covered {
                need: need.clone(),
                answer: select(registry, machine, &ask),
            }
        })
        .collect()
}

/// The entry bound to every need in `band`, or the first need, in the order
/// given, that has none. The refusal is the typed one: it keeps the band,
/// the entries set aside and the hole ([`NoVariant::hole`]); a caller that
/// must answer with an `OmError` makes `OmError::hole` of that id at its
/// own edge.
pub fn bind<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    needs: &[Need],
    purpose: Purpose,
    band: Band,
) -> Result<Vec<(Operation, &'r Entry)>, NoVariant> {
    coverage(registry, machine, needs, purpose, band)
        .into_iter()
        .map(|c| c.answer.map(|entry| (c.need.operation, entry)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::substrate::Backends;

    /// The cloud host of ledger row R-001.
    fn linux() -> Substrate {
        Substrate {
            os: Os::Linux,
            arch: Arch::X86_64,
            logical_cores: 4,
            perf_cores: None,
            memory_bytes: 16 << 30,
            page_bytes: 4096,
            backends: Backends::of(&[Backend::Reference]),
            cpu_name: None,
        }
    }

    fn on(substrate: &Substrate) -> Machine<'_> {
        Machine {
            substrate,
            accelerator: None,
        }
    }

    fn ask(operation: Operation, phase: Phase, rows: u32, context: u32) -> Ask {
        Ask {
            operation,
            band: Band::of(phase, rows, context).unwrap(),
            purpose: Purpose::Verify,
            weights: Fact::Unknown,
        }
    }

    fn shipped() -> Registry<'static> {
        Registry::shipped().unwrap()
    }

    /// The real reference attention, for the tests that are about it.
    const ATTN: &Entry = &VARIANTS[0];

    // ---------------------------------------------------------- stand-ins
    //
    // NO BUILD SHIPS what follows. `STAND` is an entry made for the tests of
    // the rule: it describes no kernel, holds no parity receipt and was
    // measured by nobody, and each of its strings says so, so that a refusal
    // printed from it cannot be read as a claim about ledger rows R-001 or
    // R-003. It borrows a variant id because the ids are a closed set of the
    // kernels in `native/`; where a test needs a second variant it borrows
    // the other id. The costs are inputs to the ranking rule.

    const NO_PARITY_RUN: &str = "none: a test stand-in, no parity run";
    const NO_TEST: &str = "none: a test stand-in, shown by no test";
    const NOBODY: &str = "none: an input to the ranking test, measured by nobody";

    const STAND: Entry = Entry {
        variant: KernelVariant::ReferenceAttention,
        family: Family::Own,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        operations: &[Operation::AttentionPaged, Operation::AttentionSliding],
        phases: &[Phase::PrefillChunk, Phase::Decode],
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        weights: WeightAccept::ReadsNone,
        elements: &[Dtype::F32],
        row_invariance: RowInvariance::Proven { evidence: NO_TEST },
        certified: &[(LINUX_X86_64, NO_PARITY_RUN), (MACOS_ARM64, NO_PARITY_RUN)],
        costs: &[],
    };

    const SMALL: RowSpan = RowSpan { min: 1, max: 32 };

    const fn cost(phase: Phase, rows: RowSpan, ns_per_row: u64, bytes_per_row: u64) -> Cost {
        Cost {
            class: LINUX_X86_64,
            phase,
            rows,
            context: ContextSpan::ANY,
            ns_per_row,
            bytes_per_row,
            ledger: NOBODY,
        }
    }

    fn narrowed(rows: RowSpan, context: ContextSpan) -> Entry {
        Entry {
            rows,
            context,
            ..STAND
        }
    }

    /// Two stand-ins that both fit paged attention on rows 1..=32: one for
    /// all rows and one, under the other id, for small passes.
    fn two(wide: &'static [Cost], small: &'static [Cost]) -> [Entry; 2] {
        [
            Entry {
                costs: wide,
                ..STAND
            },
            Entry {
                variant: KernelVariant::ReferencePosition,
                operations: &[Operation::AttentionPaged],
                rows: SMALL,
                costs: small,
                ..STAND
            },
        ]
    }

    fn chosen(entries: &[Entry], s: &Substrate, a: &Ask) -> Result<KernelVariant, NoVariant> {
        select(&Registry::new(entries).unwrap(), &on(s), a).map(|e| e.variant)
    }

    // ------------------------------------------------- the shipped registry

    #[test]
    fn the_shipped_registry_is_well_formed_and_holds_no_throughput_variant() {
        check(VARIANTS).unwrap();
        assert_eq!(shipped().entries(), VARIANTS);
        assert!(VARIANTS.iter().all(|e| e.class == KernelClass::Oracle));
        // One row per variant the IR names, and no other; each its own family.
        let mut named: Vec<_> = VARIANTS.iter().map(|e| e.variant).collect();
        named.sort();
        assert_eq!(named, KernelVariant::ALL);
        assert!(VARIANTS.iter().all(|e| e.family_name() == e.variant));
        // No cost is in the ledger, so none is recorded.
        assert!(VARIANTS.iter().all(|e| e.costs.is_empty()));
    }

    #[test]
    fn the_reference_attention_answers_prefill_and_decode_in_every_band_probed() {
        let s = linux();
        for op in [Operation::AttentionPaged, Operation::AttentionSliding] {
            for phase in [Phase::PrefillChunk, Phase::Decode] {
                for rows in [1, 2, 16, 32, 33, 512, 4096] {
                    for ctx in [0, 1, 16, 8192, 32768, 262_144] {
                        let got = select(&shipped(), &on(&s), &ask(op, phase, rows, ctx)).unwrap();
                        assert_eq!(got.variant, KernelVariant::ReferenceAttention);
                    }
                }
            }
        }
    }

    #[test]
    fn an_operation_with_no_entry_is_refused_naming_the_band_and_the_hole() {
        let s = linux();
        let e = select(
            &shipped(),
            &on(&s),
            &ask(Operation::Linear, Phase::Decode, 1, 8192),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for linear in band [decode rows=1 \
             context=4097..=8192 id=0x604d] (hole=H-KERNEL-01, registered for the operation: none)"
        );
    }

    #[test]
    fn a_verify_pass_is_refused_because_the_oracle_runs_no_drafts() {
        let s = linux();
        let e = select(
            &shipped(),
            &on(&s),
            &ask(Operation::AttentionPaged, Phase::Verify, 2, 100),
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for attention_paged in band [verify rows=2 \
             context=65..=128 id=0x7087] (hole=H-KERNEL-01, reference-attention: it does not run \
             in the verify phase)"
        );
    }

    #[test]
    fn serving_is_refused_because_no_throughput_variant_exists() {
        let s = linux();
        let mut a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        a.purpose = Purpose::Serve;
        let e = select(&shipped(), &on(&s), &a).unwrap_err();
        assert_eq!(
            e.to_string(),
            "intel.kernel: no throughput variant for attention_paged in band [decode rows=1 \
             context=65..=128 id=0x6047] (hole=H-KERNEL-01, reference-attention: it is of class \
             oracle, and the purpose needs class throughput)"
        );
    }

    #[test]
    fn each_machine_condition_is_refused_by_its_own_name() {
        let a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        // The backend is not in the build.
        let mut s = linux();
        s.backends = Backends::of(&[Backend::Mlx]);
        assert_eq!(
            ATTN.fit(&on(&s), &a),
            Err(Unfit::BackendNotCompiled(Backend::Reference))
        );
        // No parity receipt for Linux on arm64: the parity script never ran there.
        let mut s = linux();
        s.arch = Arch::Arm64;
        let class = SubstrateClass::of(&s);
        assert_eq!(ATTN.fit(&on(&s), &a), Err(Unfit::NotCertified(class)));
        assert_eq!(
            Unfit::NotCertified(class).to_string(),
            "it holds no parity receipt for substrate class linux/arm64"
        );
    }

    // --------------------------------------------------- the rule's conditions

    #[test]
    fn an_entry_serves_a_band_only_when_its_spans_hold_all_of_it() {
        let s = linux();
        let reg = [narrowed(
            RowSpan { min: 1, max: 48 },
            ContextSpan {
                min: 0,
                max: 10_000,
            },
        )];
        let reg = Registry::new(&reg).unwrap();
        let op = Operation::AttentionPaged;
        // Rows 33..=64 is one band; serving up to 48 does not hold it, so
        // 40 rows is refused although 40 <= 48: two requests in one band
        // must get one answer.
        assert!(select(&reg, &on(&s), &ask(op, Phase::PrefillChunk, 32, 100)).is_ok());
        let e = select(&reg, &on(&s), &ask(op, Phase::PrefillChunk, 40, 100)).unwrap_err();
        assert_eq!(
            e.set_aside,
            vec![(
                KernelVariant::ReferenceAttention,
                Unfit::Rows {
                    serves: RowSpan { min: 1, max: 48 }
                }
            )]
        );
        // The same for the context octave 8193..=16384.
        assert!(select(&reg, &on(&s), &ask(op, Phase::Decode, 1, 8192)).is_ok());
        let e = select(&reg, &on(&s), &ask(op, Phase::Decode, 1, 9000)).unwrap_err();
        assert_eq!(
            e.set_aside[0].1,
            Unfit::Context {
                serves: ContextSpan {
                    min: 0,
                    max: 10_000
                }
            }
        );
    }

    #[test]
    fn an_entry_not_shown_row_invariant_serves_prefill_and_wide_decode_only() {
        let s = linux();
        let reg = [Entry {
            phases: Phase::ALL,
            row_invariance: RowInvariance::NotShown,
            ..STAND
        }];
        let op = Operation::AttentionPaged;
        for rows in [1, 2, 32] {
            let e = chosen(&reg, &s, &ask(op, Phase::Decode, rows, 100)).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::NotRowInvariant);
        }
        // K-R2 binds decode up to 32 rows and no prefill band.
        assert!(chosen(&reg, &s, &ask(op, Phase::Decode, 33, 100)).is_ok());
        assert!(chosen(&reg, &s, &ask(op, Phase::PrefillChunk, 1, 100)).is_ok());
        // A verify pass stands for one-row decode steps, so it is refused at
        // every width, above 32 rows as below.
        for rows in [2, 32, 33, 34, 64, 600] {
            let e = chosen(&reg, &s, &ask(op, Phase::Verify, rows, 100)).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::NotRowInvariant, "rows={rows}");
            assert_eq!(e.hole(), HoleId::Kernel01);
        }
        assert_eq!(
            Unfit::NotRowInvariant.to_string(),
            "it is not shown to be row-invariant, which a decode pass of at most 32 rows and \
             every verify pass require (K-R2)"
        );
        // The same entry shown row-invariant serves them.
        let proven = [Entry {
            phases: Phase::ALL,
            ..STAND
        }];
        for rows in [2, 34, 600] {
            assert!(chosen(&proven, &s, &ask(op, Phase::Verify, rows, 100)).is_ok());
        }
    }

    #[test]
    fn an_accelerator_entry_needs_the_device_in_the_hardware_record() {
        use om_ir::substrate::AcceleratorKind;
        let s = linux();
        let reg = [Entry {
            device: Device::Accelerator(AcceleratorKind::Metal),
            ..STAND
        }];
        let reg = Registry::new(&reg).unwrap();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        let e = select(&reg, &on(&s), &a).unwrap_err();
        assert_eq!(
            e.set_aside[0].1.to_string(),
            "it runs on device metal and the hardware record holds none"
        );
        // The record the M1 measured (ledger row R-006).
        let metal = Accelerator {
            kind: AcceleratorKind::Metal,
            unified_memory: true,
            working_set_bytes: Some(5_726_633_984),
            max_buffer_bytes: Some(4_294_967_296),
            name: None,
        };
        let with = Machine {
            substrate: &s,
            accelerator: Some(&metal),
        };
        assert!(select(&reg, &with, &a).is_ok());
    }

    #[test]
    fn a_weight_reading_operation_needs_a_stated_format_the_entry_reads_exactly() {
        let s = linux();
        let reg = [Entry {
            operations: &[Operation::Linear],
            weights: WeightAccept::Affine {
                bits: 8,
                group_size: 64,
                scale: Dtype::F16,
                bias: Dtype::F16,
            },
            ..STAND
        }];
        let mut a = ask(Operation::Linear, Phase::Decode, 1, 100);
        // No format stated: the entry is there, and the fact is what is
        // missing, so the hole is discovery's and not the kernel's.
        let e = chosen(&reg, &s, &a).unwrap_err();
        assert_eq!(e.set_aside[0].1, Unfit::WeightsUnknown);
        assert_eq!(e.hole(), HoleId::Discover01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for linear in band [decode rows=1 context=65..=128 \
             id=0x6047] (hole=H-DISCOVER-01, reference-attention: the model facts state no \
             format for the weights this operation reads (H-DISCOVER-01))"
        );
        a.weights = Fact::NotApplicable;
        assert_eq!(
            chosen(&reg, &s, &a).unwrap_err().set_aside[0].1,
            Unfit::WeightsUnknown
        );
        let stored = |bits, group_size, scale, bias| {
            Fact::Known(WeightFormat::Affine {
                bits,
                group_size,
                scale,
                bias,
            })
        };
        // Each part of the format is the entry's or the entry does not read it.
        for other in [
            stored(4, 64, Dtype::F16, Dtype::F16),
            stored(8, 32, Dtype::F16, Dtype::F16),
            stored(8, 64, Dtype::F32, Dtype::F16),
            stored(8, 64, Dtype::F16, Dtype::F32),
            Fact::Known(WeightFormat::Dense(Dtype::F16)),
        ] {
            a.weights = other;
            let e = chosen(&reg, &s, &a).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::Weights, "{other:?}");
            assert_eq!(e.hole(), HoleId::Kernel01);
        }
        a.weights = stored(8, 64, Dtype::F16, Dtype::F16);
        assert!(chosen(&reg, &s, &a).is_ok());
    }

    // ------------------------------------------------------------- ranking

    #[test]
    fn several_fits_are_ranked_by_measured_cost_and_never_by_position() {
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE_SLOW: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        static SMALL_FAST: [Cost; 1] = [cost(Phase::Decode, SMALL, 400, 10)];
        let reg = two(&WIDE_SLOW, &SMALL_FAST);
        assert_eq!(chosen(&reg, &s, &a), Ok(KernelVariant::ReferencePosition));
        // Outside the small entry's rows only the wide one fits: no ranking,
        // so no cost is asked for (the wide one has none for prefill).
        let wide = ask(Operation::AttentionPaged, Phase::PrefillChunk, 100, 100);
        assert_eq!(
            chosen(&reg, &s, &wide),
            Ok(KernelVariant::ReferenceAttention)
        );
        // Time decides before bytes: the faster entry wins although it reads
        // more.
        static FAST_HEAVY: [Cost; 1] = [cost(Phase::Decode, SMALL, 400, 500)];
        assert_eq!(
            chosen(&two(&WIDE_SLOW, &FAST_HEAVY), &s, &a),
            Ok(KernelVariant::ReferencePosition)
        );
        // Equal time: fewer bytes wins.
        static T900_B5: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 5)];
        assert_eq!(
            chosen(&two(&WIDE_SLOW, &T900_B5), &s, &a),
            Ok(KernelVariant::ReferencePosition)
        );
        static T900_B20: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 20)];
        assert_eq!(
            chosen(&two(&WIDE_SLOW, &T900_B20), &s, &a),
            Ok(KernelVariant::ReferenceAttention)
        );
    }

    #[test]
    fn equal_cost_tie_is_refused_with_calibration_hole_in_any_order() {
        // A tie on both measured time and bytes per row is not a win: both
        // registry orders refuse with H-CALIB-01 and name the tied variants.
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        static SAME: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 10)];
        let [attention, position] = two(&WIDE, &SAME);
        assert!(attention.variant.id() < position.variant.id());
        let first = chosen(&[attention, position], &s, &a).unwrap_err();
        let second = chosen(&[position, attention], &s, &a).unwrap_err();
        assert_eq!(first, second);
        assert_eq!(first.hole(), HoleId::Calib01);
        assert_eq!(
            first.tied,
            vec![
                KernelVariant::ReferenceAttention,
                KernelVariant::ReferencePosition
            ]
        );
        assert_eq!(
            first.to_string(),
            "intel.kernel: several oracle variants fit attention_paged in band [decode rows=8 \
             context=65..=128 id=0x6207] and tied on measured cost (hole=H-CALIB-01, \
             class=linux/x86_64, tied: reference-attention, reference-position)"
        );
    }

    #[test]
    fn a_cost_ranks_only_the_phase_it_was_measured_in() {
        let s = linux();
        // Both measured in prefill chunks, over rows and contexts that hold
        // the decode band too.
        static WIDE: [Cost; 1] = [cost(Phase::PrefillChunk, RowSpan::ANY, 900, 10)];
        static SMALL_FAST: [Cost; 1] = [cost(Phase::PrefillChunk, SMALL, 400, 10)];
        let reg = two(&WIDE, &SMALL_FAST);
        let prefill = ask(Operation::AttentionPaged, Phase::PrefillChunk, 8, 100);
        assert_eq!(
            chosen(&reg, &s, &prefill),
            Ok(KernelVariant::ReferencePosition)
        );
        // In decode neither has a cost: the prefill figures decide nothing.
        let decode = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        let e = chosen(&reg, &s, &decode).unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(
            e.unranked,
            vec![
                KernelVariant::ReferenceAttention,
                KernelVariant::ReferencePosition
            ]
        );
        // One of the two measured in decode is still not a ranking.
        static SMALL_DECODE: [Cost; 1] = [cost(Phase::Decode, SMALL, 400, 10)];
        let e = chosen(&two(&WIDE, &SMALL_DECODE), &s, &decode).unwrap_err();
        assert_eq!(e.unranked, vec![KernelVariant::ReferenceAttention]);
        assert_eq!(
            SMALL_DECODE[0].phase,
            Phase::Decode,
            "the cost row carries its phase"
        );
    }

    #[test]
    fn a_cost_ranks_only_the_rows_and_contexts_its_spans_hold() {
        let s = linux();
        static WIDE: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        // Cost covers rows 1..=4 only; asking at 8 rows must treat it as unranked.
        static TINY_ROWS: [Cost; 1] = [cost(Phase::Decode, RowSpan { min: 1, max: 4 }, 100, 1)];
        let e = chosen(
            &two(&WIDE, &TINY_ROWS),
            &s,
            &ask(Operation::AttentionPaged, Phase::Decode, 8, 100),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(e.unranked, vec![KernelVariant::ReferencePosition]);
        // Cost covers context 0..=1024 only; asking at 5000 tokens must treat it as unranked.
        static SHORT_CTX: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            phase: Phase::Decode,
            rows: SMALL,
            context: ContextSpan { min: 0, max: 1024 },
            ns_per_row: 100,
            bytes_per_row: 1,
            ledger: "NO BUILD SHIPS: test stand-in short-context cost",
        }];
        let e = chosen(
            &two(&WIDE, &SHORT_CTX),
            &s,
            &ask(Operation::AttentionPaged, Phase::Decode, 8, 5000),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(e.unranked, vec![KernelVariant::ReferencePosition]);
    }

    #[test]
    fn several_fits_with_one_unmeasured_are_refused_naming_it_and_the_calibration_hole() {
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        static SMALL_COST: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 10)];
        let e = chosen(&two(&WIDE, &[]), &s, &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: several oracle variants fit attention_paged in band [decode rows=8 \
             context=65..=128 id=0x6207] and cannot be ranked (hole=H-CALIB-01, \
             class=linux/x86_64, no measured cost for: reference-position)"
        );
        // A cost measured on another substrate class is not a cost here. The
        // unranked variants are listed by id whatever the registry's order.
        let mut mac = linux();
        mac.os = Os::Macos;
        mac.arch = Arch::Arm64;
        let [attention, position] = two(&WIDE, &SMALL_COST);
        for reg in [[attention, position], [position, attention]] {
            let e = chosen(&reg, &mac, &a).unwrap_err();
            assert_eq!(
                e.unranked,
                vec![
                    KernelVariant::ReferenceAttention,
                    KernelVariant::ReferencePosition
                ],
                "{:?}",
                reg.map(|e| e.variant)
            );
            assert_eq!(
                e.to_string(),
                "intel.kernel: several oracle variants fit attention_paged in band [decode \
                 rows=8 context=65..=128 id=0x6207] and cannot be ranked (hole=H-CALIB-01, \
                 class=macos/arm64, no measured cost for: reference-attention, \
                 reference-position)"
            );
        }
    }

    /// Every ordering of `items` (Heap's algorithm).
    fn orderings<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
        fn go<T: Clone>(k: usize, a: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
            if k <= 1 {
                out.push(a.clone());
                return;
            }
            for i in 0..k {
                go(k - 1, a, out);
                a.swap(if k.is_multiple_of(2) { i } else { 0 }, k - 1);
            }
        }
        let mut out = Vec::new();
        go(items.len(), &mut items.to_vec(), &mut out);
        out
    }

    #[test]
    fn the_choice_does_not_depend_on_registry_order_or_on_being_asked_again() {
        let s = linux();
        static FAST: [Cost; 2] = [
            cost(Phase::PrefillChunk, SMALL, 400, 10),
            cost(Phase::Decode, SMALL, 400, 10),
        ];
        // Measured in decode only, so that the prefill bands where both fit
        // are refused for calibration and the decode bands are ranked.
        static SLOW: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        // Five entries that pass `check`: two ranked ones for paged
        // attention, the shipped position entry, one for sliding attention
        // that never fits a small decode pass (not row-invariant, decode
        // only) and one for sliding attention on long prefill contexts only.
        let reg = vec![
            Entry {
                operations: &[Operation::AttentionPaged],
                costs: &SLOW,
                ..STAND
            },
            Entry {
                variant: KernelVariant::ReferencePosition,
                operations: &[Operation::AttentionPaged],
                rows: SMALL,
                costs: &FAST,
                ..STAND
            },
            VARIANTS[1],
            Entry {
                operations: &[Operation::AttentionSliding],
                phases: &[Phase::Decode],
                rows: SMALL,
                row_invariance: RowInvariance::NotShown,
                ..STAND
            },
            Entry {
                operations: &[Operation::AttentionSliding],
                phases: &[Phase::PrefillChunk],
                context: ContextSpan {
                    min: 4097,
                    max: u32::MAX,
                },
                ..STAND
            },
        ];
        let mut asks = Vec::new();
        for op in Operation::ALL {
            for phase in Phase::ALL {
                for rows in [1, 8, 32, 33, 600] {
                    for ctx in [1, 100, 5000, 40_000] {
                        asks.push(ask(*op, *phase, rows, ctx));
                    }
                }
            }
        }
        let answer = |reg: &[Entry], a: &Ask| {
            select(&Registry::new(reg).unwrap(), &on(&s), a).map(|e| (e.variant, e.rows, e.context))
        };
        let first: Vec<_> = asks.iter().map(|a| answer(&reg, a)).collect();
        // Some asks are answered and some are refused, for each of the holes.
        assert!(first.iter().any(|r| r.is_ok()));
        for hole in [HoleId::Kernel01, HoleId::Calib01] {
            assert!(
                first
                    .iter()
                    .any(|r| matches!(r, Err(n) if n.hole() == hole)),
                "{hole}"
            );
        }
        let all = orderings(&reg);
        assert_eq!(all.len(), 120);
        for shuffled in &all {
            for (a, expected) in asks.iter().zip(&first) {
                assert_eq!(&answer(shuffled, a), expected, "{a:?}");
                assert_eq!(&answer(shuffled, a), expected, "asked twice: {a:?}");
            }
        }
    }

    // ------------------------------------------------------- the registry check

    fn refused(entries: &[Entry]) -> String {
        let text = check(entries).unwrap_err().to_string();
        // What `check` refuses cannot be made a registry, so it cannot reach
        // `select`: that is select's precondition, held by the type.
        assert_eq!(Registry::new(entries).unwrap_err().to_string(), text);
        text
    }

    #[test]
    fn a_list_select_would_answer_from_by_position_cannot_be_made_a_registry() {
        // The reviewer's case: one variant twice with overlapping spans and
        // nothing to rank them by. Given to an unchecked choice, the order of
        // the two would pick which entry (and so which spans) comes back.
        let small = narrowed(SMALL, ContextSpan::ANY);
        for entries in [[small, STAND], [STAND, small]] {
            assert_eq!(
                refused(&entries),
                "intel.kernel.registry: two entries of one variant overlap \
                 (variant=reference-attention)"
            );
        }
        // The same variant in two disjoint row spans is two claims, not a
        // tie: each band has one of them, in either order.
        let wide = narrowed(
            RowSpan {
                min: 33,
                max: u32::MAX,
            },
            ContextSpan::ANY,
        );
        let s = linux();
        for entries in [[small, wide], [wide, small]] {
            let reg = Registry::new(&entries).unwrap();
            let got = |rows| {
                select(
                    &reg,
                    &on(&s),
                    &ask(Operation::AttentionPaged, Phase::PrefillChunk, rows, 100),
                )
                .map(|e| e.rows)
            };
            assert_eq!(got(8), Ok(SMALL));
            assert_eq!(got(40), Ok(wide.rows));
        }
    }

    #[test]
    fn overlapping_cost_rows_of_one_class_and_phase_are_refused() {
        // The reviewer's case: [100 ns, 1000 ns] over one span. Which is the
        // cost would depend on which comes first, in either order.
        static BOTH: [Cost; 2] = [
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
            cost(Phase::Decode, SMALL, 1000, 10),
        ];
        static BOTH_REVERSED: [Cost; 2] = [
            cost(Phase::Decode, SMALL, 1000, 10),
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
        ];
        for costs in [&BOTH, &BOTH_REVERSED] {
            assert_eq!(
                refused(&[Entry { costs, ..STAND }]),
                "intel.kernel.registry: two cost rows of one substrate class and phase overlap \
                 (variant=reference-attention)"
            );
        }
        // Not an overlap: another phase, another class, disjoint rows, or
        // disjoint contexts.
        static PHASES: [Cost; 2] = [
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
            cost(Phase::PrefillChunk, RowSpan::ANY, 1000, 10),
        ];
        static CLASSES: [Cost; 2] = [
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
            Cost {
                class: MACOS_ARM64,
                ..cost(Phase::Decode, RowSpan::ANY, 1000, 10)
            },
        ];
        static ROWS: [Cost; 2] = [
            cost(Phase::Decode, SMALL, 100, 10),
            cost(
                Phase::Decode,
                RowSpan {
                    min: 33,
                    max: u32::MAX,
                },
                1000,
                10,
            ),
        ];
        static CONTEXTS: [Cost; 2] = [
            Cost {
                context: ContextSpan { min: 0, max: 4096 },
                ..cost(Phase::Decode, RowSpan::ANY, 100, 10)
            },
            Cost {
                context: ContextSpan {
                    min: 4097,
                    max: u32::MAX,
                },
                ..cost(Phase::Decode, RowSpan::ANY, 1000, 10)
            },
        ];
        let cases: [&'static [Cost]; 4] = [&PHASES, &CLASSES, &ROWS, &CONTEXTS];
        for costs in cases {
            check(&[Entry { costs, ..STAND }]).unwrap();
        }
    }

    #[test]
    fn a_malformed_entry_is_refused_by_what_is_wrong() {
        static NO_LEDGER: [Cost; 1] = [Cost {
            ledger: "",
            ..cost(Phase::Decode, RowSpan::ANY, 1, 1)
        }];
        static VERIFY_COST: [Cost; 1] = [cost(Phase::Verify, RowSpan::ANY, 1, 1)];
        let cases: [(Entry, &str); 7] = [
            (
                Entry {
                    operations: &[],
                    ..STAND
                },
                "an entry implements no operation",
            ),
            (
                Entry {
                    phases: &[],
                    ..STAND
                },
                "an entry runs in no phase",
            ),
            (
                Entry {
                    certified: &[],
                    ..STAND
                },
                "an entry holds no parity receipt",
            ),
            (
                narrowed(RowSpan { min: 0, max: 4 }, ContextSpan::ANY),
                "an entry's row or context span is empty",
            ),
            (
                Entry {
                    operations: &[Operation::Linear],
                    ..STAND
                },
                "an entry's weight acceptance disagrees with an operation it lists",
            ),
            (
                Entry {
                    costs: &NO_LEDGER,
                    ..STAND
                },
                "a cost names no ledger row",
            ),
            (
                // STAND runs in prefill and decode, not in verify.
                Entry {
                    costs: &VERIFY_COST,
                    ..STAND
                },
                "a cost is measured in a phase the entry does not run in",
            ),
        ];
        for (entry, what) in cases {
            assert_eq!(
                refused(&[entry]),
                format!("intel.kernel.registry: {what} (variant=reference-attention)")
            );
        }
    }

    #[test]
    fn a_cost_measured_outside_the_entrys_own_rows_or_contexts_is_refused() {
        const OUTSIDE: &str = "intel.kernel.registry: a cost is measured outside the entry's own \
                               spans (variant=reference-attention)";
        // Each of the four edges on its own: rows above, rows below, context
        // above, context below. The other three edges are inside, so each
        // comparison is the only one that can refuse its row.
        const fn spans(rows: RowSpan, context: ContextSpan) -> [Cost; 1] {
            [Cost {
                context,
                ..cost(Phase::Decode, rows, 1, 1)
            }]
        }
        const ROWS: RowSpan = RowSpan { min: 4, max: 32 };
        const CONTEXT: ContextSpan = ContextSpan {
            min: 100,
            max: 8192,
        };
        static ROWS_ABOVE: [Cost; 1] = spans(RowSpan { min: 4, max: 33 }, CONTEXT);
        static ROWS_BELOW: [Cost; 1] = spans(RowSpan { min: 3, max: 32 }, CONTEXT);
        static CONTEXT_ABOVE: [Cost; 1] = spans(
            ROWS,
            ContextSpan {
                min: 100,
                max: 8193,
            },
        );
        static CONTEXT_BELOW: [Cost; 1] = spans(ROWS, ContextSpan { min: 99, max: 8192 });
        static INSIDE: [Cost; 1] = spans(ROWS, CONTEXT);
        let entry = |costs| Entry {
            costs,
            ..narrowed(ROWS, CONTEXT)
        };
        check(&[entry(&INSIDE)]).unwrap();
        let outside: [&'static [Cost]; 4] =
            [&ROWS_ABOVE, &ROWS_BELOW, &CONTEXT_ABOVE, &CONTEXT_BELOW];
        for costs in outside {
            assert_eq!(refused(&[entry(costs)]), OUTSIDE, "{costs:?}");
        }
    }

    #[test]
    fn a_family_must_name_another_registered_variant_with_evidence_and_one_per_variant() {
        let equal = |variant, evidence| Entry {
            variant: KernelVariant::ReferencePosition,
            operations: &[Operation::AttentionPaged],
            phases: &[Phase::Verify],
            family: Family::EqualTo { variant, evidence },
            ..STAND
        };
        let good = equal(KernelVariant::ReferenceAttention, NO_TEST);
        check(&[STAND, good]).unwrap();
        assert_eq!(good.family_name(), KernelVariant::ReferenceAttention);
        assert_eq!(STAND.family_name(), KernelVariant::ReferenceAttention);
        assert_eq!(
            refused(&[STAND, equal(KernelVariant::ReferencePosition, NO_TEST)]),
            "intel.kernel.registry: an entry's family is stated equal to its own variant \
             (variant=reference-position)"
        );
        assert_eq!(
            refused(&[STAND, equal(KernelVariant::ReferenceAttention, "")]),
            "intel.kernel.registry: an entry's family names no evidence \
             (variant=reference-position)"
        );
        // The named variant is not registered at all.
        assert_eq!(
            refused(&[good]),
            "intel.kernel.registry: an entry's family names a variant no entry registers as a \
             family of its own (variant=reference-position)"
        );
        // One variant, two entries, two families.
        let own = Entry {
            variant: KernelVariant::ReferencePosition,
            operations: &[Operation::Position],
            ..STAND
        };
        for entries in [[STAND, good, own], [STAND, own, good]] {
            assert_eq!(
                refused(&entries),
                "intel.kernel.registry: two entries of one variant state two families \
                 (variant=reference-position)"
            );
        }
    }

    #[test]
    fn a_family_is_named_in_one_step_and_never_through_another_equal_to() {
        // `family_name` is read in one step, so the variant an entry names
        // must itself be a family of its own. With the two variants there
        // are, the shortest chain is the one that closes on itself: each is
        // stated equal to the other and neither is a family. A longer chain
        // (A equal to B, B equal to C) breaks the same rule at A.
        let attention = Entry {
            family: Family::EqualTo {
                variant: KernelVariant::ReferencePosition,
                evidence: NO_TEST,
            },
            ..STAND
        };
        let position = Entry {
            variant: KernelVariant::ReferencePosition,
            operations: &[Operation::Position],
            family: Family::EqualTo {
                variant: KernelVariant::ReferenceAttention,
                evidence: NO_TEST,
            },
            ..STAND
        };
        // Each names a registered variant, with evidence, and not itself:
        // only the "of its own" part of the rule can refuse these.
        assert_eq!(
            refused(&[attention, position]),
            "intel.kernel.registry: an entry's family names a variant no entry registers as a \
             family of its own (variant=reference-attention)"
        );
        assert_eq!(
            refused(&[position, attention]),
            "intel.kernel.registry: an entry's family names a variant no entry registers as a \
             family of its own (variant=reference-position)"
        );
        // One end made a family of its own and the same pair is a registry.
        let own = Entry {
            family: Family::Own,
            ..position
        };
        check(&[attention, own]).unwrap();
        assert_eq!(attention.family_name(), own.family_name());
    }

    // ------------------------------------------------------ weights per tensor

    #[test]
    fn the_stored_format_is_read_per_kind_of_tensor_and_never_assumed_for_a_norm() {
        let q8 = WeightFormat::Affine {
            bits: 8,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        };
        for stated in [
            Fact::Known(q8),
            Fact::Known(WeightFormat::Dense(Dtype::Bf16)),
            Fact::Unknown,
        ] {
            let numerics = ModelNumerics {
                weights: stated,
                ..ModelNumerics::UNKNOWN
            };
            for op in Operation::ALL {
                let expected = match op {
                    // A vector the facts carry no element type for, in a
                    // quantized checkpoint as in a dense one.
                    Operation::Norm => Fact::Unknown,
                    o if o.reads_weights() => stated,
                    _ => Fact::NotApplicable,
                };
                assert_eq!(stored_as(*op, &numerics), expected, "{op} {stated:?}");
            }
        }
    }
}
