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
//! 6. are row-invariant by a named test, when the band is a decode or
//!    verify pass of at most 32 rows (K-R2).
//!
//! No entry left: the answer is [`NoVariant`], which names the operation,
//! the band, hole `H-KERNEL-01` and why each registered entry for the
//! operation was set aside (K-R6). There is no generic kernel to fall into.
//!
//! One entry left: it is chosen.
//!
//! Several left: the one with the lowest measured cost for this substrate
//! class in this band is chosen (time per row, then bytes read per row,
//! then the lower variant id). An entry among them with no measured cost
//! there cannot be ranked, and the answer is [`NoVariant`] naming hole
//! `H-CALIB-01` and the unmeasured entries: a variant is kept only where it
//! is measured to win, and an unmeasured one is not assumed to.
//!
//! The answer does not depend on the order of the registry (tested over
//! every ordering), on the clock, or on any shape beyond the band.

use crate::registry::{KernelClass, KernelSetId, SubstrateClass};
use crate::resolve::Purpose;
use om_ir::core::{Fact, Phase};
use om_ir::kernel::{
    Band, ContextSpan, Device, KernelVariant, Operation, RowInvariance, RowSpan, WeightAccept,
};
use om_ir::model::{Dtype, FfnKind, LayerKind, ModelFacts, PositionFacts, WeightFormat};
use om_ir::substrate::{Accelerator, Arch, Backend, Os, Substrate};
use om_ir::{HoleId, OmError};
use std::collections::BTreeMap;
use std::fmt;

/// A measured cost of one entry on one substrate class (K-R1). Every row
/// names the §9 ledger row it was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub class: SubstrateClass,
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
    /// The kernel set the variant belongs to.
    pub set: KernelSetId,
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
        set: KernelSetId::ReferenceOracle,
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
        set: KernelSetId::ReferenceOracle,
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
    /// How the checkpoint stores its weights. Read only for an operation
    /// that reads weights.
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
    /// The checkpoint's weight format is not one the entry reads.
    Weights,
    /// The operation reads weights and the model facts state no format
    /// (no weight file was read).
    WeightsUnknown,
    /// K-R2: the band is a decode or verify pass of at most 32 rows and the
    /// entry is not shown to be row-invariant.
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
                "the model facts state no weight format, which this operation reads ({})",
                HoleId::Discover01
            ),
            Unfit::NotRowInvariant => f.write_str(
                "it is not shown to be row-invariant, which a decode or verify pass of at most \
                 32 rows requires (K-R2)",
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
    /// The cost measured for `class` that holds `band`, if one is recorded.
    pub fn cost(&self, class: SubstrateClass, band: Band) -> Option<&Cost> {
        self.costs.iter().find(|c| {
            c.class == class && c.rows.holds(band.rows()) && c.context.holds(band.context())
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
    /// Entries that fit and could not be ranked: at least two fit, and
    /// these have no measured cost for this substrate class in this band.
    pub unranked: Vec<KernelVariant>,
    /// The substrate class the ask was made for.
    pub class: SubstrateClass,
}

impl NoVariant {
    /// `H-CALIB-01` when entries fit and could not be ranked; else
    /// `H-KERNEL-01`.
    pub fn hole(&self) -> HoleId {
        if self.unranked.is_empty() {
            HoleId::Kernel01
        } else {
            HoleId::Calib01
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

impl From<NoVariant> for OmError {
    fn from(n: NoVariant) -> OmError {
        OmError::Refused(n.to_string())
    }
}

/// The module's rule. See the module text.
pub fn select<'r>(
    registry: &'r [Entry],
    machine: &Machine<'_>,
    ask: &Ask,
) -> Result<&'r Entry, NoVariant> {
    let class = SubstrateClass::of(machine.substrate);
    let mut fits: Vec<&Entry> = Vec::new();
    let mut set_aside: Vec<(KernelVariant, Unfit)> = Vec::new();
    for entry in registry
        .iter()
        .filter(|e| e.operations.contains(&ask.operation))
    {
        match entry.fit(machine, ask) {
            Ok(()) => fits.push(entry),
            Err(why) => set_aside.push((entry.variant, why)),
        }
    }
    set_aside.sort_by_key(|(v, why)| (v.id(), *why));
    let none = |set_aside, unranked| NoVariant {
        operation: ask.operation,
        band: ask.band,
        purpose: ask.purpose,
        set_aside,
        unranked,
        class,
    };
    match fits.len() {
        0 => Err(none(set_aside, Vec::new())),
        1 => Ok(fits[0]),
        _ => {
            let mut unranked: Vec<KernelVariant> = fits
                .iter()
                .filter(|e| e.cost(class, ask.band).is_none())
                .map(|e| e.variant)
                .collect();
            if !unranked.is_empty() {
                unranked.sort_by_key(|v| v.id());
                unranked.dedup();
                return Err(none(set_aside, unranked));
            }
            // Every fit has a cost here (checked just above), so the key's
            // first part is `Some` for all and orders by time, then bytes.
            fits.sort_by_key(|e| {
                let c = e.cost(class, ask.band);
                (c.map(|c| (c.ns_per_row, c.bytes_per_row)), e.variant.id())
            });
            Ok(fits[0])
        }
    }
}

/// Whether a registry is one [`select`] can answer from without ambiguity.
///
/// Refuses: an entry with no operation, no phase or no certified class; an
/// empty span; an entry that lists a weight-reading operation and reads no
/// weights, or the reverse; a cost row with no ledger row or with a span
/// outside the entry's own; and two entries of one variant that serve one
/// operation in overlapping phases, rows and contexts (the tie between them
/// would have no rule).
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
        for c in e.costs {
            if c.ledger.is_empty() {
                return Err(bad(e, "a cost names no ledger row"));
            }
            if c.rows.min < e.rows.min
                || c.rows.max > e.rows.max
                || c.context.min < e.context.min
                || c.context.max > e.context.max
            {
                return Err(bad(e, "a cost is measured outside the entry's own spans"));
            }
        }
        for other in &registry[..i] {
            let overlap = other.variant == e.variant
                && other.operations.iter().any(|o| e.operations.contains(o))
                && other.phases.iter().any(|p| e.phases.contains(p))
                && other.rows.min <= e.rows.max
                && e.rows.min <= other.rows.max
                && other.context.min <= e.context.max
                && e.context.min <= other.context.max;
            if overlap {
                return Err(bad(e, "two entries of one variant overlap"));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- coverage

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
}

/// The operations a model's forward pass needs (K-R7), in
/// `Operation::ALL` order.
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
pub fn needs(model: &ModelFacts) -> Result<Vec<Need>, OmError> {
    let mut layers: BTreeMap<Operation, Vec<u16>> = BTreeMap::new();
    for (i, l) in model.layers.iter().enumerate() {
        let index = u16::try_from(i).map_err(|_| {
            OmError::Refused(format!(
                "intel.kernel.needs: the model has more layers than a launch can name (layer={i}, max={})",
                u16::MAX
            ))
        })?;
        let mut ops: Vec<Operation> = vec![Operation::Norm];
        match l.kind {
            LayerKind::FullAttention | LayerKind::SlidingAttention => {
                ops.push(Operation::Linear);
                match l.position {
                    Fact::Known(PositionFacts::Rope(_)) => ops.push(Operation::Position),
                    Fact::Known(PositionFacts::None) => {}
                    Fact::Unknown | Fact::NotApplicable => {
                        return Err(OmError::Refused(format!(
                            "intel.kernel.needs: layer {i} does not state its position scheme, \
                             so whether it needs the position transform is not known ({})",
                            HoleId::Discover01
                        )));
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
        match layers.remove(o) {
            Some(layers) => out.push(Need {
                operation: *o,
                layers,
                model_level: at_model,
            }),
            // No layer needs it, and the model as a whole does.
            None if at_model => out.push(Need {
                operation: *o,
                layers: Vec::new(),
                model_level: true,
            }),
            None => {}
        }
    }
    Ok(out)
}

/// One row of a model's coverage in one band.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Covered {
    pub need: Need,
    pub answer: Result<KernelVariant, NoVariant>,
}

/// For each operation `model` needs, the variant chosen in `band` or why
/// there is none (K-R7).
pub fn coverage(
    registry: &[Entry],
    machine: &Machine<'_>,
    model: &ModelFacts,
    purpose: Purpose,
    band: Band,
) -> Result<Vec<Covered>, OmError> {
    Ok(needs(model)?
        .into_iter()
        .map(|need| {
            let ask = Ask {
                operation: need.operation,
                band,
                purpose,
                weights: model.numerics.weights,
            };
            let answer = select(registry, machine, &ask).map(|e| e.variant);
            Covered { need, answer }
        })
        .collect())
}

/// The variant bound to every operation `model` needs in `band`, or the
/// first operation that has none.
pub fn bind(
    registry: &[Entry],
    machine: &Machine<'_>,
    model: &ModelFacts,
    purpose: Purpose,
    band: Band,
) -> Result<Vec<(Operation, KernelVariant)>, OmError> {
    coverage(registry, machine, model, purpose, band)?
        .into_iter()
        .map(|c| match c.answer {
            Ok(v) => Ok((c.need.operation, v)),
            Err(n) => Err(n.into()),
        })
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

    const ATTN: &Entry = &VARIANTS[0];

    #[test]
    fn the_shipped_registry_is_well_formed_and_holds_no_throughput_variant() {
        check(VARIANTS).unwrap();
        assert!(VARIANTS.iter().all(|e| e.class == KernelClass::Oracle));
        // One row per variant the IR names, and no other.
        let mut named: Vec<_> = VARIANTS.iter().map(|e| e.variant).collect();
        named.sort();
        assert_eq!(named, KernelVariant::ALL);
    }

    #[test]
    fn the_reference_attention_answers_prefill_and_decode_in_every_band_probed() {
        let s = linux();
        for op in [Operation::AttentionPaged, Operation::AttentionSliding] {
            for phase in [Phase::PrefillChunk, Phase::Decode] {
                for rows in [1, 2, 16, 32, 33, 512, 4096] {
                    for ctx in [0, 1, 16, 8192, 32768, 262_144] {
                        let got = select(VARIANTS, &on(&s), &ask(op, phase, rows, ctx)).unwrap();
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
            VARIANTS,
            &on(&s),
            &ask(Operation::Linear, Phase::Decode, 1, 8192),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for linear in band [decode rows=1 \
             context=4097..=8192 id=0x204d] (hole=H-KERNEL-01, registered for the operation: none)"
        );
    }

    #[test]
    fn a_verify_pass_is_refused_because_the_oracle_runs_no_drafts() {
        let s = linux();
        let e = select(
            VARIANTS,
            &on(&s),
            &ask(Operation::AttentionPaged, Phase::Verify, 2, 100),
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for attention_paged in band [verify rows=2 \
             context=65..=128 id=0x3087] (hole=H-KERNEL-01, reference-attention: it does not run \
             in the verify phase)"
        );
    }

    #[test]
    fn serving_is_refused_because_no_throughput_variant_exists() {
        let s = linux();
        let mut a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        a.purpose = Purpose::Serve;
        let e = select(VARIANTS, &on(&s), &a).unwrap_err();
        assert_eq!(
            e.to_string(),
            "intel.kernel: no throughput variant for attention_paged in band [decode rows=1 \
             context=65..=128 id=0x2047] (hole=H-KERNEL-01, reference-attention: it is of class \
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

    // The entries below are the real reference attention with narrower
    // claims than it could make, or with a field changed to reach one
    // refusal. Where a test needs a second variant it borrows the id of the
    // position reference, the only other id there is. None is in the
    // shipped registry and none describes a kernel that exists. The costs
    // are inputs to the ranking rule and were measured by nobody.

    fn narrowed(rows: RowSpan, context: ContextSpan) -> Entry {
        Entry {
            rows,
            context,
            ..*ATTN
        }
    }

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
        check(&reg).unwrap();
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
    fn an_entry_not_shown_row_invariant_serves_prefill_and_wide_passes_only() {
        let s = linux();
        let reg = [Entry {
            row_invariance: RowInvariance::NotShown,
            ..*ATTN
        }];
        let op = Operation::AttentionPaged;
        for rows in [1, 2, 32] {
            let e = select(&reg, &on(&s), &ask(op, Phase::Decode, rows, 100)).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::NotRowInvariant);
        }
        // K-R2 binds rows up to 32 of decode and verify, and no prefill band.
        assert!(select(&reg, &on(&s), &ask(op, Phase::Decode, 33, 100)).is_ok());
        assert!(select(&reg, &on(&s), &ask(op, Phase::PrefillChunk, 1, 100)).is_ok());
    }

    #[test]
    fn an_accelerator_entry_needs_the_device_in_the_hardware_record() {
        use om_ir::substrate::AcceleratorKind;
        let s = linux();
        let reg = [Entry {
            device: Device::Accelerator(AcceleratorKind::Metal),
            ..*ATTN
        }];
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
    fn a_weight_reading_operation_needs_a_stated_format_the_entry_reads() {
        let s = linux();
        let reg = [Entry {
            operations: &[Operation::Linear],
            weights: WeightAccept::Affine {
                bits: 8,
                group_size: 64,
            },
            ..*ATTN
        }];
        check(&reg).unwrap();
        let mut a = ask(Operation::Linear, Phase::Decode, 1, 100);
        assert_eq!(
            select(&reg, &on(&s), &a).unwrap_err().set_aside[0]
                .1
                .to_string(),
            "the model facts state no weight format, which this operation reads (H-DISCOVER-01)"
        );
        let stored = |bits| {
            Fact::Known(WeightFormat::Affine {
                bits,
                group_size: 64,
                scale: Dtype::F16,
                bias: Dtype::F16,
            })
        };
        a.weights = stored(4);
        assert_eq!(
            select(&reg, &on(&s), &a).unwrap_err().set_aside[0].1,
            Unfit::Weights
        );
        a.weights = stored(8);
        assert!(select(&reg, &on(&s), &a).is_ok());
    }

    /// Two entries that both fit rows 1..=32, as if the reference attention
    /// were registered once for all rows and once for small passes.
    fn two(wide: &'static [Cost], small: &'static [Cost]) -> [Entry; 2] {
        [
            Entry {
                costs: wide,
                ..*ATTN
            },
            Entry {
                variant: KernelVariant::ReferencePosition,
                operations: &[Operation::AttentionPaged],
                rows: RowSpan { min: 1, max: 32 },
                costs: small,
                ..*ATTN
            },
        ]
    }

    #[test]
    fn several_fits_are_ranked_by_measured_cost_and_never_by_position() {
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        const SMALL: RowSpan = RowSpan { min: 1, max: 32 };
        static WIDE_SLOW: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            rows: RowSpan::ANY,
            context: ContextSpan::ANY,
            ns_per_row: 900,
            bytes_per_row: 10,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        static SMALL_FAST: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            rows: SMALL,
            context: ContextSpan::ANY,
            ns_per_row: 400,
            bytes_per_row: 10,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        let reg = two(&WIDE_SLOW, &SMALL_FAST);
        check(&reg).unwrap();
        assert_eq!(
            select(&reg, &on(&s), &a).unwrap().variant,
            KernelVariant::ReferencePosition
        );
        // Outside the small entry's rows only the wide one fits: no ranking.
        let wide = ask(Operation::AttentionPaged, Phase::PrefillChunk, 100, 100);
        assert_eq!(
            select(&reg, &on(&s), &wide).unwrap().variant,
            KernelVariant::ReferenceAttention
        );
        // Time decides before bytes: the faster entry wins although it reads
        // more.
        static FAST_HEAVY: [Cost; 1] = [Cost {
            bytes_per_row: 500,
            ns_per_row: 400,
            class: LINUX_X86_64,
            rows: SMALL,
            context: ContextSpan::ANY,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        assert_eq!(
            select(&two(&WIDE_SLOW, &FAST_HEAVY), &on(&s), &a)
                .unwrap()
                .variant,
            KernelVariant::ReferencePosition
        );
        // Equal time: fewer bytes wins. Equal both: the lower variant id.
        static T900_B5: [Cost; 1] = [Cost {
            bytes_per_row: 5,
            ns_per_row: 900,
            class: LINUX_X86_64,
            rows: SMALL,
            context: ContextSpan::ANY,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        static T900_B10: [Cost; 1] = [Cost {
            bytes_per_row: 10,
            ns_per_row: 900,
            class: LINUX_X86_64,
            rows: SMALL,
            context: ContextSpan::ANY,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        assert_eq!(
            select(&two(&WIDE_SLOW, &T900_B5), &on(&s), &a)
                .unwrap()
                .variant,
            KernelVariant::ReferencePosition
        );
        assert_eq!(
            select(&two(&WIDE_SLOW, &T900_B10), &on(&s), &a)
                .unwrap()
                .variant,
            KernelVariant::ReferenceAttention
        );
    }

    #[test]
    fn several_fits_with_one_unmeasured_are_refused_naming_it_and_the_calibration_hole() {
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            rows: RowSpan::ANY,
            context: ContextSpan::ANY,
            ns_per_row: 900,
            bytes_per_row: 10,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        let e = select(&two(&WIDE, &[]), &on(&s), &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: several oracle variants fit attention_paged in band [decode rows=8 \
             context=65..=128 id=0x2207] and cannot be ranked (hole=H-CALIB-01, \
             class=linux/x86_64, no measured cost for: reference-position)"
        );
        // A cost measured on another substrate class is not a cost here.
        let mut mac = linux();
        mac.os = Os::Macos;
        mac.arch = Arch::Arm64;
        let e = select(&two(&WIDE, &WIDE), &on(&mac), &a).unwrap_err();
        assert_eq!(
            e.unranked,
            vec![
                KernelVariant::ReferenceAttention,
                KernelVariant::ReferencePosition
            ]
        );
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
        static FAST: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            rows: RowSpan { min: 1, max: 32 },
            context: ContextSpan::ANY,
            ns_per_row: 400,
            bytes_per_row: 10,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        static SLOW: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            rows: RowSpan::ANY,
            context: ContextSpan::ANY,
            ns_per_row: 900,
            bytes_per_row: 10,
            ledger: "none: an input to the ranking test, measured by nobody",
        }];
        // Five entries: the two ranked ones, the shipped position entry, one
        // that never fits (not row-invariant, decode only) and one for
        // sliding attention on long contexts only.
        let [wide, small] = two(&SLOW, &FAST);
        let reg = vec![
            wide,
            small,
            VARIANTS[1],
            Entry {
                operations: &[Operation::AttentionSliding],
                phases: &[Phase::Decode],
                rows: RowSpan { min: 1, max: 32 },
                row_invariance: RowInvariance::NotShown,
                costs: &[],
                ..*ATTN
            },
            Entry {
                operations: &[Operation::AttentionSliding],
                phases: &[Phase::PrefillChunk],
                context: ContextSpan {
                    min: 4097,
                    max: u32::MAX,
                },
                costs: &[],
                ..*ATTN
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
            select(reg, &on(&s), a).map(|e| (e.variant, e.rows, e.context))
        };
        let first: Vec<_> = asks.iter().map(|a| answer(&reg, a)).collect();
        // Some asks are answered and some are refused, of both kinds.
        assert!(first.iter().any(|r| r.is_ok()));
        assert!(first
            .iter()
            .any(|r| matches!(r, Err(n) if n.hole() == HoleId::Kernel01)));
        let all = orderings(&reg);
        assert_eq!(all.len(), 120);
        for shuffled in &all {
            for (a, expected) in asks.iter().zip(&first) {
                assert_eq!(&answer(shuffled, a), expected, "{a:?}");
                assert_eq!(&answer(shuffled, a), expected, "asked twice: {a:?}");
            }
        }
    }

    #[test]
    fn a_registry_select_could_not_answer_from_is_refused_by_what_is_wrong() {
        let overlap = [
            *ATTN,
            narrowed(RowSpan { min: 1, max: 32 }, ContextSpan::ANY),
        ];
        assert_eq!(
            check(&overlap).unwrap_err().to_string(),
            "intel.kernel.registry: two entries of one variant overlap \
             (variant=reference-attention)"
        );
        // The same variant in two disjoint row spans is two claims, not a tie.
        let disjoint = [
            narrowed(RowSpan { min: 1, max: 32 }, ContextSpan::ANY),
            narrowed(
                RowSpan {
                    min: 33,
                    max: u32::MAX,
                },
                ContextSpan::ANY,
            ),
        ];
        check(&disjoint).unwrap();
        let cases: [(Entry, &str); 6] = [
            (
                Entry {
                    operations: &[],
                    ..*ATTN
                },
                "an entry implements no operation",
            ),
            (
                Entry {
                    phases: &[],
                    ..*ATTN
                },
                "an entry runs in no phase",
            ),
            (
                Entry {
                    certified: &[],
                    ..*ATTN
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
                    ..*ATTN
                },
                "an entry's weight acceptance disagrees with an operation it lists",
            ),
            (
                Entry {
                    costs: &[Cost {
                        class: LINUX_X86_64,
                        rows: RowSpan::ANY,
                        context: ContextSpan::ANY,
                        ns_per_row: 1,
                        bytes_per_row: 1,
                        ledger: "",
                    }],
                    ..*ATTN
                },
                "a cost names no ledger row",
            ),
        ];
        for (entry, what) in cases {
            assert_eq!(
                check(&[entry]).unwrap_err().to_string(),
                format!("intel.kernel.registry: {what} (variant=reference-attention)")
            );
        }
        let outside = Entry {
            rows: RowSpan { min: 1, max: 32 },
            costs: &[Cost {
                class: LINUX_X86_64,
                rows: RowSpan { min: 1, max: 64 },
                context: ContextSpan::ANY,
                ns_per_row: 1,
                bytes_per_row: 1,
                ledger: "R-000",
            }],
            ..*ATTN
        };
        assert_eq!(
            check(&[outside]).unwrap_err().to_string(),
            "intel.kernel.registry: a cost is measured outside the entry's own spans \
             (variant=reference-attention)"
        );
    }
}
