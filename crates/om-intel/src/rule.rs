//! Rule ids and evidence labels. One row per rule in ONE_MIND.md §3.4.4;
//! gate G-AI-2 keeps the two lists equal.
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried. Values labelled `Carried`
//! are numbers taken from `sbarteau2022/Rust-TS-Tokio-Inference-Engine` at
//! `e2ef7dc524`, not code.

use std::fmt;

/// Where a value's inputs came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Evidence {
    /// Read from this machine by the hardware probe.
    Probed,
    /// Stated by the operator or by the model description.
    Declared,
    /// Exact arithmetic over probed and declared values.
    Derived,
    /// Carried from the source engine at `e2ef7dc524`; not re-measured here.
    Inherited,
    /// Set by a design decision in ONE_MIND.md; no measurement behind it.
    Designed,
}

impl Evidence {
    pub const fn name(self) -> &'static str {
        match self {
            Evidence::Probed => "probed",
            Evidence::Declared => "declared",
            Evidence::Derived => "derived",
            Evidence::Inherited => "inherited",
            Evidence::Designed => "designed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuleId {
    S1,
    S2,
    A1,
    K1,
    K2,
    K3,
    T1,
    M0,
    M1,
    M2,
    M3,
    M4,
    P1,
    P2,
    P3,
    P4,
    P5,
    Q1,
    Q2,
    Q3,
    V1,
    X1,
    X2,
}

impl RuleId {
    pub const ALL: &'static [RuleId] = &[
        RuleId::S1,
        RuleId::S2,
        RuleId::A1,
        RuleId::K1,
        RuleId::K2,
        RuleId::K3,
        RuleId::T1,
        RuleId::M0,
        RuleId::M1,
        RuleId::M2,
        RuleId::M3,
        RuleId::M4,
        RuleId::P1,
        RuleId::P2,
        RuleId::P3,
        RuleId::P4,
        RuleId::P5,
        RuleId::Q1,
        RuleId::Q2,
        RuleId::Q3,
        RuleId::V1,
        RuleId::X1,
        RuleId::X2,
    ];

    /// The id as written in ONE_MIND.md §3.4.4.
    pub const fn code(self) -> &'static str {
        match self {
            RuleId::S1 => "AI-S1",
            RuleId::S2 => "AI-S2",
            RuleId::A1 => "AI-A1",
            RuleId::K1 => "AI-K1",
            RuleId::K2 => "AI-K2",
            RuleId::K3 => "AI-K3",
            RuleId::T1 => "AI-T1",
            RuleId::M0 => "AI-M0",
            RuleId::M1 => "AI-M1",
            RuleId::M2 => "AI-M2",
            RuleId::M3 => "AI-M3",
            RuleId::M4 => "AI-M4",
            RuleId::P1 => "AI-P1",
            RuleId::P2 => "AI-P2",
            RuleId::P3 => "AI-P3",
            RuleId::P4 => "AI-P4",
            RuleId::P5 => "AI-P5",
            RuleId::Q1 => "AI-Q1",
            RuleId::Q2 => "AI-Q2",
            RuleId::Q3 => "AI-Q3",
            RuleId::V1 => "AI-V1",
            RuleId::X1 => "AI-X1",
            RuleId::X2 => "AI-X2",
        }
    }

    /// The rule in one line.
    pub const fn statement(self) -> &'static str {
        match self {
            RuleId::S1 => "The substrate class is the operating system and CPU architecture the probe read; kernel certification is keyed by it.",
            RuleId::S2 => "The certification key is (backend, arch id): the accelerator's own architecture string for a device backend, cpu:<os>-<isa> for the reference oracle (its float output differs by platform, so the operating system stays in its key); a key with no parity receipt is refused naming it, and a device that reports no arch id gives no key. Serving takes a kernel-network entry only where a row the entry names was read on this key.",
            RuleId::A1 => "The attention style is the set of mixers the layers use (global attention, sliding attention, gated-delta, Mamba2) and whether any feed-forward is a sparse MoE.",
            RuleId::K1 => "A kernel set is eligible when its backend is compiled in, it accepts every layer and feed-forward kind in the model, every attention layer states its query heads, attention scale and position scheme, and it holds a parity receipt for this substrate class.",
            RuleId::K2 => "Verifying may use the oracle. Serving binds the kernel network for every operation the model needs in every served band; an operation with no fit is refused with the network's hole (H-KERNEL-01 where no kernel fits), never given to the oracle.",
            RuleId::K3 => "K/V pages and state are stored in the chosen set's element type; a difference from the model's own type, or a model that states no type, is stated in the plan.",
            RuleId::T1 => "Edge worker threads = logical cores - 2 (one core for the engine's single worker thread, one for the planner thread), at least 1.",
            RuleId::M0 => "Where kernels run on a device, the device budget is the working set it reports, or the operator's lower number; a higher number is refused and, with neither figure, H-ACCEL-01 answers. No margin is taken (Q10). The page pool and the snapshot store are one array each, and neither may exceed the largest buffer the device reports: the width is held to that, or the plan is refused with both numbers.",
            RuleId::M1 => "Page bytes = page_tokens x sum over page-owning attention layers of 2 x kv_heads x head_dim x element bytes.",
            RuleId::M2 => "Snapshot bytes = sum of recurrent-state elements x element bytes.",
            RuleId::M3 => "Usable bytes = device budget - weights (serving only) - working reserve; a model whose fixed costs reach the budget is refused.",
            RuleId::M4 => "One running sequence costs ceil(context / page_tokens) pages plus, when the model has recurrent layers, the in-flight snapshot pair and one reuse checkpoint per stride boundary that fits in the context, plus the prompt-end slab when the prompt is not a multiple of the stride; max_running is how many fit, or the operator's lower number.",
            RuleId::P1 => "page_tokens = 16, the source's addressing contract (open question Q9).",
            RuleId::P2 => "page_count = every usable byte not held by snapshots, in whole pages; pages beyond the running sequences' need are the prefix cache.",
            RuleId::P3 => "snapshot_count = 0 with no recurrent layer. Otherwise each running sequence keeps an in-flight pair, because the plan validator forbids a step's output snapshot from aliasing its input, plus reuse checkpoints: one per stride boundary that fits in the context, and the prompt-end slab when the prompt length is not a multiple of the stride. A recurrent plan that does not supply a checkpoint stride is refused.",
            RuleId::P4 => "max_in_flight = 1 on the MLX executor: depth 2 (ASYNC-1) is checked on the CPU reference engine only; packet ASYNC-M1 checks it on the M1. --pipeline-depth 2 overrides it where a step ahead is possible: a run with recurrent layers, the typed index or the draft lane is served 1 whatever is asked (F3-CAPTURE), which holds for the MLX executor's only proven checkpoints (Qwen3.5-0.8B, gated-delta layers); GET /v1/engine reports the depth served. Depth 2's host copies are not in this plan.",
            RuleId::P5 => "host_page_count = 0: the spill tier is not in this repository (Phase 3).",
            RuleId::Q1 => "max_seqs_per_step = min(max_running, 256), the plan limit.",
            RuleId::Q2 => "token_budget = prefill_chunk = 512, the values of the source's real-model drivers.",
            RuleId::Q3 => "prefix_cache = on, as in the source's real-model drivers.",
            RuleId::V1 => "Logits buffer = max_seqs_per_step x vocab_size x 4 bytes (float32 logits per sequence in the ABI); the working reserve may not be smaller.",
            RuleId::X1 => "The tokenizer class is the model type and every normalizer and pre-tokenizer step the checkpoint's own files state; a step the transducer's compiler lacks is refused with H-TOKENIZER-01 naming it.",
            RuleId::X2 => "The transducer program is compiled once per vocabulary; its identity is SHA-256 over the scheme name, the compiler version and the vocabulary digest.",
        }
    }
}

impl fmt::Display for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn rule_codes_are_unique_and_every_rule_has_a_statement() {
        let codes: BTreeSet<_> = RuleId::ALL.iter().map(|r| r.code()).collect();
        assert_eq!(codes.len(), RuleId::ALL.len());
        for r in RuleId::ALL {
            assert!(r.code().starts_with("AI-"));
            assert!(r.statement().ends_with('.'), "{r}");
        }
    }
}
