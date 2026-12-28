//! What [`VARIANTS`] may claim, as rules over its rows (packet AIN-5). A
//! certificate must not widen by accident: a row that leaves out one of its
//! own fields takes the common one of `MLX`, which is the wider claim.
//!
//! Provenance: written in this repository (2026-12-25, packet AIN-5 of
//! `evidence/crate-audit/om-intel/PREREG-FIX.txt`). Each rule names the
//! evidence or the native code it rests on.

use super::*;

const EXECUTOR: &str = include_str!("../../../../native/rt/rt_mlx_model_executor.cpp");

/// A decode or a verify pass: each row is one token at a position of its own.
fn steps_rows(e: &Entry) -> bool {
    e.phases.contains(&Phase::Decode) || e.phases.contains(&Phase::Verify)
}

fn evidence(e: &Entry) -> Option<&'static str> {
    match e.row_invariance {
        RowInvariance::Proven { evidence } => Some(evidence),
        RowInvariance::NotShown => None,
    }
}

/// K-R2: a decode pass of up to 32 rows needs a kernel shown row-invariant.
/// An entry that is not shown so and states decode claims bands it can never
/// serve, or serves them once somebody calls it proven.
#[test]
fn an_entry_that_decodes_or_verifies_is_shown_row_invariant() {
    for e in VARIANTS.iter().filter(|e| steps_rows(e)) {
        assert!(evidence(e).is_some(), "{}", e.variant);
    }
}

/// R-036 and `rows.rs` compare one pass of several one-token rows with single
/// steps. That speaks for an entry that computes such a pass, and for no other.
#[test]
fn the_joint_pass_is_evidence_only_for_an_entry_that_runs_one() {
    let mut resting = 0;
    for e in VARIANTS
        .iter()
        .filter(|e| evidence(e) == Some(JOINT_EQUALS_SOLO))
    {
        assert!(steps_rows(e) && e.rows.max > 1, "{}", e.variant);
        resting += 1;
    }
    assert!(resting > 0);
}

/// Several rows of a prefill chunk are several positions of one sequence, and
/// no ledger row compares a chunk with its rows alone. Only the head may be
/// called invariant there: the executor gives it one row, the last.
#[test]
fn an_entry_for_prefill_chunks_of_several_rows_is_not_called_invariant() {
    assert!(EXECUTOR.contains(
        "auto last = mx::slice(rms(x, w_->final_norm), {0, int(L) - 1, 0}, {1, int(L), hidden_}"
    ));
    for e in VARIANTS.iter().filter(|e| !steps_rows(e) && e.rows.max > 1) {
        assert_eq!(
            evidence(e).is_some(),
            e.operations == [Operation::Head],
            "{}",
            e.variant
        );
    }
}

/// The rows of a joint pass read different K/V, so a page reader's rows are
/// equal to solo only if each finds its own pages. Its evidence says how; the
/// common text about the joint pass does not.
#[test]
fn an_invariant_reader_of_pages_says_how_a_row_finds_its_own() {
    let mut readers = 0;
    for e in VARIANTS
        .iter()
        .filter(|e| e.class == KernelClass::Throughput && e.stores.kv.is_some())
    {
        if let Some(evidence) = evidence(e) {
            assert!(evidence.contains("own block table"), "{}", e.variant);
            readers += 1;
        }
    }
    assert!(readers > 0);
}

/// The executor writes new K/V into the page pool on the host, through the
/// address of a page, and the device reads the same bytes. An entry on an
/// accelerator that keeps pages needs memory both share.
#[test]
fn an_accelerator_entry_that_keeps_pages_needs_shared_memory() {
    assert!(EXECUTOR.contains("static_cast<uint16_t*>(pages.host_row(blocks[b].index))"));
    for e in VARIANTS
        .iter()
        .filter(|e| e.device != Device::Cpu && e.stores.kv.is_some())
    {
        assert_eq!(e.capability, Capability::UnifiedMemory, "{}", e.variant);
    }
}

/// The executor's own condition for the paged read: one query row, and a
/// context before it, so at least two tokens after it. A verify pass, two rows
/// or more behind a context, reads each row that way by itself. An entry of the
/// paged read claims nothing outside that.
#[test]
fn the_paged_read_is_claimed_only_where_the_executor_takes_it() {
    assert!(EXECUTOR.contains(
        "const bool paged_step = attn_read_ == RT_MLX_ATTN_PAGED_DECODE && ctx > 0 && L == 1;"
    ));
    assert!(EXECUTOR.contains("auto o = rt::paged_sdpa(qi, upto(ks), upto(vs), view,"));
    for e in VARIANTS
        .iter()
        .filter(|e| e.variant == KernelVariant::RtPagedSdpa)
    {
        if e.phases == [Phase::Verify] {
            assert_eq!((e.rows.min, e.context.min), (2, 3));
            continue;
        }
        assert_eq!(e.context.min, 2);
        // A decode pass brings one row a sequence, whatever its width.
        assert!(e.phases == [Phase::Decode] || e.rows.max == 1);
    }
}

/// `Entry::layer_kinds`: empty where only the model as a whole needs the
/// operations.
#[test]
fn an_entry_only_the_model_needs_serves_no_layer_kind() {
    let model_only =
        |o: &Operation| matches!(o, Operation::Embed | Operation::Head | Operation::Sample);
    let mut found = 0;
    for e in VARIANTS
        .iter()
        .filter(|e| e.operations.iter().all(model_only))
    {
        assert!(e.layer_kinds.is_empty(), "{}", e.variant);
        found += 1;
    }
    assert_eq!(found, 5);
}

/// What a kernel keeps in the engine's pools is written there by the host, so
/// each entry that keeps pages or state states that need.
#[test]
fn an_entry_that_keeps_pages_or_state_on_a_device_needs_shared_memory() {
    for e in VARIANTS.iter().filter(|e| e.device != Device::Cpu) {
        assert_eq!(
            e.stores != Storage::NONE,
            e.capability == Capability::UnifiedMemory,
            "{}",
            e.variant
        );
    }
}

/// A layer asks an operation of its mixer only of its own kind ([`needs`]), so
/// an entry claims no kind whose layers never ask one of its operations.
#[test]
fn an_entry_claims_only_layer_kinds_that_ask_for_its_operations() {
    let asked_by = |o: Operation, kind: LayerKind| match o {
        Operation::AttentionPaged => kind == LayerKind::FullAttention,
        Operation::AttentionSliding => kind == LayerKind::SlidingAttention,
        Operation::Position => kind.is_attention(),
        Operation::GatedDeltaUpdate => kind == LayerKind::GatedDelta,
        Operation::Mamba2Update => kind == LayerKind::Mamba2,
        Operation::Embed | Operation::Head | Operation::Sample => false,
        // Of the projections, the feed-forward part or the block itself.
        Operation::Norm
        | Operation::Linear
        | Operation::MoeRoute
        | Operation::MoeExperts
        | Operation::Activation => true,
    };
    for e in VARIANTS {
        for kind in LayerKind::ALL {
            assert!(
                !e.layer_kinds.contains(*kind) || e.operations.iter().any(|o| asked_by(*o, *kind)),
                "{} for {}",
                e.variant,
                kind.name()
            );
        }
    }
}

/// The executor refuses a layer that is neither full attention nor
/// gated-delta, so nothing that serves is claimed for another kind.
#[test]
fn a_serving_entry_claims_only_layer_kinds_the_executor_runs() {
    assert!(EXECUTOR.contains(r#".kv("implemented", "1=FULL_ATTENTION,2=GATED_DELTA")"#));
    for e in VARIANTS
        .iter()
        .filter(|e| e.class == KernelClass::Throughput)
    {
        for kind in LayerKind::ALL {
            assert!(
                !e.layer_kinds.contains(*kind) || ATTN_AND_GD.contains(*kind),
                "{} for {}",
                e.variant,
                kind.name()
            );
        }
    }
}
