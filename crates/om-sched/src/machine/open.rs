//! What a configuration and a pool must hold before the scheduler opens.
//!
//! Provenance: see [`crate::machine`].

use super::*;

/// The prefill chunk length the batching rule uses: a page for a recurrent
/// model, `prefill_chunk` otherwise, or the length of a piece. The typed index plans with the same.
pub(super) fn eff_chunk(cfg: &SchedulerConfig) -> u32 {
    if let Some(piece) = cfg.piece_tokens {
        piece
    } else if cfg.has_recurrent {
        cfg.page_tokens
    } else {
        cfg.prefill_chunk
    }
}

pub(super) fn validate_open(
    cfg: &SchedulerConfig,
    pages: &[PageRef],
    snapshots: &[SnapRef],
) -> Result<(), Refusal> {
    if cfg.prefix_index.typed() && !cfg.prefix_cache {
        return Err(Refusal::new(
            RefusalKind::ConfigPrefixIndex,
            0,
            [u64::from(cfg.prefix_cache), 0, 0],
        ));
    }
    // A planned chunk is never trimmed, and decodes are planned first, so a
    // budget below chunk + (max_running - 1) can hold a prompt back while
    // other requests decode (outside review of DAG-2a, N1). Refused here.
    if (cfg.prefix_index.typed() || cfg.piece_tokens.is_some())
        && u64::from(cfg.token_budget)
            < u64::from(eff_chunk(cfg)) + u64::from(cfg.max_running.saturating_sub(1))
    {
        return Err(Refusal::new(
            RefusalKind::ConfigDagBudget,
            0,
            [
                u64::from(cfg.token_budget),
                u64::from(eff_chunk(cfg)),
                u64::from(cfg.max_running),
            ],
        ));
    }
    if cfg.page_tokens == 0 || !cfg.page_tokens.is_power_of_two() {
        return Err(Refusal::new(
            RefusalKind::ConfigPageTokens,
            0,
            [u64::from(cfg.page_tokens), 0, 0],
        ));
    }
    if let Some(piece) = cfg.piece_tokens {
        let every = cfg.prefix_index == PrefixIndex::Dag && cfg.checkpoint_stride == Some(1);
        if !cfg.has_recurrent
            || piece == 0
            || !piece.is_multiple_of(cfg.page_tokens)
            || (cfg.prefix_cache && !every)
        {
            return Err(Refusal::new(
                RefusalKind::ConfigPieces,
                0,
                [
                    u64::from(piece),
                    u64::from(cfg.page_tokens),
                    cfg.checkpoint_stride.map_or(0, u64::from),
                ],
            ));
        }
    }
    let cap = MAX_SEQS_PER_PLAN as u64;
    if cfg.max_running == 0
        || cfg.max_seqs_per_step == 0
        || cfg.max_seqs_per_step as usize > MAX_SEQS_PER_PLAN
        || cfg.max_running > cfg.max_seqs_per_step
    {
        return Err(Refusal::new(
            RefusalKind::ConfigLimits,
            0,
            [
                u64::from(cfg.max_running),
                u64::from(cfg.max_seqs_per_step),
                cap,
            ],
        ));
    }
    if cfg.token_budget == 0
        || cfg.prefill_chunk == 0
        || cfg.vocab_size == 0
        || u64::from(cfg.token_budget) > MAX_TOKENS_PER_PLAN
        || u64::from(cfg.prefill_chunk) > MAX_TOKENS_PER_PLAN
    {
        return Err(Refusal::new(
            RefusalKind::ConfigBudget,
            0,
            [
                u64::from(cfg.token_budget),
                u64::from(cfg.prefill_chunk),
                u64::from(cfg.vocab_size),
            ],
        ));
    }
    if cfg.max_waiting == 0 {
        return Err(Refusal::new(RefusalKind::ConfigQueue, 0, [0, 0, 0]));
    }
    // One entry per slot: two generations of one slot are one piece of memory.
    let free_pages: BTreeSet<_> = pages.iter().map(|p| p.index).collect();
    let free_snaps: BTreeSet<_> = snapshots.iter().map(|s| s.index).collect();
    let bad_pool = free_pages.len() != pages.len()
        || free_snaps.len() != snapshots.len()
        || pages.len() > MAX_POOL_ENTRIES
        || snapshots.len() > MAX_POOL_ENTRIES
        || pages
            .iter()
            .any(|p| p.generation == 0 || p.index >= cfg.page_count)
        || snapshots
            .iter()
            .any(|s| s.generation == 0 || s.index >= cfg.snapshot_count);
    if bad_pool {
        return Err(Refusal::new(
            RefusalKind::ConfigPool,
            0,
            [pages.len() as u64, snapshots.len() as u64, 0],
        ));
    }
    if cfg.spill_snapshots && (!cfg.has_recurrent || !cfg.prefix_cache) {
        return Err(Refusal::new(
            RefusalKind::ConfigSpill,
            0,
            [u64::from(cfg.has_recurrent), u64::from(cfg.prefix_cache), 0],
        ));
    }
    if cfg.resume_value && (!cfg.has_recurrent || !cfg.prefix_cache || cfg.prompt_end_states) {
        return Err(Refusal::new(
            RefusalKind::ConfigResumeValue,
            0,
            [
                u64::from(cfg.has_recurrent),
                u64::from(cfg.prefix_cache),
                u64::from(cfg.prompt_end_states),
            ],
        ));
    }
    if let Some(b) = cfg.byte_budget {
        // A running sequence holds its own two states and the cached one it
        // resumed from.
        let least = u64::from(cfg.max_running)
            .saturating_mul(3)
            .saturating_mul(b.state_bytes)
            .saturating_add(b.page_bytes);
        if !cfg.resume_value || b.page_bytes == 0 || b.state_bytes == 0 || b.bytes < least {
            return Err(Refusal::new(
                RefusalKind::ConfigByteBudget,
                0,
                [b.bytes, b.page_bytes, b.state_bytes],
            ));
        }
    }
    if cfg.has_recurrent && snapshots.len() < 2 {
        return Err(Refusal::new(
            RefusalKind::ConfigRecurrentSnapshots,
            0,
            [snapshots.len() as u64, 0, 0],
        ));
    }
    // Packet SV-2, ONE_MIND.md §8.4.9. No default: a recurrent plan that does
    // not supply a stride refuses by name. A model with no recurrent layer
    // does not require one.
    if cfg.has_recurrent {
        match cfg.checkpoint_stride {
            None => {
                return Err(Refusal::new(
                    RefusalKind::ConfigCheckpointStride,
                    0,
                    [0, 0, 0],
                ))
            }
            Some(0) => {
                return Err(Refusal::new(
                    RefusalKind::ConfigCheckpointStrideZero,
                    0,
                    [0, 0, 0],
                ))
            }
            Some(_) => {}
        }
    }
    Ok(())
}
