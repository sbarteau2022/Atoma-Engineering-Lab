//! The decision points of the scheduler, as a typed interface, and the one
//! policy that implements them.
//!
//! Provenance: the rules are the source's (table below;
//! `sandbox/scheduler/src/rt/scheduler.rs` and `policy.rs` at `e2ef7dc524` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine`, record IR-A-SCHED-01). The
//! `Policy` interface, its closed option sets and the policy digest are
//! written in this repository.
//!
//! Each decision the source's scheduler took with a rule written inline is a
//! method of [`Policy`]: it is given a view of exactly what the rule read, and
//! it answers with a value from a closed set. The core validates the answer
//! (an answer outside the options latches a fault; it is never "repaired"),
//! executes it, and records the decision. A later regulator can therefore
//! choose among enumerated options at each point without touching the core.
//! Nothing but the default policy is implemented here, on purpose.
//!
//! | Method | Source rule it carries | Source lines (e2ef7dc524) |
//! |---|---|---|
//! | [`Policy::admission`] | head-of-line FCFS: admit the front request iff its first chunk's pages and its snapshots are free after eviction, else hold | `scheduler.rs:1130-1135` |
//! | [`Policy::evict`] | `LruPolicy::choose_victims`: oldest access first, ties by page index; a hashed page is asked for a host tier | `policy.rs:100-115`, `scheduler.rs:825` |
//! | [`Policy::take`] | decode takes 1 token; prefill takes `min(pending, chunk, budget)`, trimmed to the last page boundary on a recurrent model with a prefix cache | `scheduler.rs:1256-1297` |
//! | [`Policy::preempt`] | recompute preemption of the most recently admitted other sequence | `scheduler.rs:1303` |
//!
//! Fixed structure, not a decision point: decode sequences are considered
//! before prefill sequences, each in admission order; the waiting queue is
//! FIFO with preempted requests in front; leaf-first eviction restricts the
//! candidates; the budget is flat (one unit per query token).
//!
//! # Identity
//!
//! A policy has a name and a version and states its rules in words
//! ([`Policy::rules`]). [`policy_digest`] hashes the three; that digest is in
//! every input and decision receipt, so a log names the rules it was made
//! under, and a replay under other rules is refused.
//!
//! # Purity
//!
//! A policy takes `&self`. It must be a pure function of the view it is
//! given: no clock, no randomness, no state of its own. The replay test of
//! this crate cannot prove that for a policy it has not seen; it is a rule of
//! the interface, and the one policy here keeps it.

use crate::abi::PageRef;
use crate::pages::BlockHash;
use om_ir::harness::Digest32;
use sha2::{Digest, Sha256};

/// A policy's name and version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyId {
    pub name: &'static str,
    pub version: u32,
}

/// What the scheduler knows about one eviction candidate: a cached block with
/// no live reference and no cached child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageMeta {
    pub page: PageRef,
    /// The chain hash of the block the page holds.
    pub hash: BlockHash,
    /// The scheduler's logical access counter at the last access.
    pub last_access: u64,
    /// Prefix-cache hits on this page.
    pub hits: u64,
    /// Block position within its prefix (0 = first block).
    pub prefix_depth: u32,
}

/// Where an evicted page goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Spill to a host slot. This core has no host tier: the request is
    /// recorded as made and as not honoured, and the page is dropped.
    Host,
    /// Free outright.
    Drop,
}

/// Admission of the front waiting request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Admit,
    /// Hold the front request, and every request behind it.
    Hold,
}

/// What the admission rule reads. Evictions to make room have already been
/// tried when the policy is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionView {
    pub request: u64,
    /// Pages the front request's first chunk needs beyond its cache hit, plus
    /// the pages that requests admitted earlier in this pass still draw at
    /// their first step.
    pub pages_needed: u32,
    pub pages_free: u32,
    pub snapshots_needed: u32,
    pub snapshots_free: u32,
    /// Prompt tokens served from the prefix cache.
    pub hit_tokens: u32,
    pub running: u32,
    pub max_running: u32,
}

/// What the eviction rule reads.
#[derive(Clone, Copy, Debug)]
pub struct EvictionView<'a> {
    /// Pages still wanted.
    pub need: u32,
    /// Cached leaf blocks with refcount 0, in `(index, generation)` order.
    pub candidates: &'a [PageMeta],
}

/// One chosen eviction: an index into the candidates and where the page goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Victim {
    pub candidate: usize,
    pub placement: Placement,
}

/// Which phase of a step a sequence is considered in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// One token pending.
    Decode,
    /// More than one token pending.
    Prefill,
}

/// What the batching rule reads for one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqView {
    pub seq_id: u64,
    pub phase: Phase,
    /// Tokens not yet computed.
    pub pending: u32,
    /// Tokens already computed (the context length).
    pub computed: u32,
    pub page_tokens: u32,
    pub prefill_chunk: u32,
    pub recurrent: bool,
    /// A recurrent model with a prefix cache: chunks end on page boundaries.
    pub align: bool,
    /// Query tokens the step can still take.
    pub budget_left: u64,
    /// This is the first sequence of the step.
    pub first: bool,
    /// Under the typed-DAG prefix index (packet DAG-2), a prefill runs whole
    /// planned chunks: the only query the core accepts is this one (the ids
    /// up to the next cut of the request's chunk plan), or a skip. The core
    /// skips it, as over budget, when it does not fit. `None` otherwise.
    pub cut: Option<u32>,
}

/// The batching answer for one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// Take this many query tokens, at least 1 and at most `pending`.
    Query(u32),
    /// Leave the sequence out of this step.
    Skip,
}

/// One preemption candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunView {
    pub seq_id: u64,
    pub pages_held: u32,
    pub generated: u32,
    /// How often this request has been preempted before (the thrash count).
    pub times_preempted: u32,
}

/// What the preemption rule reads.
#[derive(Clone, Copy, Debug)]
pub struct PreemptView<'a> {
    /// The sequence that needs pages.
    pub growing: u64,
    /// Every other running sequence, in admission order.
    pub candidates: &'a [RunView],
}

/// What the draft rule reads for the one decode sequence of a step (packet
/// B1-LANE). The core asks only when the step holds exactly one sequence, a
/// decode of one query token after a context, with greedy sampling: the only
/// shape whose verify is exact on every engine this core drives (U-1).
#[derive(Clone, Copy, Debug)]
pub struct DraftView<'a> {
    pub seq_id: u64,
    /// Every token the sequence holds: the prompt, then what was generated.
    /// The last one is the query token of this step.
    pub tokens: &'a [u32],
    /// The chain hashes (`BlockManager::chain_hash`, salted with `salt`) of
    /// the full pages of `tokens` the core has accounted: the first
    /// `chain.len() * page_tokens` tokens. A draft rule that binds its draft
    /// to the prefix hashes on from the last entry instead of from the start.
    pub chain: &'a [BlockHash],
    /// The request's cache salt (what else changes the K/V of a prefix).
    pub salt: &'a [u8],
    /// The request's stop tokens. A draft holding one is refused
    /// (`DraftAnswer`), so a draft rule cuts its draft before the first.
    pub stop_tokens: &'a [u32],
    pub page_tokens: u32,
    /// Steps the sequence has completed.
    pub steps: u32,
    /// At most this many drafts: the ABI maximum, what the request may still
    /// generate after the step's own token, and what the free pages hold.
    pub cap: u32,
}

/// The decision points. See the module documentation.
pub trait Policy {
    /// Name and version.
    fn id(&self) -> PolicyId;

    /// The rules, in words. Hashed into the policy digest, so a change of
    /// rule is a change of digest.
    fn rules(&self) -> &'static str;

    /// Admit or hold the front waiting request.
    fn admission(&self, view: &AdmissionView) -> Admission;

    /// Choose eviction victims among the candidates, in eviction order, at
    /// most `need` of them.
    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim>;

    /// Choose how many query tokens one sequence takes in this step.
    fn take(&self, view: &SeqView) -> Take;

    /// Choose the sequence to preempt: an index into the candidates, or `None`
    /// to preempt nobody.
    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize>;

    /// The draft rule, in words, or `None` for a policy that never drafts.
    /// When `Some`, it is hashed into the policy digest (packet B1-LANE), so
    /// a log made with drafts names a policy that drafts.
    fn draft_rules(&self) -> Option<String> {
        None
    }

    /// Draft tokens to verify after the step's query token: at most
    /// `view.cap`, each below the vocabulary and none a stop token of the
    /// request. Asked only when [`Policy::draft_rules`] is `Some`. A policy
    /// that does not draft never answers anything but no drafts.
    fn draft(&self, _view: &DraftView<'_>) -> Vec<u32> {
        Vec::new()
    }
}

/// The digest of a policy: SHA-256 of `"om-sched-policy-v1"`, 0x00, the name,
/// 0x00, the version as `u32` little endian, 0x00, the rules text; for a
/// policy with a draft rule, then 0x00, `"drafts"`, 0x00, the draft rule text.
pub fn policy_digest(policy: &dyn Policy) -> Digest32 {
    let id = policy.id();
    policy_digest_of(
        id.name,
        id.version,
        policy.rules(),
        policy.draft_rules().as_deref(),
    )
}

/// [`policy_digest`] from the four things it hashes, for a reader that must
/// name a policy's digest without holding the policy (a replay that reads
/// which policy a record was made under).
pub fn policy_digest_of(name: &str, version: u32, rules: &str, drafts: Option<&str>) -> Digest32 {
    let mut h = Sha256::new();
    h.update(b"om-sched-policy-v1");
    h.update([0u8]);
    h.update(name.as_bytes());
    h.update([0u8]);
    h.update(version.to_le_bytes());
    h.update([0u8]);
    h.update(rules.as_bytes());
    if let Some(drafts) = drafts {
        // Only a drafting policy adds these bytes: every other policy's
        // digest is the one it had before drafts existed.
        h.update([0u8]);
        h.update(b"drafts");
        h.update([0u8]);
        h.update(drafts.as_bytes());
    }
    Digest32(h.finalize().into())
}

/// The source scheduler's rules: FCFS head-of-line admission, lazy page
/// assignment, LRU eviction of leaf blocks, decode before prefill, and
/// recompute preemption of the most recently admitted sequence. Version 1.
#[derive(Clone, Copy, Debug, Default)]
pub struct FcfsLazyLru;

/// The name of the default policy.
pub const DEFAULT_POLICY_NAME: &str = "fcfs-lazy-lru";
/// The version of the default policy.
pub const DEFAULT_POLICY_VERSION: u32 = 1;

const DEFAULT_RULES: &str = "\
admission: admit the front waiting request iff pages_free >= pages_needed and snapshots_free >= snapshots_needed after eviction, else hold it and everything behind it; \
evict: least recently used first, ties by page index, a hashed page asked for a host tier; \
take: decode takes 1 token, prefill takes min(pending, chunk, budget left) where chunk is page_tokens on a recurrent model, and on a recurrent model with a prefix cache a chunk is trimmed to the last page boundary it crosses, the first sequence of a step takes at least 1 token whatever the budget; under the typed-DAG prefix index prefill takes the planned chunk the core names, never trimmed, and the core skips it when it does not fit; \
preempt: the most recently admitted running sequence other than the one that needs pages; \
budget: one unit per query token";

impl Policy for FcfsLazyLru {
    fn id(&self) -> PolicyId {
        PolicyId {
            name: DEFAULT_POLICY_NAME,
            version: DEFAULT_POLICY_VERSION,
        }
    }

    fn rules(&self) -> &'static str {
        DEFAULT_RULES
    }

    /// Source `scheduler.rs:1130-1135`.
    fn admission(&self, view: &AdmissionView) -> Admission {
        if view.pages_free < view.pages_needed || view.snapshots_free < view.snapshots_needed {
            Admission::Hold
        } else {
            Admission::Admit
        }
    }

    /// Source `LruPolicy::choose_victims` (`policy.rs:100-115`): the source
    /// kept its own access table, which always equals the access tick the
    /// scheduler stores in the candidate (both are written at the same ticks),
    /// so the candidate's `last_access` is used and the policy holds no state.
    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        let mut ranked: Vec<(usize, &PageMeta)> = view.candidates.iter().enumerate().collect();
        ranked.sort_by(|a, b| {
            a.1.last_access.cmp(&b.1.last_access).then_with(|| {
                (a.1.page.index, a.1.page.generation).cmp(&(b.1.page.index, b.1.page.generation))
            })
        });
        ranked
            .into_iter()
            .take(view.need as usize)
            .map(|(candidate, _)| Victim {
                candidate,
                placement: Placement::Host,
            })
            .collect()
    }

    /// Source `scheduler.rs:1256-1297` with the flat weights (1, 1, 0) that
    /// the source defaults to.
    fn take(&self, view: &SeqView) -> Take {
        if !view.first && view.budget_left < 1 {
            return Take::Skip;
        }
        if view.phase == Phase::Decode {
            return Take::Query(1);
        }
        if let Some(c) = view.cut {
            // A planned chunk is not trimmed by the budget: the state at a
            // cut must not depend on load (§3.5.2, finding b of the DAG-1
            // review). The core skips a chunk that does not fit what is left
            // (recorded as over budget); the first of a step always fits.
            // The core refuses any other answer; DEFAULT_RULES states the
            // rule (outside review of DAG-2a, N3).
            return Take::Query(c);
        }
        let avail = if view.first {
            view.budget_left.max(1)
        } else {
            view.budget_left
        };
        let max_q = u32::try_from(avail).unwrap_or(u32::MAX);
        let chunk = if view.recurrent {
            view.page_tokens
        } else {
            view.prefill_chunk
        };
        let mut q = view.pending.min(chunk).min(max_q);
        if view.align && view.page_tokens > 0 {
            let end = view.computed + q;
            let aligned = end - end % view.page_tokens;
            if aligned > view.computed && aligned < end {
                q = aligned - view.computed;
            }
        }
        Take::Query(q)
    }

    /// Source `scheduler.rs:1303`: the last running sequence that is not the
    /// one being grown.
    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        view.candidates.len().checked_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pm(index: u32, last_access: u64) -> PageMeta {
        PageMeta {
            page: PageRef {
                index,
                generation: 1,
            },
            hash: [index as u8; 32],
            last_access,
            hits: 0,
            prefix_depth: 0,
        }
    }

    fn view(phase: Phase, pending: u32, computed: u32, budget_left: u64, first: bool) -> SeqView {
        SeqView {
            seq_id: 1,
            phase,
            pending,
            computed,
            page_tokens: 4,
            prefill_chunk: 6,
            recurrent: false,
            align: false,
            budget_left,
            first,
            cut: None,
        }
    }

    /// Source `LruPolicy::choose_victims`: oldest first, ties by page index.
    #[test]
    fn lru_orders_by_age_then_page_and_stops_at_need() {
        let cands = [pm(3, 5), pm(1, 5), pm(2, 1), pm(0, 9)];
        let victims = FcfsLazyLru.evict(&EvictionView {
            need: 3,
            candidates: &cands,
        });
        let pages: Vec<u32> = victims
            .iter()
            .map(|v| cands[v.candidate].page.index)
            .collect();
        assert_eq!(pages, vec![2, 1, 3]);
        assert!(victims.iter().all(|v| v.placement == Placement::Host));
        let all = FcfsLazyLru.evict(&EvictionView {
            need: 99,
            candidates: &cands,
        });
        assert_eq!(all.len(), 4, "all candidates when need >= candidates");
    }

    #[test]
    fn take_rules_follow_the_source() {
        let p = FcfsLazyLru;
        assert_eq!(p.take(&view(Phase::Decode, 1, 9, 5, true)), Take::Query(1));
        assert_eq!(
            p.take(&view(Phase::Prefill, 30, 0, 16, false)),
            Take::Query(6)
        );
        assert_eq!(
            p.take(&view(Phase::Prefill, 30, 0, 3, false)),
            Take::Query(3)
        );
        assert_eq!(
            p.take(&view(Phase::Prefill, 30, 0, 3, true)),
            Take::Query(3)
        );
        assert_eq!(
            p.take(&view(Phase::Prefill, 2, 0, 16, false)),
            Take::Query(2)
        );
        // Nothing left in the budget: a later sequence is skipped, the first never is.
        assert_eq!(p.take(&view(Phase::Decode, 1, 4, 0, false)), Take::Skip);
        assert_eq!(p.take(&view(Phase::Prefill, 9, 0, 0, false)), Take::Skip);
        assert_eq!(
            p.take(&view(Phase::Prefill, 9, 0, 0, true)),
            Take::Query(1),
            "the first takes at least one"
        );
        // A recurrent model's chunk is a page; align trims to the last boundary crossed.
        let mut v = view(Phase::Prefill, 5, 8, 16, false);
        v.recurrent = true;
        v.align = true;
        assert_eq!(p.take(&v), Take::Query(4), "chunk is page_tokens");
        v.pending = 5;
        v.computed = 2;
        assert_eq!(
            p.take(&v),
            Take::Query(2),
            "2 + 4 = 6 trimmed to the boundary at 4"
        );
        v.pending = 1;
        v.computed = 12;
        assert_eq!(
            p.take(&v),
            Take::Query(1),
            "a tail below a page is taken whole"
        );
    }

    #[test]
    fn admission_and_preemption_rules() {
        let p = FcfsLazyLru;
        let mut v = AdmissionView {
            request: 1,
            pages_needed: 2,
            pages_free: 2,
            snapshots_needed: 2,
            snapshots_free: 2,
            hit_tokens: 0,
            running: 0,
            max_running: 4,
        };
        assert_eq!(p.admission(&v), Admission::Admit);
        v.pages_free = 1;
        assert_eq!(p.admission(&v), Admission::Hold);
        v.pages_free = 2;
        v.snapshots_free = 1;
        assert_eq!(p.admission(&v), Admission::Hold);
        let run = |id| RunView {
            seq_id: id,
            pages_held: 1,
            generated: 0,
            times_preempted: 0,
        };
        let c = [run(2), run(3)];
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 1,
                candidates: &c
            }),
            Some(1)
        );
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 1,
                candidates: &[]
            }),
            None
        );
    }

    #[test]
    fn the_digest_names_name_version_and_rules() {
        struct Other(u32, &'static str, &'static str);
        impl Policy for Other {
            fn id(&self) -> PolicyId {
                PolicyId {
                    name: self.1,
                    version: self.0,
                }
            }
            fn rules(&self) -> &'static str {
                self.2
            }
            fn admission(&self, v: &AdmissionView) -> Admission {
                FcfsLazyLru.admission(v)
            }
            fn evict(&self, v: &EvictionView<'_>) -> Vec<Victim> {
                FcfsLazyLru.evict(v)
            }
            fn take(&self, v: &SeqView) -> Take {
                FcfsLazyLru.take(v)
            }
            fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
                FcfsLazyLru.preempt(v)
            }
        }
        let d = policy_digest(&FcfsLazyLru);
        assert_eq!(d, policy_digest(&FcfsLazyLru));
        assert_ne!(
            d,
            policy_digest(&Other(2, DEFAULT_POLICY_NAME, DEFAULT_RULES)),
            "version"
        );
        assert_ne!(d, policy_digest(&Other(1, "other", DEFAULT_RULES)), "name");
        assert_ne!(
            d,
            policy_digest(&Other(1, DEFAULT_POLICY_NAME, "other rules")),
            "rules"
        );
    }
}
