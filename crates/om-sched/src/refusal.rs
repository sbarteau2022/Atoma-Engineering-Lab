//! Typed refusals: every way the core says no, as data.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6). The source
//! (`sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`) kept no
//! record of its inputs or its decisions (audit F9 and F10,
//! `evidence/intake/scheduler/AUDIT.txt`). No source file is carried.
//!
//! A [`Refusal`] is a [`RefusalKind`], the id of the request it concerns (0
//! when it concerns none) and three numbers whose names the kind fixes. It is
//! encoded into the decision log as it is, and it displays in the house shape
//! `<site>: <what is wrong> (<key>=<value>, ...)`.
//!
//! A refusal of an ordinary input changes no state: every check that can
//! refuse runs before the first change (finding F4); only the `rejected`
//! counter moves. The three kinds that mean a bug rather than a bad input,
//! [`RefusalKind::Invariant`], [`RefusalKind::PolicyAnswer`] and
//! [`RefusalKind::DraftAnswer`], latch the core as faulted; the core then
//! refuses every later input with [`RefusalKind::Faulted`] and the cause stays
//! readable.

use om_ir::OmError;
use std::fmt;

/// Which internal invariant broke, for [`RefusalKind::Invariant`]; the first
/// detail number of such a refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum InvariantSite {
    /// The plan the core built failed the plan validator.
    PlanInvalid = 1,
    /// A running sequence named by the core was not found.
    RunningLookup = 2,
    /// The page accounting no longer adds up.
    PagesConservation = 3,
    /// The snapshot accounting no longer adds up.
    SnapshotsConservation = 4,
    /// An owned snapshot the core must hold is missing.
    OwnedSnapshot = 5,
    /// A cached block's bookkeeping is missing.
    BlockBookkeeping = 6,
    /// A page the core must be able to take is not free.
    FreePage = 7,
    /// A snapshot the core must be able to take is not free.
    FreeSnapshot = 8,
    /// A per-request map has no entry for a live request.
    RequestMaps = 9,
    /// A cached snapshot a hit relies on is missing.
    CachedSnapshot = 10,
    /// A session was handed a receipt that does not continue its log.
    LogChain = 11,
    /// The core answered an input with an output that input never gets: the
    /// first number is the input's code, the second the output's (see
    /// `machine::Session`).
    UnexpectedOutput = 12,
    /// The typed DAG refused a path the core built itself.
    Dag = 13,
}

impl InvariantSite {
    /// The numeric code written to the log.
    pub const fn code(self) -> u64 {
        self as u64
    }

    /// The site a code names.
    pub fn from_code(code: u64) -> Option<InvariantSite> {
        Some(match code {
            1 => InvariantSite::PlanInvalid,
            2 => InvariantSite::RunningLookup,
            3 => InvariantSite::PagesConservation,
            4 => InvariantSite::SnapshotsConservation,
            5 => InvariantSite::OwnedSnapshot,
            6 => InvariantSite::BlockBookkeeping,
            7 => InvariantSite::FreePage,
            8 => InvariantSite::FreeSnapshot,
            9 => InvariantSite::RequestMaps,
            10 => InvariantSite::CachedSnapshot,
            11 => InvariantSite::LogChain,
            12 => InvariantSite::UnexpectedOutput,
            13 => InvariantSite::Dag,
            _ => return None,
        })
    }

    fn name(code: u64) -> &'static str {
        match InvariantSite::from_code(code) {
            Some(InvariantSite::PlanInvalid) => "plan-invalid",
            Some(InvariantSite::RunningLookup) => "running-lookup",
            Some(InvariantSite::PagesConservation) => "pages-conservation",
            Some(InvariantSite::SnapshotsConservation) => "snapshots-conservation",
            Some(InvariantSite::OwnedSnapshot) => "owned-snapshot",
            Some(InvariantSite::BlockBookkeeping) => "block-bookkeeping",
            Some(InvariantSite::FreePage) => "free-page",
            Some(InvariantSite::FreeSnapshot) => "free-snapshot",
            Some(InvariantSite::RequestMaps) => "request-maps",
            Some(InvariantSite::CachedSnapshot) => "cached-snapshot",
            Some(InvariantSite::LogChain) => "log-chain",
            Some(InvariantSite::UnexpectedOutput) => "unexpected-output",
            Some(InvariantSite::Dag) => "dag",
            None => "unknown",
        }
    }
}

macro_rules! kinds {
    ( $( $variant:ident = $code:literal, $site:literal, $what:literal, [$k0:literal, $k1:literal, $k2:literal]; )* ) => {
        /// What was refused. The code is what the log stores.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u8)]
        pub enum RefusalKind {
            $( $variant = $code, )*
        }

        impl RefusalKind {
            /// Every kind, in code order.
            pub const ALL: &'static [RefusalKind] = &[ $( RefusalKind::$variant, )* ];

            /// The code written to the log. Code 0 is never used.
            pub const fn code(self) -> u8 {
                self as u8
            }

            /// The kind a code names.
            pub fn from_code(code: u8) -> Option<RefusalKind> {
                match code {
                    $( $code => Some(RefusalKind::$variant), )*
                    _ => None,
                }
            }

            /// The site that refuses: the part before the colon.
            pub const fn site(self) -> &'static str {
                match self { $( RefusalKind::$variant => $site, )* }
            }

            /// What is wrong, in words.
            pub const fn what(self) -> &'static str {
                match self { $( RefusalKind::$variant => $what, )* }
            }

            /// The names of the three detail numbers; an empty name is unused.
            pub const fn keys(self) -> [&'static str; 3] {
                match self { $( RefusalKind::$variant => [$k0, $k1, $k2], )* }
            }
        }
    };
}

kinds! {
    EmptyPrompt = 1, "sched.submit", "the prompt is empty", ["", "", ""];
    ZeroMaxNew = 2, "sched.submit", "max_new_tokens must be at least 1", ["", "", ""];
    TokenOutOfVocab = 3, "sched.submit", "a prompt token is not below vocab_size", ["token", "vocab_size", ""];
    PositionsOverflow = 4, "sched.submit", "prompt plus max_new_tokens exceeds the u32 position space", ["prompt_len", "max_new", ""];
    BadSampling = 5, "sched.submit", "seeded sampling needs a finite temperature above 0 and 0 < top_p <= 1", ["", "", ""];
    FieldTooLong = 6, "sched.submit", "a field is longer than the encoding limit", ["field", "len", "max"];
    ExceedsPool = 7, "sched.submit", "prompt plus max_new_tokens cannot fit the page pool", ["need_pages", "pool_pages", "page_tokens"];
    DuplicateId = 8, "sched.submit", "a live request already has this id", ["", "", ""];
    QueueFull = 9, "sched.submit", "the waiting queue is full", ["waiting", "max_waiting", ""];
    DeadlinePassed = 10, "sched.submit", "the deadline is not after the current tick", ["deadline", "now", ""];
    UnknownRequest = 11, "sched.cancel", "no live request has this id", ["", "", ""];
    AlreadyCancelling = 12, "sched.cancel", "the request is already being finished", ["", "", ""];
    TickRegressed = 13, "sched.tick", "the tick is below the last tick", ["now", "last", ""];
    NoStepInFlight = 14, "sched.complete", "no step is in flight", ["plan_id", "", ""];
    PlanIdMismatch = 15, "sched.complete", "the result is for another plan than the one in flight", ["plan_id", "in_flight", ""];
    PlanAlreadyCompleted = 16, "sched.complete", "this plan was already completed", ["plan_id", "", ""];
    ResultSetMismatch = 17, "sched.complete", "the results do not cover exactly the plan's sequences", ["results", "plan_seqs", "seq_id"];
    ResultTokens = 18, "sched.complete", "an OK sequence must carry one token more than its accepted drafts", ["token_count", "accepted_drafts", ""];
    ResultTokenOutOfVocab = 19, "sched.complete", "a sampled token is not below vocab_size", ["token", "vocab_size", ""];
    ResultTokensOutside = 20, "sched.complete", "a result row names tokens outside the token buffer", ["token_offset", "token_count", "tokens"];
    StatusInconsistent = 21, "sched.complete", "the plan status is not the first failing sequence's status", ["status", "expected", ""];
    StepStatusOk = 22, "sched.complete", "a failed step must carry a failing status", ["plan_id", "", ""];
    AdoptNotIdle = 23, "sched.adopt", "the scheduler is not idle", ["", "", ""];
    AdoptCacheOff = 24, "sched.adopt", "the prefix cache is off", ["", "", ""];
    AdoptBlockSize = 25, "sched.adopt", "the tokens are not exactly one block", ["tokens", "page_tokens", ""];
    AdoptTokenOutOfVocab = 26, "sched.adopt", "a block token is not below vocab_size", ["token", "vocab_size", ""];
    AdoptParentMissing = 27, "sched.adopt", "the parent block is not cached", ["", "", ""];
    AdoptDuplicate = 28, "sched.adopt", "the block is already cached", ["", "", ""];
    AdoptNoRoom = 29, "sched.adopt", "no free page, or fewer than two free snapshots would remain", ["free_pages", "free_snapshots", ""];
    ConfigPageTokens = 30, "sched.open", "page_tokens must be a power of two", ["page_tokens", "", ""];
    ConfigLimits = 31, "sched.open", "need 1 <= max_running <= max_seqs_per_step <= 256", ["max_running", "max_seqs_per_step", "max"];
    ConfigBudget = 32, "sched.open", "token_budget and prefill_chunk must be in 1..=1048576, vocab_size above 0", ["token_budget", "prefill_chunk", "vocab_size"];
    ConfigPool = 33, "sched.open", "page or snapshot references are duplicated, dead or outside the engine pool", ["pages", "snapshots", ""];
    ConfigRecurrentSnapshots = 34, "sched.open", "a recurrent model needs at least 2 snapshots", ["snapshots", "", ""];
    ConfigCheckpointStride = 41, "sched.open", "checkpoint stride is absent", ["", "", ""];
    ConfigCheckpointStrideZero = 42, "sched.open", "checkpoint stride is zero", ["", "", ""];
    ConfigQueue = 35, "sched.open", "max_waiting must be at least 1", ["max_waiting", "", ""];
    Invariant = 36, "sched.invariant", "an internal invariant broke", ["site", "a", "b"];
    Faulted = 37, "sched.fault", "the scheduler stopped after an internal fault", ["fault_kind", "a", "b"];
    PolicyAnswer = 38, "sched.policy", "a policy answered outside the options it was given", ["point", "answer", "options"];
    ZeroId = 40, "sched.submit", "request id 0 is reserved", ["", "", ""];
    AlreadyOpen = 39, "sched.open", "the scheduler is already open", ["", "", ""];
    ConfigPrefixIndex = 43, "sched.open", "the typed-DAG prefix index needs the prefix cache on and persistence off", ["prefix_cache", "persist", ""];
    SpansNotTiled = 44, "sched.submit", "the spans do not tile the prompt in order", ["spans", "prompt_len", ""];
    TypedNeedsDag = 45, "sched.submit", "a typed submit needs the typed-DAG prefix index", ["", "", ""];
    DraftAnswer = 47, "sched.policy", "a policy's drafts are more than the cap, outside the vocabulary or hold a stop token", ["drafts", "cap", "token"];
    ResultDrafts = 48, "sched.complete", "the accepted drafts are more than were planned or are not the planned ones", ["accepted_drafts", "drafts", "position"];
    ConfigSpill = 49, "sched.open", "spilling checkpoints needs a recurrent model, the prefix cache on and restart persistence off", ["has_recurrent", "prefix_cache", "persist"];
    SpillNotPending = 50, "sched.spill", "no evicted checkpoint of this block waits for its spill", ["", "", ""];
    PageSpillNotPending = 51, "sched.spill", "no evicted page of this block waits for its spill", ["", "", ""];
    DiskBudget = 53, "sched.spill", "a disk budget needs a run that spills, comes before its first spill, and names the same two sizes, not 0, each time", ["bytes", "page_bytes", "snapshot_bytes"];
    ForcedReply = 52, "sched.submit", "a forced reply must hold exactly max_new_tokens tokens, each below vocab_size, with a stop token only at its end", ["forced", "max_new", "token"];
    ConfigPieces = 54, "sched.open", "pieces that end where spans end need a recurrent model, a length of whole pages, and under a prefix cache the typed index with a state at every page", ["piece_tokens", "page_tokens", "checkpoint_stride"];
    ConfigDagBudget = 46, "sched.open", "under the typed-DAG prefix index the step budget must hold a whole planned chunk beside a decode of every other running request", ["token_budget", "chunk", "max_running"];
}

/// One refusal: what, for which request, and three numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub kind: RefusalKind,
    /// The request the refusal concerns, or 0.
    pub request: u64,
    pub detail: [u64; 3],
}

impl Refusal {
    /// A refusal of `kind` with no request and no detail.
    pub const fn of(kind: RefusalKind) -> Refusal {
        Refusal {
            kind,
            request: 0,
            detail: [0; 3],
        }
    }

    /// A refusal for `request` with detail numbers.
    pub const fn new(kind: RefusalKind, request: u64, detail: [u64; 3]) -> Refusal {
        Refusal {
            kind,
            request,
            detail,
        }
    }

    /// A broken internal invariant at `site`, with two numbers that name it.
    pub const fn invariant(site: InvariantSite, a: u64, b: u64) -> Refusal {
        Refusal::new(RefusalKind::Invariant, 0, [site.code(), a, b])
    }

    /// Whether this refusal means a bug (and so latches the core).
    pub const fn is_fault(&self) -> bool {
        matches!(
            self.kind,
            RefusalKind::Invariant | RefusalKind::PolicyAnswer | RefusalKind::DraftAnswer
        )
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} (", self.kind.site(), self.kind.what())?;
        let mut first = true;
        let mut sep = |f: &mut fmt::Formatter<'_>| -> fmt::Result {
            if first {
                first = false;
                Ok(())
            } else {
                f.write_str(", ")
            }
        };
        if self.request != 0 {
            sep(f)?;
            write!(f, "request={}", self.request)?;
        }
        for (key, value) in self.kind.keys().iter().zip(self.detail) {
            if key.is_empty() {
                continue;
            }
            sep(f)?;
            if self.kind == RefusalKind::Invariant && *key == "site" {
                write!(f, "site={}", InvariantSite::name(value))?;
            } else {
                write!(f, "{key}={value}")?;
            }
        }
        f.write_str(")")
    }
}

impl std::error::Error for Refusal {}

impl From<Refusal> for OmError {
    fn from(r: Refusal) -> OmError {
        OmError::Refused(r.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn codes_are_unique_nonzero_and_round_trip() {
        let mut seen = BTreeSet::new();
        for &k in RefusalKind::ALL {
            assert_ne!(k.code(), 0);
            assert!(seen.insert(k.code()), "{k:?}");
            assert_eq!(RefusalKind::from_code(k.code()), Some(k));
            assert!(k.site().starts_with("sched."), "{k:?}");
            assert!(!k.what().is_empty());
        }
        assert_eq!(RefusalKind::from_code(0), None);
        assert_eq!(RefusalKind::from_code(200), None);
    }

    #[test]
    fn invariant_site_codes_round_trip() {
        for code in 1u64..=13 {
            assert!(
                InvariantSite::from_code(code).is_some(),
                "site code {code} must map"
            );
        }
        assert!(InvariantSite::from_code(0).is_none());
        assert!(InvariantSite::from_code(14).is_none());
    }

    #[test]
    fn display_has_the_house_shape() {
        let r = Refusal::new(RefusalKind::ExceedsPool, 7, [26, 16, 4]);
        assert_eq!(
            r.to_string(),
            "sched.submit: prompt plus max_new_tokens cannot fit the page pool \
             (request=7, need_pages=26, pool_pages=16, page_tokens=4)"
        );
        let inv = Refusal::invariant(InvariantSite::FreePage, 3, 4);
        assert_eq!(
            inv.to_string(),
            "sched.invariant: an internal invariant broke (site=free-page, a=3, b=4)"
        );
        let e: OmError = r.into();
        assert!(matches!(e, OmError::Refused(_)));
    }
}
