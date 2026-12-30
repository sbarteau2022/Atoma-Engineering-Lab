//! The request receipt body: why a request ended, its deterministic part, its
//! canonical encoding, and its measured part.
//!
//! Provenance: ours, split out of `ir.rs` on 2026-12-27.
//! `ir.rs` was written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8; no code
//! was carried over from the CoreLM source.

use super::read::Reader;
use super::shared::{
    pages_bytes, put_list, put_refusal, read_pages, read_refusal, read_reported, reported_u32,
    reported_u64,
};
use super::{
    PageRef, Reported, SamplingRule, StepRefusal, CORE_VERSION, REQUEST_ENDS_VERSION,
    REQUEST_MAGIC, REQUEST_TIME_MAGIC,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fmt;

/// Why a request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopReason {
    EndToken,
    Budget,
    Time,
    Refusal,
    /// The caller cancelled the request (added for the scheduler driver: a
    /// cancel is neither a budget, a time limit nor a refusal).
    Cancelled,
    /// The scheduler took the request's pages back to run another sequence
    /// and put it in the queue to be recomputed from its prompt and the
    /// tokens it had produced. The receipts of the recompute are another
    /// request in the log (its prompt holds those tokens).
    Preempted,
}

impl StopReason {
    pub const ALL: &'static [StopReason] = &[
        StopReason::EndToken,
        StopReason::Budget,
        StopReason::Time,
        StopReason::Refusal,
        StopReason::Cancelled,
        StopReason::Preempted,
    ];

    const fn tag(self) -> u8 {
        match self {
            StopReason::EndToken => 1,
            StopReason::Budget => 2,
            StopReason::Time => 3,
            StopReason::Refusal => 4,
            StopReason::Cancelled => 5,
            StopReason::Preempted => 6,
        }
    }
}

/// Which ends a request of version 2 states.
const ENDS_STATE: u8 = 1;
const ENDS_PAGE: u8 = 2;

fn digests_bytes(digests: &[Digest32]) -> Vec<u8> {
    let mut out = Vec::new();
    put_list(&mut out, digests, |o, d| o.extend_from_slice(&d.0));
    out
}

fn read_digests(r: &mut Reader<'_>, field: &str) -> Result<Vec<Digest32>, OmError> {
    r.list(field, 32, |r| r.digest("digest"))
}

named_fields! {
    /// A field of the deterministic part of a request, in encoding order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum RequestField {
        Identity => "identity",
        RequestId => "request_id",
        RequestDigest => "request_digest",
        PromptTokens => "prompt_tokens",
        Sampling => "sampling",
        TokenBudget => "token_budget",
        TimeBudgetMs => "time_budget_ms",
        PagesRestored => "pages_restored",
        PagesPublished => "pages_published",
        SnapshotsRestored => "snapshots_restored",
        SnapshotsPublished => "snapshots_published",
        StepCount => "step_count",
        FirstStep => "first_step",
        LastStep => "last_step",
        OutputDigest => "output_digest",
        OutputTokens => "output_tokens",
        Stop => "stop",
        WeightBytesRead => "weight_bytes_read",
        KvBytesRead => "kv_bytes_read",
        StoreCalls => "store_calls",
        Compiles => "compiles",
        GraphBuilds => "graph_builds",
        Refusals => "refusals",
        StateAtEnd => "state_at_end",
        PageAtEnd => "page_at_end",
        PreviousRequest => "previous_request",
    }
}

impl fmt::Display for RequestField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The deterministic part of one request receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestDeterministic {
    pub identity: Digest32,
    pub request_id: u64,
    /// The opening digest: over the identity, prompt ids, sampling rule,
    /// limits and the pages and snapshots restored. Step 0 links to it.
    pub request_digest: Digest32,
    pub prompt_tokens: u32,
    pub sampling: SamplingRule,
    pub token_budget: u32,
    pub time_budget_ms: u32,
    pub pages_restored: Vec<PageRef>,
    /// The write-behind set.
    pub pages_published: Vec<PageRef>,
    pub snapshots_restored: Vec<Digest32>,
    pub snapshots_published: Vec<Digest32>,
    pub step_count: u32,
    /// All zero for a request with no step.
    pub first_step: Digest32,
    pub last_step: Digest32,
    pub output_digest: Digest32,
    pub output_tokens: u32,
    pub stop: StopReason,
    pub weight_bytes_read: Reported<u64>,
    pub kv_bytes_read: Reported<u64>,
    pub store_calls: Reported<u32>,
    pub compiles: Reported<u32>,
    pub graph_builds: Reported<u32>,
    pub refusals: Vec<StepRefusal>,
    /// The digest of the whole recurrent state after the last step, in a log
    /// whose steps prove what they added to it; `None` in an older log and
    /// where the last step left no state.
    pub state_at_end: Option<Digest32>,
    /// The digest of the whole last page the steps wrote, when its digest in
    /// the last step's receipt is one of rows added to it
    /// ([`crate::Identity::tag_page_row`]); `None` in an older log, and when
    /// the last step's receipt has the whole page's.
    pub page_at_end: Option<Digest32>,
    /// The digest of the request receipt before this one in the session, zero
    /// for the first.
    pub previous_request: Digest32,
}

impl RequestDeterministic {
    /// Every deterministic field with its canonical bytes, in encoding
    /// order, from a destructuring without `..`.
    pub fn fields(&self) -> Vec<(RequestField, Vec<u8>)> {
        let RequestDeterministic {
            identity,
            request_id,
            request_digest,
            prompt_tokens,
            sampling,
            token_budget,
            time_budget_ms,
            pages_restored,
            pages_published,
            snapshots_restored,
            snapshots_published,
            step_count,
            first_step,
            last_step,
            output_digest,
            output_tokens,
            stop,
            weight_bytes_read,
            kv_bytes_read,
            store_calls,
            compiles,
            graph_builds,
            refusals,
            state_at_end,
            page_at_end,
            previous_request,
        } = self;
        let mut refusal_bytes = Vec::new();
        put_list(&mut refusal_bytes, refusals, put_refusal);
        vec![
            (RequestField::Identity, identity.0.to_vec()),
            (RequestField::RequestId, request_id.to_le_bytes().to_vec()),
            (RequestField::RequestDigest, request_digest.0.to_vec()),
            (
                RequestField::PromptTokens,
                prompt_tokens.to_le_bytes().to_vec(),
            ),
            (RequestField::Sampling, sampling.encode()),
            (
                RequestField::TokenBudget,
                token_budget.to_le_bytes().to_vec(),
            ),
            (
                RequestField::TimeBudgetMs,
                time_budget_ms.to_le_bytes().to_vec(),
            ),
            (RequestField::PagesRestored, pages_bytes(pages_restored)),
            (RequestField::PagesPublished, pages_bytes(pages_published)),
            (
                RequestField::SnapshotsRestored,
                digests_bytes(snapshots_restored),
            ),
            (
                RequestField::SnapshotsPublished,
                digests_bytes(snapshots_published),
            ),
            (RequestField::StepCount, step_count.to_le_bytes().to_vec()),
            (RequestField::FirstStep, first_step.0.to_vec()),
            (RequestField::LastStep, last_step.0.to_vec()),
            (RequestField::OutputDigest, output_digest.0.to_vec()),
            (
                RequestField::OutputTokens,
                output_tokens.to_le_bytes().to_vec(),
            ),
            (RequestField::Stop, vec![stop.tag()]),
            (
                RequestField::WeightBytesRead,
                reported_u64(weight_bytes_read),
            ),
            (RequestField::KvBytesRead, reported_u64(kv_bytes_read)),
            (RequestField::StoreCalls, reported_u32(store_calls)),
            (RequestField::Compiles, reported_u32(compiles)),
            (RequestField::GraphBuilds, reported_u32(graph_builds)),
            (RequestField::Refusals, refusal_bytes),
            // Version 2 says before these two which of them are there.
            (
                RequestField::StateAtEnd,
                state_at_end.map_or(Vec::new(), |d| d.0.to_vec()),
            ),
            (
                RequestField::PageAtEnd,
                page_at_end.map_or(Vec::new(), |d| d.0.to_vec()),
            ),
            (RequestField::PreviousRequest, previous_request.0.to_vec()),
        ]
    }

    /// The fields in which two requests differ, in encoding order.
    pub fn differing_fields(&self, other: &RequestDeterministic) -> Vec<RequestField> {
        self.fields()
            .into_iter()
            .zip(other.fields())
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
            .collect()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(REQUEST_MAGIC);
        let ends = u8::from(self.state_at_end.is_some()) * ENDS_STATE
            + u8::from(self.page_at_end.is_some()) * ENDS_PAGE;
        let version = match ends {
            0 => CORE_VERSION,
            _ => REQUEST_ENDS_VERSION,
        };
        out.extend_from_slice(&version.to_le_bytes());
        for (field, bytes) in self.fields() {
            if field == RequestField::StateAtEnd && ends != 0 {
                out.push(ends);
            }
            out.extend_from_slice(&bytes);
        }
        out
    }

    pub fn decode(bytes: &[u8], base: usize) -> Result<RequestDeterministic, OmError> {
        let mut r = Reader::new(bytes, base);
        let version = r.header_of(
            REQUEST_MAGIC,
            "request",
            &[CORE_VERSION, REQUEST_ENDS_VERSION],
        )?;
        let identity = r.digest("identity digest")?;
        let request_id = r.u64("request id")?;
        let request_digest = r.digest("request digest")?;
        let prompt_tokens = r.u32("prompt tokens")?;
        let sampling = SamplingRule::read(&mut r)?;
        let token_budget = r.u32("token budget")?;
        let time_budget_ms = r.u32("time budget")?;
        let pages_restored = read_pages(&mut r, "pages restored count")?;
        let pages_published = read_pages(&mut r, "pages published count")?;
        let snapshots_restored = read_digests(&mut r, "snapshots restored count")?;
        let snapshots_published = read_digests(&mut r, "snapshots published count")?;
        let step_count = r.u32("step count")?;
        let first_step = r.digest("first step digest")?;
        let last_step = r.digest("last step digest")?;
        let output_digest = r.digest("output digest")?;
        let output_tokens = r.u32("output tokens")?;
        let at = r.at();
        let stop = match r.u8("stop reason")? {
            1 => StopReason::EndToken,
            2 => StopReason::Budget,
            3 => StopReason::Time,
            4 => StopReason::Refusal,
            5 => StopReason::Cancelled,
            6 => StopReason::Preempted,
            tag => return Err(r.unknown_tag("stop reason", at, tag)),
        };
        let weight_bytes_read =
            read_reported(&mut r, "weight bytes read", |r| r.u64("weight bytes read"))?;
        let kv_bytes_read = read_reported(&mut r, "kv bytes read", |r| r.u64("kv bytes read"))?;
        let store_calls = read_reported(&mut r, "store calls", |r| r.u32("store calls"))?;
        let compiles = read_reported(&mut r, "compiles", |r| r.u32("compiles"))?;
        let graph_builds = read_reported(&mut r, "graph builds", |r| r.u32("graph builds"))?;
        let refusals = r.list("refusal count", 2, |r| {
            let at = r.at();
            match r.u8("refusal")? {
                0x02 => read_refusal(r),
                tag => Err(r.unknown_tag("refusal", at, tag)),
            }
        })?;
        let ends = match version {
            REQUEST_ENDS_VERSION => {
                let at = r.at();
                match r.u8("ends stated")? {
                    ends @ 1..=3 => ends,
                    tag => return Err(r.unknown_tag("ends stated", at, tag)),
                }
            }
            _ => 0,
        };
        let mut end = |bit: u8, field: &str| (ends & bit != 0).then(|| r.digest(field)).transpose();
        let state_at_end = end(ENDS_STATE, "state at the end")?;
        let page_at_end = end(ENDS_PAGE, "page at the end")?;
        let previous_request = r.digest("previous request digest")?;
        r.finish("request")?;
        Ok(RequestDeterministic {
            identity,
            request_id,
            request_digest,
            prompt_tokens,
            sampling,
            token_budget,
            time_budget_ms,
            pages_restored,
            pages_published,
            snapshots_restored,
            snapshots_published,
            step_count,
            first_step,
            last_step,
            output_digest,
            output_tokens,
            stop,
            weight_bytes_read,
            kv_bytes_read,
            store_calls,
            compiles,
            graph_builds,
            refusals,
            state_at_end,
            page_at_end,
            previous_request,
        })
    }
}

/// The measured part of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestMeasured {
    pub total_wall_ns: u64,
}

impl RequestMeasured {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(REQUEST_TIME_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.total_wall_ns.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8], base: usize) -> Result<RequestMeasured, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(REQUEST_TIME_MAGIC, "request time")?;
        let total_wall_ns = r.u64("total wall ns")?;
        r.finish("request time")?;
        Ok(RequestMeasured { total_wall_ns })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ir::read::tests::message;
    use crate::ir::step::phase_tag;
    use crate::ir::step::tests::step;
    use crate::ir::{NotReportedReason, StepField};
    use om_engine_ir::ids::Phase;
    use om_ir::HoleId;

    fn request() -> RequestDeterministic {
        RequestDeterministic {
            identity: Digest32([1; 32]),
            request_id: 7,
            request_digest: Digest32([2; 32]),
            prompt_tokens: 9,
            sampling: SamplingRule::seeded(5, 0.7, 0.9, 40).unwrap(),
            token_budget: 100,
            time_budget_ms: 60_000,
            pages_restored: vec![PageRef {
                id: 1,
                digest: Digest32([3; 32]),
            }],
            pages_published: vec![PageRef {
                id: 2,
                digest: Digest32([4; 32]),
            }],
            snapshots_restored: vec![Digest32([5; 32])],
            snapshots_published: vec![Digest32([6; 32]), Digest32([7; 32])],
            step_count: 12,
            first_step: Digest32([8; 32]),
            last_step: Digest32([9; 32]),
            output_digest: Digest32([10; 32]),
            output_tokens: 11,
            stop: StopReason::EndToken,
            weight_bytes_read: Reported::Value(1 << 40),
            kv_bytes_read: Reported::NotReported(NotReportedReason::NoKvByteCounter),
            store_calls: Reported::Value(2),
            compiles: Reported::Value(0),
            graph_builds: Reported::Value(1),
            refusals: vec![StepRefusal {
                hole: HoleId::Kernel01,
                operation: None,
            }],
            state_at_end: None,
            page_at_end: None,
            previous_request: Digest32([11; 32]),
        }
    }

    #[test]
    fn a_request_body_round_trips_and_is_refused_cut_anywhere() {
        round_trips(request(), 1);
        let mut with_state = request();
        with_state.state_at_end = Some(Digest32([12; 32]));
        let mut with_page = request();
        with_page.page_at_end = with_state.state_at_end;
        assert_ne!(with_page.encode(), with_state.encode());
        let mut with_both = with_state.clone();
        with_both.page_at_end = Some(Digest32([13; 32]));
        for (r, digests) in [(with_state, 1), (with_page, 1), (with_both, 2)] {
            let more = r.encode().len() - request().encode().len();
            assert_eq!(more, 1 + 32 * digests, "one byte says which are there");
            round_trips(r, 2);
        }
    }

    fn round_trips(r: RequestDeterministic, version: u8) {
        let bytes = r.encode();
        assert_eq!(&bytes[..15], REQUEST_MAGIC);
        assert_eq!(bytes[15..17], [version, 0]);
        assert_eq!(RequestDeterministic::decode(&bytes, 0).unwrap(), r);
        assert_eq!(
            RequestDeterministic::decode(&bytes, 0).unwrap().encode(),
            bytes
        );
        for len in 0..bytes.len() {
            let m = message(RequestDeterministic::decode(&bytes[..len], 5));
            assert!(m.contains("offset="), "{len}: {m}");
        }
        let mut more = bytes.clone();
        more.push(1);
        assert!(RequestDeterministic::decode(&more, 0).is_err());
    }

    #[test]
    fn every_closed_enum_has_distinct_nonzero_tags() {
        let reasons: Vec<u8> = NotReportedReason::ALL.iter().map(|r| r.tag()).collect();
        let mut sorted = reasons.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), reasons.len());
        assert!(reasons.iter().all(|t| *t != 0));
        let phases: Vec<u8> = Phase::ALL.iter().map(|p| phase_tag(*p)).collect();
        assert_eq!(phases, [1, 2, 3]);
        let stops: Vec<u8> = StopReason::ALL.iter().map(|s| s.tag()).collect();
        assert_eq!(stops, [1, 2, 3, 4, 5, 6]);
        // step fields and request fields are listed once each
        let step_names: Vec<&str> = step().fields().iter().map(|f| f.0.name()).collect();
        let all: Vec<&str> = StepField::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(step_names, all);
        let req_names: Vec<&str> = request().fields().iter().map(|f| f.0.name()).collect();
        let all: Vec<&str> = RequestField::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(req_names, all);
    }
}
