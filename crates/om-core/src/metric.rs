//! A derived metric: bytes read per output token, from receipts alone.
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! This is the number the plan's kernel-fitness measure is built on (K-R8).
//! It is computed from what a request receipt states, so it is only as
//! available as the counters are: when the engine that produced the receipts
//! reported no per-kernel bytes, the weight part is `NotReported` with the
//! reason, never zero. The ratio is kept exact (bytes over tokens); turning it
//! into a float is the caller's act.

use crate::log::CoreLog;
use crate::receipt::RequestReceipt;
use om_ir::core::Reported;
use om_ir::OmError;

/// An exact ratio of bytes read to output tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerToken {
    pub bytes: u64,
    pub tokens: u32,
}

impl PerToken {
    /// The ratio as a float.
    pub fn as_f64(&self) -> f64 {
        self.bytes as f64 / f64::from(self.tokens)
    }
}

/// Bytes read per output token, by kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytesRead {
    /// Weight and scale bytes (the sum of the launches' reads).
    pub weights: Reported<PerToken>,
    /// Key/value bytes.
    pub kv: Reported<PerToken>,
    /// Both; reported only when both are.
    pub total: Reported<PerToken>,
}

fn ratio(bytes: &Reported<u64>, tokens: u32) -> Reported<PerToken> {
    match bytes {
        Reported::Value(b) => Reported::Value(PerToken { bytes: *b, tokens }),
        Reported::NotReported(r) => Reported::NotReported(*r),
    }
}

fn combine(
    weights: &Reported<u64>,
    kv: &Reported<u64>,
    tokens: u32,
    context: &str,
) -> Result<BytesRead, OmError> {
    let total = match (weights, kv) {
        (Reported::Value(a), Reported::Value(b)) => {
            let sum = a.checked_add(*b).ok_or_else(|| {
                OmError::Refused(format!(
                    "core.metric: the bytes read do not fit 64 bits ({context}, weights={a}, kv={b})"
                ))
            })?;
            Reported::Value(PerToken { bytes: sum, tokens })
        }
        (Reported::NotReported(r), _) | (_, Reported::NotReported(r)) => Reported::NotReported(*r),
    };
    Ok(BytesRead {
        weights: ratio(weights, tokens),
        kv: ratio(kv, tokens),
        total,
    })
}

fn no_tokens(context: &str) -> OmError {
    OmError::Refused(format!(
        "core.metric: no output tokens, so there is no per-token rate ({context})"
    ))
}

/// The rate of one request. Refuses a request that produced no tokens.
pub fn bytes_read_per_output_token(request: &RequestReceipt) -> Result<BytesRead, OmError> {
    let body = request.body();
    if body.output_tokens == 0 {
        return Err(no_tokens(&format!("request_id={}", body.request_id)));
    }
    combine(
        &body.weight_bytes_read,
        &body.kv_bytes_read,
        body.output_tokens,
        &format!("request_id={}", body.request_id),
    )
}

/// The rate over every request of a log: the sums, not an average of rates.
/// Refuses a log with no output tokens.
pub fn session_bytes_read_per_output_token(log: &CoreLog) -> Result<BytesRead, OmError> {
    let mut tokens = 0u32;
    let mut weights = Reported::Value(0u64);
    let mut kv = Reported::Value(0u64);
    for entry in log.entries() {
        if let crate::receipt::Entry::Request(r) = entry {
            let b = r.body();
            tokens = tokens.checked_add(b.output_tokens).ok_or_else(|| {
                OmError::Refused("core.metric: the output tokens do not fit 32 bits".to_string())
            })?;
            for (total, next) in [
                (&mut weights, &b.weight_bytes_read),
                (&mut kv, &b.kv_bytes_read),
            ] {
                *total = match (&*total, next) {
                    (Reported::Value(a), Reported::Value(c)) => {
                        Reported::Value(a.checked_add(*c).ok_or_else(|| {
                            OmError::Refused(
                                "core.metric: the bytes read do not fit 64 bits (session)"
                                    .to_string(),
                            )
                        })?)
                    }
                    (Reported::Value(_), Reported::NotReported(r)) => Reported::NotReported(*r),
                    (Reported::NotReported(r), _) => Reported::NotReported(*r),
                };
            }
        }
    }
    if tokens == 0 {
        return Err(no_tokens("session"));
    }
    combine(&weights, &kv, tokens, "session")
}
