//! TypeScript display types for the prediction operator (design section 11, gate P-C8).
//!
//! Feature `ts-bindings` (dev-only). Logic stays in Rust; TypeScript gets generated declarations
//! only, written to `bindings/prediction-operator/` and committed. These are display types, not a
//! storage format: receipts are stored as FlatBuffers (Amendment A1.5).
//!
//! Serialisation rules (section 11): every `u64`/`i64` id, count of observations, and Q32.31 raw
//! value is a decimal string, because JavaScript numbers lose integers above 2^53; f64 report
//! values are numbers; digests and keys are lowercase hex; enums are string unions. The fields
//! here are already `String` where the rule says string, so the generated types need no overrides.
//!
//! `cargo test --features ts-bindings export_bindings` fails if the committed files differ from
//! what the Rust types generate; run it with `RT_TS_BINDINGS_UPDATE=1` to rewrite them.

use super::law::{Dir, Status as LawStatus};
use super::observe::ConvState as CoreConvState;
use super::operator::{Bases as OpBases, NoObservation, Reading as OpReading};
use super::receipts::Receipt;
use ts_rs::TS;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Regulator status (from `status_q`).
#[derive(TS, Clone, Copy, Debug, PartialEq, Eq)]
#[ts(rename = "Status", rename_all = "snake_case", export_to = "prediction-operator/")]
pub enum StatusTs {
    Strained,
    Holding,
    Charged,
}

impl From<LawStatus> for StatusTs {
    fn from(s: LawStatus) -> Self {
        match s {
            LawStatus::Strained => Self::Strained,
            LawStatus::Holding => Self::Holding,
            LawStatus::Charged => Self::Charged,
        }
    }
}

/// Why a step produced no observation.
#[derive(TS, Clone, Copy, Debug, PartialEq, Eq)]
#[ts(rename = "SkipReason", rename_all = "snake_case", export_to = "prediction-operator/")]
pub enum SkipReasonTs {
    NoDrafts,
    EngineError,
    Cancelled,
    RollbackFailure,
}

impl From<NoObservation> for SkipReasonTs {
    fn from(n: NoObservation) -> Self {
        match n {
            NoObservation::NoDrafts => Self::NoDrafts,
            NoObservation::EngineError => Self::EngineError,
            NoObservation::Cancelled => Self::Cancelled,
            NoObservation::RollbackFailure => Self::RollbackFailure,
        }
    }
}

/// Direction of a law step.
#[derive(TS, Clone, Copy, Debug, PartialEq, Eq)]
#[ts(rename = "Direction", rename_all = "snake_case", export_to = "prediction-operator/")]
pub enum DirectionTs {
    Strain,
    Recover,
}

impl From<Dir> for DirectionTs {
    fn from(d: Dir) -> Self {
        match d {
            Dir::Strain => Self::Strain,
            Dir::Recover => Self::Recover,
        }
    }
}

/// Frozen per policy version.
#[derive(TS, Clone, Debug, PartialEq, Eq)]
#[ts(rename = "Bases", export_to = "prediction-operator/")]
pub struct BasesTs {
    pub l_base: u32,
    pub lanes_base: u32,
}

impl From<OpBases> for BasesTs {
    fn from(b: OpBases) -> Self {
        Self { l_base: b.l_base, lanes_base: b.lanes_base }
    }
}

/// Definition tags every reading and receipt carries (law L7).
#[derive(TS, Clone, Debug, PartialEq, Eq)]
#[ts(rename = "DefTags", export_to = "prediction-operator/")]
pub struct DefTagsTs {
    pub conv_def: String,
    pub obs_def: String,
    pub op_def: String,
    pub policy_version: u32,
}

/// Regulator state shared by every adapter.
#[derive(TS, Clone, Debug, PartialEq)]
#[ts(rename = "ConvState", export_to = "prediction-operator/")]
pub struct ConvStateTs {
    pub z: f64,
    pub step: String,
    pub dev_scale: f64,
}

impl From<&CoreConvState> for ConvStateTs {
    fn from(c: &CoreConvState) -> Self {
        Self { z: c.z, step: c.step.to_string(), dev_scale: c.dev_scale }
    }
}

/// One operator reading (section 7).
#[derive(TS, Clone, Debug, PartialEq)]
#[ts(rename = "Reading", export_to = "prediction-operator/")]
pub struct ReadingTs {
    pub seq_id: String,
    pub key: String,
    pub tags: DefTagsTs,
    pub step: String,
    /// Report only.
    pub z: f64,
    /// Report only.
    pub kappa: f64,
    /// Q32.31 raw, control.
    pub z_q: String,
    /// Q32.31 raw, control.
    pub kappa_q: String,
    pub status: StatusTs,
    pub l_cap: u32,
    pub lanes_cap: u32,
    pub mu: Option<f64>,
}

impl From<&OpReading> for ReadingTs {
    fn from(r: &OpReading) -> Self {
        Self {
            seq_id: r.seq_id.to_string(),
            key: hex(&r.key),
            tags: DefTagsTs {
                conv_def: r.conv_def.to_string(),
                obs_def: r.obs_def.to_string(),
                op_def: r.op_def.to_string(),
                policy_version: r.policy_version.0,
            },
            step: r.step.to_string(),
            z: r.z,
            kappa: r.kappa,
            z_q: r.z_q.0.to_string(),
            kappa_q: r.kappa_q.0.to_string(),
            status: r.status.into(),
            l_cap: r.l_cap,
            lanes_cap: r.lanes_cap,
            mu: r.mu,
        }
    }
}

/// Display form of one stored RTPR receipt plus its digest.
#[derive(TS, Clone, Debug, PartialEq)]
#[ts(rename = "ObservationReceipt", export_to = "prediction-operator/")]
pub struct ObservationReceiptTs {
    pub seq_id: String,
    pub step_plan_id: String,
    pub step_receipt: String,
    pub key: String,
    pub tags: DefTagsTs,
    pub drafted: u32,
    pub accepted: u32,
    pub observed: bool,
    pub skip_reason: Option<SkipReasonTs>,
    pub first_observation: bool,
    pub q: f64,
    pub mu_prev: f64,
    pub e: f64,
    pub w: f64,
    pub dir: Option<DirectionTs>,
    pub z_prev: f64,
    pub z: f64,
    pub z_q: String,
    pub kappa_q: String,
    pub status: Option<StatusTs>,
    pub l_cap: u32,
    pub lanes_cap: u32,
    pub operator_ns: String,
    pub step: String,
    pub mu: f64,
    pub receipt_digest: String,
}

impl ObservationReceiptTs {
    /// From a decoded receipt and its digest. Unknown codes fail rather than guess.
    pub fn from_receipt(r: &Receipt, digest: &[u8; 32]) -> Result<Self, String> {
        let skip_reason = match r.skip_reason {
            0 => None,
            1 => Some(SkipReasonTs::NoDrafts),
            2 => Some(SkipReasonTs::EngineError),
            3 => Some(SkipReasonTs::Cancelled),
            4 => Some(SkipReasonTs::RollbackFailure),
            other => return Err(format!("unknown skip_reason code {other}")),
        };
        let dir = match r.dir {
            0 => None,
            1 => Some(DirectionTs::Strain),
            2 => Some(DirectionTs::Recover),
            other => return Err(format!("unknown dir code {other}")),
        };
        let status = match r.status {
            0 => None,
            1 => Some(StatusTs::Strained),
            2 => Some(StatusTs::Holding),
            3 => Some(StatusTs::Charged),
            other => return Err(format!("unknown status code {other}")),
        };
        Ok(Self {
            seq_id: r.seq_id.to_string(),
            step_plan_id: r.step_plan_id.to_string(),
            step_receipt: hex(&r.step_receipt),
            key: hex(&r.key),
            tags: DefTagsTs {
                conv_def: r.conv_def.clone(),
                obs_def: r.obs_def.clone(),
                op_def: r.op_def.clone(),
                policy_version: r.policy_version,
            },
            drafted: r.drafted,
            accepted: r.accepted,
            observed: r.observed,
            skip_reason,
            first_observation: r.first_observation,
            q: r.q,
            mu_prev: r.mu_prev,
            e: r.e,
            w: r.w,
            dir,
            z_prev: r.z_prev,
            z: r.z,
            z_q: r.z_q.to_string(),
            kappa_q: r.kappa_q.to_string(),
            status,
            l_cap: r.l_cap,
            lanes_cap: r.lanes_cap,
            operator_ns: r.operator_ns.to_string(),
            step: r.step.to_string(),
            mu: r.mu,
            receipt_digest: hex(digest),
        })
    }
}

/// One Elle parity record (an `O` line of `fixtures/predict/elle_conviction_v1.txt`), for
/// displaying parity results. Elle's price adapter itself is test-only (Amendment A1.1).
#[derive(TS, Clone, Debug, PartialEq)]
#[ts(rename = "ElleParityRecord", export_to = "prediction-operator/")]
pub struct ElleParityRecordTs {
    pub path_id: u32,
    pub price: f64,
    pub z: f64,
    pub step: String,
    pub dev_scale: f64,
    pub prev_price: f64,
    pub kappa: f64,
    pub status: StatusTs,
    pub target_fraction: f64,
    pub trim: f64,
    /// Distance from Elle's kappa in units in the last place (Amendment A2 bound: 2).
    pub kappa_ulps: u32,
}

/// (file name, generated TypeScript) for every exported type, in a fixed order.
pub fn generated() -> Vec<(&'static str, String)> {
    let cfg = ts_rs::Config::new();
    let one = |name: &'static str, s: Result<String, ts_rs::ExportError>| (name, s.expect(name));
    vec![
        one("Status.ts", StatusTs::export_to_string(&cfg)),
        one("SkipReason.ts", SkipReasonTs::export_to_string(&cfg)),
        one("Direction.ts", DirectionTs::export_to_string(&cfg)),
        one("Bases.ts", BasesTs::export_to_string(&cfg)),
        one("DefTags.ts", DefTagsTs::export_to_string(&cfg)),
        one("ConvState.ts", ConvStateTs::export_to_string(&cfg)),
        one("Reading.ts", ReadingTs::export_to_string(&cfg)),
        one("ObservationReceipt.ts", ObservationReceiptTs::export_to_string(&cfg)),
        one("ElleParityRecord.ts", ElleParityRecordTs::export_to_string(&cfg)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::predict::operator::{pooled_key, Bases, Outcome, PolicyVersion, PredictionOperator};
    use crate::rt::predict::receipts::{decode, encode, receipt_digest, receipt_of, ReceiptContext};
    use std::path::PathBuf;

    fn dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bindings/prediction-operator")
    }

    /// P-C8: committed bindings equal what the Rust types generate (or rewrite them on request).
    #[test]
    fn export_bindings() {
        let update = std::env::var("RT_TS_BINDINGS_UPDATE").as_deref() == Ok("1");
        if update {
            std::fs::create_dir_all(dir()).unwrap();
        }
        for (name, ts) in generated() {
            let path = dir().join(name);
            if update {
                std::fs::write(&path, &ts).unwrap();
            } else {
                let committed = std::fs::read_to_string(&path)
                    .unwrap_or_else(|_| panic!("{name} missing: run with RT_TS_BINDINGS_UPDATE=1"));
                assert_eq!(committed, ts, "{name} is stale: run with RT_TS_BINDINGS_UPDATE=1 and commit");
            }
        }
    }

    #[test]
    fn p_c8_shapes_follow_the_serialisation_rules() {
        let g: std::collections::BTreeMap<_, _> = generated().into_iter().collect();
        assert!(g["Status.ts"].contains(r#""strained" | "holding" | "charged""#), "{}", g["Status.ts"]);
        assert!(g["SkipReason.ts"].contains(r#""no_drafts" | "engine_error" | "cancelled" | "rollback_failure""#));
        let reading = &g["Reading.ts"];
        for frag in ["seq_id: string", "z_q: string", "kappa_q: string", "step: string", "z: number",
                     "mu: number | null", "status: Status", "tags: DefTags"] {
            assert!(reading.contains(frag), "Reading.ts lacks `{frag}`:\n{reading}");
        }
        let receipt = &g["ObservationReceipt.ts"];
        for frag in ["operator_ns: string", "skip_reason: SkipReason | null", "dir: Direction | null",
                     "status: Status | null", "receipt_digest: string"] {
            assert!(receipt.contains(frag), "ObservationReceipt.ts lacks `{frag}`:\n{receipt}");
        }
        for (name, ts) in &g {
            assert!(!ts.contains("bigint"), "{name} uses bigint; integers above 2^53 must be strings");
        }
    }

    #[test]
    fn p_c8_conversions_keep_large_integers_exact() {
        let mut o = PredictionOperator::new(Bases { l_base: 16, lanes_base: 4 }, PolicyVersion(3)).unwrap();
        let key = pooled_key();
        o.observe(u64::MAX, key, 8, 8).unwrap();
        let r = o.observe(u64::MAX, key, 8, 0).unwrap();
        let t = ReadingTs::from(&r);
        assert_eq!(t.seq_id, "18446744073709551615");
        assert_eq!(t.key.len(), 64);
        assert!(t.key.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(t.z_q, r.z_q.0.to_string());
        assert!(t.z_q.starts_with('-'), "a strain leaves a negative z_q: {}", t.z_q);
        let outcome = o.observe_outcome(u64::MAX, key, 0, 0);
        assert!(matches!(outcome, Outcome::Skipped(_)));
        let ctx = ReceiptContext { step_plan_id: u64::MAX - 1, step_receipt: [0xAB; 32], operator_ns: 1 << 60 };
        let bytes = encode(&receipt_of(&outcome, &ctx));
        let rec = decode(&bytes).unwrap();
        let ts = ObservationReceiptTs::from_receipt(&rec, &receipt_digest(&bytes)).unwrap();
        assert_eq!(ts.step_plan_id, "18446744073709551614");
        assert_eq!(ts.operator_ns, "1152921504606846976");
        assert_eq!(ts.skip_reason, Some(SkipReasonTs::NoDrafts));
        assert_eq!((ts.status, ts.dir), (None, None));
        assert_eq!(ts.step_receipt, "ab".repeat(32));
    }
}
