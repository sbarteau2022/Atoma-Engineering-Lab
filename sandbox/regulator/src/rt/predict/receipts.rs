//! Prediction-operator receipts as typed FlatBuffers (design 9.3, Amendment A1.5;
//! schema `schema/predict_receipt.fbs`). Built by hand with the builder, like
//! `rt::store::disk_blob`: every field always written, fixed build order, so equal receipts are
//! equal bytes and `receipt_digest` (SHA-256 of the bytes) is reproducible (gate P-C7).
//!
//! Local log format (authoritative): records of `u32 LE length | FlatBuffer bytes | 32-byte digest`.

use super::law::{Dir, Status};
use super::operator::{KeyDigest, NoObservation, Outcome};
use flatbuffers::{FlatBufferBuilder, Follow, InvalidFlatbuffer, Table, Vector, Verifiable, Verifier, VerifierOptions, WIPOffset};
use sha2::{Digest, Sha256};
use std::io::Write;

pub const RECEIPT_FILE_ID: &str = "RTPR";
pub const RECEIPT_VERSION: u16 = 1;

// vtable offsets: 4 + 2 * field index, in schema order.
const VT_VERSION: u16 = 4;
const VT_SEQ_ID: u16 = 6;
const VT_STEP_PLAN_ID: u16 = 8;
const VT_STEP_RECEIPT: u16 = 10;
const VT_KEY: u16 = 12;
const VT_CONV_DEF: u16 = 14;
const VT_OBS_DEF: u16 = 16;
const VT_OP_DEF: u16 = 18;
const VT_POLICY_VERSION: u16 = 20;
const VT_DRAFTED: u16 = 22;
const VT_ACCEPTED: u16 = 24;
const VT_OBSERVED: u16 = 26;
const VT_SKIP_REASON: u16 = 28;
const VT_FIRST_OBS: u16 = 30;
const VT_Q: u16 = 32;
const VT_MU_PREV: u16 = 34;
const VT_E: u16 = 36;
const VT_W: u16 = 38;
const VT_DIR: u16 = 40;
const VT_Z_PREV: u16 = 42;
const VT_Z: u16 = 44;
const VT_Z_Q: u16 = 46;
const VT_KAPPA_Q: u16 = 48;
const VT_STATUS: u16 = 50;
const VT_L_CAP: u16 = 52;
const VT_LANES_CAP: u16 = 54;
const VT_OPERATOR_NS: u16 = 56;
const VT_STEP: u16 = 58;
const VT_MU: u16 = 60;

/// Caller-side facts about the step: plan id, engine step receipt, measured operator time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiptContext {
    pub step_plan_id: u64,
    pub step_receipt: [u8; 32],
    pub operator_ns: u64,
}

/// A decoded receipt: every field of the table.
#[derive(Clone, Debug, PartialEq)]
pub struct Receipt {
    pub version: u16,
    pub seq_id: u64,
    pub step_plan_id: u64,
    pub step_receipt: [u8; 32],
    pub key: KeyDigest,
    pub conv_def: String,
    pub obs_def: String,
    pub op_def: String,
    pub policy_version: u32,
    pub drafted: u32,
    pub accepted: u32,
    pub observed: bool,
    pub skip_reason: u8,
    pub first_observation: bool,
    pub q: f64,
    pub mu_prev: f64,
    pub e: f64,
    pub w: f64,
    pub dir: u8,
    pub z_prev: f64,
    pub z: f64,
    pub z_q: i64,
    pub kappa_q: i64,
    pub status: u8,
    pub l_cap: u32,
    pub lanes_cap: u32,
    pub operator_ns: u64,
    pub step: u64,
    pub mu: f64,
}

pub fn skip_code(why: NoObservation) -> u8 {
    match why {
        NoObservation::NoDrafts => 1,
        NoObservation::EngineError => 2,
        NoObservation::Cancelled => 3,
        NoObservation::RollbackFailure => 4,
    }
}

pub fn status_code(s: Status) -> u8 {
    match s {
        Status::Strained => 1,
        Status::Holding => 2,
        Status::Charged => 3,
    }
}

fn dir_code(d: Dir) -> u8 {
    match d {
        Dir::Strain => 1,
        Dir::Recover => 2,
    }
}

/// Flatten an outcome into the receipt record (fields that do not apply are 0).
pub fn receipt_of(outcome: &Outcome, ctx: &ReceiptContext) -> Receipt {
    let mut r = Receipt {
        version: RECEIPT_VERSION,
        seq_id: 0,
        step_plan_id: ctx.step_plan_id,
        step_receipt: ctx.step_receipt,
        key: [0; 32],
        conv_def: super::law::CONV_DEF.to_string(),
        obs_def: super::OBS_DEF.to_string(),
        op_def: super::OPERATOR_DEF.to_string(),
        policy_version: 0,
        drafted: 0,
        accepted: 0,
        observed: false,
        skip_reason: 0,
        first_observation: false,
        q: 0.0,
        mu_prev: 0.0,
        e: 0.0,
        w: 0.0,
        dir: 0,
        z_prev: 0.0,
        z: 0.0,
        z_q: 0,
        kappa_q: 0,
        status: 0,
        l_cap: 0,
        lanes_cap: 0,
        operator_ns: ctx.operator_ns,
        step: 0,
        mu: 0.0,
    };
    match outcome {
        Outcome::Observed(o) => {
            let rd = &o.reading;
            r.seq_id = rd.seq_id;
            r.key = rd.key;
            r.conv_def = rd.conv_def.to_string();
            r.obs_def = rd.obs_def.to_string();
            r.op_def = rd.op_def.to_string();
            r.policy_version = rd.policy_version.0;
            r.drafted = o.drafted;
            r.accepted = o.accepted;
            r.observed = true;
            r.first_observation = o.detail.is_none();
            r.q = o.q;
            r.mu_prev = o.mu_prev.unwrap_or(0.0);
            r.e = o.e.unwrap_or(0.0);
            if let Some(d) = o.detail {
                r.w = d.w;
                r.dir = dir_code(d.dir);
                r.z_prev = d.z_prev;
            }
            r.z = rd.z;
            r.z_q = rd.z_q.0;
            r.kappa_q = rd.kappa_q.0;
            r.status = status_code(rd.status);
            r.l_cap = rd.l_cap;
            r.lanes_cap = rd.lanes_cap;
            r.step = rd.step;
            r.mu = rd.mu.unwrap_or(0.0);
        }
        Outcome::Skipped(s) => {
            r.seq_id = s.seq_id;
            r.key = s.key;
            r.policy_version = s.policy_version.0;
            r.drafted = s.drafted;
            r.accepted = s.accepted;
            r.skip_reason = skip_code(s.why);
            r.l_cap = s.l_cap;
            r.lanes_cap = s.lanes_cap;
        }
    }
    r
}

/// Canonical FlatBuffers bytes of a receipt.
pub fn encode(r: &Receipt) -> Vec<u8> {
    let mut b = FlatBufferBuilder::with_capacity(512);
    let step_receipt = b.create_vector(&r.step_receipt);
    let key = b.create_vector(&r.key);
    let conv_def = b.create_string(&r.conv_def);
    let obs_def = b.create_string(&r.obs_def);
    let op_def = b.create_string(&r.op_def);
    let start = b.start_table();
    b.push_slot_always::<u16>(VT_VERSION, r.version);
    b.push_slot_always::<u64>(VT_SEQ_ID, r.seq_id);
    b.push_slot_always::<u64>(VT_STEP_PLAN_ID, r.step_plan_id);
    b.push_slot_always::<WIPOffset<_>>(VT_STEP_RECEIPT, step_receipt);
    b.push_slot_always::<WIPOffset<_>>(VT_KEY, key);
    b.push_slot_always::<WIPOffset<_>>(VT_CONV_DEF, conv_def);
    b.push_slot_always::<WIPOffset<_>>(VT_OBS_DEF, obs_def);
    b.push_slot_always::<WIPOffset<_>>(VT_OP_DEF, op_def);
    b.push_slot_always::<u32>(VT_POLICY_VERSION, r.policy_version);
    b.push_slot_always::<u32>(VT_DRAFTED, r.drafted);
    b.push_slot_always::<u32>(VT_ACCEPTED, r.accepted);
    b.push_slot_always::<bool>(VT_OBSERVED, r.observed);
    b.push_slot_always::<u8>(VT_SKIP_REASON, r.skip_reason);
    b.push_slot_always::<bool>(VT_FIRST_OBS, r.first_observation);
    b.push_slot_always::<f64>(VT_Q, r.q);
    b.push_slot_always::<f64>(VT_MU_PREV, r.mu_prev);
    b.push_slot_always::<f64>(VT_E, r.e);
    b.push_slot_always::<f64>(VT_W, r.w);
    b.push_slot_always::<u8>(VT_DIR, r.dir);
    b.push_slot_always::<f64>(VT_Z_PREV, r.z_prev);
    b.push_slot_always::<f64>(VT_Z, r.z);
    b.push_slot_always::<i64>(VT_Z_Q, r.z_q);
    b.push_slot_always::<i64>(VT_KAPPA_Q, r.kappa_q);
    b.push_slot_always::<u8>(VT_STATUS, r.status);
    b.push_slot_always::<u32>(VT_L_CAP, r.l_cap);
    b.push_slot_always::<u32>(VT_LANES_CAP, r.lanes_cap);
    b.push_slot_always::<u64>(VT_OPERATOR_NS, r.operator_ns);
    b.push_slot_always::<u64>(VT_STEP, r.step);
    b.push_slot_always::<f64>(VT_MU, r.mu);
    let root = b.end_table(start);
    b.finish(WIPOffset::<ReceiptTable<'_>>::new(root.value()), Some(RECEIPT_FILE_ID));
    b.finished_data().to_vec()
}

/// SHA-256 of the canonical bytes.
pub fn receipt_digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

struct ReceiptTable<'a>(Table<'a>);
impl<'a> Follow<'a> for ReceiptTable<'a> {
    type Inner = ReceiptTable<'a>;
    unsafe fn follow(buf: &'a [u8], loc: usize) -> Self::Inner {
        // SAFETY: `loc` comes from a verified root offset (see `decode`).
        ReceiptTable(unsafe { Table::new(buf, loc) })
    }
}
type Bytes<'a> = flatbuffers::ForwardsUOffset<Vector<'a, u8>>;
type Str<'a> = flatbuffers::ForwardsUOffset<&'a str>;
impl Verifiable for ReceiptTable<'_> {
    fn run_verifier(v: &mut Verifier, pos: usize) -> Result<(), InvalidFlatbuffer> {
        v.visit_table(pos)?
            .visit_field::<u16>("version", VT_VERSION, true)?
            .visit_field::<u64>("seq_id", VT_SEQ_ID, true)?
            .visit_field::<u64>("step_plan_id", VT_STEP_PLAN_ID, true)?
            .visit_field::<Bytes<'_>>("step_receipt", VT_STEP_RECEIPT, true)?
            .visit_field::<Bytes<'_>>("key", VT_KEY, true)?
            .visit_field::<Str<'_>>("conv_def", VT_CONV_DEF, true)?
            .visit_field::<Str<'_>>("obs_def", VT_OBS_DEF, true)?
            .visit_field::<Str<'_>>("op_def", VT_OP_DEF, true)?
            .visit_field::<u32>("policy_version", VT_POLICY_VERSION, true)?
            .visit_field::<u32>("drafted", VT_DRAFTED, true)?
            .visit_field::<u32>("accepted", VT_ACCEPTED, true)?
            .visit_field::<bool>("observed", VT_OBSERVED, true)?
            .visit_field::<u8>("skip_reason", VT_SKIP_REASON, true)?
            .visit_field::<bool>("first_observation", VT_FIRST_OBS, true)?
            .visit_field::<f64>("q", VT_Q, true)?
            .visit_field::<f64>("mu_prev", VT_MU_PREV, true)?
            .visit_field::<f64>("e", VT_E, true)?
            .visit_field::<f64>("w", VT_W, true)?
            .visit_field::<u8>("dir", VT_DIR, true)?
            .visit_field::<f64>("z_prev", VT_Z_PREV, true)?
            .visit_field::<f64>("z", VT_Z, true)?
            .visit_field::<i64>("z_q", VT_Z_Q, true)?
            .visit_field::<i64>("kappa_q", VT_KAPPA_Q, true)?
            .visit_field::<u8>("status", VT_STATUS, true)?
            .visit_field::<u32>("l_cap", VT_L_CAP, true)?
            .visit_field::<u32>("lanes_cap", VT_LANES_CAP, true)?
            .visit_field::<u64>("operator_ns", VT_OPERATOR_NS, true)?
            .visit_field::<u64>("step", VT_STEP, true)?
            .visit_field::<f64>("mu", VT_MU, true)?
            .finish();
        Ok(())
    }
}

/// Verify and decode canonical receipt bytes. Every field is required.
pub fn decode(bytes: &[u8]) -> Result<Receipt, String> {
    if !flatbuffers::buffer_has_identifier(bytes, RECEIPT_FILE_ID, false) {
        return Err("missing RTPR FlatBuffer identifier".into());
    }
    let opts = VerifierOptions { max_tables: 4, ..Default::default() };
    let t = flatbuffers::root_with_opts::<ReceiptTable<'_>>(&opts, bytes)
        .map_err(|e| format!("invalid RTPR FlatBuffer: {e}"))?
        .0;
    // SAFETY: the verifier above checked every field's presence, type and bounds.
    let g = |vt| unsafe { t.get::<Bytes<'_>>(vt, None) }.map(|v| v.bytes().to_vec()).unwrap_or_default();
    let s = |vt| unsafe { t.get::<Str<'_>>(vt, None) }.unwrap_or_default().to_string();
    macro_rules! get {
        ($ty:ty, $vt:expr) => {
            unsafe { t.get::<$ty>($vt, None) }.ok_or_else(|| format!("missing field at vtable {}", $vt))?
        };
    }
    let arr32 = |v: Vec<u8>, name: &str| -> Result<[u8; 32], String> {
        v.try_into().map_err(|_| format!("{name} must be 32 bytes"))
    };
    let r = Receipt {
        version: get!(u16, VT_VERSION),
        seq_id: get!(u64, VT_SEQ_ID),
        step_plan_id: get!(u64, VT_STEP_PLAN_ID),
        step_receipt: arr32(g(VT_STEP_RECEIPT), "step_receipt")?,
        key: arr32(g(VT_KEY), "key")?,
        conv_def: s(VT_CONV_DEF),
        obs_def: s(VT_OBS_DEF),
        op_def: s(VT_OP_DEF),
        policy_version: get!(u32, VT_POLICY_VERSION),
        drafted: get!(u32, VT_DRAFTED),
        accepted: get!(u32, VT_ACCEPTED),
        observed: get!(bool, VT_OBSERVED),
        skip_reason: get!(u8, VT_SKIP_REASON),
        first_observation: get!(bool, VT_FIRST_OBS),
        q: get!(f64, VT_Q),
        mu_prev: get!(f64, VT_MU_PREV),
        e: get!(f64, VT_E),
        w: get!(f64, VT_W),
        dir: get!(u8, VT_DIR),
        z_prev: get!(f64, VT_Z_PREV),
        z: get!(f64, VT_Z),
        z_q: get!(i64, VT_Z_Q),
        kappa_q: get!(i64, VT_KAPPA_Q),
        status: get!(u8, VT_STATUS),
        l_cap: get!(u32, VT_L_CAP),
        lanes_cap: get!(u32, VT_LANES_CAP),
        operator_ns: get!(u64, VT_OPERATOR_NS),
        step: get!(u64, VT_STEP),
        mu: get!(f64, VT_MU),
    };
    if r.version != RECEIPT_VERSION {
        return Err(format!("unsupported RTPR version {}", r.version));
    }
    Ok(r)
}

/// Append one record to a local log; returns its digest.
pub fn append_record<W: Write>(log: &mut W, bytes: &[u8]) -> std::io::Result<[u8; 32]> {
    let digest = receipt_digest(bytes);
    let len = u32::try_from(bytes.len()).map_err(|_| std::io::Error::other("receipt too large"))?;
    log.write_all(&len.to_le_bytes())?;
    log.write_all(bytes)?;
    log.write_all(&digest)?;
    Ok(digest)
}

/// Read a whole log, checking every record's digest and decodability. Fails closed.
pub fn read_records(log: &[u8]) -> Result<Vec<(Receipt, [u8; 32])>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < log.len() {
        let len_bytes: [u8; 4] = log.get(i..i + 4).ok_or("truncated length")?.try_into().unwrap();
        let len = u32::from_le_bytes(len_bytes) as usize;
        let body = log.get(i + 4..i + 4 + len).ok_or("truncated record")?;
        let digest: [u8; 32] = log.get(i + 4 + len..i + 36 + len).ok_or("truncated digest")?.try_into().unwrap();
        if receipt_digest(body) != digest {
            return Err(format!("digest mismatch in record at byte {i}"));
        }
        out.push((decode(body)?, digest));
        i += 36 + len;
    }
    Ok(out)
}
