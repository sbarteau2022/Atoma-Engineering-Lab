//! The seal file's bytes and the body's named fields.
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL; split
//! from the crate root 2026-12-28). No source file is carried.

use crate::{refuse, sha, AuthEntry, Seal, SealBody, SealedCall, SealedRecord, ServedAt};
use om_ir::digest::Digest32;
use om_ir::reader::Reader;
use om_ir::OmError;

/// The seal file's first bytes.
const SEAL_MAGIC: &[u8; 8] = b"om-seal\0";
/// The one version this build reads and writes. Version 1 had no times.
const SEAL_VERSION: u16 = 2;
const BODY_DOMAIN: &[u8] = b"om-seal-body-v1";

/// A length as the field that writes it. [`crate::build`], [`crate::sign`]
/// and [`Seal::decode`] make no body or list past a field's range, so only a
/// value put together by hand can stop here.
fn width<T: TryFrom<usize>>(n: usize) -> T {
    T::try_from(n)
        .ok()
        .expect("a seal longer than its count field")
}

/// The body as named fields, in their order: what is encoded, and what
/// [`crate::verify`] compares to name the first difference.
pub(crate) fn fields(b: &SealBody) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![
        ("plan".to_string(), b.plan.0.to_vec()),
        ("loop_head".to_string(), b.loop_head.0.to_vec()),
        (
            "loop_entries".to_string(),
            b.loop_entries.to_le_bytes().to_vec(),
        ),
        ("times".to_string(), opt_digest(b.times)),
        (
            "records".to_string(),
            width::<u16>(b.records.len()).to_le_bytes().to_vec(),
        ),
    ];
    for (k, r) in b.records.iter().enumerate() {
        let n = |f: &str| format!("records[{k}].{f}");
        out.push((n("record"), r.record.0.to_vec()));
        out.push((n("identity"), r.identity.0.to_vec()));
        out.push((n("activation"), r.activation.0.to_vec()));
        out.push((n("manifest"), r.manifest.0.to_vec()));
        out.push((n("unclosed"), vec![if r.unclosed { 0x02 } else { 0x01 }]));
        out.push((n("edge_head"), r.edge_head.0.to_vec()));
        out.push((n("edge_frames"), r.edge_frames.to_le_bytes().to_vec()));
        out.push((n("times"), opt_digest(r.times)));
    }
    out.push((
        "calls".to_string(),
        width::<u32>(b.calls.len()).to_le_bytes().to_vec(),
    ));
    for (k, c) in b.calls.iter().enumerate() {
        let n = |f: &str| format!("calls[{k}].{f}");
        out.push((n("turn"), c.turn.to_le_bytes().to_vec()));
        out.push((n("attempt"), c.attempt.to_le_bytes().to_vec()));
        out.push((n("request_id"), opt_u64(c.request_id)));
        match &c.at {
            None => out.push((n("at"), vec![0x01])),
            Some(a) => {
                out.push((n("at"), vec![0x02]));
                out.push((n("at.record"), a.record.to_le_bytes().to_vec()));
                out.push((n("at.ticket"), a.ticket.to_le_bytes().to_vec()));
                out.push((n("at.frame"), a.frame.0.to_vec()));
                out.push((n("at.transcript"), a.transcript.to_le_bytes().to_vec()));
                out.push((n("at.core"), opt_digest(a.core)));
            }
        }
    }
    out
}

fn opt_digest(v: Option<Digest32>) -> Vec<u8> {
    match v {
        None => vec![0x01],
        Some(d) => [&[0x02u8][..], &d.0].concat(),
    }
}

fn opt_u64(v: Option<u64>) -> Vec<u8> {
    match v {
        None => vec![0x01],
        Some(x) => [&[0x02u8][..], &x.to_le_bytes()].concat(),
    }
}

/// `0x01` absent, `0x02` present; anything else is refused.
fn tag(r: &mut Reader, field: &str) -> Result<bool, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(false),
        0x02 => Ok(true),
        t => Err(r.unknown_tag(field, at, t)),
    }
}

fn read_opt_digest(r: &mut Reader, field: &str) -> Result<Option<Digest32>, OmError> {
    tag(r, field)?.then(|| r.digest(field)).transpose()
}

impl SealBody {
    fn encode(&self) -> Vec<u8> {
        fields(self).into_iter().flat_map(|(_, b)| b).collect()
    }

    /// SHA-256("om-seal-body-v1" 0x00 body): what a signature would sign.
    pub fn digest(&self) -> Digest32 {
        sha(&[BODY_DOMAIN, &[0], &self.encode()])
    }
}

impl Seal {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = SEAL_MAGIC.to_vec();
        out.extend_from_slice(&SEAL_VERSION.to_le_bytes());
        out.extend_from_slice(&self.body.encode());
        out.push(width(self.auth.len()));
        for a in &self.auth {
            out.extend_from_slice(&a.alg.to_le_bytes());
            out.extend_from_slice(&a.key_id);
            out.extend_from_slice(&width::<u32>(a.bytes.len()).to_le_bytes());
            out.extend_from_slice(&a.bytes);
        }
        out
    }

    /// Reads a seal: exactly one form, every byte accounted for. No count in
    /// it is trusted before the bytes it counts are there.
    pub fn decode(bytes: &[u8]) -> Result<Seal, OmError> {
        let mut r = Reader::new(bytes, 0, "seal");
        if r.take(8, "magic")? != SEAL_MAGIC {
            return Err(refuse("not a seal file", "offset=0, field=magic"));
        }
        let version = r.u16("version")?;
        if version != SEAL_VERSION {
            return Err(refuse(
                "a seal version this build does not read",
                format!("offset=8, version={version}, known={SEAL_VERSION}"),
            ));
        }
        let plan = r.digest("plan")?;
        let loop_head = r.digest("loop_head")?;
        let loop_entries = r.u64("loop_entries")?;
        let times = read_opt_digest(&mut r, "times")?;
        let nrec = r.u16("records")?;
        let mut records = Vec::new();
        for _ in 0..nrec {
            records.push(SealedRecord {
                record: r.digest("record")?,
                identity: r.digest("identity")?,
                activation: r.digest("activation")?,
                manifest: r.digest("manifest")?,
                unclosed: tag(&mut r, "unclosed")?,
                edge_head: r.digest("edge_head")?,
                edge_frames: r.u64("edge_frames")?,
                times: read_opt_digest(&mut r, "times")?,
            });
        }
        let ncalls = r.u32("calls")?;
        let mut calls = Vec::new();
        for _ in 0..ncalls {
            let turn = r.u32("turn")?;
            let attempt = r.u32("attempt")?;
            let request_id = match tag(&mut r, "request_id")? {
                false => None,
                true => Some(r.u64("request_id")?),
            };
            let at = match tag(&mut r, "at")? {
                false => None,
                true => {
                    let offset = r.at();
                    let record = r.u16("at.record")?;
                    if usize::from(record) >= records.len() {
                        return Err(refuse(
                            "a call names a record the seal does not hold",
                            format!(
                                "offset={offset}, record={record}, records={}",
                                records.len()
                            ),
                        ));
                    }
                    Some(ServedAt {
                        record,
                        ticket: r.u64("at.ticket")?,
                        frame: r.digest("at.frame")?,
                        transcript: r.u32("at.transcript")?,
                        core: read_opt_digest(&mut r, "at.core")?,
                    })
                }
            };
            calls.push(SealedCall {
                turn,
                attempt,
                request_id,
                at,
            });
        }
        let n = r.u8("auth_count")?;
        let mut auth = Vec::new();
        for _ in 0..n {
            let alg = r.u16("auth.alg")?;
            let key_id = r.digest("auth.key_id")?.0;
            // A length past the address space is past the file too.
            let len = usize::try_from(r.u32("auth.len")?).unwrap_or(usize::MAX);
            auth.push(AuthEntry {
                alg,
                key_id,
                bytes: r.take(len, "auth.bytes")?.to_vec(),
            });
        }
        r.finish("seal")?;
        Ok(Seal {
            body: SealBody {
                plan,
                loop_head,
                loop_entries,
                times,
                records,
                calls,
            },
            auth,
        })
    }
}
