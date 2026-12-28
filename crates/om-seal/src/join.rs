//! What joins the two sides: the body built from them, and what checks,
//! signs and lists a stored seal against it.
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL; split
//! from the crate root 2026-12-28). No source file is carried.

use crate::auth::{self, Signer, TrustedKey};
use crate::codec::fields;
use crate::{
    read_file, refuse, LoopRun, Requirement, Seal, SealBody, SealedCall, SealedRecord, ServedAt,
    ServerRun,
};
use om_core::receipt::RequestReceipt;
use om_core::Entry;
use om_harness::ir::harness_loop::EntryKind;
use om_ir::digest::{hex, Digest32};
use om_ir::OmError;
use om_server::edge_log::{body_digest, EdgeFrame};
use std::collections::{BTreeMap, BTreeSet};

/// `n` as the seal's count field of `T` holds it, or refused by name.
fn bounded<T: TryFrom<usize>>(what: &str, n: usize) -> Result<T, OmError> {
    T::try_from(n).map_err(|_| {
        refuse(
            "more than the seal's count field holds",
            format!("field={what}, value={n}"),
        )
    })
}

/// A server run's admission frames and core receipts by ticket, read once.
struct Tickets<'a> {
    frames: BTreeMap<u64, &'a EdgeFrame>,
    /// The core receipt of the last attempt of each ticket that has one.
    closed: BTreeMap<u64, &'a RequestReceipt>,
}

impl<'a> Tickets<'a> {
    fn of(s: &'a ServerRun) -> Tickets<'a> {
        Tickets {
            frames: s.edge.frames.iter().map(|f| (f.ticket, f)).collect(),
            // A later attempt replaces an earlier one.
            closed: s.receipts().collect(),
        }
    }
}

fn receipt_digest(r: &RequestReceipt) -> Digest32 {
    Entry::Request(r.clone()).digest()
}

/// Joins a harness run to the server runs that served it (see the crate docs
/// for the four facts) and returns the body a seal binds, its records in the
/// order the servers are given.
pub fn build(run: &LoopRun, servers: &[ServerRun]) -> Result<SealBody, OmError> {
    rebuild(run, &servers.iter().collect::<Vec<_>>())
}

fn rebuild(run: &LoopRun, servers: &[&ServerRun]) -> Result<SealBody, OmError> {
    bounded::<u16>("records", servers.len())?;
    let records: Vec<SealedRecord> = servers
        .iter()
        .map(|s| SealedRecord {
            record: s.id.record,
            identity: s.id.identity,
            activation: s.id.activation,
            manifest: s.record_digest(),
            unclosed: s.unclosed.is_some(),
            edge_head: s.edge.head(),
            edge_frames: s.edge.frames.len() as u64,
            times: s.times.as_ref().map(|t| t.head),
        })
        .collect();
    let mut seen = BTreeSet::new();
    if let Some(r) = records.iter().find(|r| !seen.insert(r.record)) {
        return Err(refuse(
            "the same server run is given twice",
            format!("record={}", r.record),
        ));
    }
    let tickets: Vec<Tickets> = servers.iter().map(|s| Tickets::of(s)).collect();
    let bodies: Vec<Digest32> = run
        .transcript
        .iter()
        .map(|p| read_file(p).map(|b| body_digest(&b)))
        .collect::<Result<_, _>>()?;
    if let Some(t) = &run.times {
        // A call whose request could not be written has no exchange.
        let timed = t
            .calls()
            .map(|(_, c)| c.request)
            .filter(|d| *d != Digest32::ZERO);
        if !timed.eq(bodies.iter().copied()) {
            return Err(refuse(
                "the calls of times.log are not the transcript's requests, in order",
                format!(
                    "dir={}, calls={}, requests={}",
                    run.dir.display(),
                    t.calls().count(),
                    bodies.len()
                ),
            ));
        }
    }
    let mut next_transcript = 0usize;
    // One admitted request serves one call.
    let mut claimed = BTreeSet::new();
    let mut calls = Vec::new();
    for e in run.log.entries() {
        let EntryKind::Sealed {
            turn,
            attempt,
            request_id,
            at,
        } = &e.body().kind
        else {
            continue;
        };
        let place = format!("turn={turn}, attempt={attempt}");
        let at = match at {
            None => None,
            Some((record, ticket)) => {
                let Some(k) = records.iter().position(|r| r.record == *record) else {
                    return Err(refuse(
                        "a call names a server record no given directory holds",
                        format!("{place}, record={record}"),
                    ));
                };
                let s = servers[k];
                let frame: &EdgeFrame = tickets[k].frames.get(ticket).ok_or_else(|| {
                    refuse(
                        "the server's admission log has no frame for the call's ticket",
                        format!("{place}, ticket={ticket}, dir={}", s.dir.display()),
                    )
                })?;
                if Some(frame.edge_id) != *request_id {
                    return Err(refuse(
                        "the call's request id is not the edge id the server admitted under its ticket",
                        format!("{place}, ticket={ticket}, recorded={request_id:?}, edge={}", frame.edge_id),
                    ));
                }
                if !claimed.insert((k, *ticket)) {
                    return Err(refuse(
                        "two calls of the harness run name one request of a server",
                        format!("{place}, ticket={ticket}, dir={}", s.dir.display()),
                    ));
                }
                let Some(i) = bodies[next_transcript..]
                    .iter()
                    .position(|b| *b == frame.body)
                else {
                    return Err(refuse(
                        "no later transcript request has the body the server received",
                        format!(
                            "{place}, ticket={ticket}, body={}, from={next_transcript}",
                            frame.body
                        ),
                    ));
                };
                let transcript = next_transcript + i;
                next_transcript = transcript + 1;
                // A closed run opens only with every frame's request admitted.
                if !s.admitted.contains(ticket) {
                    return Err(refuse(
                        "the call was admitted past the last checkpoint of an unclosed server run: its record died with the server",
                        format!(
                            "{place}, ticket={ticket}, dir={}, checkpoint={}",
                            s.dir.display(),
                            s.unclosed.as_ref().map_or(0, |c| c.seq)
                        ),
                    ));
                }
                Some(ServedAt {
                    record: bounded("at.record", k)?,
                    ticket: *ticket,
                    frame: frame.digest,
                    transcript: bounded("at.transcript", transcript)?,
                    core: tickets[k].closed.get(ticket).map(|r| receipt_digest(r)),
                })
            }
        };
        calls.push(SealedCall {
            turn: *turn,
            attempt: *attempt,
            request_id: *request_id,
            at,
        });
    }
    bounded::<u32>("calls", calls.len())?;
    Ok(SealBody {
        plan: run.plan_digest()?,
        loop_head: run.log.head(),
        loop_entries: run.log.entries().len() as u64,
        times: run.times.as_ref().map(|t| t.head),
        records,
        calls,
    })
}

/// What [`verify`] checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub body_digest: Digest32,
    pub calls: usize,
    pub served: usize,
    pub closed: usize,
    pub signatures: usize,
    /// Requests the given servers admitted that no call of this run names:
    /// another client's, or a call this run does not own up to. The seal
    /// cannot tell which, so it says how many.
    pub unclaimed: usize,
}

/// Checks a stored seal against both sides: decodes it, checks every
/// signature against `trusted` (with none, every signature is refused as by a
/// key the caller does not trust) and the list against `required`, rebuilds
/// the body and names the first field that differs.
pub fn verify(
    seal_bytes: &[u8],
    run: &LoopRun,
    servers: &[ServerRun],
    required: Requirement,
    trusted: &[TrustedKey],
) -> Result<Verified, OmError> {
    let seal = Seal::decode(seal_bytes)?;
    check_signatures(&seal, &required, trusted)?;
    let servers = check_body(&seal, run, servers)?;
    let calls = || seal.body.calls.iter().filter_map(|c| c.at.as_ref());
    let admitted: usize = servers.iter().map(|s| s.edge.frames.len()).sum();
    Ok(Verified {
        body_digest: seal.body.digest(),
        calls: seal.body.calls.len(),
        served: calls().count(),
        closed: calls().filter(|a| a.core.is_some()).count(),
        signatures: seal.auth.len(),
        // The rebuild found a frame of its own for every served call.
        unclaimed: admitted - calls().count(),
    })
}

/// One entry per key: a second one adds nothing its key holder did not
/// already say, and anyone can copy an entry.
fn one_per_key(seal: &Seal) -> Result<(), OmError> {
    let mut seen = BTreeSet::new();
    match seal.auth.iter().find(|a| !seen.insert((a.alg, a.key_id))) {
        None => Ok(()),
        Some(a) => Err(refuse(
            "this key has signed this seal already",
            format!("alg={}, key_id={}", a.alg, hex(&a.key_id)),
        )),
    }
}

/// Every entry of the list against `trusted`, then the list against
/// `required`.
fn check_signatures(
    seal: &Seal,
    required: &Requirement,
    trusted: &[TrustedKey],
) -> Result<(), OmError> {
    let body = seal.body.digest();
    one_per_key(seal)?;
    for a in &seal.auth {
        auth::check(a, body, trusted)?;
    }
    match required {
        Requirement::Unsigned => {}
        Requirement::Signed if seal.auth.is_empty() => {
            return Err(refuse(
                "a signed seal was required and this one carries no signature",
                "auth_count=0",
            ))
        }
        Requirement::Signed => {}
        Requirement::All(algs) => {
            if algs.is_empty() {
                return Err(refuse(
                    "a requirement that names no algorithm; say unsigned or signed",
                    "algs=0",
                ));
            }
            let mut named = BTreeSet::new();
            for alg in algs {
                if !named.insert(*alg) {
                    return Err(refuse(
                        "a requirement names one algorithm twice; one entry would meet both",
                        format!("alg={alg}"),
                    ));
                }
                let name = auth::alg_name(*alg).map_err(|_| {
                    refuse(
                        "a requirement names an algorithm number that is not in the table",
                        format!("alg={alg}"),
                    )
                })?;
                if !seal.auth.iter().any(|a| a.alg == *alg) {
                    return Err(refuse(
                        "a signature of an algorithm the caller requires is missing",
                        format!("alg={alg} {name}, entries={}", seal.auth.len()),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// `servers` in the order of the records the seal names, matched by record id.
fn arrange<'a>(body: &SealBody, servers: &'a [ServerRun]) -> Result<Vec<&'a ServerRun>, OmError> {
    let mut given = BTreeMap::new();
    for s in servers {
        if given.insert(s.id.record, s).is_some() {
            return Err(refuse(
                "the same server run is given twice",
                format!("record={}", s.id.record),
            ));
        }
    }
    let mut out = Vec::new();
    for r in &body.records {
        let Some(s) = given.remove(&r.record) else {
            return Err(refuse(
                "the seal names a server record that no given directory holds, or names it twice",
                format!("record={}", r.record),
            ));
        };
        out.push(s);
    }
    if let Some((record, s)) = given.pop_first() {
        return Err(refuse(
            "a given server run is not one the seal names",
            format!("dir={}, record={record}", s.dir.display()),
        ));
    }
    Ok(out)
}

/// Rebuilds the body from both sides and names the first field that differs
/// from the stored one. Returns the servers in the seal's order.
fn check_body<'a>(
    seal: &Seal,
    run: &LoopRun,
    servers: &'a [ServerRun],
) -> Result<Vec<&'a ServerRun>, OmError> {
    let servers = arrange(&seal.body, servers)?;
    let rebuilt = rebuild(run, &servers)?;
    let stored = fields(&seal.body);
    let now = fields(&rebuilt);
    for (k, (name, bytes)) in stored.iter().enumerate() {
        match now.get(k) {
            Some((n2, b2)) if n2 == name && b2 == bytes => {}
            Some((n2, _)) => {
                return Err(refuse(
                    "the seal differs from what the two sides give",
                    format!("field={name}, rebuilt_field={n2}"),
                ))
            }
            None => {
                return Err(refuse(
                    "the seal holds more than the two sides give",
                    format!("field={name}"),
                ))
            }
        }
    }
    if let Some((name, _)) = now.get(stored.len()) {
        return Err(refuse(
            "the two sides give more than the seal holds",
            format!("field={name}"),
        ));
    }
    Ok(servers)
}

/// Adds `signer`'s signature to a stored seal, after rebuilding its body
/// from both sides: a key never vouches for a body it did not check. The
/// entries already there are kept as they are (they sign the same body).
/// Refuses a body that differs, a second entry by the same key, and a list
/// that would pass 255 entries. Returns the new seal's bytes.
pub fn sign(
    seal_bytes: &[u8],
    run: &LoopRun,
    servers: &[ServerRun],
    signer: &Signer,
) -> Result<Vec<u8>, OmError> {
    let mut seal = Seal::decode(seal_bytes)?;
    check_body(&seal, run, servers)?;
    if seal.auth.len() >= usize::from(u8::MAX) {
        return Err(refuse(
            "the signature list is full",
            format!("entries={}", seal.auth.len()),
        ));
    }
    seal.auth.push(signer.sign(seal.body.digest())?);
    one_per_key(&seal)?;
    Ok(seal.encode())
}

/// The server side of each call of one turn: the core receipt's counts. The
/// body is checked against both sides first; signatures are not asked for and
/// not checked (that is [`verify`]'s).
pub fn steps(
    seal_bytes: &[u8],
    run: &LoopRun,
    servers: &[ServerRun],
    turn: u32,
) -> Result<Vec<String>, OmError> {
    let seal = Seal::decode(seal_bytes)?;
    let servers = check_body(&seal, run, servers)?;
    let tickets: Vec<Tickets> = servers.iter().map(|s| Tickets::of(s)).collect();
    let line = |c: &SealedCall| {
        let Some(a) = &c.at else {
            return format!(
                "turn={} attempt={} request_id={:?} served_at=none",
                c.turn, c.attempt, c.request_id
            );
        };
        // The body matched the rebuild, so the index is in range.
        let k = usize::from(a.record);
        let record = servers[k].id.record;
        match tickets[k].closed.get(&a.ticket) {
            None => format!(
                "turn={} attempt={} ticket={} record={record} closed=no",
                c.turn, c.attempt, a.ticket
            ),
            Some(r) => {
                let b = r.body();
                format!(
                    "turn={} attempt={} ticket={} record={record} prompt_tokens={} steps={} output_tokens={} stop={:?} receipt={}",
                    c.turn,
                    c.attempt,
                    a.ticket,
                    b.prompt_tokens,
                    b.step_count,
                    b.output_tokens,
                    b.stop,
                    receipt_digest(r)
                )
            }
        }
    };
    Ok(seal
        .body
        .calls
        .iter()
        .filter(|c| c.turn == turn)
        .map(line)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::bounded;

    #[test]
    fn a_count_is_taken_at_its_fields_bound_and_refused_one_past_it() {
        assert_eq!(bounded::<u16>("records", 65_535).unwrap(), u16::MAX);
        let e = bounded::<u16>("records", 65_536).unwrap_err().to_string();
        assert!(
            e.contains("field=records") && e.contains("value=65536"),
            "{e}"
        );
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(bounded::<u32>("calls", 0xffff_ffff).unwrap(), u32::MAX);
            assert!(bounded::<u32>("calls", 0x1_0000_0000).is_err());
        }
    }
}
