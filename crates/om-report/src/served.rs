//! The other side of a sealed run: when our own server took each of its
//! calls in and when each step gave it tokens.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use om_seal::{LoopRun, ServerRun};
use om_task::agent::{fault, Recorded};
use om_task::Served;
use om_times::{Times, What};
use std::collections::BTreeMap;
use std::path::Path;

/// Every request of a server's times log, by ticket.
pub(crate) fn by_ticket(times: &Times) -> Result<BTreeMap<u64, Served>, String> {
    let mut admitted: BTreeMap<u64, u64> = BTreeMap::new();
    let mut last: BTreeMap<u64, u64> = BTreeMap::new();
    let mut out: BTreeMap<u64, Served> = BTreeMap::new();
    let lost = |t| fault("a server's times.log names a request it never admitted", t);
    for f in &times.frames {
        match &f.what {
            What::Admitted { ticket } => {
                admitted.insert(*ticket, f.at);
                out.insert(
                    *ticket,
                    Served {
                        ticket: *ticket,
                        first: None,
                        gaps: Vec::new(),
                        ended: None,
                        tokens: 0,
                    },
                );
            }
            What::Step { tokens, .. } => {
                for (ticket, n) in tokens.iter().filter(|(_, n)| *n > 0) {
                    let s = out.get_mut(ticket).ok_or_else(|| lost(ticket))?;
                    match last.insert(*ticket, f.at) {
                        None => s.first = Some(f.at - admitted[ticket]),
                        Some(before) => s.gaps.push(f.at - before),
                    }
                    s.tokens += u64::from(*n);
                }
            }
            What::Ended { ticket } => {
                let s = out.get_mut(ticket).ok_or_else(|| lost(ticket))?;
                s.ended = Some(f.at - admitted[ticket]);
            }
            What::Call(_) | What::Closed | What::Stages { .. } | What::Memory(_) => {}
        }
    }
    Ok(out)
}

/// Joins the run in `dir` to the server records, as its seal does: by ticket,
/// admission frame, prompt and request bytes. A call no record holds, and a
/// run that was not made to be sealed, are refused by the seal's own words.
pub fn join(r: &mut Recorded, dir: &Path, servers: &[ServerRun]) -> Result<(), String> {
    if !r.finished() {
        r.seal = Err("a run that did not close is not sealed".into());
        return Ok(());
    }
    let run = LoopRun::open(dir).map_err(|e| e.to_string())?;
    let body = om_seal::build(&run, servers).map_err(|e| e.to_string())?;
    let tables: Vec<_> = servers
        .iter()
        .map(|s| s.times.as_ref().map(by_ticket).transpose())
        .collect::<Result<_, _>>()?;
    for call in &body.calls {
        let Some(at) = &call.at else { continue };
        if let Some(table) = &tables[usize::from(at.record)] {
            let s = table.get(&at.ticket).ok_or_else(|| {
                fault(
                    "a server's times.log lacks a request of its record",
                    at.ticket,
                )
            })?;
            r.served.insert((call.turn, call.attempt), s.clone());
        }
    }
    r.seal = Ok(body.digest());
    Ok(())
}
