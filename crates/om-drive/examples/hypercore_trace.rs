//! Export aligned driver clocks from verified times.log frames for HyperCore audits.
//! Provenance: written here for HyperCore, 2026-12-31.
use om_times::{Side, What};
use std::collections::BTreeMap;
use std::path::Path;

fn main() -> Result<(), String> {
    println!("run,plan,streams,gap,planned,submit,wait,record,prev_apply,prev_journal,other,exec");
    for dir in std::env::args().skip(1) {
        let t = om_times::read(Path::new(&dir))
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("missing log: {dir}"))?;
        if t.side != Side::Server || !t.closed || t.torn != 0 {
            return Err(format!("incomplete server log: {dir}"));
        }
        let mut stages = BTreeMap::new();
        for frame in &t.frames {
            if let What::Stages { plan, stages: s } = &frame.what {
                if stages.insert(*plan, *s).is_some() {
                    return Err(format!("duplicate stages: {dir}"));
                }
            }
        }
        let mut previous = None;
        for frame in &t.frames {
            if let What::Step {
                plan,
                status,
                engine,
                tokens,
            } = &frame.what
            {
                let s = stages
                    .remove(plan)
                    .ok_or_else(|| format!("missing stages for {plan}: {dir}"))?;
                if *status != 0 || tokens.iter().any(|(_, n)| *n > 1) {
                    return Err(format!("expected successful single-token outputs: {dir}"));
                }
                let n = tokens.iter().filter(|(_, k)| *k == 1).count();
                let exec = engine
                    .and_then(|e| e.exec_end.checked_sub(e.start))
                    .ok_or_else(|| format!("missing execution stamps: {dir}"))?;
                // The Step frame precedes apply and journal. Its gap includes
                // those two stages of the PREVIOUS plan, never the current one.
                if let Some((at, apply, journal)) = previous {
                    let gap = frame.at - at;
                    let other = i128::from(gap)
                        - [s.planned, s.submit, s.wait, s.record, apply, journal]
                            .into_iter()
                            .map(i128::from)
                            .sum::<i128>();
                    println!(
                        "{dir},{plan},{n},{gap},{},{},{},{},{apply},{journal},{other},{exec}",
                        s.planned, s.submit, s.wait, s.record
                    );
                }
                previous = Some((frame.at, s.apply, s.journal));
            }
        }
        if !stages.is_empty() || previous.is_none() {
            return Err(format!("unmatched stages or empty log: {dir}"));
        }
    }
    Ok(())
}
