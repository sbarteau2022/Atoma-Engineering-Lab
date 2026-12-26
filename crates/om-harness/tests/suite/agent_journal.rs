//! Packet LOOP-WAL: the loop hands each entry to a journal port as it mints
//! it, before it acts on it.
//!
//! Provenance: written in this repository (2026-12-25). The model is the
//! hand-built protocol case of `agent_kit`; the tools are [`FixedTools`],
//! which counts the calls it was asked to make.

use super::agent_kit::*;
use super::agent_live::FixedTools;
use om_harness::ir::harness_loop::{EntryKind, LoopOutcome};
use om_harness::{run_loop_ports, JournalPort, LoopPorts, LoopReceipt};
use om_ir::OmError;

/// Keeps the frames it is handed and refuses the `n`-th entry of a kind.
struct Kept {
    frames: Vec<Vec<u8>>,
    refuse_intent: Option<usize>,
    intents: usize,
}

impl JournalPort for Kept {
    fn append(&mut self, receipt: &LoopReceipt) -> Result<(), OmError> {
        if matches!(receipt.body().kind, EntryKind::Intent { .. }) {
            self.intents += 1;
            if self.refuse_intent == Some(self.intents) {
                return Err(OmError::Refused("journal: disk full (test)".to_string()));
            }
        }
        self.frames.push(receipt.frame());
        Ok(())
    }
}

fn script() -> HandBuilt {
    HandBuilt::replies(vec![
        calling(vec![echo("e1", "one")]),
        calling(vec![echo("e2", "two")]),
        finish_reply(),
    ])
}

#[test]
fn the_journal_is_handed_every_entry_in_order_and_holds_the_log_s_bytes() {
    let pl = plan(parts());
    let mut rig = Rig::new("journal-whole");
    let mut tools = FixedTools::same();
    let mut kept = Kept {
        frames: Vec::new(),
        refuse_intent: None,
        intents: 0,
    };
    let ports = LoopPorts {
        journal: Some(&mut kept),
        ..LoopPorts::default()
    };
    let run = run_loop_ports(
        &pl,
        &mut script(),
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(kept.intents, 2);
    let mut bytes = om_harness::agent::header_bytes();
    for f in &kept.frames {
        bytes.extend_from_slice(f);
    }
    assert_eq!(bytes, run.log.encode());
    // The chain is the one a run with no journal makes.
    let mut rig2 = Rig::new("journal-none");
    let plain = run_loop_ports(
        &pl,
        &mut script(),
        &mut FixedTools::same(),
        &mut Clock::ticking(5),
        &mut rig2.store,
        LoopPorts::default(),
    )
    .unwrap();
    assert_eq!(plain.log.encode(), run.log.encode());
    replays(&mut rig, &pl, &run);
}

#[test]
fn a_journal_that_refuses_an_intent_stops_the_run_before_the_call() {
    let pl = plan(parts());
    let mut rig = Rig::new("journal-refuses");
    let mut tools = FixedTools::same();
    let mut kept = Kept {
        frames: Vec::new(),
        refuse_intent: Some(2),
        intents: 0,
    };
    let ports = LoopPorts {
        journal: Some(&mut kept),
        ..LoopPorts::default()
    };
    let ran = run_loop_ports(
        &pl,
        &mut script(),
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    );
    let Err(abort) = ran else {
        panic!("a refused journal is an error, not an outcome");
    };
    assert!(
        abort.error.to_string().contains("disk full"),
        "{}",
        abort.error
    );
    // The first call ran; the second, whose intent the journal refused, did not.
    assert_eq!(tools.ran, 1);
    // What the journal holds is the log up to the refused entry.
    assert_eq!(kept.frames.len() + 1, abort.log.len());
    assert!(matches!(
        abort.log.entries().last().unwrap().body().kind,
        EntryKind::Intent {
            call: 0,
            turn: 2,
            ..
        }
    ));
    assert!(abort.log.closed().is_none());
}
