//! Fixtures shared by the integration tests: a tiny checkpoint directory on
//! disk (a real `config.json` and a real safetensors file, read back by
//! `om_discover`), a small byte-level vocabulary, the template the build
//! knows, and the model description of the shape the reference executor is
//! driven with (`native/rt/tests/rt_step_driver.h`, `hgdn_dense`).
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").
#![allow(dead_code)]

use om_core::digest::tagged;
use om_core::ir::{
    Launch, NotReportedReason, PageRef, Reported, RowOutput, StateProof, StepMeasured,
};
use om_core::{CoreLog, Entry, RequestClose, RequestReceipt, StepDraft, StepReceipt};
use om_engine_ir::ids::{BandId, OperationId, Phase, VariantId};
use om_ir::digest::Digest32;

// The checkpoint fixture this crate shares with om-drive and om-discover.
#[path = "fixture.rs"]
mod fixture;
pub use fixture::*;

// ------------------------------------------------- plain-data step fixtures

pub fn launch(bytes_read: u64) -> Launch {
    Launch {
        operation: OperationId(1),
        variant: VariantId(2),
        layer: 3,
        rows: 1,
        bytes_read,
        bytes_written: 8,
    }
}

/// A decode step whose every counter is reported. The values are plain
/// data for exercising the log's rules; they claim nothing about an engine.
pub fn draft(position_start: u32, token: u32, out: u32) -> StepDraft {
    StepDraft {
        phase: Phase::Decode,
        position_start,
        input_tokens: vec![token],
        outputs: vec![RowOutput::Token(out)],
        plan_id: u64::from(position_start) + 1,
        engine_receipt: Digest32([(position_start as u8).wrapping_add(1); 32]),
        band: Reported::Value(BandId(1)),
        launches: Reported::Value(vec![launch(100), launch(28)]),
        weight_bytes_read: Reported::Value(128),
        pages_read: vec![PageRef {
            id: 1,
            digest: Digest32([7; 32]),
        }],
        pages_appended: vec![PageRef {
            id: 2,
            digest: Digest32([8; 32]),
        }],
        state_after: Reported::Value(Some(StateProof::Whole(Digest32([9; 32])))),
        logits: Reported::Value(Digest32([10; 32])),
        store_calls: Reported::Value(0),
        compiles: Reported::Value(0),
        graph_builds: Reported::Value(0),
        refusal: None,
    }
}

pub fn measured(wall: u64) -> StepMeasured {
    StepMeasured {
        wall_ns: wall,
        encode_ns: wall / 2,
        gpu_ns: Reported::Value(wall / 3),
        launch_times: Reported::Value(vec![
            om_core::ir::LaunchTime {
                gpu_ns: 1,
                encode_ns: 2,
            },
            om_core::ir::LaunchTime {
                gpu_ns: 3,
                encode_ns: 4,
            },
        ]),
    }
}

pub fn close(stop: om_core::ir::StopReason) -> RequestClose {
    RequestClose {
        stop,
        pages_published: vec![PageRef {
            id: 2,
            digest: Digest32([8; 32]),
        }],
        snapshots_published: vec![Digest32([9; 32])],
        kv_bytes_read: Reported::NotReported(NotReportedReason::NoKvByteCounter),
        state_at_end: None,
        page_at_end: None,
    }
}

/// The step receipts of one request that `log` holds, in order.
pub fn steps_of(log: &CoreLog, request_id: u64) -> Vec<&StepReceipt> {
    log.entries()
        .iter()
        .filter_map(|e| match e {
            Entry::Step(s) if s.body().request_id == request_id => Some(s),
            _ => None,
        })
        .collect()
}

/// A finished request's receipt.
pub fn request(log: &CoreLog, request_id: u64) -> &RequestReceipt {
    log.entries()
        .iter()
        .find_map(|e| match e {
            Entry::Request(r) if r.body().request_id == request_id => Some(r),
            _ => None,
        })
        .unwrap()
}

// ------------------------------------------------- the log file, by hand

use sha2::{Digest, Sha256};

pub struct Frame {
    pub kind: u8,
    pub body: Vec<u8>,
    pub digest: [u8; 32],
    pub measured: Vec<u8>,
}

/// Splits a log file the way `log.rs` documents it.
pub fn split(bytes: &[u8]) -> (Vec<u8>, Vec<Frame>) {
    let identity_len = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
    let header_end = 17 + identity_len;
    let mut at = header_end;
    let mut frames = Vec::new();
    while at < bytes.len() {
        let kind = bytes[at];
        let body_len = u32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap()) as usize;
        let body = bytes[at + 5..at + 5 + body_len].to_vec();
        let mut p = at + 5 + body_len;
        let digest: [u8; 32] = bytes[p..p + 32].try_into().unwrap();
        p += 32;
        let measured_len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        let measured = bytes[p + 4..p + 4 + measured_len].to_vec();
        p += 4 + measured_len + 32;
        frames.push(Frame {
            kind,
            body,
            digest,
            measured,
        });
        at = p;
    }
    (bytes[..header_end].to_vec(), frames)
}

/// The file bytes and head of `frames` under `header`, links recomputed by an
/// independent statement of the documented scheme: what a forger who knows the
/// scheme can do.
pub fn reassemble(header: &[u8], identity: Digest32, frames: &[Frame]) -> (Vec<u8>, Digest32) {
    // The start scheme is the version's: the header holds the version after the magic.
    let mut h = tagged(match header[11] {
        1 => "om-core-log-start-v1",
        2 => "om-core-log-start-v2",
        _ => "om-core-log-start-v3",
    });
    h.update(identity.0);
    let mut link: [u8; 32] = h.finalize().into();
    let mut out = header.to_vec();
    for f in frames {
        let mut h = tagged("om-core-log-link-v1");
        h.update(link);
        h.update([f.kind]);
        h.update(f.digest);
        h.update((f.measured.len() as u32).to_le_bytes());
        h.update(&f.measured);
        link = h.finalize().into();
        out.push(f.kind);
        out.extend_from_slice(&(f.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&f.body);
        out.extend_from_slice(&f.digest);
        out.extend_from_slice(&(f.measured.len() as u32).to_le_bytes());
        out.extend_from_slice(&f.measured);
        out.extend_from_slice(&link);
    }
    (out, Digest32(link))
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// A frame whose digest is the SHA-256 of its body, as the writer makes it.
pub fn frame(kind: u8, body: Vec<u8>, measured: Vec<u8>) -> Frame {
    Frame {
        kind,
        digest: sha256(&body),
        body,
        measured,
    }
}
