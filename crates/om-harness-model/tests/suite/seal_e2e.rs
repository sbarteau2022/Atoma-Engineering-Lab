//! Packet SEAL end to end: `om-loop --seal` against this repository's own
//! server (the CPU reference executor, in process, over HTTP), then the seal
//! made from both run directories, verified, and refused by name after each
//! edit: a flipped byte, a swapped request id, a cut tail, an edited server
//! admission log, and a signature asked for and not carried.
//!
//! The model is the small dense checkpoint om-server's own tests use (a case
//! of the format, not a trained model), so what it says is noise; what is
//! tested is that every call it served joins on four independent facts.
//! The checkpoint, vocabulary and template are in `reference_model.rs`.
//!
//! Provenance: written in this repository (packet SEAL, 2026-12-24).

use super::common::*;
use super::reference_model::{template, vocabulary, write_model};
use om_seal::{build, steps, verify, LoopRun, Requirement, Seal, ServerRun};
use om_server::backend::PrefixChoice;
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::{serve, ServerConfig, TextEdge};
use std::path::Path;
use std::sync::Arc;

/// Serves the reference executor on 127.0.0.1 until `om-loop` ends, then
/// drains and closes the run record. Returns `om-loop`'s output.
pub(super) fn sealed_run(
    model_dir: &Path,
    run_dir: &Path,
    out: &Path,
    task: &Path,
    prefix: PrefixChoice,
) -> std::process::Output {
    write_model(model_dir);
    let (identity, spec) = attach(
        om_discover::discover(model_dir).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (backend, engine) = {
        let _guard = rt.enter();
        let cfg = ReferenceConfig {
            prefix,
            ..ReferenceConfig::default()
        };
        start_reference(identity, spec, cfg, run_dir).unwrap()
    };
    let text = Arc::new(TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        template(),
        vec![259],
    ));
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let cfg = ServerConfig {
        text: Some(text),
        ..ServerConfig::default()
    };
    let server = rt.spawn(serve(listener, engine, cfg, async move {
        let _ = stopped.await;
    }));
    let output = std::process::Command::new(recorder_path())
        .args([
            "--endpoint",
            &format!("http://{addr}"),
            "--model",
            "reference",
        ])
        .arg("--out")
        .arg(out)
        .args([
            "--context-window",
            "8192",
            "--max-output-tokens",
            "4",
            "--max-turns",
            "2",
            "--seal",
            "--tap",
            "--tokens-unlimited",
        ])
        .arg(task)
        .output()
        .expect("om-loop did not start");
    let _ = stop.send(());
    rt.block_on(server).unwrap().unwrap();
    rt.block_on(backend.shutdown()).unwrap();
    output
}

fn refused(r: Result<impl std::fmt::Debug, om_ir::OmError>) -> String {
    r.expect_err("refused").to_string()
}

#[test]
fn a_sealed_run_joins_every_served_call_and_any_edit_is_refused_by_name() {
    let dir = TempDir::new("seal-e2e");
    let model = dir.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    let run_dir = dir.path().join("server-run");
    let out = dir.path().join("loop");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Say ab.").unwrap();
    let o = sealed_run(&model, &run_dir, &out, &task, PrefixChoice::Pages);
    let say = format!(
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        out.join("loop.head").is_file(),
        "om-loop left no run: {say}"
    );

    let run = LoopRun::open(&out).unwrap();
    let servers = vec![ServerRun::open(&run_dir).unwrap()];
    let body = build(&run, &servers).unwrap();
    assert!(!body.calls.is_empty(), "{say}");
    let served = body.calls.iter().filter(|c| c.at.is_some()).count();
    assert!(served > 0, "no call reached the driver: {body:?}\n{say}");
    for c in body.calls.iter().filter_map(|c| c.at.as_ref()) {
        assert!(
            c.core.is_some(),
            "a drained run closes every request: {c:?}"
        );
    }
    let seal = Seal {
        body,
        auth: Vec::new(),
    };
    let bytes = seal.encode();
    assert_eq!(Seal::decode(&bytes).unwrap(), seal);
    let v = verify(&bytes, &run, &servers, Requirement::Unsigned, &[]).unwrap();
    assert_eq!(
        (v.calls, v.served, v.closed),
        (seal.body.calls.len(), served, served)
    );
    assert_eq!(v.unclaimed, 0, "this run was the server's only client");
    let lines = steps(&bytes, &run, &servers, 1).unwrap();
    assert!(lines[0].contains("steps="), "{lines:?}");

    // A signature asked for and not carried.
    let e = refused(verify(&bytes, &run, &servers, Requirement::Signed, &[]));
    assert!(e.contains("a signed seal was required"), "{e}");
    // A signature this build cannot check is never skipped.
    let mut signed = seal.clone();
    signed.auth.push(om_seal::AuthEntry {
        alg: 7,
        key_id: [3; 32],
        bytes: vec![1, 2, 3],
    });
    let e = refused(verify(
        &signed.encode(),
        &run,
        &servers,
        Requirement::Unsigned,
        &[],
    ));
    assert!(e.contains("alg=7"), "{e}");

    // Signatures (ONE_MIND §8.4.48.1): ML-DSA-65 and Ed25519 both, the
    // two-algorithm requirement; each key signs only after the body is
    // rebuilt from both sides.
    use om_seal::auth::{keygen, ALG_ECDSA_P256_SHA256, ALG_ED25519, ALG_ML_DSA_65};
    use om_seal::{sign, Signer, TrustedKey};
    let key = |alg| {
        let (private, public) = keygen(alg).unwrap();
        (
            Signer::load(alg, &private, None).unwrap(),
            TrustedKey::public(alg, &public).unwrap(),
        )
    };
    let (pq, pq_trust) = key(ALG_ML_DSA_65);
    let (ed, ed_trust) = key(ALG_ED25519);
    let one = sign(&bytes, &run, &servers, &pq).unwrap();
    let both = sign(&one, &run, &servers, &ed).unwrap();
    let trust = [pq_trust.clone(), ed_trust.clone()];
    let pair = Requirement::All(vec![ALG_ML_DSA_65, ALG_ED25519]);
    let v = verify(&both, &run, &servers, pair.clone(), &trust).unwrap();
    assert_eq!(v.signatures, 2);
    assert_eq!(
        v.body_digest,
        seal.body.digest(),
        "signing leaves the body as it was"
    );
    // One of the pair missing.
    let e = refused(verify(&one, &run, &servers, pair.clone(), &trust));
    assert!(e.contains("is missing") && e.contains("Ed25519"), "{e}");
    // A key the verifier does not trust is refused, not skipped, even when
    // the other signature would meet the requirement.
    let e = refused(verify(
        &both,
        &run,
        &servers,
        Requirement::Signed,
        std::slice::from_ref(&pq_trust),
    ));
    assert!(e.contains("does not trust"), "{e}");
    // The same key twice.
    let e = refused(sign(&one, &run, &servers, &pq));
    assert!(e.contains("signed this seal already"), "{e}");
    // A requirement of an algorithm nobody signed with.
    let e = refused(verify(
        &both,
        &run,
        &servers,
        Requirement::All(vec![ALG_ECDSA_P256_SHA256]),
        &trust,
    ));
    assert!(e.contains("is missing"), "{e}");
    // A body edited after signing: the signatures no longer hold.
    let mut edited = Seal::decode(&both).unwrap();
    edited.body.loop_entries += 1;
    let e = refused(verify(
        &edited.encode(),
        &run,
        &servers,
        Requirement::Unsigned,
        &trust,
    ));
    assert!(e.contains("does not hold"), "{e}");
    // A key never vouches for a body it could not rebuild.
    let e = refused(sign(&edited.encode(), &run, &servers, &ed));
    assert!(e.contains("field=loop_entries"), "{e}");
    // A flipped byte of the loop head.
    let mut flipped = bytes.clone();
    flipped[10 + 32] ^= 1;
    let e = refused(verify(&flipped, &run, &servers, Requirement::Unsigned, &[]));
    assert!(e.contains("field=loop_head"), "{e}");
    // A swapped request id.
    let mut swapped = seal.clone();
    let c = swapped
        .body
        .calls
        .iter_mut()
        .find(|c| c.request_id.is_some())
        .unwrap();
    c.request_id = Some(c.request_id.unwrap() + 1);
    let e = refused(verify(
        &swapped.encode(),
        &run,
        &servers,
        Requirement::Unsigned,
        &[],
    ));
    assert!(e.contains(".request_id"), "{e}");
    // A cut tail.
    let e = refused(verify(
        &bytes[..bytes.len() - 3],
        &run,
        &servers,
        Requirement::Unsigned,
        &[],
    ));
    assert!(e.contains("ends inside a field"), "{e}");
    // Packet TAP: both sides were timed and their logs join by the ticket.
    // The reference executor's stream is token ids and no text, so the call
    // has no piece; `streamed.rs` has the server's text form.
    use om_times::{How, What, FILE_TIMES};
    let (ours, theirs) = (run.times.as_ref().unwrap(), servers[0].times.as_ref());
    let theirs = theirs.unwrap();
    assert!(ours.closed && theirs.closed);
    assert_eq!(seal.body.times, Some(ours.head));
    assert_eq!(seal.body.records[0].times, Some(theirs.head));
    let tickets = seal.body.calls.iter().filter_map(|c| c.at.as_ref());
    for ((_, call), at) in ours.calls().zip(tickets) {
        assert_eq!(call.how, How::Streamed);
        let tokens: u32 = theirs
            .frames
            .iter()
            .filter_map(|f| match &f.what {
                What::Step { tokens, .. } => Some(tokens),
                _ => None,
            })
            .flatten()
            .filter(|(ticket, _)| *ticket == at.ticket)
            .map(|(_, n)| n)
            .sum();
        assert!(tokens > 0 && call.pieces.is_empty());
    }
    // An edited time, a cut one, and another run's log.
    for (side, dir) in [("run", &out), ("server", &run_dir)] {
        let path = dir.join(FILE_TIMES);
        let whole = std::fs::read(&path).unwrap();
        // The side that changed is opened again, and the other as it was.
        let open = || {
            if side == "run" {
                let run = LoopRun::open(&out)?;
                return verify(&bytes, &run, &servers, Requirement::Unsigned, &[]);
            }
            let servers = [ServerRun::open(&run_dir)?];
            verify(&bytes, &run, &servers, Requirement::Unsigned, &[])
        };
        let mut edited = whole.clone();
        let mid = edited.len() / 2;
        edited[mid] ^= 1;
        std::fs::write(&path, &edited).unwrap();
        let e = refused(open());
        assert!(e.contains("times"), "{side}: {e}");
        std::fs::write(&path, &whole[..whole.len() - 4]).unwrap();
        let e = refused(open());
        assert!(e.contains("times"), "{side}: {e}");
        std::fs::remove_file(&path).unwrap();
        let e = refused(open());
        assert!(e.contains("times"), "{side}: {e}");
        let other = [&out, &run_dir][usize::from(side == "run")];
        std::fs::copy(other.join(FILE_TIMES), &path).unwrap();
        let e = refused(open());
        assert!(e.contains("beside another record"), "{side}: {e}");
        std::fs::write(&path, &whole).unwrap();
    }

    // A second spelling of the same head: a digest has one, in lowercase.
    let head = std::fs::read_to_string(out.join("loop.head")).unwrap();
    std::fs::write(out.join("loop.head"), head.to_ascii_uppercase()).unwrap();
    let e = refused(LoopRun::open(&out).map(|_| ()));
    assert!(e.contains("64 lowercase hex digits"), "{e}");
    // An admission log cut before anything sealed it: its chain still holds,
    // so only the input log can say a frame is gone. At a frame's edge, then
    // inside a frame.
    let edge = run_dir.join(om_server::edge_log::FILE_EDGE_LOG);
    let mut log = std::fs::read(&edge).unwrap();
    let frame = om_server::edge_log::EDGE_FRAME_LEN;
    std::fs::write(&edge, &log[..log.len() - frame]).unwrap();
    om_server::edge_log::read_edge_log(&run_dir).expect("the shorter chain verifies");
    let e = refused(ServerRun::open(&run_dir).map(|_| ()));
    assert!(e.contains("a frame was lost or cut"), "{e}");
    std::fs::write(&edge, &log[..log.len() - 5]).unwrap();
    let e = refused(ServerRun::open(&run_dir).map(|_| ()));
    assert!(e.contains("ends inside a frame"), "{e}");
    // An edited admission log on the server side.
    let at = om_server::edge_log::EDGE_HEADER_LEN + 20;
    log[at] ^= 1;
    std::fs::write(&edge, &log).unwrap();
    let e = refused(ServerRun::open(&run_dir).map(|_| ()));
    assert!(e.contains("frame=1"), "{e}");
}

/// B17: a server under the typed-DAG prefix index (`--prefix dag`) takes the
/// harness's requests as `SubmitTyped`, with spans. Each joins its admission
/// frame like a plain submit, so the run seals and verifies; its spans are
/// bound through the input log's head in the manifest, so a span changed and
/// the log chained again over it is refused.
#[test]
fn a_sealed_dag_run_verifies_and_a_changed_span_is_refused() {
    use om_sched::log::{sha256, Body, InputBody};
    use om_sched::InputEvent;
    let dir = TempDir::new("seal-dag");
    let model = dir.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    let run_dir = dir.path().join("server-run");
    let out = dir.path().join("loop");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Say ab.").unwrap();
    let o = sealed_run(&model, &run_dir, &out, &task, PrefixChoice::Dag);
    let say = format!(
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let run = LoopRun::open(&out).unwrap();
    let servers = vec![ServerRun::open(&run_dir).unwrap()];
    let body = build(&run, &servers).unwrap();
    let served = body.calls.iter().filter(|c| c.at.is_some()).count();
    assert!(served > 0, "no call reached the driver: {body:?}\n{say}");
    let bytes = Seal {
        body,
        auth: Vec::new(),
    }
    .encode();
    let v = verify(&bytes, &run, &servers, Requirement::Unsigned, &[]).unwrap();
    assert_eq!((v.served, v.closed, v.unclaimed), (served, served, 0));

    // The input log, frame by frame (om-sched log.rs): a header, then per
    // receipt `len:u32 body digest:[u8;32]`, the digest SHA-256 of the body.
    let path = run_dir.join(om_drive::run::FILE_INPUTS);
    let whole = std::fs::read(&path).unwrap();
    let header = om_sched::InputLog::encode_header();
    let mut bodies = Vec::new();
    let mut at = header.len();
    while at < whole.len() {
        let len = u32::from_le_bytes(whole[at..at + 4].try_into().unwrap()) as usize;
        bodies.push(InputBody::decode(&whole[at + 4..at + 4 + len], at + 4).unwrap());
        at += 4 + len + 32;
    }
    let typed = bodies
        .iter()
        .filter(|b| matches!(b.event, InputEvent::SubmitTyped { .. }))
        .count();
    assert_eq!(typed, served, "every served call went in typed: {say}");
    // One span moved by a token, every receipt after it linked again.
    let i = bodies
        .iter()
        .position(|b| matches!(&b.event, InputEvent::SubmitTyped { spans, .. } if spans.len() > 1))
        .expect("a typed submit with more than one span");
    if let InputEvent::SubmitTyped { spans, .. } = &mut bodies[i].event {
        spans[0].end -= 1;
        spans[1].start -= 1;
    }
    let mut edited = header;
    let mut prev = om_ir::digest::Digest32::ZERO;
    for b in &mut bodies {
        b.prev = prev;
        let enc = b.encode();
        prev = sha256(&enc);
        edited.extend_from_slice(&(enc.len() as u32).to_le_bytes());
        edited.extend_from_slice(&enc);
        edited.extend_from_slice(&prev.0);
    }
    std::fs::write(&path, &edited).unwrap();
    let e = refused(ServerRun::open(&run_dir).map(|_| ()));
    assert!(
        e.contains("log=input") && e.contains("not the head the caller holds"),
        "{e}"
    );
    std::fs::write(&path, &whole).unwrap();
    ServerRun::open(&run_dir).expect("the log as written opens again");
}
