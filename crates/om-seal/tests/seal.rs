//! A seal built, checked, signed and listed against a harness run and the
//! server runs that served it, and what each refuses.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

mod common;

use common::*;
use om_ir::digest::Digest32;
use om_seal::auth::keygen;
use om_seal::{
    build, sign, steps, verify, LoopRun, Requirement, Seal, ServerRun, Signer, TrustedKey,
};
use om_server::edge_log::{body_digest, EdgeWriter, RecordId, FILE_EDGE_LOG, FILE_RECORD_ID};
use om_times::{How, Side, What, Writer};

fn sealed(run: &LoopRun, servers: &[ServerRun]) -> Vec<u8> {
    Seal {
        body: build(run, servers).unwrap(),
        auth: Vec::new(),
    }
    .encode()
}

fn two_servers() -> Vec<ServerRun> {
    vec![server("a"), server("b")]
}

fn swapped() -> Vec<ServerRun> {
    vec![server("b"), server("a")]
}

fn refusal<T>(r: Result<T, om_ir::OmError>) -> String {
    match r {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

fn keys(alg: u16) -> (Signer, TrustedKey) {
    let (private, public) = keygen(alg).unwrap();
    (
        Signer::load(alg, &private, None).unwrap(),
        TrustedKey::public(alg, &public).unwrap(),
    )
}

#[test]
fn a_seal_checks_against_its_folders_given_in_any_order() {
    let dir = TempDir::new("order");
    let run = loop_run(&dir, &[served_by("a"), served_by("b")]);
    let bytes = sealed(&run, &two_servers());
    let v = verify(&bytes, &run, &swapped(), Requirement::Unsigned, &[]).unwrap();
    assert_eq!((v.calls, v.served, v.closed, v.unclaimed), (2, 2, 2, 0));
    let a = server("a");
    let ticket = a.edge.frames[0].ticket;
    let receipt = a.closed(ticket).expect("the request ended");
    assert_eq!(receipt.body().request_id, ticket);
    assert!(a.closed(ticket + 1).is_none());
    let listed = steps(&bytes, &run, &two_servers(), 1).unwrap();
    assert_eq!(listed, steps(&bytes, &run, &swapped(), 1).unwrap());
    assert!(listed[0].contains("output_tokens="), "{listed:?}");

    let (signer, trusted) = keys(2);
    let signed = sign(&bytes, &run, &swapped(), &signer).unwrap();
    assert_eq!(signed, sign(&bytes, &run, &two_servers(), &signer).unwrap());
    let one = Requirement::All(vec![2]);
    verify(&signed, &run, &swapped(), one, &[trusted]).unwrap();
}

#[test]
fn a_folder_too_few_or_too_many_is_refused_by_name() {
    let dir = TempDir::new("folders");
    let run = loop_run(&dir, &[served_by("a"), served_by("b")]);
    let both = sealed(&run, &two_servers());
    let (signer, _) = keys(2);
    for (given, wanted) in [
        (vec![server("a")], "no given directory holds"),
        (vec![server("b")], "no given directory holds"),
        (vec![], "no given directory holds"),
        (
            vec![server("a"), server("b"), server("a")],
            "the same server run is given twice",
        ),
    ] {
        for said in [
            refusal(steps(&both, &run, &given, 2)),
            refusal(sign(&both, &run, &given, &signer)),
            refusal(verify(&both, &run, &given, Requirement::Unsigned, &[])),
        ] {
            assert!(said.contains(wanted), "{said}");
        }
    }
    let other = TempDir::new("folders-one");
    let alone = loop_run(&other, &[served_by("a")]);
    let one = sealed(&alone, &[server("a")]);
    let said = refusal(steps(&one, &alone, &two_servers(), 1));
    assert!(said.contains("is not one the seal names"), "{said}");
}

#[test]
fn steps_lists_nothing_from_a_seal_that_differs_from_the_two_sides() {
    let dir = TempDir::new("steps");
    let run = loop_run(&dir, &[served_by("a")]);
    let bytes = sealed(&run, &[server("a")]);
    let mut seal = Seal::decode(&bytes).unwrap();
    seal.body.calls[0].at.as_mut().unwrap().ticket += 1;
    let said = refusal(steps(&seal.encode(), &run, &[server("a")], 1));
    assert!(said.contains("field=calls[0]"), "{said}");
    seal = Seal::decode(&bytes).unwrap();
    seal.body.calls[0].turn = 7;
    let said = refusal(steps(&seal.encode(), &run, &[server("a")], 7));
    assert!(said.contains("field=calls[0]"), "{said}");
}

#[test]
fn a_key_signs_a_seal_once() {
    let dir = TempDir::new("twice");
    let run = loop_run(&dir, &[served_by("a")]);
    let servers = [server("a")];
    let (signer, trusted) = keys(1);
    let signed = sign(&sealed(&run, &servers), &run, &servers, &signer).unwrap();
    let said = refusal(sign(&signed, &run, &servers, &signer));
    assert!(said.contains("this key has signed"), "{said}");
    let mut copied = Seal::decode(&signed).unwrap();
    copied.auth.push(copied.auth[0].clone());
    let said = refusal(verify(
        &copied.encode(),
        &run,
        &servers,
        Requirement::Signed,
        &[trusted],
    ));
    assert!(said.contains("this key has signed"), "{said}");
}

#[test]
fn one_admission_serves_one_call() {
    let dir = TempDir::new("claimed");
    let run = loop_run(&dir, &[served_by("a"), served_by("a")]);
    let said = refusal(build(&run, &[server("a")]));
    assert!(said.contains("name one request of a server"), "{said}");
}

#[test]
fn a_run_with_no_call_and_a_call_with_no_server_are_sealed_as_that() {
    let none = TempDir::new("none");
    let run = loop_run(&none, &[]);
    let bytes = sealed(&run, &[]);
    let v = verify(&bytes, &run, &[], Requirement::Unsigned, &[]).unwrap();
    assert_eq!((v.calls, v.served), (0, 0));
    assert!(steps(&bytes, &run, &[], 1).unwrap().is_empty());

    let other = TempDir::new("unrecorded");
    let run = loop_run(&other, &[unrecorded()]);
    let bytes = sealed(&run, &[server("a")]);
    let v = verify(&bytes, &run, &[server("a")], Requirement::Unsigned, &[]).unwrap();
    assert_eq!((v.calls, v.served, v.unclaimed), (1, 0, 1));
    let listed = steps(&bytes, &run, &[server("a")], 1).unwrap();
    assert!(listed[0].ends_with("served_at=none"), "{listed:?}");
}

#[test]
fn a_call_that_names_a_server_not_given_is_refused() {
    let dir = TempDir::new("not-given");
    let run = loop_run(&dir, &[served_by("a")]);
    let said = refusal(build(&run, &[server("b")]));
    assert!(said.contains("no given directory holds"), "{said}");
    let said = refusal(build(&run, &[server("a"), server("a")]));
    assert!(said.contains("given twice"), "{said}");
}

/// A times log is on one side only: taken away, the seal no longer matches.
#[test]
fn a_times_log_taken_away_is_named() {
    let dir = TempDir::new("times");
    let run = loop_run(&dir, &[served_by("a")]);
    let bytes = sealed(&run, &[server("a")]);
    let copy = dir.0.join("server");
    std::fs::create_dir(&copy).unwrap();
    for f in std::fs::read_dir(server_dir("a")).unwrap() {
        let f = f.unwrap();
        if f.file_name() != "times.log" {
            std::fs::copy(f.path(), copy.join(f.file_name())).unwrap();
        }
    }
    let untimed = [ServerRun::open(&copy).unwrap()];
    let said = refusal(verify(&bytes, &run, &untimed, Requirement::Unsigned, &[]));
    assert!(said.contains("field=records[0]"), "{said}");
}

/// Bytes nobody sealed: each is refused, and none makes the program panic or
/// take memory for a count it cannot hold.
#[test]
fn a_cut_padded_or_miscounted_seal_is_refused() {
    let dir = TempDir::new("hostile");
    let run = loop_run(&dir, &[served_by("a")]);
    let servers = [server("a")];
    let bytes = sealed(&run, &servers);
    for n in 0..bytes.len() {
        assert!(Seal::decode(&bytes[..n]).is_err(), "cut at {n}");
    }
    let mut padded = bytes.clone();
    padded.push(0);
    let said = refusal(Seal::decode(&padded));
    assert!(said.contains("bytes follow the end"), "{said}");
    // Every run of four bytes set to all ones: each count and length in turn.
    for at in 0..bytes.len() - 4 {
        let mut high = bytes.clone();
        high[at..at + 4].fill(0xff);
        assert!(
            verify(&high, &run, &servers, Requirement::Unsigned, &[]).is_err(),
            "at {at}"
        );
    }
}

/// Prediction A1 (evidence/crate-audit/om-seal/PREREG.txt): no one-bit change
/// of a seal signed under each of algorithms 1 to 4 verifies, and none panics.
#[test]
fn no_one_bit_change_of_a_signed_seal_verifies() {
    let dir = TempDir::new("bits");
    let run = loop_run(&dir, &[served_by("a"), served_by("b")]);
    let servers = two_servers();
    let mut signed = sealed(&run, &servers);
    let mut trusted = Vec::new();
    for alg in 1..=4 {
        let (signer, key) = keys(alg);
        signed = sign(&signed, &run, &servers, &signer).unwrap();
        trusted.push(key);
    }
    let all = || Requirement::All(vec![1, 2, 3, 4]);
    verify(&signed, &run, &servers, all(), &trusted).unwrap();
    let twice = Requirement::All(vec![2, 2]);
    let said = refusal(verify(&signed, &run, &servers, twice, &trusted));
    assert!(said.contains("one algorithm twice"), "{said}");
    let (mut accepted, mut panicked) = (Vec::new(), Vec::new());
    for bit in 0..signed.len() * 8 {
        let mut changed = signed.clone();
        changed[bit / 8] ^= 1 << (bit % 8);
        let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify(&changed, &run, &servers, all(), &trusted).is_ok()
        }));
        match checked {
            Ok(false) => {}
            Ok(true) => accepted.push(bit),
            Err(_) => panicked.push(bit),
        }
    }
    println!(
        "A1 bytes={} flips={} accepted={} panicked={}",
        signed.len(),
        signed.len() * 8,
        accepted.len(),
        panicked.len()
    );
    assert!(accepted.is_empty(), "{accepted:?}");
    assert!(panicked.is_empty(), "{panicked:?}");
}

/// The requests of a transcript that no given server served are passed over,
/// and each served call is tied to its own.
#[test]
fn a_served_call_is_tied_to_its_own_request_of_the_transcript() {
    let dir = TempDir::new("between");
    let calls = [unrecorded(), served_by("a"), unrecorded(), served_by("b")];
    let run = loop_run(&dir, &calls);
    let seal = Seal::decode(&sealed(&run, &two_servers())).unwrap();
    let at = seal.body.calls.iter().map(|c| c.at.as_ref());
    let at: Vec<Option<u32>> = at.map(|a| a.map(|a| a.transcript)).collect();
    assert_eq!(at, [None, Some(1), None, Some(3)]);
}

#[test]
fn a_required_signature_is_met_by_one_and_missed_by_none() {
    let dir = TempDir::new("signed");
    let run = loop_run(&dir, &[served_by("a")]);
    let servers = [server("a")];
    let bytes = sealed(&run, &servers);
    let (signer, trusted) = keys(2);
    let trusted = [trusted];
    let said = refusal(verify(
        &bytes,
        &run,
        &servers,
        Requirement::Signed,
        &trusted,
    ));
    assert!(said.contains("carries no signature"), "{said}");
    let signed = sign(&bytes, &run, &servers, &signer).unwrap();
    let v = verify(&signed, &run, &servers, Requirement::Signed, &trusted).unwrap();
    assert_eq!(v.signatures, 1);
}

/// The times log of a harness run says the same calls as its transcript, and
/// was closed.
#[test]
fn a_harness_times_log_that_is_open_or_of_other_calls_is_refused() {
    let dir = TempDir::new("harness-times");
    let out = dir.0.join("loop");
    let calls = [served_by("a"), unrecorded()];
    write_loop(&out, &calls);
    let servers = [server("a")];
    let plan = body_digest(&std::fs::read(out.join("plan.bin")).unwrap());
    let [a, b] = calls.map(|c| body_digest(&c.request));
    let timed = |requests: &[Digest32], close: bool| {
        let _ = std::fs::remove_file(out.join(om_times::FILE_TIMES));
        let mut w = Writer::create(&out, Side::Harness, plan).unwrap();
        for (k, request) in requests.iter().enumerate() {
            let call = om_times::Call {
                n: k as u32 + 1,
                request: *request,
                sent: 0,
                answered: None,
                how: How::NoReply,
                cached: None,
                thinking: None,
                pieces: Vec::new(),
            };
            w.append(&What::Call(call)).unwrap();
        }
        if close {
            w.close().unwrap();
        }
        LoopRun::open(&out)
    };
    // A request that could not be written has no file in the transcript.
    let whole = timed(&[a, Digest32::ZERO, b], true).unwrap();
    let seal = Seal::decode(&sealed(&whole, &servers)).unwrap();
    assert_eq!(seal.body.times, whole.times.as_ref().map(|t| t.head));
    for other in [&[b, a][..], &[a], &[a, b, b]] {
        let said = refusal(build(&timed(other, true).unwrap(), &servers));
        assert!(said.contains("not the transcript's requests"), "{said}");
    }
    let said = refusal(timed(&[a, b], false));
    assert!(said.contains("its times log did not"), "{said}");
}

/// A server run whose edge files are whole and agree, and are another run's.
#[test]
fn edge_files_of_another_run_or_cut_are_refused() {
    let dir = TempDir::new("other-edge");
    let from = server_dir("a");
    let own = server("a").id;
    let copy = |name: &str| {
        let to = dir.0.join(name);
        std::fs::create_dir(&to).unwrap();
        for f in std::fs::read_dir(&from).unwrap() {
            let f = f.unwrap();
            std::fs::copy(f.path(), to.join(f.file_name())).unwrap();
        }
        to
    };
    let other = Digest32([9; 32]);
    let id = RecordId::from_nonce(&[1; 32], other, own.activation);
    let at = copy("identity");
    std::fs::write(at.join(FILE_RECORD_ID), id.encode()).unwrap();
    std::fs::remove_file(at.join(FILE_EDGE_LOG)).unwrap();
    drop(EdgeWriter::create(&at, id.record).unwrap());
    let said = refusal(ServerRun::open(&at));
    assert!(said.contains("another identity"), "{said}");

    let at = copy("cut");
    let mut edge = std::fs::read(at.join(FILE_EDGE_LOG)).unwrap();
    edge.extend([7, 0]);
    std::fs::write(at.join(FILE_EDGE_LOG), edge).unwrap();
    let said = refusal(ServerRun::open(&at));
    assert!(said.contains("ends inside a frame"), "{said}");
}
