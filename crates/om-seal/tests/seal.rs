//! A seal built, checked, signed and listed against a harness run and the
//! server runs that served it, and what each refuses.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

mod common;

use common::*;
use om_seal::auth::keygen;
use om_seal::{
    build, sign, steps, verify, LoopRun, Requirement, Seal, ServerRun, Signer, TrustedKey,
};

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
