//! The `om-seal` binary: which key files it takes, what it writes and what a
//! failure leaves behind.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

mod common;

use common::*;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::process::{Command, Output};

fn om_seal(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_om-seal"))
        .args(args)
        .output()
        .unwrap()
}

fn ok<S: AsRef<str>>(args: &[S]) -> String {
    let args: Vec<&str> = args.iter().map(AsRef::as_ref).collect();
    let out = om_seal(&args);
    assert!(out.status.success(), "{args:?}: {out:?}");
    String::from_utf8(out.stdout).unwrap()
}

fn refused<S: AsRef<str>>(args: &[S]) -> String {
    let args: Vec<&str> = args.iter().map(AsRef::as_ref).collect();
    let out = om_seal(&args);
    assert_eq!(out.status.code(), Some(1), "{args:?}: {out:?}");
    String::from_utf8(out.stderr).unwrap()
}

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o7777
}

fn set_mode(path: &Path, to: u32) {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(to)).unwrap();
}

#[test]
fn keygen_leaves_nothing_that_blocks_a_second_try() {
    let dir = TempDir::new("cli-keygen");
    for (name, held) in [("a.key", "a.key.pub"), ("b.key", "b.key")] {
        let key = dir.0.join(name);
        let held = dir.0.join(held);
        std::fs::write(&held, "old").unwrap();
        let args = ["keygen", "--alg", "2", "--out", key.to_str().unwrap()];
        let said = refused(&args);
        assert!(said.contains("cannot write"), "{said}");
        assert_eq!(std::fs::read(&held).unwrap(), b"old", "{name}");
        std::fs::remove_file(&held).unwrap();
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 0, "{name}");
        ok(&args);
        assert_eq!(mode(&key), 0o600);
        assert_eq!(mode(&dir.0.join(format!("{name}.pub"))), 0o644);
        std::fs::remove_file(&key).unwrap();
        std::fs::remove_file(dir.0.join(format!("{name}.pub"))).unwrap();
    }
}

#[test]
fn keys_that_others_could_read_or_write_are_refused() {
    let dir = TempDir::new("cli-keys");
    let at = |n: &str| dir.0.join(n).to_str().unwrap().to_string();
    write_loop(&dir.0.join("loop"), &[served_by("a"), served_by("b")]);
    let (a, b) = (server_dir("a"), server_dir("b"));
    let (a, b) = (a.to_str().unwrap(), b.to_str().unwrap());
    let lp = at("loop");
    let sides = |x, y| ["--loop", lp.as_str(), "--server", x, "--server", y];
    let call = |head: &[&str], folders: [&str; 6], tail: &[&str]| -> Vec<String> {
        head.iter()
            .chain(&folders)
            .chain(tail)
            .map(|s| s.to_string())
            .collect()
    };

    let (seal, signed, key) = (at("run.seal"), at("signed.seal"), at("k"));
    ok(&call(&["seal"], sides(a, b), &["--out", &seal]));
    assert_eq!(mode(Path::new(&seal)), 0o600);
    ok(&["keygen", "--alg", "2", "--out", &key]);
    let sign = call(
        &["sign", "--seal", &seal],
        sides(b, a),
        &["--alg", "2", "--key", &key, "--out", &signed],
    );
    set_mode(Path::new(&key), 0o640);
    refused(&sign);
    assert!(!Path::new(&signed).exists());
    set_mode(Path::new(&key), 0o600);
    ok(&sign);
    let said = refused(&sign);
    assert!(said.contains("cannot write"), "{said}");

    let public = at("k.pub");
    let trust = format!("2:{public}");
    let verify = call(
        &["verify", "--seal", &signed],
        sides(b, a),
        &["--require", "all:2", "--trust", &trust],
    );
    // Readable by others is fine for a public key; writable is not.
    set_mode(Path::new(&public), 0o644);
    assert!(ok(&verify).contains("signatures=1"));
    for bad in [0o620, 0o602] {
        set_mode(Path::new(&public), bad);
        let said = refused(&verify);
        assert!(said.contains("could have written"), "{said}");
    }
    set_mode(Path::new(&public), 0o600);
    std::fs::write(&public, vec![0; 4097]).unwrap();
    let said = refused(&verify);
    assert!(said.contains("longer than"), "{said}");
    std::fs::remove_file(&public).unwrap();
    std::os::unix::fs::symlink(&key, &public).unwrap();
    let said = refused(&verify);
    assert!(said.contains("regular file"), "{said}");

    let secret = at("mac");
    ok(&["keygen", "--alg", "16", "--out", &secret]);
    let named = format!("team:{secret}");
    let verify = call(
        &["verify", "--seal", &seal],
        sides(a, b),
        &["--require", "unsigned", "--trust-hmac", &named],
    );
    ok(&verify);
    set_mode(Path::new(&secret), 0o604);
    refused(&verify);
    set_mode(Path::new(&secret), 0o600);
    std::fs::write(&secret, vec![7; 16 * 1024 + 1]).unwrap();
    refused(&verify);

    let twice = call(
        &["verify", "--seal", &seal, "--require", "signed"],
        sides(a, b),
        &["--require", "unsigned"],
    );
    let twice: Vec<&str> = twice.iter().map(String::as_str).collect();
    let out = om_seal(&twice);
    assert_eq!(out.status.code(), Some(2), "{out:?}");

    let listed = ok(&call(
        &["steps", "--seal", &seal],
        sides(b, a),
        &["--turn", "1"],
    ));
    assert!(listed.contains("signatures (om-seal verify)"), "{listed}");
}

/// A pipe with no writer would hold the reader for ever.
#[test]
fn a_pipe_or_a_link_in_place_of_a_file_is_refused_at_once() {
    let dir = TempDir::new("cli-pipe");
    let at = |n: &str| dir.0.join(n).to_str().unwrap().to_string();
    write_loop(&dir.0.join("loop"), &[served_by("a")]);
    let (lp, server, seal) = (at("loop"), server_dir("a"), at("run.seal"));
    let sides = ["--loop", &lp, "--server", server.to_str().unwrap()];
    ok(&[&["seal"], &sides[..], &["--out", &seal]].concat());
    let verify = [
        &["verify", "--seal", &seal],
        &sides[..],
        &["--require", "unsigned"],
    ]
    .concat();
    ok(&verify);
    for path in [at("loop/plan.bin"), seal.clone()] {
        let kept = format!("{path}.kept");
        std::fs::rename(&path, &kept).unwrap();
        let made = Command::new("mkfifo").arg(&path).status().unwrap();
        assert!(made.success());
        let said = refused(&verify);
        assert!(said.contains("not a regular file"), "{said}");
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&kept, &path).unwrap();
        let said = refused(&verify);
        assert!(said.contains("not a regular file"), "{said}");
        std::fs::remove_file(&path).unwrap();
        std::fs::rename(&kept, &path).unwrap();
        ok(&verify);
    }
}

#[test]
fn a_run_that_reached_no_server_is_sealed_without_one_and_a_served_run_is_not() {
    let dir = TempDir::new("cli-no-server");
    let at = |n: &str| dir.0.join(n).to_str().unwrap().to_string();
    write_loop(&dir.0.join("none"), &[unrecorded()]);
    write_loop(&dir.0.join("served"), &[served_by("a")]);
    let (none, served, seal) = (at("none"), at("served"), at("run.seal"));
    refused(&["seal", "--loop", &served, "--out", &seal]);
    ok(&["seal", "--loop", &none, "--out", &seal]);
    let said = ok(&[
        "verify",
        "--seal",
        &seal,
        "--loop",
        &none,
        "--require",
        "unsigned",
    ]);
    assert!(said.contains("signatures=0"), "{said}");
}

/// Every algorithm of the table, from a new key to a checked signature.
#[test]
fn a_key_of_each_algorithm_signs_and_verifies() {
    let dir = TempDir::new("cli-algs");
    let at = |n: &str| dir.0.join(n).to_str().unwrap().to_string();
    write_loop(&dir.0.join("loop"), &[unrecorded()]);
    let (lp, seal) = (at("loop"), at("run.seal"));
    ok(&["seal", "--loop", &lp, "--out", &seal]);
    for alg in ["1", "2", "3", "4", "16"] {
        let (key, signed) = (at(&format!("{alg}.key")), at(&format!("{alg}.seal")));
        let said = ok(&["keygen", "--alg", alg, "--out", &key]);
        assert!(said.contains(&format!("alg={alg} ")), "{said}");
        let mut sign = vec!["sign", "--seal", &seal, "--loop", &lp, "--alg", alg];
        sign.extend(["--key", &key, "--out", &signed]);
        let (trust, required) = (format!("{alg}:{key}.pub"), format!("all:{alg}"));
        let named = format!("team:{key}");
        let mut verify = vec!["verify", "--seal", &signed, "--loop", &lp];
        verify.extend(["--require", &required]);
        if alg == "16" {
            // The longest secret that is taken.
            std::fs::write(&key, vec![7; 16 * 1024]).unwrap();
            sign.extend(["--key-name", "team"]);
            verify.extend(["--trust-hmac", &named]);
        } else {
            verify.extend(["--trust", &trust]);
        }
        ok(&sign);
        assert!(ok(&verify).contains("signatures=1"));
    }
    let said = refused(&[
        "verify",
        "--seal",
        &at("none"),
        "--loop",
        &lp,
        "--require",
        "signed",
    ]);
    assert!(said.contains("none"), "{said}");
    let gone = format!("2:{}", at("gone.pub"));
    let mut verify = vec!["verify", "--seal", &seal, "--loop", &lp];
    verify.extend(["--require", "unsigned", "--trust", &gone]);
    let said = refused(&verify);
    assert!(
        said.contains(&format!("cannot read {}", at("gone.pub"))),
        "{said}"
    );
}

/// Only root can give a file away, so only root can make the refused case. A
/// file of root's is everybody's to trust (this one holds no key, which is
/// another matter).
#[test]
fn a_trusted_key_of_another_account_is_refused_and_one_of_root_s_is_not() {
    let dir = TempDir::new("cli-foreign");
    let at = |n: &str| dir.0.join(n).to_str().unwrap().to_string();
    write_loop(&dir.0.join("loop"), &[unrecorded()]);
    let (lp, seal, key) = (at("loop"), at("run.seal"), at("k"));
    ok(&["seal", "--loop", &lp, "--out", &seal]);
    let of_root = ["verify", "--seal", &seal, "--loop", &lp];
    let of_root = [&of_root[..], &["--require", "unsigned"]].concat();
    let of_root = om_seal(&[&of_root[..], &["--trust", "2:/etc/hosts"]].concat());
    let said = String::from_utf8(of_root.stderr).unwrap();
    assert!(!said.contains("another account"), "{said}");
    ok(&["keygen", "--alg", "2", "--out", &key]);
    let public = format!("{key}.pub");
    if std::os::unix::fs::chown(&public, Some(65_534), None).is_err() {
        assert_ne!(std::fs::metadata(&public).unwrap().uid(), 0);
        return;
    }
    let trust = format!("2:{public}");
    let mut verify = vec!["verify", "--seal", &seal, "--loop", &lp];
    verify.extend(["--require", "unsigned", "--trust", &trust]);
    let said = refused(&verify);
    assert!(
        said.contains("another account could have written"),
        "{said}"
    );
}

/// Where the system cannot hide a process, `om-seal` says so, and only there.
#[test]
fn a_system_that_cannot_hide_the_process_is_named() {
    let dir = TempDir::new("cli-says");
    let key = dir.0.join("k");
    let made = om_seal(&["keygen", "--alg", "2", "--out", key.to_str().unwrap()]);
    let said = String::from_utf8(made.stderr).unwrap();
    let warned = said.contains("cannot hide this process");
    assert_eq!(warned, !cfg!(target_os = "linux"), "{said}");
}

/// While `om-seal` holds a secret, the files under `/proc` that show its
/// memory are root's. It is looked at while it waits to print into a pipe
/// that is full. Root's own processes look the same hidden or not, so as root
/// this says nothing.
#[cfg(target_os = "linux")]
#[test]
fn a_process_that_holds_a_secret_is_hidden_and_one_that_holds_none_is_not() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let dir = TempDir::new("cli-hidden");
    if std::fs::metadata(&dir.0).unwrap().uid() == 0 {
        return;
    }
    let at = |n: &str| dir.0.join(n).to_str().unwrap().to_string();
    write_loop(&dir.0.join("loop"), &[unrecorded()]);
    let (lp, seal, key, mac) = (at("loop"), at("run.seal"), at("k"), at("mac"));
    ok(&["seal", "--loop", &lp, "--out", &seal]);
    ok(&["keygen", "--alg", "2", "--out", &key]);
    ok(&["keygen", "--alg", "16", "--out", &mac]);
    let (named, made, signed) = (format!("team:{mac}"), at("new"), at("signed.seal"));
    let verify = [
        "verify",
        "--seal",
        &seal,
        "--loop",
        &lp,
        "--require",
        "unsigned",
    ];
    let sign = ["sign", "--seal", &seal, "--loop", &lp, "--alg", "2"];
    for (args, hidden) in [
        (["keygen", "--alg", "2", "--out", &made].to_vec(), true),
        (
            [&sign[..], &["--key", &key, "--out", &signed]].concat(),
            true,
        ),
        ([&verify[..], &["--trust-hmac", &named]].concat(), true),
        (verify.to_vec(), false),
    ] {
        let (reader, writer) = std::io::pipe().unwrap();
        let mut full = Command::new("cat")
            .arg("/dev/zero")
            .stdout(writer.try_clone().unwrap())
            .spawn()
            .unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let mut held = Command::new(env!("CARGO_BIN_EXE_om-seal"))
            .args(&args)
            .stdout(writer)
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let shown = format!("/proc/{}/environ", held.id());
        let until = Instant::now() + Duration::from_secs(if hidden { 60 } else { 1 });
        let mut roots = false;
        while !roots && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
            roots = std::fs::metadata(&shown).unwrap().uid() == 0;
        }
        // It waits still: a process that has ended is shown as root's too.
        let ended = held.try_wait().unwrap();
        for p in [&mut held, &mut full] {
            let _ = p.kill();
            p.wait().unwrap();
        }
        drop(reader);
        assert_eq!((roots, ended), (hidden, None), "{args:?}");
    }
}
