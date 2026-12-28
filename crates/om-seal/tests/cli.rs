//! The `om-seal` binary: which key files it takes, what it writes and what a
//! failure leaves behind.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

mod common;

use common::*;
use std::os::unix::fs::PermissionsExt;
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
    assert!(said.contains("too long"), "{said}");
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

    let listed = ok(&call(
        &["steps", "--seal", &seal],
        sides(b, a),
        &["--turn", "1"],
    ));
    assert!(listed.contains("signatures (om-seal verify)"), "{listed}");
}
