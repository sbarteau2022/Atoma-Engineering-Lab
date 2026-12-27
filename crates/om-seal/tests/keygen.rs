//! `om-seal keygen` writes its secret whole and for its owner alone, or not at
//! all.
//!
//! Provenance: written in this repository. No source file is carried.

#![cfg(unix)]

use om_seal::auth::ALG_HMAC_SHA256;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

/// The kernel stops the write of the key (a file size limit of zero, with the
/// signal for it ignored): no empty key stays to refuse the next try.
#[test]
fn a_secret_that_cannot_be_written_leaves_nothing_and_the_next_try_writes_it() {
    let dir = std::env::temp_dir().join(format!("om-seal-keygen-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let key = dir.join("hmac.key");
    let bin = env!("CARGO_BIN_EXE_om-seal");
    let alg = ALG_HMAC_SHA256.to_string();
    let args = ["keygen", "--alg", &alg, "--out", key.to_str().unwrap()];
    let stopped = Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 0; exec \"$0\" \"$@\"", bin])
        .args(args)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&stopped.stderr);
    assert!(!stopped.status.success(), "{said}");
    assert!(said.contains("cannot write"), "{said}");
    assert!(!key.exists(), "a part file stayed");
    let wrote = Command::new(bin).args(args).output().unwrap();
    assert!(wrote.status.success(), "{wrote:?}");
    let found = std::fs::metadata(&key).unwrap();
    assert_eq!(found.permissions().mode() & 0o7777, 0o600);
    assert!(found.len() > 0);
    std::fs::remove_dir_all(&dir).unwrap();
}
