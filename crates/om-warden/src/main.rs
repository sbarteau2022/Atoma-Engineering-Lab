//! Operator-only out-of-band CLI for `om-warden` (`keygen`, `status`, `verify`, `unlock`).
//!
//! Provenance: written in this repository (2026-12-27). Intended strictly for
//! the human operator outside the agent cage; never exposed as an agent tool.

#![forbid(unsafe_code)]

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use om_ir::digest::Digest32;
use om_warden::{CageState, LockdownSeal, OperatorUnlockRequest, SessionKeys, Warden, WardenLog};
use std::path::PathBuf;
use std::process::ExitCode;

fn usage() {
    eprintln!(
        "usage:
  om-warden-ctl keygen --out-dir <dir>
  om-warden-ctl status --state-root <dir> --hmac-key <file> --verify-key <file>
  om-warden-ctl verify --log <path> --hmac-key <file>
  om-warden-ctl unlock --state-root <dir> --seal <hex64> --hmac-key <file> --signing-key <file> --reason <text>"
    );
}

fn arg_val(args: &[String], flag: &str) -> Result<String, String> {
    let idx = args
        .iter()
        .position(|a| a == flag)
        .ok_or_else(|| format!("missing required flag {flag}"))?;
    args.get(idx + 1)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn read_32(path: &str) -> Result<[u8; 32], String> {
    let b = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    b.try_into()
        .map_err(|_| format!("{path}: expected exactly 32 raw key bytes"))
}

fn parse_digest(hex: &str) -> Result<Digest32, String> {
    om_ir::digest::unhex::<32>(hex)
        .map(Digest32)
        .ok_or_else(|| format!("invalid seal digest '{hex}': expected 64 lowercase hex chars"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
        return ExitCode::FAILURE;
    };

    let res: Result<(), String> = match cmd {
        "keygen" => (|| {
            let out_dir = PathBuf::from(arg_val(&args, "--out-dir")?);
            std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
            let mut seed = [0u8; 32];
            let mut hmac = [0u8; 32];
            let mut rng = std::fs::File::open("/dev/urandom").map_err(|e| e.to_string())?;
            use std::io::Read;
            rng.read_exact(&mut seed).map_err(|e| e.to_string())?;
            rng.read_exact(&mut hmac).map_err(|e| e.to_string())?;
            let sk = SigningKey::from_bytes(&seed);
            let vk = sk.verifying_key();
            std::fs::write(out_dir.join("operator_ed25519.sk"), sk.to_bytes())
                .map_err(|e| e.to_string())?;
            std::fs::write(out_dir.join("operator_ed25519.vk"), vk.to_bytes())
                .map_err(|e| e.to_string())?;
            std::fs::write(out_dir.join("session_hmac.key"), hmac).map_err(|e| e.to_string())?;
            println!("generated split keys under {}", out_dir.display());
            Ok(())
        })(),
        "verify" => (|| {
            let log_path = PathBuf::from(arg_val(&args, "--log")?);
            let hmac_key = read_32(&arg_val(&args, "--hmac-key")?)?;
            let (_log, outcome) = WardenLog::open(log_path, hmac_key).map_err(|e| e.to_string())?;
            println!(
                "verified {} frame(s); head={}; torn_bytes_discarded={}",
                outcome.frames.len(),
                outcome.head_digest,
                outcome.torn_bytes_discarded
            );
            Ok(())
        })(),
        "status" => (|| {
            let state_root = PathBuf::from(arg_val(&args, "--state-root")?);
            let hmac_key = read_32(&arg_val(&args, "--hmac-key")?)?;
            let vk_bytes = read_32(&arg_val(&args, "--verify-key")?)?;
            let vk = VerifyingKey::from_bytes(&vk_bytes).map_err(|e| e.to_string())?;
            let w = Warden::open(
                state_root,
                SessionKeys {
                    session_hmac_key: hmac_key,
                    operator_verify_key: vk,
                },
                "operator-status".to_string(),
            )
            .map_err(|e| e.to_string())?;
            match w.state() {
                CageState::Active => println!("state=ACTIVE"),
                CageState::Locked {
                    seal_digest,
                    reason,
                    seq,
                } => println!(
                    "state=LOCKED seq={seq} seal={} reason={reason}",
                    seal_digest
                ),
            }
            Ok(())
        })(),
        "unlock" => (|| {
            let state_root = PathBuf::from(arg_val(&args, "--state-root")?);
            let seal_digest = parse_digest(&arg_val(&args, "--seal")?)?;
            let hmac_key = read_32(&arg_val(&args, "--hmac-key")?)?;
            let sk_bytes = read_32(&arg_val(&args, "--signing-key")?)?;
            let reason = arg_val(&args, "--reason")?;
            let sk = SigningKey::from_bytes(&sk_bytes);
            let vk = sk.verifying_key();
            let msg = LockdownSeal::unlock_message(&seal_digest, &reason);
            let signature: Signature = sk.sign(&msg);
            let w = Warden::open(
                state_root,
                SessionKeys {
                    session_hmac_key: hmac_key,
                    operator_verify_key: vk,
                },
                "operator-unlock".to_string(),
            )
            .map_err(|e| e.to_string())?;
            let receipt = w
                .unlock_with_operator_signature(OperatorUnlockRequest {
                    seal_digest,
                    reason,
                    signature,
                })
                .map_err(|e| e.to_string())?;
            println!(
                "unlocked seal={} recovery_seq={} frame={}",
                receipt.seal_digest, receipt.recovery_seq, receipt.recovery_frame_digest
            );
            Ok(())
        })(),
        _ => {
            usage();
            Err(format!("unknown subcommand '{cmd}'"))
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
