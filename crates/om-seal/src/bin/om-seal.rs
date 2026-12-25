//! `om-seal`: make, sign, check and read a run seal (packet SEAL; see the
//! crate docs).
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL). No
//! source file is carried.
//!
//! ```text
//! om-seal seal   --loop DIR --server DIR... [--unclosed-server DIR...] --out FILE
//! om-seal sign   --seal FILE --loop DIR --server DIR... --alg N --key FILE [--key-name NAME] --out FILE
//! om-seal verify --seal FILE --loop DIR --server DIR... --require unsigned|signed|all:N,N...
//!                [--trust N:FILE...] [--trust-hmac NAME:FILE...]
//! om-seal steps  --seal FILE --loop DIR --server DIR... --turn N
//! om-seal keygen --alg N --out FILE
//! ```
//!
//! `--unclosed-server` names a server run that did not close (packet SYS):
//! it is read to its last whole checkpoint. `sign`, `verify` and `steps` take
//! it as `seal` does. Servers are matched to calls by
//! record id, so the order of the two lists does not matter.
//!
//! Signatures use the algorithm numbers of ONE_MIND.md §8.4.48.1: 1 ECDSA
//! P-256 SHA-256, 2 Ed25519, 3 ML-DSA-65, 4 ECDSA P-384 SHA-384, 16
//! HMAC-SHA-256. `sign` rebuilds the body from both sides before it signs.
//! `--key` is a PKCS#8 file (an HMAC key's secret bytes for 16, with
//! `--key-name`); `--trust N:FILE` is a public key's bytes as `keygen`
//! writes them (`FILE.pub`); `--trust-hmac NAME:FILE` an HMAC key. Keys are
//! read from files only, never from the environment, and `keygen` refuses to
//! write into an existing file.
//!
//! Exit 0 on success. 2 on an unknown subcommand or a command line that does
//! not parse. 1 on everything else that fails, named on standard error: a
//! refusal, an unreadable file, or an option the subcommand needs and did not
//! get.

use om_seal::auth::{alg_name, keygen, ALG_HMAC_SHA256};
use om_seal::{
    build, sign, steps, verify_trusting, LoopRun, Requirement, Seal, ServerRun, Signer, TrustedKey,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: om-seal seal --loop DIR --server DIR... [--unclosed-server DIR...] --out FILE\n       om-seal sign --seal FILE --loop DIR --server DIR... --alg N --key FILE [--key-name NAME] --out FILE\n       om-seal verify --seal FILE --loop DIR --server DIR... --require unsigned|signed|all:N,N... [--trust N:FILE...] [--trust-hmac NAME:FILE...]\n       om-seal steps --seal FILE --loop DIR --server DIR... --turn N\n       om-seal keygen --alg N --out FILE";

#[derive(Default)]
struct Args {
    seal: Option<PathBuf>,
    out: Option<PathBuf>,
    loop_dir: Option<PathBuf>,
    servers: Vec<PathBuf>,
    unclosed: Vec<PathBuf>,
    require: Option<Requirement>,
    turn: Option<u32>,
    alg: Option<u16>,
    key: Option<PathBuf>,
    key_name: Option<String>,
    trust: Vec<(u16, PathBuf)>,
    trust_hmac: Vec<(String, PathBuf)>,
}

fn alg_number(v: &str) -> Result<u16, String> {
    v.parse()
        .map_err(|_| format!("an algorithm is a number of §8.4.48.1's table, not {v}"))
}

fn parse(rest: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--seal" => a.seal = Some(val()?.into()),
            "--out" => a.out = Some(val()?.into()),
            "--loop" => a.loop_dir = Some(val()?.into()),
            "--server" => a.servers.push(val()?.into()),
            "--unclosed-server" => a.unclosed.push(val()?.into()),
            "--require" => {
                let v = val()?;
                a.require = Some(match v.as_str() {
                    "unsigned" => Requirement::Unsigned,
                    "signed" => Requirement::Signed,
                    v => match v.strip_prefix("all:") {
                        Some(list) => Requirement::All(
                            list.split(',').map(alg_number).collect::<Result<_, _>>()?,
                        ),
                        None => {
                            return Err(format!(
                                "--require takes unsigned, signed or all:N,N..., not {v}"
                            ))
                        }
                    },
                })
            }
            "--turn" => {
                let v = val()?;
                a.turn = Some(
                    v.parse()
                        .map_err(|_| format!("--turn takes a number, not {v}"))?,
                )
            }
            "--alg" => {
                if a.alg.is_some() {
                    return Err("--alg is given once".into());
                }
                a.alg = Some(alg_number(&val()?)?)
            }
            "--key" => a.key = Some(val()?.into()),
            "--key-name" => a.key_name = Some(val()?),
            "--trust" => {
                let v = val()?;
                let (n, f) = v
                    .split_once(':')
                    .ok_or(format!("--trust takes N:FILE, not {v}"))?;
                a.trust.push((alg_number(n)?, f.into()));
            }
            "--trust-hmac" => {
                let v = val()?;
                let (n, f) = v
                    .split_once(':')
                    .ok_or(format!("--trust-hmac takes NAME:FILE, not {v}"))?;
                a.trust_hmac.push((n.to_string(), f.into()));
            }
            f => return Err(format!("unknown option {f}")),
        }
    }
    Ok(a)
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|x| format!("cannot read {}: {x}", path.display()))
}

/// Writes a new file; refuses one that exists. `secret` makes it readable by
/// its owner only.
fn write_new(path: &Path, bytes: &[u8], secret: bool) -> Result<(), String> {
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    if secret {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    #[cfg(not(unix))]
    let _ = secret;
    o.open(path)
        .and_then(|mut f| std::io::Write::write_all(&mut f, bytes))
        .map_err(|x| format!("cannot write {}: {x}", path.display()))
}

fn keygen_cmd(a: Args) -> Result<(), String> {
    let alg = a.alg.ok_or("--alg is required")?;
    let out = a.out.ok_or("--out is required")?;
    let (private, public) = keygen(alg).map_err(|e| e.to_string())?;
    write_new(&out, &private, true)?;
    if alg == ALG_HMAC_SHA256 {
        println!(
            "key: alg={alg} {} secret={} (shared: whoever verifies holds it too; name it with --key-name)",
            alg_name(alg),
            out.display()
        );
    } else {
        let pub_path = PathBuf::from(format!("{}.pub", out.display()));
        write_new(&pub_path, &public, false)?;
        println!(
            "key: alg={alg} {} private={} public={} key_id={}",
            alg_name(alg),
            out.display(),
            pub_path.display(),
            om_ir::digest::hex(&om_seal::auth::public_key_id(&public))
        );
    }
    Ok(())
}

fn run(cmd: &str, a: Args) -> Result<(), String> {
    if cmd == "keygen" {
        return keygen_cmd(a);
    }
    let loop_dir = a.loop_dir.clone().ok_or("--loop is required")?;
    if a.servers.is_empty() && a.unclosed.is_empty() {
        return Err("at least one --server or --unclosed-server is required".into());
    }
    let e = |x: om_ir::OmError| x.to_string();
    let run = LoopRun::open(&loop_dir).map_err(e)?;
    let servers = a
        .servers
        .iter()
        .map(|d| ServerRun::open(d))
        .chain(a.unclosed.iter().map(|d| ServerRun::open_unclosed(d)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(e)?;
    match cmd {
        "seal" => {
            let out = a.out.ok_or("--out is required")?;
            let body = build(&run, &servers).map_err(e)?;
            let seal = Seal {
                body,
                auth: Vec::new(),
            };
            let digest = seal.body.digest();
            write_new(&out, &seal.encode(), false)?;
            println!(
                "sealed: calls={} served={} records={} body_digest={digest} signatures=0",
                seal.body.calls.len(),
                seal.body.calls.iter().filter(|c| c.at.is_some()).count(),
                seal.body.records.len()
            );
        }
        "sign" => {
            let path = a.seal.ok_or("--seal is required")?;
            let out = a.out.ok_or("--out is required")?;
            let alg = a.alg.ok_or("--alg is required")?;
            let key = a.key.ok_or("--key is required")?;
            let signer = Signer::load(alg, &read(&key)?, a.key_name.as_deref()).map_err(e)?;
            let signed = sign(&read(&path)?, &run, &servers, &signer).map_err(e)?;
            write_new(&out, &signed, false)?;
            let seal = Seal::decode(&signed).map_err(e)?;
            println!(
                "signed: alg={alg} {} key_id={} body_digest={} signatures={}",
                alg_name(alg),
                om_ir::digest::hex(&signer.key_id),
                seal.body.digest(),
                seal.auth.len()
            );
        }
        "verify" => {
            let path = a.seal.ok_or("--seal is required")?;
            let required = a
                .require
                .ok_or("--require is required (unsigned, signed or all:N,N...)")?;
            let mut trusted = Vec::new();
            for (alg, f) in &a.trust {
                trusted.push(TrustedKey::public(*alg, &read(f)?).map_err(e)?);
            }
            for (name, f) in &a.trust_hmac {
                trusted.push(TrustedKey::hmac(name, &read(f)?).map_err(e)?);
            }
            let v =
                verify_trusting(&read(&path)?, &run, &servers, required, &trusted).map_err(e)?;
            println!(
                "verified: calls={} served={} closed={} unclaimed={} signatures={} body_digest={}",
                v.calls, v.served, v.closed, v.unclaimed, v.signatures, v.body_digest
            );
            println!("not done here: recomputing the engine's steps (om-server verify, which needs the model)");
        }
        "steps" => {
            let path = a.seal.ok_or("--seal is required")?;
            let turn = a.turn.ok_or("--turn is required")?;
            let seal = Seal::decode(&read(&path)?).map_err(e)?;
            for line in steps(&seal.body, &servers, turn) {
                println!("{line}");
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args
        .get(1)
        .filter(|c| matches!(c.as_str(), "seal" | "sign" | "verify" | "steps" | "keygen"))
    else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let parsed = match parse(&args[2..]) {
        Ok(a) => a,
        Err(m) => {
            eprintln!("om-seal: {m}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(cmd, parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(m) => {
            eprintln!("om-seal: {m}");
            ExitCode::from(1)
        }
    }
}
