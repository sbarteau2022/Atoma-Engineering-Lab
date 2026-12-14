//! `om-freeze`: freeze a marked preregistration, verify the record, check holes.
//!
//! Run from anywhere inside the workspace. The document is `ONE_MIND.md` and
//! the record is `preregistrations.freeze`, both at the workspace root.

#![forbid(unsafe_code)]

use om_freeze::{
    check_holes, check_intake_parity, enter, find_root, hole_codes, utc_date, verify_root, DOCUMENT,
};
use std::env;
use std::fs;
use std::process::ExitCode;

const USAGE: &str = "\
usage: om-freeze freeze <ID>
       om-freeze verify
       om-freeze check holes
       om-freeze check intake parity
  freeze <ID>            hash the bytes between <!-- PREREG:<ID>:BEGIN --> and
                         <!-- PREREG:<ID>:END --> in ONE_MIND.md and append
                         id, SHA-256, commit and date to preregistrations.freeze.
                         The commit is the first one that added the block. Refuses,
                         and writes nothing, when those bytes differ from the text now.
  verify                 recompute every entry. Fails on a changed block, a missing
                         block, or a second entry for one id.
  check holes            fail unless the hole ids in om_ir::HoleId equal the rows of §8.6.
  check intake parity    fail when a `sandbox/<record>/MANIFEST.sha256` named in §4
                         does not exist or has an entry whose SHA-256 differs from the
                         file (G-INTAKE), or when a parity artifact named in §4 does
                         not exist (G-PARITY), or when a manifest on disk is not named
                         in §4 (orphan). Packet H-4.
";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Freeze { id: String },
    Verify,
    CheckHoles,
    CheckIntakeParity,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let Some(first) = args.next() else {
        return Err("missing command".into());
    };
    match first.as_str() {
        "--help" | "-h" | "help" => {
            if args.next().is_some() {
                return Err("help takes no arguments".into());
            }
            Ok(Command::Help)
        }
        "freeze" => {
            let id = args.next().ok_or("freeze needs an id")?;
            if let Some(extra) = args.next() {
                return Err(format!("freeze: unknown argument {extra}"));
            }
            Ok(Command::Freeze { id })
        }
        "verify" => {
            if let Some(extra) = args.next() {
                return Err(format!("verify: unknown argument {extra}"));
            }
            Ok(Command::Verify)
        }
        "check" => {
            let sub = args.next().ok_or("check needs a subcommand")?;
            let command = match sub.as_str() {
                "holes" => Command::CheckHoles,
                "intake" => {
                    let next = args.next();
                    match next.as_deref() {
                        Some("parity") => Command::CheckIntakeParity,
                        Some(other) => {
                            return Err(format!(
                                "check intake {other}: the only second word is `parity`"
                            ));
                        }
                        None => {
                            return Err(
                                "check intake: give the second word `parity` (gates G-INTAKE and G-PARITY)"
                                    .into(),
                            );
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "check {other}: the subcommands are holes, intake parity"
                    ));
                }
            };
            if let Some(extra) = args.next() {
                return Err(format!("check: unknown argument {extra}"));
            }
            Ok(command)
        }
        other => Err(format!("unknown command {other}")),
    }
}

fn dispatch(command: Command) -> Result<String, String> {
    let root = find_root(&env::current_dir().map_err(|e| format!("current directory: {e}"))?)?;
    match command {
        Command::Help => Ok(USAGE.to_string()),
        Command::Freeze { id } => {
            let entry = enter(&root, &id, &utc_date()?)?;
            Ok(format!("{}\n", entry.line()))
        }
        Command::Verify => {
            let n = verify_root(&root)?;
            let word = if n == 1 { "entry" } else { "entries" };
            Ok(format!("verify: {n} {word} ok\n"))
        }
        Command::CheckHoles => {
            let doc = fs::read_to_string(root.join(DOCUMENT))
                .map_err(|e| format!("{}: {e}", root.join(DOCUMENT).display()))?;
            let codes = hole_codes();
            check_holes(&doc, &codes)?;
            Ok("check holes: ok\n".to_string())
        }
        Command::CheckIntakeParity => {
            let findings = check_intake_parity(&root)?;
            if findings.is_empty() {
                Ok("check intake parity: ok\n".to_string())
            } else {
                let mut body = String::from("check intake parity: findings\n");
                for f in &findings {
                    body.push_str(&format!("  {f}\n"));
                }
                Err(body)
            }
        }
    }
}

fn main() -> ExitCode {
    let command = match parse_args(env::args().skip(1)) {
        Ok(command) => command,
        Err(e) => {
            eprintln!("om-freeze: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if command == Command::Help {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match dispatch(command) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("om-freeze: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn the_commands_match_the_packet() {
        assert_eq!(
            parse(&["freeze", "PR-MLX-1"]).unwrap(),
            Command::Freeze {
                id: "PR-MLX-1".into()
            }
        );
        assert_eq!(parse(&["verify"]).unwrap(), Command::Verify);
        assert_eq!(parse(&["check", "holes"]).unwrap(), Command::CheckHoles);
        assert_eq!(
            parse(&["check", "intake", "parity"]).unwrap(),
            Command::CheckIntakeParity
        );
    }

    #[test]
    fn a_check_subcommand_that_is_not_recognised_is_rejected() {
        let err = parse(&["check", "something_else"]).unwrap_err();
        assert!(
            err.contains("the subcommands are holes, intake parity"),
            "{err}"
        );
    }

    #[test]
    fn check_intake_without_parity_is_rejected() {
        let err = parse(&["check", "intake"]).unwrap_err();
        assert!(err.contains("give the second word"), "{err}");
    }
}
