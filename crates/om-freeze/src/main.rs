//! `om-freeze`: freeze a marked preregistration, verify the record, check holes.
//!
//! Provenance: written in this repository (packet P7-04, ONE_MIND.md §8.4.3).
//! No source file is carried.
//!
//! Run from anywhere inside the workspace. The document is `ONE_MIND.md` and
//! the record is `preregistrations.freeze`, both at the workspace root.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

use om_freeze::{
    check_boundary, check_claims, check_doc, check_holes, check_intake_parity, check_prov_syn,
    check_wiring, document_at, enter, facts_sheet, find_root, hole_rows, utc_date, verify_root,
    DOCUMENT,
};
use std::env;
use std::fs;
use std::process::ExitCode;

const USAGE: &str = "\
usage: om-freeze freeze <ID>
       om-freeze verify
       om-freeze check holes
       om-freeze check boundary
       om-freeze check doc
       om-freeze check prov syn
       om-freeze check intake parity
       om-freeze check claims
       om-freeze check wiring
       om-freeze facts <COMMIT>
  freeze <ID>    hash the bytes between <!-- PREREG:<ID>:BEGIN --> and
                 <!-- PREREG:<ID>:END --> in ONE_MIND.md and append
                 id, SHA-256, commit and date to preregistrations.freeze.
                 The commit is the one that last changed the block. Refuses,
                 and writes nothing, when the block is not committed as it is.
  verify         recompute every entry, against the text now and against the
                 block at the recorded commit. Fails on a changed block, a
                 missing block, repeated markers, or a second entry for one id.
  check holes    fail unless the hole ids in om_ir::HoleId equal the rows of §8.6.
  check boundary fail when a crate inside the §3.2 model boundary declares a
                 forbidden dependency (serde_json, json, simd-json, pyo3,
                 cpython) or when a .py or .json file sits under one of
                 those crates or `native/rt`. Gate G-BND-1 (§5.1, packet H-1).
  check doc      fail on a root file or root directory outside the layout of
                 §3.3, or a plan-like markdown file besides ONE_MIND.md,
                 README.md and FRONTIER.md. Gates G-DOC-1 and G-DOC-3 (H-2).
  check prov syn fail unless every `.rs` file under `crates/` and `native/`
                 has a Provenance line in its head comment (G-PROV) and no
                 file outside tests holds a forbidden word read from the
                 G-SYN row of §5.1 (G-SYN). Packet H-3.
  check intake parity
                 fail when a manifest named in §4 is missing or disagrees with
                 a file (G-INTAKE), a parity artifact named in §4 is missing
                 (G-PARITY), or a manifest on disk is not named in §4. H-4.
  check claims   fail when a row in §9.1's claims table names a row id that
                 is not in §9, a row whose label does not begin MEASURED,
                 or a tier that differs from the one §9 records. G-CLAIM
                 (§5.1, packet R-1).
  check wiring   fail when a workspace crate is not reached from an `entry`
                 crate of §8.7, or a top-level module has no caller outside
                 tests on its path, and §8.7 does not list it with what is
                 owed; or when a §8.7 row is stale. G-WIRE (§5.1, §8.7).
  facts <COMMIT> print the facts sheet (R-4): each §9.1 claim that G-CLAIM
                 passes, with its ledger row, tier and the row's SHA-256.
                 Refuses when G-CLAIM fails. COMMIT is the commit the
                 document was read at; scripts/release/facts.sh passes it.
";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Freeze { id: String },
    Verify,
    CheckHoles,
    CheckBoundary,
    CheckDoc,
    CheckProvSyn,
    CheckIntakeParity,
    CheckClaims,
    CheckWiring,
    Facts { commit: String },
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
                "boundary" => Command::CheckBoundary,
                "doc" => Command::CheckDoc,
                "claims" => Command::CheckClaims,
                "wiring" => Command::CheckWiring,
                "prov" => second_word(&mut args, "prov", "syn", Command::CheckProvSyn)?,
                "intake" => second_word(&mut args, "intake", "parity", Command::CheckIntakeParity)?,
                other => {
                    return Err(format!("check {other}: the subcommands are {SUBCOMMANDS}"));
                }
            };
            if let Some(extra) = args.next() {
                return Err(format!("check {sub}: unknown argument {extra}"));
            }
            Ok(command)
        }
        "facts" => {
            let commit = args
                .next()
                .ok_or("facts needs the commit the document was read at")?;
            if let Some(extra) = args.next() {
                return Err(format!("facts: unknown argument {extra}"));
            }
            Ok(Command::Facts { commit })
        }
        other => Err(format!("unknown command {other}")),
    }
}

const SUBCOMMANDS: &str = "holes, boundary, doc, prov syn, intake parity, claims, wiring";

/// A two-word check: `check <first> <second>`.
fn second_word(
    args: &mut impl Iterator<Item = String>,
    first: &str,
    second: &str,
    command: Command,
) -> Result<Command, String> {
    match args.next().as_deref() {
        Some(word) if word == second => Ok(command),
        Some(other) => Err(format!(
            "check {first} {other}: the only second word is `{second}`"
        )),
        None => Err(format!("check {first}: give the second word `{second}`")),
    }
}

fn findings<T: std::fmt::Display>(name: &str, found: Vec<T>) -> Result<String, String> {
    if found.is_empty() {
        return Ok(format!("check {name}: ok\n"));
    }
    let mut body = format!("check {name}: findings\n");
    for f in &found {
        body.push_str(&format!("  {f}\n"));
    }
    Err(body)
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
            check_holes(&doc, &hole_rows())?;
            Ok("check holes: ok\n".to_string())
        }
        Command::CheckBoundary => findings("boundary", check_boundary(&root)?),
        Command::CheckDoc => findings("doc", check_doc(&root)?),
        Command::CheckProvSyn => findings("prov syn", check_prov_syn(&root)?),
        Command::CheckIntakeParity => findings("intake parity", check_intake_parity(&root)?),
        Command::CheckClaims => findings("claims", check_claims(&root)?),
        Command::CheckWiring => findings("wiring", check_wiring(&root)?),
        // The document is read from the commit itself, never the working tree,
        // so the sheet holds exactly what the commit it names holds (a runner
        // that folded §11 rows into its copy changes nothing here).
        Command::Facts { commit } => facts_sheet(&document_at(&root, &commit)?, &commit),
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
            parse(&["check", "boundary"]).unwrap(),
            Command::CheckBoundary
        );
        assert_eq!(parse(&["check", "doc"]).unwrap(), Command::CheckDoc);
        assert_eq!(
            parse(&["check", "prov", "syn"]).unwrap(),
            Command::CheckProvSyn
        );
        assert_eq!(
            parse(&["check", "intake", "parity"]).unwrap(),
            Command::CheckIntakeParity
        );
        assert_eq!(parse(&["check", "claims"]).unwrap(), Command::CheckClaims);
        assert_eq!(parse(&["check", "wiring"]).unwrap(), Command::CheckWiring);
        assert!(parse(&["check", "prov"])
            .unwrap_err()
            .contains("second word"));
        assert!(parse(&["check", "intake", "x"])
            .unwrap_err()
            .contains("only second word"));
        assert!(parse(&["check", "doc", "x"])
            .unwrap_err()
            .contains("unknown argument"));
    }

    #[test]
    fn a_check_subcommand_that_is_not_recognised_is_rejected() {
        let err = parse(&["check", "something_else"]).unwrap_err();
        assert!(
            err.contains("the subcommands are holes, boundary, doc"),
            "{err}"
        );
    }
}
