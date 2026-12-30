//! `om-loop mind`: the persistent mind from the harness command (PH-4).
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22). No
//! source file is carried.
//!
//! ```text
//! om-loop mind open        --dir DIR [--home URL]
//! om-loop mind mint        --dir DIR --run HEX --receipt HEX --class w|h|x
//!                          [--trajectory] FILE...
//! om-loop mind withdraw    --dir DIR --run HEX --receipt HEX
//! om-loop mind write-behind --dir DIR --home URL
//! om-loop mind show        --dir DIR --atom HEX
//! om-loop mind find        --dir DIR --tile WORD [--touching]
//! om-loop mind export      --dir DIR --out NEWDIR
//! ```
//!
//! `open` opens the mind (cloning from the home when one is given and
//! reachable) and prints what it found, one `key value` per line. A home holds
//! rows only, so a cloned mind lacks the payloads it did not mint itself:
//! `payloads_missing` counts them, and reading one is refused. `mint`
//! mints each FILE's bytes as one atom of the class, for the run under the
//! receipt, unplaced (the origin of H³ at phase zero), and with
//! `--trajectory` the trajectory through them in the order given; it prints
//! each atom id. A minting run (T-7, the distillation protocol) can put
//! atoms in the mind this way; a plain `om-loop` run with `--enrol-mind DIR`
//! also mints through [`run`] at a verified close, and gives each atom the
//! address it is placed at ([`Args::addresses`]; the command line has no
//! flag for one). `find` (packet CITE-1) reads placed atoms by their tile
//! ([`crate::tile`]): WORD is `-` for the root tile or one `0` or `1` a
//! crossing; it prints `tile WORD atoms N` and then `atom ID tile WORD` for
//! every atom in WORD's tile or a tile whose word goes on from it, tile
//! after tile, and with `--touching` for the atoms of WORD's own tile, the
//! tile a crossing back and the two a crossing further.
//! `export` (packet CIRC-2) writes every text atom the mind serves to a new
//! or empty directory, one file per atom named by its id (`<id>.txt`, the payload's
//! bytes, read back against their digest), and `atoms.txt`, one line per
//! file in id order: `atom ID run HEX receipt HEX payload SHA LEN`. A
//! withdrawn run's atoms are not served, so they are not exported; it is
//! what `om-server recall-store --text` reads through the served tokenizer.
//! Every
//! digest is 64 lowercase hex characters. Output is text lines; no JSON.
//!
//! Without the `surreal` feature every subcommand fails with the error that
//! names it, and nothing is created on disk.

use om_ir::digest::{unhex, Digest32};
use std::process::ExitCode;

const USAGE: &str = "usage: om-loop mind open --dir DIR [--home URL]\n\
       om-loop mind mint --dir DIR --run HEX --receipt HEX --class w|h|x [--trajectory] FILE...\n\
       om-loop mind withdraw --dir DIR --run HEX --receipt HEX\n\
       om-loop mind write-behind --dir DIR --home URL\n\
       om-loop mind show --dir DIR --atom HEX\n\
       om-loop mind find --dir DIR --tile WORD [--touching]\n\
       om-loop mind export --dir DIR --out NEWDIR";

/// Parses 64 lowercase hex characters.
pub fn parse_digest(flag: &str, s: &str) -> Result<Digest32, String> {
    unhex(s).map(Digest32).ok_or_else(|| {
        format!(
            "{flag} must be 64 lowercase hex characters (got {} characters)",
            s.len()
        )
    })
}

/// The parsed flags of one subcommand.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Args {
    pub dir: Option<std::path::PathBuf>,
    pub home: Option<String>,
    pub run: Option<Digest32>,
    pub receipt: Option<Digest32>,
    pub atom: Option<Digest32>,
    pub class: Option<crate::AtomClass>,
    pub trajectory: bool,
    pub files: Vec<std::path::PathBuf>,
    /// `--out`: the directory `export` writes, new or empty.
    pub out: Option<std::path::PathBuf>,
    /// `mint`, from a caller in code only: where each FILE's atom is placed,
    /// in the order of the files. Empty mints every atom unplaced; any other
    /// length than the files' is refused.
    pub addresses: Vec<crate::Address>,
    /// `--tile`: the tile `find` reads.
    pub tile: Option<crate::TileWord>,
    /// `--touching`: `find` reads the tile and the tiles that touch it.
    pub touching: bool,
}

/// Parses the flags after the subcommand name.
pub fn parse(rest: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = rest.iter();
    while let Some(f) = it.next() {
        let mut val = |name: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match f.as_str() {
            "--dir" => a.dir = Some(val("--dir")?.into()),
            "--home" => a.home = Some(val("--home")?),
            "--run" => a.run = Some(parse_digest("--run", &val("--run")?)?),
            "--receipt" => a.receipt = Some(parse_digest("--receipt", &val("--receipt")?)?),
            "--atom" => a.atom = Some(parse_digest("--atom", &val("--atom")?)?),
            "--class" => {
                a.class = Some(match val("--class")?.as_str() {
                    "w" => crate::AtomClass::Weight,
                    "h" => crate::AtomClass::Hidden,
                    "x" => crate::AtomClass::Text,
                    other => return Err(format!("--class is w, h or x (got {other})")),
                })
            }
            "--trajectory" => a.trajectory = true,
            "--out" => a.out = Some(val("--out")?.into()),
            "--tile" => {
                let word = val("--tile")?;
                a.tile =
                    Some(crate::TileWord::parse(&word).map_err(|why| format!("--tile: {why}"))?)
            }
            "--touching" => a.touching = true,
            s if s.starts_with("--") => return Err(format!("unknown flag {s}")),
            file => a.files.push(file.into()),
        }
    }
    Ok(a)
}

/// `om-loop mind ...`.
pub fn mind(rest: &[String]) -> ExitCode {
    let Some((sub, flags)) = rest.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let args = match parse(flags) {
        Ok(a) => a,
        Err(why) => {
            eprintln!("om-loop mind: {why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(sub, &args) {
        Ok(lines) => {
            for l in lines {
                println!("{l}");
            }
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop mind {sub}: {why}");
            ExitCode::from(1)
        }
    }
}

fn need<T: Clone>(v: &Option<T>, flag: &str) -> Result<T, String> {
    v.clone().ok_or_else(|| format!("{flag} is required"))
}

/// Runs one subcommand and returns its output lines.
#[cfg(not(feature = "surreal"))]
pub fn run(_sub: &str, args: &Args) -> Result<Vec<String>, String> {
    let dir = need(&args.dir, "--dir")?;
    match crate::Mind::open(&crate::MindConfig {
        dir,
        home: args.home.clone(),
    }) {
        Err(e) => Err(e.to_string()),
        // No `Mind` value exists without the feature.
        Ok((m, _)) => match m {},
    }
}

/// Runs one subcommand and returns its output lines.
#[cfg(feature = "surreal")]
pub fn run(sub: &str, args: &Args) -> Result<Vec<String>, String> {
    use crate::{Address, HomeState, Mind, MindConfig, MintAtom, Withdrawal};
    let dir = need(&args.dir, "--dir")?;
    let cfg = MindConfig {
        dir,
        home: args.home.clone(),
    };
    let report_lines = |rep: &crate::OpenReport| {
        let mut out = Vec::new();
        out.push(match &rep.home {
            HomeState::NotConfigured => "home none".to_string(),
            HomeState::Unreachable(why) => format!("home unreachable {why}"),
            HomeState::Cloned(s) => format!(
                "home cloned equal={} merged={} written={} refused={} conflicts={} withdrawn_removed={}",
                s.equal,
                s.merged,
                s.records_written,
                s.refused.len(),
                s.conflicts.len(),
                s.withdrawn_removed
            ),
        });
        if let HomeState::Cloned(s) = &rep.home {
            for r in &s.refused {
                out.push(format!(
                    "refused clone {} {} {}",
                    r.table.name(),
                    r.bucket,
                    r.reason
                ));
            }
        }
        for r in &rep.refused {
            out.push(format!(
                "refused local {} {} {}",
                r.table.name(),
                r.bucket,
                r.reason
            ));
        }
        out.push(format!("buckets_read {}", rep.buckets_read));
        out.push(format!("atoms {}", rep.atoms));
        out.push(format!("links {}", rep.links));
        out.push(format!("trajectories {}", rep.trajectories));
        out.push(format!("digest {}", rep.digest));
        if rep.payloads_missing > 0 {
            out.push(format!("payloads_missing {}", rep.payloads_missing));
        }
        out
    };
    match sub {
        "open" => {
            let (m, rep) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let mut out = report_lines(&rep);
            let loose = m.view().loose();
            out.push(format!("dangling_links {}", loose.dangling_links.len()));
            out.push(format!(
                "broken_trajectories {}",
                loose.broken_trajectories.len()
            ));
            Ok(out)
        }
        "mint" => {
            let run = need(&args.run, "--run")?;
            let receipt = need(&args.receipt, "--receipt")?;
            let class = need(&args.class, "--class")?;
            if args.files.is_empty() {
                return Err("mint needs at least one FILE".to_string());
            }
            if !args.addresses.is_empty() && args.addresses.len() != args.files.len() {
                return Err(format!(
                    "mint needs one address a FILE or none (addresses={}, files={})",
                    args.addresses.len(),
                    args.files.len()
                ));
            }
            let mut atoms = Vec::with_capacity(args.files.len());
            for (i, f) in args.files.iter().enumerate() {
                let payload =
                    std::fs::read(f).map_err(|e| format!("{e} (file={})", f.display()))?;
                atoms.push(MintAtom {
                    class,
                    payload,
                    address: args.addresses.get(i).copied().unwrap_or(Address::UNPLACED),
                });
            }
            let (mut m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let ids = m
                .mint(run, receipt, &atoms, args.trajectory)
                .map_err(|e| e.to_string())?;
            Ok(ids.iter().map(|id| format!("atom {id}")).collect())
        }
        "withdraw" => {
            let w = Withdrawal {
                run: need(&args.run, "--run")?,
                receipt: need(&args.receipt, "--receipt")?,
            };
            let (mut m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let n = m.withdraw(w).map_err(|e| e.to_string())?;
            Ok(vec![format!("removed {n}")])
        }
        "write-behind" => {
            need(&args.home, "--home")?;
            // Open clones home to local first, so the write-behind merges
            // both ways.
            let (m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let s = m.write_behind().map_err(|e| e.to_string())?;
            let mut out = vec![format!(
                "home written equal={} merged={} written={} refused={} conflicts={} withdrawn_removed={}",
                s.equal,
                s.merged,
                s.records_written,
                s.refused.len(),
                s.conflicts.len(),
                s.withdrawn_removed
            )];
            for r in &s.refused {
                out.push(format!(
                    "refused {} {} {}",
                    r.table.name(),
                    r.bucket,
                    r.reason
                ));
            }
            Ok(out)
        }
        "show" => {
            let id = need(&args.atom, "--atom")?;
            let (m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let a = m
                .view()
                .atom(&id)
                .ok_or_else(|| format!("atom {id} is not in the mind"))?;
            let p = a.address.point.0;
            Ok(vec![
                format!("atom {id}"),
                format!("class {:?}", a.class),
                format!("payload {} {}", a.payload, a.payload_len),
                format!("run {}", a.run),
                format!("receipt {}", a.receipt),
                format!(
                    "address_q32_31 {} {} {} {} phase {} {} version {}",
                    p[0].0,
                    p[1].0,
                    p[2].0,
                    p[3].0,
                    a.address.phase[0],
                    a.address.phase[1],
                    a.address.version
                ),
                format!("tile {}", a.address.tile),
                format!("out_links {}", m.view().out_links(&id).len()),
                format!("in_links {}", m.view().in_links(&id).len()),
            ])
        }
        "find" => {
            let tile = need(&args.tile, "--tile")?;
            let (m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let view = m.view();
            let ids = if args.touching {
                view.atoms_touching(&tile)
            } else {
                view.atoms_under(&tile)
            };
            let mut out = vec![format!("tile {tile} atoms {}", ids.len())];
            for id in ids {
                let a = view
                    .atom(&id)
                    .ok_or_else(|| format!("atom {id} is in the tile index and not in the mind"))?;
                out.push(format!("atom {id} tile {}", a.address.tile));
            }
            Ok(out)
        }
        "export" => {
            let out = need(&args.out, "--out")?;
            let (m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            export(&m, &out)
        }
        other => Err(format!("unknown subcommand {other}\n{USAGE}")),
    }
}

/// `export` (packet CIRC-2): every text atom the mind serves, as files.
#[cfg(feature = "surreal")]
fn export(m: &crate::Mind, out: &std::path::Path) -> Result<Vec<String>, String> {
    let mut atoms: Vec<(Digest32, crate::Atom)> = m
        .view()
        .atoms()
        .filter(|(_, a)| a.class == crate::AtomClass::Text)
        .map(|(id, a)| (*id, *a))
        .collect();
    atoms.sort_by_key(|x| x.0 .0);
    om_private::keep_empty(out).map_err(|e| match e {
        om_private::NotKept::Holds => format!(
            "--out must be a new or empty directory (dir={})",
            out.display()
        ),
        om_private::NotKept::Refused(why) => format!("--out: {why}"),
    })?;
    let mut manifest = String::new();
    for (id, a) in &atoms {
        let bytes = m.payload(a).map_err(|e| e.to_string())?;
        let file = out.join(format!("{id}.txt"));
        std::fs::write(&file, &bytes).map_err(|e| format!("{e} (file={})", file.display()))?;
        manifest.push_str(&format!(
            "atom {id} run {} receipt {} payload {} {}\n",
            a.run, a.receipt, a.payload, a.payload_len
        ));
    }
    let file = out.join("atoms.txt");
    std::fs::write(&file, manifest.as_bytes())
        .map_err(|e| format!("{e} (file={})", file.display()))?;
    Ok(vec![
        format!("exported {}", atoms.len()),
        format!("manifest {}", crate::sha256(manifest.as_bytes())),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_parse_and_bad_digests_are_refused() {
        let hex = "ab".repeat(32);
        let a = parse(&[
            "--dir".into(),
            "/tmp/m".into(),
            "--run".into(),
            hex.clone(),
            "--class".into(),
            "x".into(),
            "--trajectory".into(),
            "f1".into(),
        ])
        .unwrap();
        assert_eq!(a.run, Some(Digest32([0xab; 32])));
        assert_eq!(a.class, Some(crate::AtomClass::Text));
        assert!(a.trajectory);
        assert_eq!(a.files.len(), 1);
        assert!(parse(&["--run".into(), "AB".repeat(32)]).is_err());
        assert!(parse(&["--run".into(), "ab".into()]).is_err());
        assert!(parse(&["--class".into(), "q".into()]).is_err());
        let a = parse(&["--tile".into(), "0110".into(), "--touching".into()]).unwrap();
        assert_eq!(a.tile.map(|t| t.to_string()), Some("0110".to_string()));
        assert!(a.touching);
        assert_eq!(
            parse(&["--tile".into(), "-".into()]).unwrap().tile,
            Some(crate::TileWord::ROOT)
        );
        assert!(parse(&["--tile".into(), "012".into()]).is_err());
        assert!(parse(&["--nope".into()]).is_err());
    }

    #[test]
    fn a_command_that_fails_does_not_exit_as_one_that_succeeded() {
        let said = |v: &[&str]| {
            let v: Vec<String> = v.iter().map(|s| s.to_string()).collect();
            format!("{:?}", mind(&v))
        };
        let usage = format!("{:?}", ExitCode::from(2));
        assert_eq!(said(&[]), usage);
        assert_eq!(said(&["open", "--nope"]), usage);
        // No `--dir`: refused in both builds.
        assert_eq!(said(&["open"]), format!("{:?}", ExitCode::from(1)));
    }

    #[cfg(not(feature = "surreal"))]
    #[test]
    fn without_the_engine_a_command_names_the_feature_and_creates_nothing() {
        let dir = std::env::temp_dir().join(format!("om-mind-absent-{}", std::process::id()));
        let args = Args {
            dir: Some(dir.clone()),
            ..Args::default()
        };
        let e = run("open", &args).unwrap_err();
        assert!(e.contains("feature=surreal"), "{e}");
        assert!(!dir.exists());
    }
}
