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
//! om-loop mind find        --dir DIR (--paper ID | --text ID | --run HEX |
//!                          --well CORNER [--cell OCTAVE:X:Y])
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
//! flag for one). `find` (packet CITE-1) reads placed atoms by the well,
//! octave and cell of their address (crate `om-tile`; the rule that places
//! them is [`crate::place`]): `--paper ID` is every statement read from a
//! paper of the library, `--text ID` from one of its texts (`PAPER/abstract`
//! or `PAPER/full`), `--run HEX` every atom of a run's own work, `--well
//! CORNER` (0 to 5) a whole well, and with `--cell OCTAVE:X:Y` that cell of
//! it and every finer cell under it. It prints `cell CORNER OCTAVE X Y
//! atoms N` (`well CORNER atoms N` for a whole well) and then, for each
//! atom, octave by octave from the finest, `atom ID well CORNER octave O
//! cell X Y fraction A B C`: the whole coordinate in integers, the place in
//! the cell and the height above the octave in units of 2^-32. `show`
//! prints the same after `well`, or `well none` for an atom that is not
//! placed.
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
       om-loop mind find --dir DIR (--paper ID | --text ID | --run HEX | --well CORNER [--cell OCTAVE:X:Y])\n\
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
    /// `--paper`: `find` reads the cell of this paper of the library.
    pub paper: Option<String>,
    /// `--text`: `find` reads the cell of this text of a paper.
    pub text: Option<String>,
    /// `--well`: the well `find` reads, 0 to 5.
    pub well: Option<u8>,
    /// `--cell OCTAVE:X:Y`: the cell of `--well` that `find` reads.
    pub cell: Option<(i32, [i64; 2])>,
}

/// A cell of a well without its corner: the octave and the two cell numbers.
type OctaveCell = (i32, [i64; 2]);

/// `OCTAVE:X:Y`, three integers.
fn parse_cell(s: &str) -> Result<OctaveCell, String> {
    let bad = || format!("--cell is OCTAVE:X:Y, three integers (got {s})");
    let mut parts = s.split(':');
    let mut next = || parts.next().ok_or_else(bad);
    let octave = next()?.parse().map_err(|_| bad())?;
    let x = next()?.parse().map_err(|_| bad())?;
    let y = next()?.parse().map_err(|_| bad())?;
    if parts.next().is_some() {
        return Err(bad());
    }
    Ok((octave, [x, y]))
}

/// The cell `find` reads, or the whole well when the cell is `None`.
#[cfg(any(feature = "surreal", test))]
fn find_cell(a: &Args) -> Result<(u8, Option<OctaveCell>), String> {
    let asked = [
        a.paper.is_some(),
        a.text.is_some(),
        a.run.is_some(),
        a.well.is_some(),
    ];
    if asked.iter().filter(|b| **b).count() != 1 {
        return Err("find reads one of --paper, --text, --run and --well".to_string());
    }
    if a.cell.is_some() && a.well.is_none() {
        return Err("--cell names a cell of --well".to_string());
    }
    let whole = |(corner, octave, cell): crate::place::Cell| (corner, Some((octave, cell)));
    if let Some(paper) = &a.paper {
        return crate::place::paper_cell(paper).map(whole);
    }
    if let Some(text) = &a.text {
        return crate::place::text_cell(text).map(whole);
    }
    if let Some(run) = &a.run {
        return Ok(whole(crate::place::run_cell(run)));
    }
    Ok((a.well.unwrap_or_default(), a.cell))
}

/// `well C octave O cell X Y fraction A B C`: a well coordinate in integers.
#[cfg(any(feature = "surreal", test))]
fn well_text(w: &om_tile::Well) -> String {
    let (corner, octave, [x, y]) = w.key();
    let [a, b, c] = w.residual();
    format!("well {corner} octave {octave} cell {x} {y} fraction {a} {b} {c}")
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
            "--paper" => a.paper = Some(val("--paper")?),
            "--text" => a.text = Some(val("--text")?),
            "--well" => {
                let corner = val("--well")?;
                a.well = Some(
                    corner
                        .parse()
                        .ok()
                        .filter(|c| *c < 6)
                        .ok_or_else(|| format!("--well is a corner, 0 to 5 (got {corner})"))?,
                )
            }
            "--cell" => a.cell = Some(parse_cell(&val("--cell")?)?),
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
                a.address
                    .well
                    .map_or_else(|| "well none".to_string(), |w| well_text(&w)),
                format!("out_links {}", m.view().out_links(&id).len()),
                format!("in_links {}", m.view().in_links(&id).len()),
            ])
        }
        "find" => {
            let (corner, cell) = find_cell(args)?;
            let (m, _) = Mind::open(&cfg).map_err(|e| e.to_string())?;
            let view = m.view();
            let (head, ids) = match cell {
                Some((octave, [x, y])) => (
                    format!("cell {corner} {octave} {x} {y}"),
                    view.atoms_under((corner, octave, [x, y])),
                ),
                None => (format!("well {corner}"), view.atoms_in_well(corner)),
            };
            let mut out = vec![format!("{head} atoms {}", ids.len())];
            for id in ids {
                let w = view
                    .well_of(&id)
                    .ok_or_else(|| format!("atom {id} is in the well index and not placed"))?;
                out.push(format!("atom {id} {}", well_text(&w)));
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
        let flags = |v: &[&str]| parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let a = flags(&["--well", "5", "--cell", "-3:26:-8"]).unwrap();
        assert_eq!((a.well, a.cell), (Some(5), Some((-3, [26, -8]))));
        assert_eq!(find_cell(&a), Ok((5, Some((-3, [26, -8])))));
        assert_eq!(find_cell(&flags(&["--well", "0"]).unwrap()), Ok((0, None)));
        for bad in [
            &["--well", "6"][..],
            &["--well", "x"],
            &["--cell", "1:2"],
            &["--cell", "1:2:3:4"],
            &["--cell", "a:2:3"],
        ] {
            assert!(flags(bad).is_err(), "{bad:?}");
        }
        // One of the four, and a cell only of a well.
        let paper = "arxiv:1802.08802v1";
        let text = format!("{paper}/full");
        let cell = |(c, o, at): crate::place::Cell| Ok((c, Some((o, at))));
        assert_eq!(
            find_cell(&flags(&["--paper", paper]).unwrap()),
            cell(crate::place::paper_cell(paper).unwrap())
        );
        assert_eq!(
            find_cell(&flags(&["--text", &text]).unwrap()),
            cell(crate::place::text_cell(&text).unwrap())
        );
        assert_eq!(
            find_cell(&flags(&["--run", &hex]).unwrap()),
            cell(crate::place::run_cell(&Digest32([0xab; 32])))
        );
        for bad in [
            &[][..],
            &["--paper", paper, "--well", "0"],
            &["--paper", paper, "--cell", "0:0:0"],
            &["--text", paper],
        ] {
            assert!(find_cell(&flags(bad).unwrap()).is_err(), "{bad:?}");
        }
        let w = om_tile::Well::from_parts(1, -3, [26, -8], [1, 2, 3]).unwrap();
        assert_eq!(well_text(&w), "well 1 octave -3 cell 26 -8 fraction 1 2 3");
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
