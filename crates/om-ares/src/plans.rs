//! The plan library: what `POST /v1/runs` can start, and the program that
//! runs it (packet EDGE-5, ONE_MIND.md §3.4.2.1).
//!
//! A folder of files `NAME.txt`, each a run template of version 2 with no
//! task, or a coordinated plan. It is read once, when the edge starts, and a run is started from the
//! bytes read then. What a plan may say is not known here: the program
//! that runs it is asked (`om-loop template check`), and one refused plan
//! refuses the whole library.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! source file is carried.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use sha2::Digest as _;

use crate::acts::plain_folder;
use crate::view::{Digest, PlanRow};

/// The most plans of a library, and the most bytes of one.
pub const MAX_PLANS: usize = 256;
pub const MAX_PLAN_BYTES: usize = 1024 * 1024;

/// One plan, as it was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The file's name without `.txt`.
    pub name: String,
    pub digest: Digest,
    pub bytes: Vec<u8>,
    /// How long a run of it may take before it is stopped from outside.
    pub wall: Duration,
    /// It has a coordinator, whose chain a run of it is followed by.
    pub coordinated: bool,
    /// A person can act on a run of it while it goes on.
    pub seat: bool,
}

#[derive(Debug)]
pub struct Library {
    /// What no run of a plan may be handed: the program refuses a plan that
    /// reaches one of them.
    keep_out: Vec<PathBuf>,
    program: PathBuf,
    program_digest: Digest,
    /// By name.
    plans: Vec<Plan>,
}

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.plans: {what} ({detail})")
}

fn digest_of(path: &Path) -> Result<Digest, String> {
    let no = |e| {
        at(
            "cannot read the program",
            format!("{}: {e}", path.display()),
        )
    };
    let mut file = File::open(path).map_err(no)?;
    let mut hash = sha2::Sha256::new();
    let mut part = vec![0; 256 * 1024];
    loop {
        match file.read(&mut part).map_err(no)? {
            0 => return Ok(Digest(hash.finalize().into())),
            n => hash.update(&part[..n]),
        }
    }
}

/// `om-loop` with nothing of this process's environment but where programs
/// and temporary files are.
pub fn command(program: &Path) -> Command {
    let mut c = Command::new(program);
    c.env_clear();
    for name in ["PATH", "TMPDIR"] {
        if let Some(value) = std::env::var_os(name) {
            c.env(name, value);
        }
    }
    c.stdin(std::process::Stdio::null());
    c
}

/// `--keep-out PATH` for each of `paths`.
pub fn keep_out(c: &mut Command, paths: &[PathBuf]) {
    for p in paths {
        c.arg("--keep-out").arg(p);
    }
}

/// Asks the program what it says of the plan in `file`: the digest of what it
/// read, the wall, and what it says of its coordinator.
fn asked(
    program: &Path,
    file: &Path,
    keep: &[PathBuf],
) -> Result<(String, Duration, Option<bool>), String> {
    let mut c = command(program);
    c.args(["template", "check"]).arg(file);
    keep_out(&mut c, keep);
    let out = c.output().map_err(|e| {
        at(
            "cannot run the program",
            format!("{}: {e}", program.display()),
        )
    })?;
    let refused = |why: &str| {
        at(
            "the program refuses a plan",
            format!("{}: {why}", file.display()),
        )
    };
    if !out.status.success() {
        return Err(refused(String::from_utf8_lossy(&out.stderr).trim_end()));
    }
    let said = String::from_utf8_lossy(&out.stdout);
    let (digest, wall, seat) = match said.trim_end().split(' ').collect::<Vec<_>>()[..] {
        ["template", digest, "wall-seconds", wall] => (digest, wall, None),
        ["coordinated", digest, "wall-seconds", wall, "seat", "on"] => (digest, wall, Some(true)),
        ["coordinated", digest, "wall-seconds", wall, "seat", "off"] => (digest, wall, Some(false)),
        _ => return Err(refused("it does not answer as om-loop template check does")),
    };
    match wall.parse() {
        Ok(wall) => Ok((digest.into(), Duration::from_secs(wall), seat)),
        Err(_) => Err(refused("it names no wall")),
    }
}

impl Library {
    /// The plans in `dir`, run by `program`. No run of them may reach `dir` or
    /// one of `keep`, the files of whoever starts the edge.
    pub fn open(dir: &Path, program: &Path, keep: &[&Path]) -> Result<Library, String> {
        let keep_out = std::iter::once(&dir)
            .chain(keep)
            .map(std::path::absolute)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| at("cannot tell where a file of the edge is", e))?;
        let program = std::fs::canonicalize(program).map_err(|e| {
            at(
                "cannot find the program",
                format!("{}: {e}", program.display()),
            )
        })?;
        let program_digest = digest_of(&program)?;
        let no = |e: std::io::Error| at("cannot list the plans", format!("{}: {e}", dir.display()));
        om_private::own(dir)?;
        let mut plans: Vec<Plan> = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(no)? {
            let entry = entry.map_err(no)?;
            let (file, name) = (entry.path(), entry.file_name());
            let name = name.to_str().and_then(|n| n.strip_suffix(".txt"));
            let Some(name) = name.filter(|n| plain_folder(n)) else {
                return Err(at(
                    "a plan is a file NAME.txt, NAME of letters, digits, '.', '_' and '-'",
                    file.display(),
                ));
            };
            let bytes = om_private::read_own(&file, MAX_PLAN_BYTES)?;
            let digest = Digest(crate::sha256(&[&bytes]));
            let (read, wall, coordinated) = asked(&program, &file, &keep_out)?;
            if read != digest.to_string() {
                return Err(at("a plan changed while it was read", file.display()));
            }
            if let Some(same) = plans.iter().find(|p| p.digest == digest) {
                return Err(at(
                    "two plans are the same file",
                    format!("{name}, {}", same.name),
                ));
            }
            plans.push(Plan {
                name: name.into(),
                digest,
                bytes,
                wall,
                coordinated: coordinated.is_some(),
                seat: coordinated == Some(true),
            });
            if plans.len() > MAX_PLANS {
                return Err(at("too many plans", format!("at most {MAX_PLANS}")));
            }
        }
        if plans.is_empty() {
            return Err(at("no plan is there", dir.display()));
        }
        plans.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Library {
            keep_out,
            program,
            program_digest,
            plans,
        })
    }

    /// A library of these plans, with nobody asked about them.
    #[cfg(test)]
    pub(crate) fn of(program: &Path, plans: Vec<Plan>, keep_out: Vec<PathBuf>) -> Library {
        Library {
            keep_out,
            program: program.into(),
            program_digest: digest_of(program).unwrap(),
            plans,
        }
    }

    pub fn rows(&self) -> Vec<PlanRow> {
        let row = |p: &Plan| PlanRow {
            name: p.name.clone(),
            digest: p.digest,
            seat: p.seat,
        };
        self.plans.iter().map(row).collect()
    }

    pub fn keep_out(&self) -> &[PathBuf] {
        &self.keep_out
    }

    pub fn plan(&self, digest: &Digest) -> Option<&Plan> {
        self.plans.iter().find(|p| p.digest == *digest)
    }

    /// The program and its digest, if it is still the file that was there
    /// when the library was opened. One put there between this look and the
    /// start of the process is not seen.
    pub fn program(&self) -> Result<(&Path, Digest), String> {
        let now = digest_of(&self.program)?;
        if now != self.program_digest {
            return Err(at(
                "the program is not the one the edge was started with",
                format!("was={}, is={now}", self.program_digest),
            ));
        }
        Ok((&self.program, now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan without a seat has its coordinator all the same.
    #[test]
    fn what_the_program_says_of_a_plan_s_coordinator_is_kept() {
        let d = std::env::temp_dir().join(format!("om-ares-plans-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        om_private::keep(&d).unwrap();
        om_private::keep(&d.join("plans")).unwrap();
        let program = d.join("program");
        // It answers with the plan's own words, the digest put in.
        let sh = "#!/bin/sh\nread -r a b < \"$3\"\nset -- $(sha256sum \"$3\")\necho \"$a $1 $b\"\n";
        std::fs::write(&program, sh).unwrap();
        let may = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700);
        std::fs::set_permissions(&program, may).unwrap();
        for (name, says) in [
            ("off", "coordinated wall-seconds 5 seat off"),
            ("on", "coordinated wall-seconds 5 seat on"),
            ("plain", "template wall-seconds 5"),
        ] {
            let file = d.join("plans").join(format!("{name}.txt"));
            let mut o = std::fs::OpenOptions::new();
            std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
            let mut f = o.write(true).create_new(true).open(file).unwrap();
            std::io::Write::write_all(&mut f, format!("{says}\n").as_bytes()).unwrap();
        }
        let library = Library::open(&d.join("plans"), &program, &[]).unwrap();
        let of = |p: &Plan| (p.name.clone(), p.coordinated, p.seat);
        let want = [
            ("off", true, false),
            ("on", true, true),
            ("plain", false, false),
        ];
        let got: Vec<_> = library.plans.iter().map(of).collect();
        assert_eq!(got, want.map(|(n, c, s)| (n.to_string(), c, s)));
        let rows: Vec<_> = library.rows().into_iter().map(|r| r.name).collect();
        assert_eq!(rows, ["off", "on", "plain"]);
        // 256 plans at most, of 1048576 bytes each at most.
        let put = |name: String, size: usize| {
            let file = d.join("plans").join(&name);
            let mut o = std::fs::OpenOptions::new();
            std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
            let mut f = o
                .write(true)
                .create(true)
                .truncate(true)
                .open(file)
                .unwrap();
            // No two plans are the same bytes: the second line is the name.
            let mut text = format!("template wall-seconds 5\n{name}\n").into_bytes();
            text.resize(size.max(text.len()), b'\n');
            std::io::Write::write_all(&mut f, &text).unwrap();
        };
        let open = || Library::open(&d.join("plans"), &program, &[]);
        put("plain.txt".into(), 1_048_576);
        for n in 3..256 {
            put(format!("p{n}.txt"), 0);
        }
        assert_eq!(open().unwrap().rows().len(), 256);
        put("one-more.txt".into(), 0);
        let e = open().unwrap_err();
        assert!(e.starts_with("edge.plans: too many plans"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
