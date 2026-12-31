//! A coordinated plan (packet EDGE-5, ONE_MIND.md §3.4.2.1): all that one
//! `om-loop dispatch --coord` takes but its output folder, in one file, so
//! that the app edge starts a coordinated run by one digest as it starts a
//! plain one.
//!
//! ```text
//! om-loop coordinated plan v1
//! workspace DIR                absolute
//! commit HEX
//! default-excludes yes|no
//! exclude-path P               any number, then
//! exclude-name N               any number
//! parallel N                   1 to 64
//! stop-on-failure yes|no
//! wall-seconds N               of the whole dispatch
//! part decomposition LEN       then LEN bytes and a line feed
//! part template LEN            the same
//! part coord LEN               the same
//! ```
//!
//! Every line is given, in this order and once. The three parts are the
//! files the dispatch would be given. The template is held to what a
//! template run by a request is held to: version 2, and nothing of the
//! account of whoever starts it. `om-loop template coordinated` writes such
//! a file from the dispatch's own options.
//!
//! The caller's task is put after each slice's own words, under
//! [`CALLER_LINE`]. The template so made is the one the dispatch records, so
//! `om-loop dispatch verify` holds with nothing of the plan at hand.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! code from other repositories.

use super::{
    agree, child_args, decimal, dispatch, hands_nothing_over, parse_template, Request, Scope,
    Start, Template, MAX_PARALLEL, MAX_WALL_SECONDS,
};
use crate::coord_run::{parse_dispatch_coord, DispatchCoord};
use crate::slice_command::{commit_hex, exclusion_flag};
use om_harness::agent::slice::Decomposition;
use std::path::{Path, PathBuf};

/// The first line of a coordinated plan.
pub const PLAN_HEADER: &[u8] = b"om-loop coordinated plan v1\n";
/// What stands between a slice's own words and the caller's.
pub const CALLER_LINE: &str = "\n\nThe person who started this run asks:\n\n";

/// A coordinated plan, read and held to every rule that its bytes settle.
pub struct CoordinatedPlan {
    /// Absolute.
    pub workspace: PathBuf,
    /// Of the whole dispatch; whoever starts it enforces it.
    pub wall_seconds: u64,
    pub template: Template,
    /// A person can act on the run while it goes on.
    pub seat: bool,
    scope: Scope,
    parallel: usize,
    stop_on_failure: bool,
    decomposition_bytes: Vec<u8>,
    template_bytes: Vec<u8>,
    coord: (Vec<u8>, DispatchCoord),
}

/// What is left of the file.
struct Rest<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Rest<'a> {
    fn fault(&self, what: &str) -> String {
        format!("the coordinated plan: {what} (offset={})", self.at)
    }

    /// The value of the next line when it is `key VALUE`.
    fn maybe(&mut self, key: &str) -> Result<Option<&'a str>, String> {
        let rest = &self.bytes[self.at..];
        let Some(value) = rest
            .strip_prefix(key.as_bytes())
            .and_then(|r| r.strip_prefix(b" "))
        else {
            return Ok(None);
        };
        let Some(end) = value.iter().position(|b| *b == b'\n') else {
            return Err(self.fault("a line does not end in a line feed"));
        };
        let Ok(text) = std::str::from_utf8(&value[..end]) else {
            return Err(self.fault("a line is not UTF-8"));
        };
        self.at += key.len() + 1 + end + 1;
        Ok(Some(text))
    }

    fn line(&mut self, key: &str) -> Result<&'a str, String> {
        self.maybe(key)?
            .ok_or_else(|| self.fault(&format!("a `{key} VALUE` line is expected here")))
    }

    fn yes(&mut self, key: &str) -> Result<bool, String> {
        match self.line(key)? {
            "yes" => Ok(true),
            "no" => Ok(false),
            other => Err(self.fault(&format!("{key} is yes or no, got {other:?}"))),
        }
    }

    fn number(&mut self, key: &str, most: u64) -> Result<u64, String> {
        let text = self.line(key)?;
        decimal(text.as_bytes())
            .filter(|n| (1..=most).contains(n))
            .ok_or_else(|| {
                self.fault(&format!(
                    "{key} is a decimal from 1 to {most} with no leading zero, got {text:?}"
                ))
            })
    }

    fn part(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let len = self.number(&format!("part {name}"), self.bytes.len() as u64)? as usize;
        let rest = &self.bytes[self.at..];
        if rest.len() <= len || rest[len] != b'\n' {
            return Err(self.fault(&format!("the {name} is not {len} bytes and a line feed")));
        }
        self.at += len + 1;
        Ok(rest[..len].to_vec())
    }
}

/// Whether `bytes` say that they are a coordinated plan.
pub fn is_coordinated(bytes: &[u8]) -> bool {
    bytes.starts_with(PLAN_HEADER)
}

impl CoordinatedPlan {
    /// Reads a plan file. Refuses one that is not whole and in order, parts
    /// that do not read or do not agree with each other, and a template that
    /// would hand the run something of its starter's account. It does not
    /// look at the workspace.
    pub fn parse(bytes: &[u8]) -> Result<CoordinatedPlan, String> {
        let mut r = Rest { bytes, at: 0 };
        if !is_coordinated(bytes) {
            return Err(r.fault("the first line is not \"om-loop coordinated plan v1\""));
        }
        r.at = PLAN_HEADER.len();
        let workspace = PathBuf::from(r.line("workspace")?);
        if !workspace.is_absolute() {
            return Err(r.fault("the workspace is not an absolute path"));
        }
        let commit = commit_hex(r.line("commit")?)?;
        let no_defaults = !r.yes("default-excludes")?;
        let mut declared = Vec::new();
        for (key, flag) in [
            ("exclude-path", "--workspace-exclude"),
            ("exclude-name", "--workspace-exclude-name"),
        ] {
            while let Some(v) = r.maybe(key)? {
                declared.push(exclusion_flag(flag, v.to_string())?);
            }
        }
        let scope = Scope::new(commit, declared, no_defaults)?;
        let parallel = r.number("parallel", MAX_PARALLEL as u64)? as usize;
        let stop_on_failure = r.yes("stop-on-failure")?;
        let wall_seconds = r.number("wall-seconds", MAX_WALL_SECONDS)?;
        let decomposition_bytes = r.part("decomposition")?;
        let template_bytes = r.part("template")?;
        let coord_bytes = r.part("coord")?;
        if r.at != bytes.len() {
            return Err(r.fault("bytes follow the last part"));
        }
        let d = Decomposition::parse(&decomposition_bytes).map_err(|e| e.to_string())?;
        let template = parse_template(&template_bytes)?;
        hands_nothing_over(&template)?;
        let coord = parse_dispatch_coord(&coord_bytes)?;
        coord.without_outside_sources("a coordinated plan")?;
        agree(&d, &template, Some(&coord))?;
        Ok(CoordinatedPlan {
            workspace,
            wall_seconds,
            template,
            seat: coord.coordinator.seat,
            scope,
            parallel,
            stop_on_failure,
            decomposition_bytes,
            template_bytes,
            coord: (coord_bytes, coord),
        })
    }

    /// What `template check` reads: the arguments of a child of this plan.
    pub fn child_args(&self) -> Vec<String> {
        child_args(&self.template.args, &self.scope, "slice", false)
    }

    /// The template with `task` after each slice's own words.
    fn template_for(&self, task: &str) -> Result<Vec<u8>, String> {
        // The settings are the lines before the first task, which no
        // setting follows.
        let tasks_at = self
            .template_bytes
            .windows(6)
            .position(|w| w == b"\ntask ")
            .ok_or("the run template gives no task")?;
        let mut out = self.template_bytes[..=tasks_at].to_vec();
        for (name, own) in &self.template.tasks {
            let words = [own, CALLER_LINE.as_bytes(), task.as_bytes()].concat();
            out.extend_from_slice(b"task ");
            out.extend_from_slice(name);
            out.extend_from_slice(format!(" {}\n", words.len()).as_bytes());
            out.extend_from_slice(&words);
            out.push(b'\n');
        }
        let again = parse_template(&out)?;
        if (again.wall_seconds, &again.args) != (self.template.wall_seconds, &self.template.args) {
            return Err("the run template's settings did not stay as they were".to_string());
        }
        Ok(out)
    }

    /// Runs the plan with the caller's `task` into `out`, until it is done
    /// or `cancel` is there. What `om-loop dispatch` returns: whether the
    /// slices merged, and its summary.
    pub fn run(self, out: &Path, cancel: &Path, task: &str) -> Result<(bool, String), String> {
        let start = Start {
            attempt: 1,
            previous: None,
            template_bytes: self.template_for(task)?,
            decomposition_bytes: self.decomposition_bytes,
            scope: self.scope,
            earlier: Vec::new(),
            again: None,
        };
        let req = Request {
            out: out.to_path_buf(),
            workspace: self.workspace,
            parallel: self.parallel,
            stop_on_failure: self.stop_on_failure,
            cancel: Some(cancel.to_path_buf()),
            repeat: false,
            coord: Some(self.coord),
            govern: None,
        };
        dispatch(&req, start)
    }
}

/// `om-loop template coordinated`: the plan file of these options, which
/// are `om-loop dispatch`'s and `--wall-seconds N`. What it returns reads
/// back.
pub fn compose(args: &[String]) -> Result<Vec<u8>, String> {
    const NAMED: [&str; 7] = [
        "--workspace",
        "--workspace-commit",
        "--parallel",
        "--wall-seconds",
        "--decomposition",
        "--template",
        "--coord",
    ];
    let mut named: [Option<&str>; 7] = [None; 7];
    let (mut paths, mut names) = (String::new(), String::new());
    let (mut defaults, mut stop) = ("yes", "no");
    let mut it = args.iter().map(String::as_str);
    while let Some(a) = it.next() {
        match a {
            "--workspace-no-default-excludes" => defaults = "no",
            "--stop-on-failure" => stop = "yes",
            _ => {
                let v = it.next().ok_or(format!("{a} needs a value"))?;
                if v.contains('\n') {
                    return Err(format!("{a}: a value of the plan is one line, got {v:?}"));
                }
                match (a, NAMED.iter().position(|n| *n == a)) {
                    ("--workspace-exclude", _) => paths.push_str(&format!("exclude-path {v}\n")),
                    ("--workspace-exclude-name", _) => {
                        names.push_str(&format!("exclude-name {v}\n"))
                    }
                    (_, Some(i)) if named[i].is_none() => named[i] = Some(v),
                    (_, Some(_)) => return Err(format!("{a} is given twice")),
                    (_, None) => return Err(format!("unknown argument {a:?}")),
                }
            }
        }
    }
    named[2] = named[2].or(Some("1"));
    let of = |i: usize| named[i].ok_or(format!("{} is required", NAMED[i]));
    let mut out = PLAN_HEADER.to_vec();
    out.extend_from_slice(
        format!(
            "workspace {}\ncommit {}\ndefault-excludes {defaults}\n{paths}{names}parallel {}\nstop-on-failure {stop}\nwall-seconds {}\n",
            of(0)?,
            of(1)?,
            of(2)?,
            of(3)?,
        )
        .as_bytes(),
    );
    for (i, part) in [(4, "decomposition"), (5, "template"), (6, "coord")] {
        let bytes = crate::tree::read_named(Path::new(of(i)?), part)?;
        out.extend_from_slice(format!("part {part} {}\n", bytes.len()).as_bytes());
        out.extend_from_slice(&bytes);
        out.push(b'\n');
    }
    CoordinatedPlan::parse(&out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DECOMPOSITION: &str = "om-decomposition v1\nbase 1111111111111111111111111111111111111111111111111111111111111111\nslice packet-a\ninterior src/a.rs\nslice packet-b\ninterior src/b.rs\n";
    const TEMPLATE: &str = "om-loop dispatch template v2\nwall-seconds 30\narg --model\narg task x\ntask packet-a 5\nraise\ntask packet-b 16\nlower\ntask it 9\n\n";
    const COORD: &str = "om-loop dispatch coord v1\nrepeat-window 8\nrepeat-count 3\nfailing-streak 4\ngrace-turns 3\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 0\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges on\ngoverned off\nseat on\n";

    /// What `compose` makes of these three parts and `more`.
    fn made(tag: &str, parts: [&str; 3], more: &[&str]) -> Result<Vec<u8>, String> {
        let dir = std::env::temp_dir().join(format!("om-plan-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut args: Vec<String> = Vec::new();
        for (flag, text) in ["--decomposition", "--template", "--coord"]
            .iter()
            .zip(parts)
        {
            let file = dir.join(&flag[2..]);
            std::fs::write(&file, text).unwrap();
            args.extend([flag.to_string(), file.display().to_string()]);
        }
        args.extend(more.iter().map(|a| a.to_string()));
        let made = compose(&args);
        std::fs::remove_dir_all(&dir).unwrap();
        made
    }

    const GIVEN: [&str; 6] = [
        "--workspace",
        "/work/repo",
        "--workspace-commit",
        "2222222222222222222222222222222222222222",
        "--wall-seconds",
        "90",
    ];

    fn plan(tag: &str) -> Vec<u8> {
        let more = [
            &GIVEN[..],
            &["--workspace-exclude", "out", "--parallel", "2"],
            &["--workspace-exclude-name", "node_modules"],
            &["--stop-on-failure", "--workspace-exclude", "tmp/x"],
        ]
        .concat();
        made(tag, [DECOMPOSITION, TEMPLATE, COORD], &more).unwrap()
    }

    fn why(bytes: &[u8]) -> String {
        CoordinatedPlan::parse(bytes).err().expect("it was read")
    }

    #[test]
    fn a_plan_of_a_dispatch_s_options_reads_back() {
        let bytes = plan("back");
        let text = String::from_utf8(bytes.clone()).unwrap();
        let head = "om-loop coordinated plan v1\nworkspace /work/repo\ncommit 2222222222222222222222222222222222222222\ndefault-excludes yes\nexclude-path out\nexclude-path tmp/x\nexclude-name node_modules\nparallel 2\nstop-on-failure yes\nwall-seconds 90\npart decomposition ";
        assert!(text.starts_with(head), "{text}");
        let p = CoordinatedPlan::parse(&bytes).unwrap();
        assert_eq!((p.wall_seconds, p.parallel, p.seat), (90, 2, true));
        assert!(p.stop_on_failure);
        assert_eq!(p.workspace, Path::new("/work/repo"));
        assert_eq!(p.decomposition_bytes, DECOMPOSITION.as_bytes());
        assert_eq!(p.template_bytes, TEMPLATE.as_bytes());
        assert_eq!(p.coord.0, COORD.as_bytes());
        // The options not given are the dispatch's own.
        let bytes = made("own", [DECOMPOSITION, TEMPLATE, COORD], &GIVEN).unwrap();
        let p = CoordinatedPlan::parse(&bytes).unwrap();
        assert_eq!((p.parallel, p.stop_on_failure), (1, false));
        // The seat is as the policy has it.
        let off = COORD.replace("seat on", "seat off");
        let given = [&GIVEN[..], &["--workspace-no-default-excludes"]].concat();
        let bytes = made("off", [DECOMPOSITION, TEMPLATE, &off], &given).unwrap();
        assert!(!CoordinatedPlan::parse(&bytes).unwrap().seat);
        assert!(String::from_utf8_lossy(&bytes).contains("\ndefault-excludes no\n"));
    }

    /// Every cut, every line left out, given twice or moved, and bytes after
    /// the end.
    #[test]
    fn a_plan_that_is_not_whole_and_in_order_is_refused() {
        let bytes = plan("order");
        for n in 0..bytes.len() {
            assert!(CoordinatedPlan::parse(&bytes[..n]).is_err(), "cut at {n}");
        }
        assert!(why(&[&bytes[..], b"\n"].concat()).contains("bytes follow the last part"));
        let end = bytes.windows(6).position(|w| w == b"\npart ").unwrap() + 1;
        let (head, parts) = bytes.split_at(end);
        let lines: Vec<&[u8]> = head.split_inclusive(|b| *b == b'\n').collect();
        for i in 0..lines.len() {
            // An exclusion is given any number of times.
            let any = lines[i].starts_with(b"exclude-");
            let mut less = lines.clone();
            less.remove(i);
            let mut twice = lines.clone();
            twice.insert(i, lines[i]);
            for (what, l) in [("less", less), ("twice", twice)] {
                let got = CoordinatedPlan::parse(&[&l.concat(), parts].concat());
                assert!(got.is_err() || any, "{what} {i}");
            }
            if i + 1 < lines.len() && lines[i][..9] != lines[i + 1][..9] {
                let mut moved = lines.clone();
                moved.swap(i, i + 1);
                let got = CoordinatedPlan::parse(&[&moved.concat(), parts].concat());
                assert!(got.is_err(), "moved {i}");
            }
        }
    }

    #[test]
    fn a_plan_with_a_value_that_is_no_value_is_refused() {
        let text = String::from_utf8(plan("value")).unwrap();
        for (from, to, want) in [
            ("workspace /work", "workspace work", "not an absolute path"),
            ("commit 2222", "commit 222g", "commit"),
            ("default-excludes yes", "default-excludes Yes", "yes or no"),
            ("exclude-path out", "exclude-path ../out", "out"),
            ("exclude-path out", "exclude-path", "is expected here"),
            ("exclude-name node_modules", "exclude-name a/b", "a/b"),
            ("parallel 2", "parallel 0", "from 1 to 64"),
            ("parallel 2", "parallel 65", "from 1 to 64"),
            ("parallel 2", "parallel 02", "from 1 to 64"),
            ("stop-on-failure yes", "stop-on-failure", "is expected here"),
            ("wall-seconds 90", "wall-seconds 0", "wall-seconds"),
            ("wall-seconds 90", "wall-seconds +90", "wall-seconds"),
            ("part coord ", "part coord 9", "part coord is a decimal"),
            ("seat on", "seat onn", "bytes follow the last part"),
            ("nudges on", "nudges", "the coord is not"),
        ] {
            assert_eq!(text.matches(from).count(), 1, "{from}");
            let said = why(text.replace(from, to).as_bytes());
            assert!(said.contains(want), "{to}: {said}");
        }
    }

    /// Its parts are held to a dispatch's rules, and its template to those of
    /// a template that a request runs.
    #[test]
    fn a_plan_with_a_part_that_could_not_run_is_refused() {
        let arg = |a: &str| TEMPLATE.replace("arg --model\n", &format!("{a}arg --model\n"));
        let one = TEMPLATE.split_once("task packet-b").unwrap().0.to_string();
        for (tag, d, t, c, want) in [
            (
                "d",
                "om-decomposition v2\n",
                TEMPLATE,
                COORD,
                "decomposition",
            ),
            ("c", DECOMPOSITION, TEMPLATE, "om-loop\n", "coord"),
            (
                "v1",
                DECOMPOSITION,
                &TEMPLATE.replace("e v2", "e v1"),
                COORD,
                "the template is of version 1",
            ),
            (
                "jail",
                DECOMPOSITION,
                &arg("arg --unjailed-shell\n"),
                COORD,
                "--unjailed-shell",
            ),
            (
                "env",
                DECOMPOSITION,
                &arg("arg --shell-env\narg HOME\n"),
                COORD,
                "--shell-env",
            ),
            ("task", DECOMPOSITION, &one, COORD, "packet-b"),
            (
                "seat",
                DECOMPOSITION,
                TEMPLATE,
                &COORD
                    .replace("answerer rule", "answerer seat")
                    .replace("seat on", "seat off"),
                "seat",
            ),
        ] {
            let said = made(tag, [d, t, c], &GIVEN).unwrap_err();
            assert!(said.contains(want), "{tag}: {said}");
        }
        for (tag, more, want) in [
            (
                "twice",
                &["--parallel", "2", "--parallel", "2"][..],
                "given twice",
            ),
            ("unknown", &["--out", "x"], "unknown argument"),
            (
                "line",
                &["--workspace-exclude", "a\nparallel 9"],
                "is one line",
            ),
            ("bare", &["--parallel"], "needs a value"),
        ] {
            let said = made(
                tag,
                [DECOMPOSITION, TEMPLATE, COORD],
                &[&GIVEN[..], more].concat(),
            )
            .unwrap_err();
            assert!(said.contains(want), "{tag}: {said}");
        }
        let said = made("less", [DECOMPOSITION, TEMPLATE, COORD], &GIVEN[2..]).unwrap_err();
        assert!(said.contains("--workspace is required"), "{said}");
    }

    /// Whatever the caller asks for, it is words of a task: no setting and no
    /// other slice's task comes of it.
    #[test]
    fn the_caller_s_words_change_no_setting() {
        let p = CoordinatedPlan::parse(&plan("words")).unwrap();
        for words in [
            "do it",
            "",
            "x\ntask packet-a 1\ny\n",
            "\narg --unjailed-shell\nwall-seconds 9\n",
        ] {
            let t = parse_template(&p.template_for(words).unwrap()).unwrap();
            assert_eq!((t.wall_seconds, &t.args), (30, &p.template.args));
            let want = |own: &str| [own, CALLER_LINE, words].concat().into_bytes();
            let tasks = [
                (b"packet-a".to_vec(), want("raise")),
                (b"packet-b".to_vec(), want("lower\ntask it 9\n")),
            ];
            assert_eq!(t.tasks, tasks, "{words:?}");
        }
    }
}
