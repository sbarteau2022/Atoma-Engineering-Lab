//! PR-MLX-2 and PR-MLX-3 (ONE_MIND.md §6), our side, without the engine: the
//! case file the runner reads, the two decode loops it drives, and the files it
//! writes. `scripts/verify/pr_mlx2.py` names every one of those files in its
//! head (FILES); this crate writes them and nothing else does on our side. The
//! first line of the case file says which of the two criteria a run is of
//! (`Criterion`); they differ in the list of cases and in the name the files
//! carry, and the judge of PR-MLX-3 is `scripts/verify/pr_mlx3_judge.py`.
//!
//! Provenance: ours, written for this repository. Moved out of
//! `sandbox/mlx-executor/parity/src/mlx2.rs` (where it was first written by
//! the runner's author) by the independent review of the runner, part 6 of
//! `evidence/review/mlx-executor-R15.txt`, so that it builds and is tested
//! without MLX. No source repository holds a counterpart.
//!
//! The engine is reached only through the closures `free_run` and
//! `joint_run` are given. Every check here fails loud: a refusal is an
//! `Err` naming what was wrong, and the runner exits 2 on it.

use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Ids ours chooses per case after its last position.
pub const FED: usize = 32;
/// Rows per case: the last position of the case and one per chosen id.
pub const ROWS: usize = FED + 1;
/// The nine cases, in the order the judge requires (`CASES` of the judge).
pub const CASES: [&str; 9] = [
    "chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c",
];
/// The thirteen cases of PR-MLX-3: the nine, then its held-out prompts.
pub const CASES_3: [&str; 13] = [
    "chat-b02", "chat-b04", "p1-64", "p1-256", "p1-1024", "one", "new-a", "new-b", "new-c",
    "held-a", "held-b", "held-c", "held-d",
];

/// Which preregistration a run is of.
#[derive(Debug, PartialEq, Eq)]
pub struct Criterion {
    /// The name the case file and the run's text file start with.
    pub name: &'static str,
    /// Its cases, in the order its judge requires.
    pub cases: &'static [&'static str],
}
pub const CRITERIA: [Criterion; 2] = [
    Criterion {
        name: "PR-MLX-2",
        cases: &CASES,
    },
    Criterion {
        name: "PR-MLX-3",
        cases: &CASES_3,
    },
];

/// The two cases stepped together, in the order the judge reads them
/// (`JOINT` of the judge; gate 7 of the frozen block).
pub const JOINT: [&str; 2] = ["p1-64", "chat-b02"];
/// The attention reads a run can be filed under (`AttnRead::name` of
/// om-engine-sys). Each is its own full run: one process, one read.
/// The third is the second read with the prompt fed as `om-server` feeds it
/// (packet S-2b): in pieces of one page, not in one step. The others feed it
/// as `piece_tokens` = 512 or 256 would (packets PIECE-SCHED, PIECE-256), without
/// and with turns; the `-one` pair is 256 with the one-token recurrence kernel
/// (packet GDN-ONE).
pub const SETTINGS: [&str; 9] = [
    "gather-sdpa",
    "paged-decode",
    "paged-decode-served",
    "paged-decode-512",
    "paged-decode-512-turns",
    "paged-decode-256",
    "paged-decode-256-turns",
    "paged-decode-256-one",
    "paged-decode-256-turns-one",
];

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// Little-endian float32, row after row: the layout of every `.f32` file.
pub fn le_bytes(rows: &[f32]) -> Vec<u8> {
    rows.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub struct Case {
    pub name: String,
    pub ids: Vec<u32>,
}

/// The case file as `pr_mlx2.py cases` or `pr_mlx3.py cases` writes it: a first
/// line naming the criterion, its source digests, then `case <name>` /
/// `ids <n> <id ...>` / `end` per case, in the judge's order. Returns the
/// criterion, the cases and the file's sha256 (the `cases_sha256` line). Any
/// other line inside a case is refused, not skipped.
pub fn read_cases(bytes: &[u8]) -> Result<(&'static Criterion, Vec<Case>, String), String> {
    let sha = sha256_hex(bytes);
    let text = std::str::from_utf8(bytes).map_err(|_| "the case file is not UTF-8".to_string())?;
    let mut lines = text.lines();
    let first = lines.next().and_then(|l| l.strip_suffix(" cases"));
    let Some(criterion) = CRITERIA.iter().find(|c| Some(c.name) == first) else {
        return Err(
            "the case file does not start with `PR-MLX-2 cases` or `PR-MLX-3 cases`".into(),
        );
    };
    let cases = parse_cases(lines)?;
    let names: Vec<&str> = cases.iter().map(|c| c.name.as_str()).collect();
    if names != criterion.cases {
        return Err(format!(
            "the case file does not hold the {} cases of {} in order (got={names:?})",
            criterion.cases.len(),
            criterion.name
        ));
    }
    Ok((criterion, cases, sha))
}

/// The first line of a file of development texts (packet U-1).
pub const DEVELOPMENT: &str = "PR-VERIFY-M-1 development cases";

/// Texts to develop U-1 on, in the case file's form under [`DEVELOPMENT`].
/// `judged` are PR-VERIFY-M-1's cases: none of them may be among the texts,
/// so no number of that gate is seen before its run. Returns the file's
/// sha256 too.
pub fn read_development(bytes: &[u8], judged: &[Case]) -> Result<(Vec<Case>, String), String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "the case file is not UTF-8".to_string())?;
    let mut lines = text.lines();
    if lines.next() != Some(DEVELOPMENT) {
        return Err(format!("the file does not start with `{DEVELOPMENT}`"));
    }
    let cases = parse_cases(lines)?;
    if cases.is_empty() {
        return Err("the file holds no text".into());
    }
    for c in &cases {
        if let Some(j) = judged.iter().find(|j| j.ids == c.ids || j.name == c.name) {
            return Err(format!(
                "development text {} is case {} of PR-VERIFY-M-1, or has its name",
                c.name, j.name
            ));
        }
    }
    Ok((cases, sha256_hex(bytes)))
}

/// The `case` / `ids` / `end` lines of a case file, after its first line.
fn parse_cases<'a>(lines: impl Iterator<Item = &'a str>) -> Result<Vec<Case>, String> {
    let mut cases: Vec<Case> = Vec::new();
    let mut open: Option<(String, bool)> = None;
    for line in lines {
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match (head, open.as_mut()) {
            ("case", None) => {
                if cases.iter().any(|c| c.name == rest) {
                    return Err(format!("case file: case {rest} is repeated"));
                }
                open = Some((rest.to_string(), false));
            }
            ("case", Some((name, _))) => return Err(format!("case file: case {name} has no end")),
            ("ids", Some((name, seen))) => {
                if *seen {
                    return Err(format!("case file: case {name} states its ids twice"));
                }
                let mut words = rest.split_whitespace();
                let n: usize = words
                    .next()
                    .and_then(|w| w.parse().ok())
                    .ok_or_else(|| format!("case file: case {name} states no id count"))?;
                let ids = words
                    .map(|w| {
                        w.parse()
                            .map_err(|_| format!("case file: case {name} holds a non-number ({w})"))
                    })
                    .collect::<Result<Vec<u32>, String>>()?;
                if ids.len() != n || n == 0 {
                    return Err(format!(
                        "case file: case {name} states {n} ids and holds {}",
                        ids.len()
                    ));
                }
                cases.push(Case {
                    name: name.clone(),
                    ids,
                });
                *seen = true;
            }
            ("end", Some((name, seen))) => {
                if !*seen {
                    return Err(format!("case file: case {name} holds no ids"));
                }
                open = None;
            }
            ("end", None) => return Err("case file: end without case".into()),
            (_, Some((name, _))) => {
                return Err(format!(
                    "case file: case {name} holds a line it should not ({line:?})"
                ))
            }
            // The header lines (the source digests) are the judge's to check.
            (_, None) => {}
        }
    }
    if let Some((name, _)) = open {
        return Err(format!("case file: case {name} has no end"));
    }
    Ok(cases)
}

/// The engine's token must attain the maximum of the row it returned, and
/// every logit must be finite.
pub fn check_row(row: &[f32], token: u32, vocab: usize, site: &str) -> Result<(), String> {
    if row.len() != vocab {
        return Err(format!(
            "a row holds {} logits, not {vocab} ({site})",
            row.len()
        ));
    }
    if let Some(i) = row.iter().position(|v| !v.is_finite()) {
        return Err(format!("a logit is not finite ({site}, id={i})"));
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if token as usize >= vocab || row[token as usize] != max {
        return Err(format!(
            "the engine's greedy token does not attain the maximum of the logits it returned \
             ({site}, token={token})"
        ));
    }
    Ok(())
}

/// One step of one sequence: the tokens to feed; the engine answers with the
/// last position's logits and its greedy token.
pub type Answer = (Vec<f32>, u32);

/// One sequence's whole run: 33 rows and the 32 ids it fed.
pub type Rows = (Vec<f32>, Vec<u32>);

/// One case alone, free-running: one step over the whole case, then 32 steps
/// each feeding the token the engine chose at the step before. Nothing of the
/// reference enters. Returns 33 rows and the 32 ids fed.
pub fn free_run<F>(case: &Case, vocab: usize, mut step: F) -> Result<Rows, String>
where
    F: FnMut(&[u32]) -> Result<Answer, String>,
{
    let mut rows = Vec::with_capacity(ROWS * vocab);
    let mut fed = Vec::with_capacity(FED);
    let mut next: Vec<u32> = case.ids.clone();
    for row in 0..ROWS {
        let site = format!("case={}, row={row}", case.name);
        let (logits, token) =
            step(&next).map_err(|e| format!("the engine refused a step ({site}): {e}"))?;
        check_row(&logits, token, vocab, &site)?;
        rows.extend_from_slice(&logits);
        if row < FED {
            fed.push(token);
        }
        next = vec![token];
    }
    Ok((rows, fed))
}

/// The 32 ids PR-IEX-1's ground chose for each case, from the text file that
/// `reference.py iex-g32` writes. The file must be of the same case file and
/// name exactly `cases`, in their order. Every other line is the ground's own
/// record and is passed over here.
pub fn read_fed(bytes: &[u8], cases: &[Case], cases_sha256: &str) -> Result<Vec<Vec<u32>>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "the fed ids are not UTF-8".to_string())?;
    let mut lines = text.lines();
    if lines.next() != Some(GROUND) {
        return Err(format!("the fed ids' file does not start with `{GROUND}`"));
    }
    let mut of_file = None;
    let mut out: Vec<(String, Option<Vec<u32>>)> = Vec::new();
    for line in lines {
        let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
        match head {
            "cases_sha256" if of_file.is_none() => of_file = Some(rest.to_string()),
            "cases_sha256" => return Err("the fed ids' file names its cases twice".into()),
            "case" => out.push((rest.to_string(), None)),
            "fed32" => {
                let Some((name, slot)) = out.last_mut() else {
                    return Err("the fed ids' file holds fed32 before a case".into());
                };
                if slot.is_some() {
                    return Err(format!("case {name} states its fed ids twice"));
                }
                let ids = rest
                    .split_whitespace()
                    .map(|w| {
                        w.parse()
                            .map_err(|_| format!("case {name}: a fed id is no number ({w})"))
                    })
                    .collect::<Result<Vec<u32>, String>>()?;
                if ids.len() != FED {
                    return Err(format!(
                        "case {name} holds {} fed ids, not {FED}",
                        ids.len()
                    ));
                }
                *slot = Some(ids);
            }
            _ => {}
        }
    }
    if of_file.as_deref() != Some(cases_sha256) {
        return Err(format!(
            "the fed ids are of another case file (theirs={}, ours={cases_sha256})",
            of_file.as_deref().unwrap_or("none")
        ));
    }
    let theirs: Vec<&str> = out.iter().map(|(n, _)| n.as_str()).collect();
    let ours: Vec<&str> = cases.iter().map(|c| c.name.as_str()).collect();
    if theirs != ours {
        return Err(format!(
            "the fed ids' file holds other cases (theirs={theirs:?}, ours={ours:?})"
        ));
    }
    out.into_iter()
        .map(|(name, ids)| ids.ok_or_else(|| format!("case {name} holds no fed ids")))
        .collect()
}

/// The first line of the ground's text file (PR-IEX-1, `reference.py iex-g32`).
pub const GROUND: &str = "PR-IEX-1 G32";

/// One case alone, teacher forced: one step over the case, then one step per
/// given id. What the engine would have chosen is checked against its row,
/// returned, and fed to nothing. Returns 33 rows and the engine's 33 choices.
pub fn fed_run<F>(case: &Case, fed: &[u32], vocab: usize, mut step: F) -> Result<Rows, String>
where
    F: FnMut(&[u32]) -> Result<Answer, String>,
{
    if fed.len() != FED {
        return Err(format!(
            "case {}: {} fed ids, not {FED}",
            case.name,
            fed.len()
        ));
    }
    if let Some(id) = case.ids.iter().chain(fed).find(|id| **id as usize >= vocab) {
        return Err(format!(
            "case {}: id {id} is outside the vocabulary",
            case.name
        ));
    }
    let mut rows = Vec::with_capacity(ROWS * vocab);
    let mut chose = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let site = format!("case={}, row={row}", case.name);
        let next = match row {
            0 => case.ids.as_slice(),
            _ => &fed[row - 1..row],
        };
        let (logits, token) =
            step(next).map_err(|e| format!("the engine refused a step ({site}): {e}"))?;
        check_row(&logits, token, vocab, &site)?;
        rows.extend_from_slice(&logits);
        chose.push(token);
    }
    Ok((rows, chose))
}

/// The two cases of gate 7 stepped together: both are in every plan, each
/// on its own ids, each free-running on its own tokens. `step` gets the two
/// sequences' tokens in plan order and answers for both in the same order.
pub fn joint_run<F>(a: &Case, b: &Case, vocab: usize, mut step: F) -> Result<[Rows; 2], String>
where
    F: FnMut([&[u32]; 2]) -> Result<[Answer; 2], String>,
{
    let names = [a.name.as_str(), b.name.as_str()];
    if names != JOINT {
        return Err(format!(
            "the joint run is of {names:?}, not of the criterion's two cases {JOINT:?}"
        ));
    }
    let mut next = [a.ids.clone(), b.ids.clone()];
    let mut out = [
        (Vec::with_capacity(ROWS * vocab), Vec::with_capacity(FED)),
        (Vec::with_capacity(ROWS * vocab), Vec::with_capacity(FED)),
    ];
    for row in 0..ROWS {
        let answers = step([&next[0], &next[1]])
            .map_err(|e| format!("the engine refused a joint step (row={row}): {e}"))?;
        for (i, (logits, token)) in answers.into_iter().enumerate() {
            check_row(
                &logits,
                token,
                vocab,
                &format!("joint case={}, row={row}", names[i]),
            )?;
            out[i].0.extend_from_slice(&logits);
            if row < FED {
                out[i].1.push(token);
            }
            next[i] = vec![token];
        }
    }
    Ok(out)
}

/// The header of `<label>-ours.txt`. The first seven lines are the judge's
/// contract, in its order; the last four are ours, which the judge reads into
/// its header and compares with nothing.
pub struct Head<'a> {
    pub criterion: &'static Criterion,
    pub label: &'a str,
    pub weights_digest: &'a str,
    pub setting: &'a str,
    pub commit: &'a str,
    pub cases_sha256: &'a str,
    pub vocab: usize,
    pub arch: &'a str,
    pub ignored_prefixes: &'a [String],
    pub moe_path: &'a str,
    pub page_tokens: u32,
}

fn lower_hex(text: &str, lens: &[usize]) -> bool {
    lens.contains(&text.len())
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// One run of ours being written into its directory. The text file is
/// written last, by `finish`, and only when the run holds every case in
/// order and, unless it is a partial run, the two joint cases after them.
pub struct Run {
    criterion: &'static Criterion,
    dir: PathBuf,
    label: String,
    vocab: usize,
    partial: bool,
    text: String,
    cases: Vec<String>,
    solo_sha: Vec<(String, String)>,
    joint: Vec<String>,
}

impl Run {
    /// `partial` is the `--only` run: its text file is
    /// `<label>-ours.partial.txt`, which the judge cannot read as a run.
    pub fn new(dir: &Path, head: &Head, partial: bool) -> Result<Run, String> {
        if !SETTINGS.contains(&head.setting) {
            return Err(format!("unknown attention read (got={})", head.setting));
        }
        if !lower_hex(head.weights_digest, &[64]) {
            return Err(format!(
                "the weights digest is not 64 lowercase hex (got={})",
                head.weights_digest
            ));
        }
        if !lower_hex(head.commit, &[40, 64]) {
            return Err(format!(
                "the commit is not a full lowercase hex id (got={})",
                head.commit
            ));
        }
        for (what, v) in [
            ("label", head.label),
            ("arch", head.arch),
            ("moe_path", head.moe_path),
        ] {
            if v.is_empty() || v.contains(char::is_whitespace) {
                return Err(format!("the {what} is empty or holds a space (got={v:?})"));
            }
        }
        if let Some(bad) = head
            .ignored_prefixes
            .iter()
            .find(|p| p.is_empty() || p.starts_with('-') || p.contains(char::is_whitespace))
        {
            return Err(format!(
                "an ignored prefix is empty, starts with `-` or holds a space (got={bad:?})"
            ));
        }
        if !dir.is_dir() {
            return Err(format!("the out dir does not exist ({})", dir.display()));
        }
        let run = Run {
            criterion: head.criterion,
            dir: dir.to_path_buf(),
            label: head.label.to_string(),
            vocab: head.vocab,
            partial,
            text: String::new(),
            cases: Vec::new(),
            solo_sha: Vec::new(),
            joint: Vec::new(),
        };
        if run.text_path().exists() {
            return Err(format!(
                "the out dir already holds a run ({}); a run is written once",
                run.text_path().display()
            ));
        }
        let mut run = run;
        let t = &mut run.text;
        let _ = writeln!(t, "{} ours", head.criterion.name);
        let _ = writeln!(t, "checkpoint_label {}", head.label);
        let _ = writeln!(t, "weights_digest {}", head.weights_digest);
        let _ = writeln!(t, "setting {}", head.setting);
        let _ = writeln!(t, "commit {}", head.commit);
        let _ = writeln!(t, "cases_sha256 {}", head.cases_sha256);
        let _ = writeln!(t, "vocab {}", head.vocab);
        let _ = writeln!(t, "arch {}", head.arch);
        let prefixes = if head.ignored_prefixes.is_empty() {
            "none".to_string()
        } else {
            head.ignored_prefixes.join(" ")
        };
        let _ = writeln!(t, "ignored_prefixes {prefixes}");
        let _ = writeln!(t, "moe_path {}", head.moe_path);
        let _ = writeln!(t, "page_tokens {}", head.page_tokens);
        Ok(run)
    }

    pub fn text_path(&self) -> PathBuf {
        self.dir.join(if self.partial {
            format!("{}-ours.partial.txt", self.label)
        } else {
            format!("{}-ours.txt", self.label)
        })
    }

    fn rows_file(&self, name: &str, kind: &str, rows: &[f32]) -> Result<String, String> {
        if rows.len() != ROWS * self.vocab {
            return Err(format!(
                "case {name}: {} values, not {ROWS} rows of {}",
                rows.len(),
                self.vocab
            ));
        }
        let raw = le_bytes(rows);
        let path = self.dir.join(format!("{}-{name}.{kind}.f32", self.label));
        std::fs::write(&path, &raw).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok(sha256_hex(&raw))
    }

    /// A case alone: its 33 rows and the 32 ids ours fed. Each fed id must
    /// attain the maximum of the row it was chosen from.
    pub fn case(&mut self, name: &str, rows: &[f32], fed: &[u32]) -> Result<(), String> {
        let at = self.cases.len();
        let expect = if self.partial {
            self.criterion.cases.contains(&name) && at == 0
        } else {
            self.criterion.cases.get(at) == Some(&name)
        };
        if !expect || !self.joint.is_empty() {
            return Err(format!("case {name} is out of the judge's order"));
        }
        if fed.len() != FED {
            return Err(format!("case {name}: {} ids fed, not {FED}", fed.len()));
        }
        for (j, &t) in fed.iter().enumerate() {
            let row = rows
                .get(j * self.vocab..(j + 1) * self.vocab)
                .ok_or_else(|| format!("case {name}: no row {j}"))?;
            check_row(row, t, self.vocab, &format!("case={name}, row={j}"))?;
        }
        let sha = self.rows_file(name, "OURS", rows)?;
        let ids = fed.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
        let t = &mut self.text;
        let _ = writeln!(t, "case {name}");
        let _ = writeln!(t, "fed32 {ids}");
        let _ = writeln!(t, "OURS_sha256 {sha}");
        let _ = writeln!(t, "end");
        self.cases.push(name.to_string());
        self.solo_sha.push((name.to_string(), sha));
        Ok(())
    }

    /// One of the two cases of the joint run, after the solo cases, in `JOINT`'s
    /// order.
    pub fn joint(&mut self, name: &str, rows: &[f32]) -> Result<(), String> {
        if self.partial || self.cases.len() != self.criterion.cases.len() {
            return Err("a joint run is written after every case of a full run only".into());
        }
        if JOINT.get(self.joint.len()) != Some(&name) {
            return Err(format!("joint case {name} is out of the judge's order"));
        }
        let sha = self.rows_file(name, "JOINT", rows)?;
        let _ = writeln!(self.text, "joint {name} JOINT_sha256 {sha}");
        self.joint.push(name.to_string());
        Ok(())
    }

    /// Writes the text file; returns its path and whether each joint case is
    /// bit-identical to the same case alone (what gate 7 will read).
    pub fn finish(self) -> Result<(PathBuf, Vec<(String, bool)>), String> {
        let want = self.criterion.cases.len();
        if !self.partial && (self.cases.len() != want || self.joint.len() != JOINT.len()) {
            return Err(format!(
                "the run holds {} cases and {} joint cases, not {} and {}",
                self.cases.len(),
                self.joint.len(),
                want,
                JOINT.len()
            ));
        }
        if self.partial && self.cases.len() != 1 {
            return Err("a partial run holds exactly one case".into());
        }
        let path = self.text_path();
        std::fs::write(&path, self.text.as_bytes())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        let mut same = Vec::new();
        for name in &self.joint {
            let joint = std::fs::read(self.dir.join(format!("{}-{name}.JOINT.f32", self.label)))
                .map_err(|e| format!("cannot read back the joint file of {name}: {e}"))?;
            let solo = self
                .solo_sha
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, s)| s.as_str());
            same.push((name.clone(), solo == Some(sha256_hex(&joint).as_str())));
        }
        Ok((path, same))
    }
}
