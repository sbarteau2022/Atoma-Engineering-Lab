//! The reads of a recorded session: PR-MEM-2 stage A's events (packet DAG-4).
//!
//! Provenance: written in this repository (packet DAG-4). Reads the relay's
//! recorded request bodies once (this crate is at the edge, §3.2) into typed
//! sessions; the lookup arms in [`crate::mem2`] see only these.
//!
//! A *read* is a tool result of `file_read` (`file P ...`), `symbol_read`
//! (`symbol P::S ...`) or `seam_walk` (`seams of P::S ...`); a refused result
//! is not one. Its node is the file path `P`. Request `i` carries `N_i`, the
//! messages new since request `i - 1`; the history must grow by appending
//! (checked: a session whose messages are rewritten is refused by name).
//!
//! Work sessions (PR-MEM-2D, corpus c3) read and edit mostly through the
//! shell, which names no file in a typed way. With [`ShellReads`] a `shell`
//! call that ran (its result starts `exit_code=`) is a read of every file of
//! the pinned tree that its script names: each maximal run of path characters
//! in the script, less the clone root, that is a file at the pin. Under
//! [`ShellReads`] every read of a file at the pin, typed or shell, costs the
//! whole pinned file's ids and carries its text, so a file is the same item
//! however it was reached and whatever the command printed. A typed read of a
//! path outside the pin keeps the result's own cost and text. A path reached only through `cd`, a
//! glob or a variable is not seen; that is disclosed where it is used.
//!
//! The same pass also keeps where each call fell in the work cycle (packet
//! HELIX-0, PR-MEM-2E): its [`Act`], read from its tool and the words of its
//! script, and the step (user messages so far, less one) when its result was
//! read. That is the [`Track`]; a [`Session`] is unchanged by it.

use crate::corpus::{bad, json, read, Edge, Split};
use om_ir::OmError;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;

/// One tool call of a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallNode {
    /// The first file it read, if its result was a read.
    pub file: Option<u32>,
}

/// One read: a call's result that read a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadEv {
    pub call: u32,
    pub file: u32,
    /// Ids of the result text under the session's tokenizer.
    pub cost: u32,
    /// SHA-256 of the result text (same text, same item content).
    pub text_sha: [u8; 32],
    pub text: String,
    /// What the call returned, where `text` is not it: under [`ShellReads`]
    /// `text` is the pinned file, and the symbol and seams a typed result
    /// names are still read from the result.
    pub result: Option<String>,
}

impl ReadEv {
    /// The text the call returned.
    pub fn result(&self) -> &str {
        self.result.as_deref().unwrap_or(&self.text)
    }
}

/// One answered request's new messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Req {
    /// Calls whose results are in `N_i`, in order.
    pub calls: Vec<u32>,
    pub reads: Vec<ReadEv>,
    /// Calls known once `N_i` is read (every call of `N_1` to `N_i`).
    pub calls_known: u32,
    /// All new message text of `N_i`, joined by newlines.
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    pub name: String,
    pub split: Split,
    /// File paths, indexed by node id, in first-read order.
    pub files: Vec<String>,
    pub calls: Vec<CallNode>,
    pub reqs: Vec<Req>,
}

/// What a call was doing (PR-MEM-2E). The numbers are the places of the act
/// circle: inspect, change, check, review, and round to inspect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Act {
    Inspect = 0,
    Change = 1,
    Check = 2,
    Review = 3,
}

/// `cargo` followed by one of these is a check.
const CHECK_AFTER_CARGO: [&str; 5] = ["check", "build", "test", "clippy", "fmt"];
/// A script with one of these words changes something.
const CHANGE_WORDS: [&str; 11] = [
    "python",
    "python3",
    "perl",
    "apply_patch",
    "patch",
    "tee",
    "mv",
    "cp",
    "rm",
    "mkdir",
    "touch",
];
/// `git` followed by one of these changes the tree or the index.
const CHANGE_AFTER_GIT: [&str; 6] = ["apply", "checkout", "restore", "stash", "add", "commit"];
/// `git` followed by one of these reviews what was done.
const REVIEW_AFTER_GIT: [&str; 4] = ["diff", "status", "log", "show"];
/// A script with one of these words looks at something.
const INSPECT_WORDS: [&str; 9] = [
    "cat", "head", "tail", "grep", "rg", "ls", "find", "wc", "nl",
];

impl Act {
    /// The four acts in the order of the circle.
    pub const ALL: [Act; 4] = [Act::Inspect, Act::Change, Act::Check, Act::Review];

    pub fn name(self) -> &'static str {
        match self {
            Act::Inspect => "inspect",
            Act::Change => "change",
            Act::Check => "check",
            Act::Review => "review",
        }
    }

    /// The act of a call. `ran`: a shell call's result started `exit_code=`.
    /// The first rule that holds decides: `file_read`, `symbol_read` and
    /// `seam_walk` inspect; a shell call that ran checks, else changes, else
    /// reviews, else inspects, by the word lists of PR-MEM-2E, with the
    /// script cut into words at white space and at `; | & ( )` and "followed
    /// by" meaning the next word. Anything else has no act. It is a word
    /// rule: a script that edits and checks is a check, and one that only
    /// prints from Python is a change.
    pub fn of(tool: &str, script: &str, ran: bool) -> Option<Act> {
        match tool {
            "file_read" | "symbol_read" | "seam_walk" => return Some(Act::Inspect),
            "shell" if ran => {}
            _ => return None,
        }
        let words: Vec<&str> = script
            .split(|c: char| c.is_whitespace() || ";|&()".contains(c))
            .filter(|w| !w.is_empty())
            .collect();
        let has = |list: &[&str]| words.iter().any(|w| list.contains(w));
        // Some pair of neighbouring words is `first` and then a word `next` accepts.
        let then = |first: &dyn Fn(&str) -> bool, next: &dyn Fn(&str) -> bool| {
            words.windows(2).any(|w| first(w[0]) && next(w[1]))
        };
        let cargo = |w: &str| w == "cargo" || w.ends_with("/cargo");
        let (git, sed) = (|w: &str| w == "git", |w: &str| w == "sed");
        if then(&cargo, &|w| CHECK_AFTER_CARGO.contains(&w)) {
            return Some(Act::Check);
        }
        if has(&CHANGE_WORDS)
            || then(&sed, &|w| w.starts_with("-i"))
            || then(&git, &|w| CHANGE_AFTER_GIT.contains(&w))
        {
            return Some(Act::Change);
        }
        if then(&git, &|w| REVIEW_AFTER_GIT.contains(&w)) {
            return Some(Act::Review);
        }
        if has(&INSPECT_WORDS) || then(&sed, &|w| w.starts_with("-n")) {
            return Some(Act::Inspect);
        }
        None
    }
}

/// The cycle position of every request and call of one session, built in the
/// loader's one pass (PR-MEM-2E). Nothing in it looks ahead: what it holds for
/// request `i` is fixed once `N_i` is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Track {
    /// Per request `i`: user messages read once `N_i` is read, less one (0
    /// before any).
    pub step: Vec<u32>,
    /// Per request `i`: the act of the latest call with an act whose result
    /// is in `N_1` to `N_i`; `None` before the first.
    pub last_act: Vec<Option<Act>>,
    /// Per call `n`, numbered as [`Session::calls`]: the step ordinal when its
    /// result was read; `None` while it has none.
    pub at: Vec<Option<u32>>,
    /// Per call `n`: its act; `None` for a call with no act or no result.
    pub act: Vec<Option<Act>>,
    /// User messages read so far.
    users: u32,
    /// The act of the latest call with an act whose result was read.
    latest: Option<Act>,
    /// Per call: the act it has if its result shows it did not run, and if it
    /// did.
    would: Vec<[Option<Act>; 2]>,
}

impl Track {
    fn ordinal(&self) -> u32 {
        self.users.saturating_sub(1)
    }

    /// A user message was read.
    pub(crate) fn user(&mut self) {
        self.users = self.users.saturating_add(1);
    }

    /// A tool call was read; returns its number.
    pub(crate) fn call(&mut self, tool: &str, script: &str) -> u32 {
        let n = u32::try_from(self.at.len()).unwrap_or(u32::MAX);
        self.at.push(None);
        self.act.push(None);
        self.would
            .push([Act::of(tool, script, false), Act::of(tool, script, true)]);
        n
    }

    /// The tool message of call `call` was read. A number that names no call
    /// changes nothing.
    pub(crate) fn result(&mut self, call: u32, ran: bool) {
        let c = call as usize;
        let Some(would) = self.would.get(c) else {
            return;
        };
        let act = would[usize::from(ran)];
        self.at[c] = Some(self.ordinal());
        self.act[c] = act;
        if act.is_some() {
            self.latest = act;
        }
    }

    /// `N_i` is complete.
    pub(crate) fn end_request(&mut self) {
        self.step.push(self.ordinal());
        self.last_act.push(self.latest);
    }
}

/// What makes a shell call a read: the clone's root as the scripts write it,
/// the files of the pinned tree (path to blob id) and an export of that tree.
/// With it, every read's cost and text are the whole file's at the pin, so a
/// file costs the same however it was read.
pub struct ShellReads<'a> {
    pub root: &'a str,
    pub files: &'a BTreeMap<String, String>,
    pub tree: &'a Path,
    pub cache: RefCell<BTreeMap<String, PinFile>>,
}

/// How a refusal starts when the export is not the pin: a fault of the run,
/// never a reason to leave a session out.
pub const PIN_TREE_FAULT: &str = "pin-tree";

/// A pinned file: its id count under the session's tokenizer (at least 1),
/// its text and hash.
#[derive(Clone)]
pub struct PinFile {
    pub cost: u32,
    pub text_sha: [u8; 32],
    pub text: String,
}

impl ShellReads<'_> {
    /// The bytes of the pinned file at `path`, read from the export and
    /// checked against the blob id the pin's tree records (the repository's
    /// object format is SHA-256). `None` for a path outside the pin.
    fn pin_bytes(&self, path: &str) -> Result<Option<Vec<u8>>, OmError> {
        let Some(blob) = self.files.get(path) else {
            return Ok(None);
        };
        let p = self.tree.join(path);
        let bytes = std::fs::read(&p)
            .map_err(|e| bad(format!("{PIN_TREE_FAULT}: {} ({e})", p.display())))?;
        let mut framed = format!("blob {}\0", bytes.len()).into_bytes();
        framed.extend_from_slice(&bytes);
        let got: String = sha(&framed).iter().map(|b| format!("{b:02x}")).collect();
        if &got != blob {
            return Err(bad(format!(
                "{PIN_TREE_FAULT}: {} is not the pinned file (blob {got}, the pin has {blob})",
                p.display()
            )));
        }
        Ok(Some(bytes))
    }

    /// The pinned file at `path` as an item: its ids, hash and text.
    fn pin_file(&self, edge: &Edge, path: &str) -> Result<Option<PinFile>, OmError> {
        if let Some(f) = self.cache.borrow().get(path) {
            return Ok(Some(f.clone()));
        }
        let Some(bytes) = self.pin_bytes(path)? else {
            return Ok(None);
        };
        let cost = u32::try_from(edge.program.ingress(&bytes)?.ids.len().max(1))
            .map_err(|_| bad("cost".into()))?;
        let f = PinFile {
            cost,
            text_sha: sha(&bytes),
            text: String::from_utf8_lossy(&bytes).into_owned(),
        };
        self.cache.borrow_mut().insert(path.to_string(), f.clone());
        Ok(Some(f))
    }
}

/// The files of the pinned tree a script names, in first-named order.
pub fn shell_paths(script: &str, sh: &ShellReads<'_>) -> Vec<String> {
    let root = sh.root.trim_end_matches('/');
    let mut out: Vec<String> = Vec::new();
    let path_char = |c: char| c.is_ascii_alphanumeric() || "_./-".contains(c);
    for word in script.split(|c: char| !path_char(c)) {
        let mut w = word;
        if let Some(rest) = w.strip_prefix(root) {
            w = rest.trim_start_matches('/');
        }
        while let Some(rest) = w.strip_prefix("./") {
            w = rest;
        }
        if sh.files.contains_key(w) && !out.iter().any(|o| o == w) {
            out.push(w.to_string());
        }
    }
    out
}

/// The path a read result names, or `None` if the result is not a read.
pub fn read_path(tool: &str, content: &str) -> Option<String> {
    let rest = match tool {
        "file_read" => content.strip_prefix("file ")?,
        "symbol_read" => content.strip_prefix("symbol ")?,
        "seam_walk" => content.strip_prefix("seams of ")?,
        _ => return None,
    };
    let word = rest.split([' ', '\n']).next()?;
    let path = match word.find("::") {
        Some(k) => &word[..k],
        None => word,
    };
    (!path.is_empty()).then(|| path.to_string())
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

/// The text of a message's `content`, as the relay recorded it.
fn content_text(m: &serde_json::Value) -> String {
    match &m["content"] {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Read one session folder (`record/exchanges/*.request.json`), with shell
/// calls read as [`ShellReads`] says when given, and the session's [`Track`]
/// from the same pass. A shell call's script is read for its act whether or
/// not `shell` is given; its paths are read only when it is. (Before packet
/// HELIX-0 this was `load_session_with`, which returned the session alone; its
/// one caller, `mem2::load_split_tracked`, takes the pair.)
#[allow(clippy::too_many_lines)]
pub fn load_session_tracked(
    edge: &Edge,
    dir: &Path,
    name: &str,
    split: Split,
    shell: Option<&ShellReads<'_>>,
) -> Result<(Session, Track), OmError> {
    let ex = dir.join("record").join("exchanges");
    let mut seqs: Vec<String> = std::fs::read_dir(&ex)
        .map_err(|e| OmError::Refused(format!("om-reuse: {} ({e})", ex.display())))?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|f| f.strip_suffix(".request.json").map(str::to_string))
        .collect();
    seqs.sort();
    // The same filter as the corpus: an exchange the upstream refused has no
    // reply and is not a request the engine would serve.
    let mut bodies = Vec::new();
    for q in &seqs {
        let Ok(resp) = read(&ex.join(format!("{q}.response.body"))) else {
            continue;
        };
        let Ok(r) = serde_json::from_slice::<serde_json::Value>(&resp) else {
            continue;
        };
        if r["choices"][0]["message"].is_null() {
            continue;
        }
        let p = ex.join(format!("{q}.request.json"));
        bodies.push(json(&read(&p)?, &p)?);
    }
    if bodies.is_empty() {
        return Err(bad(format!("{} holds no answered exchange", ex.display())));
    }
    let mut files: Vec<String> = Vec::new();
    let mut file_ix: BTreeMap<String, u32> = BTreeMap::new();
    let mut calls: Vec<CallNode> = Vec::new();
    let mut call_ix: BTreeMap<String, (u32, String, String)> = BTreeMap::new();
    let mut reqs = Vec::new();
    let mut track = Track::default();
    let mut prev: Vec<serde_json::Value> = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        let msgs = body["messages"]
            .as_array()
            .ok_or_else(|| bad(format!("{name}: request {i} has no messages")))?;
        if msgs.len() < prev.len() || msgs[..prev.len()] != prev[..] {
            return Err(bad(format!(
                "{name}: request {i} rewrites earlier messages; reads need an appending history"
            )));
        }
        let mut req = Req {
            calls: Vec::new(),
            reads: Vec::new(),
            calls_known: 0,
            text: String::new(),
        };
        for m in &msgs[prev.len()..] {
            let text = content_text(m);
            if !req.text.is_empty() {
                req.text.push('\n');
            }
            req.text.push_str(&text);
            match m["role"].as_str() {
                Some("user") => track.user(),
                Some("assistant") => {
                    for c in m["tool_calls"].as_array().map_or(&[][..], |v| v) {
                        let id = c["id"].as_str().unwrap_or("").to_string();
                        let tool = c["function"]["name"].as_str().unwrap_or("").to_string();
                        let n = u32::try_from(calls.len()).map_err(|_| bad("calls".into()))?;
                        calls.push(CallNode { file: None });
                        // The script is used for paths only under `shell` (below);
                        // the track reads its words either way.
                        let script = match tool.as_str() {
                            "shell" => c["function"]["arguments"]
                                .as_str()
                                .and_then(|a| serde_json::from_str::<serde_json::Value>(a).ok())
                                .and_then(|a| a["script"].as_str().map(str::to_string))
                                .unwrap_or_default(),
                            _ => String::new(),
                        };
                        if track.call(&tool, &script) != n {
                            return Err(bad(format!("{name}: the track lost count of the calls")));
                        }
                        if call_ix.insert(id.clone(), (n, tool, script)).is_some() {
                            return Err(bad(format!("{name}: tool call id {id} repeats")));
                        }
                    }
                }
                Some("tool") => {
                    let id = m["tool_call_id"].as_str().unwrap_or("");
                    let (c, tool, script) = call_ix
                        .get(id)
                        .cloned()
                        .ok_or_else(|| bad(format!("{name}: result for unknown call {id}")))?;
                    req.calls.push(c);
                    track.result(c, tool == "shell" && text.starts_with("exit_code="));
                    let paths: Vec<String> = match (read_path(&tool, &text), shell) {
                        (Some(path), _) => vec![path],
                        (None, Some(sh)) if tool == "shell" && text.starts_with("exit_code=") => {
                            shell_paths(&script, sh)
                        }
                        _ => Vec::new(),
                    };
                    if !paths.is_empty() {
                        let ids = edge.program.ingress(text.as_bytes())?.ids.len();
                        let cost = u32::try_from((ids / paths.len()).max(1))
                            .map_err(|_| bad("cost".into()))?;
                        let result = PinFile {
                            cost,
                            text_sha: sha(text.as_bytes()),
                            text: text.clone(),
                        };
                        for path in paths {
                            // Under shell reads a file is the pinned file; a path
                            // outside the pin keeps the result's own cost and text.
                            let pinned = match shell {
                                Some(sh) => sh.pin_file(edge, &path)?,
                                None => None,
                            };
                            let returned = pinned.is_some().then(|| text.clone());
                            let item = pinned.unwrap_or(result.clone());
                            let f = match file_ix.get(&path) {
                                Some(&f) => f,
                                None => {
                                    let f = u32::try_from(files.len())
                                        .map_err(|_| bad("files".into()))?;
                                    files.push(path.clone());
                                    file_ix.insert(path, f);
                                    f
                                }
                            };
                            // A call's node names the first file it read.
                            calls[c as usize].file.get_or_insert(f);
                            req.reads.push(ReadEv {
                                call: c,
                                file: f,
                                cost: item.cost,
                                text_sha: item.text_sha,
                                text: item.text,
                                result: returned,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        req.calls_known = u32::try_from(calls.len()).map_err(|_| bad("calls".into()))?;
        prev = msgs.clone();
        reqs.push(req);
        track.end_request();
    }
    if track.at.len() != calls.len()
        || track.act.len() != calls.len()
        || track.step.len() != reqs.len()
        || track.last_act.len() != reqs.len()
    {
        return Err(bad(format!("{name}: the track does not fit the session")));
    }
    Ok((
        Session {
            name: name.to_string(),
            split,
            files,
            calls,
            reqs,
        },
        track,
    ))
}

#[cfg(test)]
mod tests {
    use super::{read_path, shell_paths, ShellReads};
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::path::Path;

    #[test]
    fn a_script_names_the_pinned_files_it_spells_and_nothing_else() {
        let files: BTreeMap<String, String> =
            ["crates/a/src/lib.rs", "crates/a/tests/t.rs", "Cargo.toml"]
                .iter()
                .map(|s| ((*s).to_string(), String::new()))
                .collect();
        let sh = ShellReads {
            root: "/c3/repo",
            files: &files,
            tree: Path::new("/nonexistent"),
            cache: RefCell::new(BTreeMap::new()),
        };
        let script = "cd /c3/repo && sed -n '1,9p' crates/a/src/lib.rs; grep -n x /c3/repo/crates/a/tests/t.rs \\
            ./crates/a/src/lib.rs crates/a/src/new.rs crates/a/src/*.rs; python3 - <<'PY'\np='crates/a/tests/t.rs'\nPY\ncat Cargo.toml.bak";
        assert_eq!(
            shell_paths(script, &sh),
            ["crates/a/src/lib.rs", "crates/a/tests/t.rs"]
        );
        // A path under another root, or only a directory, is not a read.
        assert!(shell_paths("cat /tmp/crates/a/src/lib.rsx; ls crates/a/src/", &sh).is_empty());
        assert_eq!(shell_paths("cat /c3/repo/Cargo.toml", &sh), ["Cargo.toml"]);
    }

    #[test]
    fn a_pinned_file_is_the_exports_only_when_its_blob_id_is_the_pins() {
        use sha2::{Digest, Sha256};
        let dir = std::env::temp_dir().join(format!("om-reuse-pin-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::write(dir.join("a/x.rs"), b"fn x() {}\n").unwrap();
        std::fs::write(dir.join("a/y.rs"), b"changed\n").unwrap();
        let blob = |bytes: &[u8]| -> String {
            let mut h = Sha256::new();
            h.update(format!("blob {}\0", bytes.len()));
            h.update(bytes);
            h.finalize().iter().map(|b| format!("{b:02x}")).collect()
        };
        let files: BTreeMap<String, String> = [
            ("a/x.rs", blob(b"fn x() {}\n")),
            ("a/y.rs", blob(b"as pinned\n")),
            ("a/gone.rs", blob(b"")),
        ]
        .into_iter()
        .map(|(p, b)| (p.to_string(), b))
        .collect();
        let sh = ShellReads {
            root: "/c3/repo",
            files: &files,
            tree: &dir,
            cache: RefCell::new(BTreeMap::new()),
        };
        assert_eq!(sh.pin_bytes("a/x.rs").unwrap().unwrap(), b"fn x() {}\n");
        assert!(
            sh.pin_bytes("a/new.rs").unwrap().is_none(),
            "outside the pin"
        );
        for wrong in ["a/y.rs", "a/gone.rs"] {
            let e = format!("{:?}", sh.pin_bytes(wrong).unwrap_err());
            assert!(e.contains(super::PIN_TREE_FAULT), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_call_has_the_act_its_tool_and_words_give() {
        use super::Act;
        for tool in ["file_read", "symbol_read", "seam_walk"] {
            assert_eq!(Act::of(tool, "", false), Some(Act::Inspect), "{tool}");
        }
        let ran = |script: &str| Act::of("shell", script, true);
        // Each list, one word at a time.
        for next in ["check", "build", "test", "clippy", "fmt"] {
            assert_eq!(
                ran(&format!("cargo {next} -p x")),
                Some(Act::Check),
                "{next}"
            );
        }
        assert_eq!(ran("/root/.cargo/bin/cargo test"), Some(Act::Check));
        for w in [
            "python",
            "python3",
            "perl",
            "apply_patch",
            "patch",
            "tee",
            "mv",
            "cp",
            "rm",
            "mkdir",
            "touch",
        ] {
            assert_eq!(ran(&format!("{w} a b")), Some(Act::Change), "{w}");
        }
        for next in ["apply", "checkout", "restore", "stash", "add", "commit"] {
            assert_eq!(ran(&format!("git {next} x")), Some(Act::Change), "{next}");
        }
        for next in ["diff", "status", "log", "show"] {
            assert_eq!(ran(&format!("git {next}")), Some(Act::Review), "{next}");
        }
        for w in [
            "cat", "head", "tail", "grep", "rg", "ls", "find", "wc", "nl",
        ] {
            assert_eq!(ran(&format!("{w} a")), Some(Act::Inspect), "{w}");
        }
        // The order of the rules: check, then change, then review, then inspect.
        assert_eq!(ran("cargo check 2>&1 | tail -5"), Some(Act::Check));
        assert_eq!(ran("python3 fix.py && cargo test"), Some(Act::Check));
        assert_eq!(ran("python3 fix.py; git diff"), Some(Act::Change));
        assert_eq!(ran("git diff | head -40"), Some(Act::Review));
        assert_eq!(ran("sed -n '1,9p' a.rs"), Some(Act::Inspect));
        assert_eq!(ran("sed -i 's/a/b/' a.rs"), Some(Act::Change));
        assert_eq!(ran("sed -i.bak 's/a/b/' a.rs"), Some(Act::Change));
        // Words are cut at `; | & ( )`, and a word is the whole word.
        assert_eq!(ran("(cd x&&cargo test)"), Some(Act::Check));
        assert_eq!(ran("echo cargo; echo test"), None);
        assert_eq!(ran("cargo run"), None);
        assert_eq!(ran("catalog headless"), None);
        assert_eq!(ran("sed 's/a/b/' a.rs"), None);
        assert_eq!(ran("git"), None);
        assert_eq!(ran(""), None);
        // A shell call that did not run, and a tool that is no part of the cycle.
        assert_eq!(Act::of("shell", "cargo test", false), None);
        assert_eq!(Act::of("yield_turn", "", false), None);
        assert_eq!(Act::of("finish", "cargo test", true), None);
        assert_eq!(Act::ALL.map(|a| a as u8), [0, 1, 2, 3]);
        assert_eq!(
            Act::ALL.map(Act::name),
            ["inspect", "change", "check", "review"]
        );
    }

    #[test]
    fn a_track_reads_step_and_latest_act_from_the_prefix() {
        use super::{Act, Track};
        let mut t = Track::default();
        // Request 0: a system message only (no user message yet), one read.
        let c0 = t.call("file_read", "");
        t.result(c0, false);
        t.end_request();
        assert_eq!((t.step[0], t.last_act[0]), (0, Some(Act::Inspect)));
        // Request 1: the first user message, a check, and a call still unanswered.
        t.user();
        let c1 = t.call("shell", "cargo test");
        t.result(c1, true);
        let c2 = t.call("shell", "git diff");
        t.end_request();
        assert_eq!((c0, c1, c2), (0, 1, 2));
        assert_eq!((t.step[1], t.last_act[1]), (0, Some(Act::Check)));
        assert_eq!(t.at, [Some(0), Some(0), None]);
        assert_eq!(t.act, [Some(Act::Inspect), Some(Act::Check), None]);
        let before = (t.step.clone(), t.last_act.clone());
        // Request 2: a second user message, then the review's result arrives.
        t.user();
        t.result(c2, true);
        // A shell call that did not run and one with no act leave the latest act alone.
        let c3 = t.call("shell", "cargo test");
        t.result(c3, false);
        let c4 = t.call("shell", "echo done");
        t.result(c4, true);
        t.end_request();
        assert_eq!((t.step[2], t.last_act[2]), (1, Some(Act::Review)));
        assert_eq!(t.at[2], Some(1), "the step when the result was read");
        assert_eq!((t.at[3], t.act[3]), (Some(1), None));
        assert_eq!((t.at[4], t.act[4]), (Some(1), None));
        // What was fixed for requests 0 and 1 did not move.
        assert_eq!(
            (&t.step[..2], &t.last_act[..2]),
            (&before.0[..], &before.1[..])
        );
        // A later user message does not move a call already answered.
        t.user();
        t.end_request();
        assert_eq!(t.at[2], Some(1));
        assert_eq!(t.step[3], 2);
        // A result for a call that was never made changes nothing.
        let snapshot = t.clone();
        t.result(99, true);
        assert_eq!(t, snapshot);
    }

    #[test]
    fn a_read_names_its_file() {
        assert_eq!(
            read_path("file_read", "file a/b.rs lines 1..=3 of 3 (x)").as_deref(),
            Some("a/b.rs")
        );
        assert_eq!(
            read_path("symbol_read", "symbol a/b.rs::S bytes 1..2").as_deref(),
            Some("a/b.rs")
        );
        assert_eq!(
            read_path("seam_walk", "seams of a/b.rs::S (graph)").as_deref(),
            Some("a/b.rs")
        );
        assert_eq!(read_path("file_read", "refused: no such file"), None);
        assert_eq!(read_path("shell", "file a/b.rs"), None);
    }
}
