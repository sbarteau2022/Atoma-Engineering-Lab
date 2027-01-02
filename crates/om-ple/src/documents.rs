//! `read_document`: the document readers of `readers/om_read`, run beside the
//! harness on a file of the task container.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-27).
//! No source file is carried. The readers are packet READ-1's.
//!
//! The reader is a program of its own with nothing of the harness's
//! environment, so a file that breaks it breaks only the call. What it gives
//! is taken in only up to [`MOST_TAKEN`].

use crate::givens::{self, Claim};
use om_json::Node;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const READ_WALL: Duration = Duration::from_secs(180);
/// The most that is taken into the harness of what one run of the readers
/// printed, and of the pictures it made. A small file can make far more.
pub const MOST_TAKEN: u64 = 32 << 20;
/// How much of the end of the readers' error text is looked at.
const ERROR_TAIL: u64 = 4096;
/// Opened up, a small file can fill the machine it is read on.
const START: &str = "import resource; resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30)); import sys; sys.path.insert(0, sys.argv.pop(1)); from om_read.__main__ import main; sys.exit(main())";

/// Where the readers are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Readers {
    pub python: PathBuf,
    /// The folder that holds `om_read`.
    pub folder: PathBuf,
}

/// Review leads only. They carry no certification or execution authority.
#[derive(Clone, Debug)]
pub struct Limit {
    /// Stable across survey order, retired by a source revision.
    pub key: String,
    pub document: String,
    pub place: String,
    pub rule: String,
    pub text: String,
    pub quote: String,
}

impl Limit {
    pub fn render(&self) -> String {
        format!(
            "{} {} from {:?} [{} {}] in {:?}",
            self.key, self.rule, self.quote, self.document, self.place, self.text
        )
    }
}

pub struct Survey {
    pub claims: Vec<Claim>,
    pub limits: Vec<Limit>,
}

/// A document as text, and the pictures made of what has no text.
pub struct Reading {
    pub text: String,
    /// Why the reader could not open the document at all, in its own words.
    pub broken: Option<String>,
    /// The rows of its tables, as [`rows`] gives them.
    pub rows: String,
    pub pictures: Vec<(String, Vec<u8>)>,
    /// The files an archive holds, by the names it gives them; none for a
    /// document that is no archive.
    pub members: Vec<String>,
}

/// What a survey of the task's instructions may take: it reads every file.
pub const SURVEY_WALL: Duration = Duration::from_secs(600);

impl Readers {
    /// Runs the readers in `dir` with `args` and gives what they printed.
    /// `what` names the file they read, for a refusal.
    fn run(
        &self,
        what: &str,
        dir: &Path,
        args: &[&std::ffi::OsStr],
        ends: Instant,
    ) -> Result<(Node, Vec<u8>), String> {
        let (out, err) = (dir.join("out.json"), dir.join("err.txt"));
        let mut child = Command::new(&self.python)
            .args(["-I", "-c", START])
            .arg(&self.folder)
            .args(args)
            .env_clear()
            .env("HOME", dir)
            .env("MPLCONFIGDIR", dir)
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(std::fs::File::create(&out).map_err(io)?)
            .stderr(std::fs::File::create(&err).map_err(io)?)
            .spawn()
            .map_err(io)?;
        let status = loop {
            match child.try_wait().map_err(io)? {
                Some(status) => break status,
                None if Instant::now() >= ends => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("the document reader reached its deadline".to_string());
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        };
        if std::fs::metadata(&out).map_err(io)?.len() > MOST_TAKEN {
            return Err(too_much(what));
        }
        let json = std::fs::read(&out).map_err(io)?;
        let node = om_json::parse(&json).map_err(|_| {
            let said = tail(&err).unwrap_or_default();
            let said = String::from_utf8_lossy(&said).into_owned();
            format!(
                "the reader failed ({status}): {}",
                said.lines().last().unwrap_or("it said nothing")
            )
        })?;
        Ok((node, json))
    }

    /// Only the bytes passed by the caller reach the trusted helper.
    pub(crate) fn inspect(
        &self,
        dir: &Path,
        name: &str,
        bytes: &[u8],
        mode: &str,
        ends: Instant,
    ) -> Result<String, String> {
        std::fs::create_dir_all(dir).map_err(io)?;
        let file = dir.join(format!("in-{name}"));
        std::fs::write(&file, bytes).map_err(io)?;
        let (result, _) = self.run(
            name,
            dir,
            &[file.as_os_str(), mode.as_ref()],
            ends.min(Instant::now() + READ_WALL),
        )?;
        result
            .get("text")
            .and_then(|v| v.value.as_str())
            .map(str::to_owned)
            .ok_or_else(|| {
                result
                    .get("broken")
                    .and_then(|v| v.value.as_str())
                    .unwrap_or("reader returned no text")
                    .to_string()
            })
    }

    /// Reads `bytes`, a file called `name`, in the empty folder `dir`.
    pub fn read(
        &self,
        dir: &Path,
        name: &str,
        bytes: &[u8],
        deadline: Instant,
    ) -> Result<Reading, String> {
        let (input, shown) = (dir.join("in"), dir.join("pictures"));
        std::fs::create_dir_all(&input).map_err(io)?;
        std::fs::create_dir_all(&shown).map_err(io)?;
        let file = input.join(name);
        std::fs::write(&file, bytes).map_err(io)?;
        let args = [file.as_os_str(), "--render-dir".as_ref(), shown.as_os_str()];
        let ends = deadline.min(Instant::now() + READ_WALL);
        let (node, json) = self.run(name, dir, &args, ends)?;
        let mut pictures = Vec::new();
        let mut names: Vec<PathBuf> = std::fs::read_dir(&shown)
            .map_err(io)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .collect();
        names.sort();
        let mut size = 0u64;
        for path in &names {
            size = size.saturating_add(std::fs::metadata(path).map_err(io)?.len());
        }
        if size > MOST_TAKEN {
            return Err(too_much(name));
        }
        for path in names {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            pictures.push((name.into_owned(), std::fs::read(&path).map_err(io)?));
        }
        Ok(Reading {
            text: render(&node, &json),
            broken: node
                .get("broken")
                .and_then(|m| m.value.as_str())
                .map(str::to_string),
            rows: rows(&node),
            pictures,
            members: members(&node),
        })
    }

    /// Every value of the data file `bytes`, called `name`, under a name of
    /// its own, worked in the empty folder `dir`.
    pub fn values(
        &self,
        dir: &Path,
        name: &str,
        bytes: &[u8],
        deadline: Instant,
        trace: bool,
    ) -> Result<Vec<(String, String)>, String> {
        std::fs::create_dir_all(dir).map_err(io)?;
        let file = dir.join(format!("in-{name}"));
        std::fs::write(&file, bytes).map_err(io)?;
        let args = [
            file.as_os_str(),
            if trace { "--trace" } else { "--values" }.as_ref(),
        ];
        let ends = deadline.min(Instant::now() + READ_WALL);
        let (node, _) = self.run(name, dir, &args, ends)?;
        if let Some(why) = node.get("broken").and_then(|m| m.value.as_str()) {
            return Err(why.to_string());
        }
        let values = node.get("values").and_then(|m| m.value.as_object());
        let values = values.ok_or("the reader gave no values")?;
        Ok(values
            .iter()
            .filter_map(|m| Some((m.key.to_string(), m.value.as_str()?.to_string())))
            .collect())
    }

    /// What the task's instructions `brief` state, each beside what `files`
    /// (path and bytes) state of it, worked in the empty folder `dir`.
    pub fn survey(
        &self,
        dir: &Path,
        brief: &str,
        files: &[(String, Vec<u8>)],
        deadline: Instant,
    ) -> Result<Survey, String> {
        let input = dir.join("in");
        std::fs::create_dir_all(&input).map_err(io)?;
        let said = input.join("brief.md");
        std::fs::write(&said, brief).map_err(io)?;
        // Two folders may hold a file of one name: a number tells them apart.
        let mut names = BTreeMap::new();
        for (n, (path, bytes)) in files.iter().enumerate() {
            let name = format!("{n}_{}", path.rsplit('/').next().unwrap_or(path));
            std::fs::write(input.join(&name), bytes).map_err(io)?;
            names.insert(name, path.clone());
        }
        let against: Vec<PathBuf> = names.keys().map(|n| input.join(n)).collect();
        let mut args = vec![said.as_os_str(), "--against".as_ref()];
        args.extend(against.iter().map(|p| p.as_os_str()));
        let ends = deadline.min(Instant::now() + SURVEY_WALL);
        let largest = files.iter().max_by_key(|(_, bytes)| bytes.len());
        let what = format!(
            "the survey of {} files, the largest {}",
            files.len(),
            largest.map_or("none", |(path, _)| path)
        );
        let (node, json) = self.run(&what, dir, &args, ends)?;
        let path = |name: &str| names.get(name).cloned().unwrap_or(name.to_string());
        // Hash each contributing file once. A changed revision note matters
        // even when the numeric line and its location have not changed.
        let mut digests = BTreeMap::new();
        let mut seen = std::collections::BTreeSet::new();
        let limits = node
            .get("limits")
            .and_then(|m| m.value.as_array())
            .unwrap_or_default()
            .iter()
            .take(96)
            .filter_map(|item| {
                let get = |key: &str| item.get(key)?.value.as_str();
                let document = match get("document")? {
                    "brief.md" => givens::BRIEF.to_owned(),
                    key => names.get(key)?.clone(),
                };
                let (text, quote, rule) = (get("text")?, get("quote")?, get("rule")?);
                if quote.is_empty() || !text.contains(quote) || !crate::quantity::candidate(rule) {
                    return None;
                }
                let bytes = if document == givens::BRIEF {
                    brief.as_bytes()
                } else {
                    files
                        .iter()
                        .find(|(path, _)| path == &document)?
                        .1
                        .as_slice()
                };
                let digest = digests
                    .entry(document.clone())
                    .or_insert_with(|| om_harness::sha256(bytes));
                let location = place(item, &json);
                let mut identity = Vec::from(digest.0);
                for part in [document.as_str(), &location, text, quote, rule] {
                    identity.extend_from_slice(&(part.len() as u64).to_le_bytes());
                    identity.extend_from_slice(part.as_bytes());
                }
                let key = format!("L-{}", &om_harness::sha256(&identity).to_string()[..24]);
                if !seen.insert(key.clone()) {
                    return None;
                }
                Some(Limit {
                    key,
                    document,
                    place: location,
                    text: text.to_owned(),
                    quote: quote.to_owned(),
                    rule: rule.to_owned(),
                })
            })
            .collect();
        Ok(Survey {
            claims: givens::claims(&node, &json, path),
            limits,
        })
    }
}

fn too_much(what: &str) -> String {
    format!("{what}: the document reader gave more than 32 MiB, which is not taken in. Read a part of it instead: read_file gives the lines asked for of a text file, and a program run with bash can write a part of any file to a smaller one.")
}

/// The last [`ERROR_TAIL`] bytes of the file at `path`.
fn tail(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    let from = file.metadata()?.len().saturating_sub(ERROR_TAIL);
    file.seek(SeekFrom::Start(from))?;
    let mut out = Vec::new();
    file.take(ERROR_TAIL).read_to_end(&mut out)?;
    Ok(out)
}

fn io(e: std::io::Error) -> String {
    format!("the reader could not be run: {e}")
}

/// The place of a line or value: `{"page": 3, "line": 2}` as `page=3 line=2`.
pub fn place(node: &Node, json: &[u8]) -> String {
    let members = node.get("place").and_then(|m| m.value.as_object());
    members
        .unwrap_or(&[])
        .iter()
        // Where on the page a line stands is in the JSON, not needed here.
        .filter(|m| m.key != "bbox")
        .map(|m| {
            let raw = String::from_utf8_lossy(m.value.bytes(json)).into_owned();
            let value = m.value.as_str().map_or(raw, str::to_string);
            format!("{}={}", m.key, value.replace(['\n', ' '], ""))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The names of the files an archive holds: the place of each of its lines.
fn members(node: &Node) -> Vec<String> {
    let lines = node.get("lines").and_then(|m| m.value.as_array());
    let name = |line: &Node| {
        let place = line.get("place")?;
        Some(place.value.get("member")?.value.as_str()?.to_string())
    };
    lines.unwrap_or(&[]).iter().filter_map(name).collect()
}

/// Every row of the tables of a reading, twice: as it stands, and with the
/// heading of its column before each cell, as the survey shows it. Without
/// these only single cells could be quoted.
fn rows(node: &Node) -> String {
    let rows = node.get("rows").and_then(|m| m.value.as_array());
    let mut out = String::new();
    for row in rows.unwrap_or(&[]) {
        for key in ["text", "shown"] {
            let line = row.get(key).and_then(|m| m.value.as_str());
            let _ = writeln!(out, "{}", line.unwrap_or(""));
        }
    }
    out
}

/// The reading as lines: what could not be read first, then every line or
/// cell with its place.
fn render(node: &Node, json: &[u8]) -> String {
    let list = |key: &str| {
        node.get(key)
            .and_then(|m| m.value.as_array())
            .unwrap_or(&[])
    };
    let word = |n: &Node, key: &str| {
        n.get(key)
            .and_then(|m| m.value.as_str())
            .unwrap_or("")
            .to_string()
    };
    let place = |n: &Node| place(n, json);
    let mut out = format!(
        "format={} sha256={}\n",
        word(node, "format"),
        word(node, "sha256")
    );
    for hint in list("revision_hints") {
        let _ = writeln!(
            out,
            "revision: {} ({})",
            word(hint, "text"),
            word(hint, "where")
        );
    }
    for gap in list("unread") {
        let _ = writeln!(out, "NOT READ: {}: {}", place(gap), word(gap, "reason"));
    }
    for line in list("lines") {
        let _ = writeln!(out, "{}\t{}", place(line), word(line, "text"));
    }
    for fact in list("facts") {
        let kind = word(fact, "kind");
        // A quantity of a document with lines stands in one of them already.
        if !list("lines").is_empty() && ["quantity", "reference", "range"].contains(&kind.as_str())
        {
            continue;
        }
        let more = fact.get("extra").map_or("", |m| {
            std::str::from_utf8(m.value.bytes(json)).unwrap_or("")
        });
        let more = if more == "{}" { "" } else { more };
        let line = format!(
            "{}\t{kind}: {} {} {}",
            place(fact),
            word(fact, "value"),
            word(fact, "unit"),
            more.split_whitespace().collect::<Vec<_>>().join(" ")
        );
        let _ = writeln!(out, "{}", line.trim_end());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::givens::quoted_in;

    /// The readers give a sheet cell by cell; who quotes it quotes a row.
    #[test]
    fn a_row_of_a_table_can_be_quoted_with_its_headings_and_without() {
        let json = br#"{"rows":[
            {"text":"Gravel | m3 | 31.0","shown":"Item=Gravel | per=m3 | USD=31.0  (above the table: 2026)"},
            {"text":"Sand | t | 17.5","shown":"Item=Sand | per=t | USD=17.5"}]}"#;
        let rows = rows(&om_json::parse(json).unwrap());
        for quote in ["Gravel | m3 | 31.0", "per=m3 | USD=31.0", "Sand  t 17.5"] {
            assert!(quoted_in(&rows, quote), "{quote}\n{rows}");
        }
        assert!(!quoted_in(&rows, "Gravel | m3 | 17.5"), "{rows}");
    }

    #[test]
    fn a_fact_that_stands_in_a_line_is_not_said_twice() {
        let shown = |json: &str| render(&om_json::parse(json.as_bytes()).unwrap(), json.as_bytes());
        let facts = r#""facts":[
            {"kind":"quantity","value":"3","unit":"m","extra":{}},
            {"kind":"heading","value":"H","unit":"","extra":{"a": 1}}]"#;
        let with = shown(&format!(r#"{{"lines":[{{"text":"3 m"}}],{facts}}}"#));
        assert!(!with.contains("quantity"), "{with}");
        assert!(with.contains("heading: H  {\"a\": 1}\n"), "{with}");
        let without = shown(&format!("{{{facts}}}"));
        assert!(without.contains("quantity: 3 m\n"), "{without}");
    }

    #[test]
    fn the_end_of_the_error_text_is_read() {
        let path = std::env::temp_dir().join(format!("om-ple-tail-{}", std::process::id()));
        let mut said = vec![b'a'; ERROR_TAIL as usize];
        said.extend(b"end");
        std::fs::write(&path, &said).unwrap();
        assert_eq!(tail(&path).unwrap(), said[3..]);
        std::fs::remove_file(path).unwrap();
    }

    /// Runs a reader that is a shell script, and reads a file with it.
    fn read_with(script: &str, wall: Duration) -> Result<Reading, String> {
        use std::os::unix::fs::PermissionsExt;
        let stand = crate::stand::desk("x");
        let python = stand.folder.join("reader.sh");
        std::fs::write(&python, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let readers = Readers {
            python,
            folder: stand.folder.clone(),
        };
        let dir = stand.folder.join("read");
        readers.read(&dir, "a.txt", b"x", Instant::now() + wall)
    }

    #[test]
    fn what_a_reader_makes_is_taken_up_to_the_bound() {
        let wall = Duration::from_secs(60);
        // $7 is the folder for pictures.
        let most = MOST_TAKEN;
        let got = read_with(
            &format!(r#"truncate -s {most} "$7/p.png"; echo '{{}}'"#),
            wall,
        );
        assert_eq!(got.unwrap().pictures[0].1.len() as u64, most);
        let printed = format!(
            r#"printf '{{}}'; head -c {} /dev/zero | tr '\0' ' '"#,
            most - 2
        );
        assert!(read_with(&printed, wall).is_ok());
        for over in [
            format!(r#"truncate -s {} "$7/p.png"; echo '{{}}'"#, most + 1),
            format!("head -c {} /dev/zero", most + 1),
        ] {
            let why = read_with(&over, wall).err().unwrap();
            assert!(why.contains("more than 32 MiB"), "{why}");
        }
    }

    #[test]
    fn a_reader_that_hangs_or_is_not_there_is_said_so() {
        let why = read_with("sleep 20", Duration::from_millis(100)).err();
        assert_eq!(why.unwrap(), "the document reader reached its deadline");
        let readers = Readers {
            python: "/no/such/python".into(),
            folder: "/".into(),
        };
        let stand = crate::stand::desk("x");
        let dir = stand.folder.join("read");
        let why = readers.read(&dir, "a.txt", b"x", Instant::now() + SURVEY_WALL);
        let why = why.err().unwrap();
        assert!(why.starts_with("the reader could not be run: "), "{why}");
    }
}
