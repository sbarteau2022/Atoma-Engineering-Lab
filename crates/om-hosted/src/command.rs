//! The subcommands `om-loop library` and `om-loop export` (the arguments
//! and the output; `om-loop`'s `main` only hands the arguments over, as it
//! does for `om-loop index`).
//!
//! Provenance: written in this repository (2026-12-20, packets LIB-H and
//! OBS-3 of the R22 card `evidence/review/harness-r22.txt`). No source file is
//! carried.
//!
//! ```text
//! om-loop library query  --url URL --collection NAME --record DIR --query TEXT
//!                        [--k N] [--memory DIR] [ENDPOINT OPTIONS]
//! om-loop library submit --queue DIR --role orchestrator --source URL
//!                        --date-read YYYY-MM-DD --receipt HEX --text-file FILE
//!                        [--key-env NAME]
//! om-loop library send   --queue DIR --role orchestrator --url URL
//!                        --collection NAME [ENDPOINT OPTIONS]
//! om-loop library show   --queue DIR
//! om-loop export         --db FILE --cursor FILE (--url URL | --dry-run FILE)
//!                        [--batch N] [ENDPOINT OPTIONS] [--key-header NAME]
//!
//! ENDPOINT OPTIONS: [--key-env NAME] [--ca FILE] [--timeout-ms N]
//! ```
//!
//! These subcommands send nothing unless a command names an endpoint: there
//! is no default host. Outside them, an `om-loop` run queries the library only
//! when given `--library` (see [`crate::port`]). `--url` follows the TLS rule of [`crate::endpoint`]. `--key-env`
//! names the environment variable holding the key (the library's `api-key`
//! header; the export's `--key-header`, `authorization` by default); the value
//! is never printed. `--ca` adds a PEM file of trust roots for a self-hosted
//! server with its own authority.
//!
//! - `query` pulls from the hosted library, keeps the answer in `--record`
//!   by digest (`pull-<hex>.bin`), and with `--memory` commits each hit to the
//!   short-term memory shard that `om-loop --memory` reads (a build with the
//!   `edge` feature; without it the commit is refused by name).
//! - `submit` checks an entry and queues it (no network; `--key-env` here only
//!   names a key value the text must not hold).
//! - `send` sends what the queue holds and has not sent; run it again after a
//!   failure.
//! - `show` prints the queue's records.
//! - `export` sends the closed runs of the store that the cursor does not
//!   list; `--dry-run FILE` writes the bodies to FILE instead and leaves the
//!   cursor as it is.
//!
//! Exit status 0 on success, 1 on a refusal, 2 on a malformed command line.

use crate::endpoint::{Endpoint, Secret};
use crate::entry::{hex, parse_hex, ResearchEntry};
use crate::export::{export, Target, DEFAULT_BATCH};
use crate::http::Client;
use crate::library::{Library, KEY_HEADER};
use crate::queue::{Kind, Queue, Role};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

const LIBRARY_USAGE: &str =
    "usage: om-loop library (query|submit|send|show) ... (see the om-hosted command docs)";
const EXPORT_USAGE: &str = "usage: om-loop export --db FILE --cursor FILE (--url URL | --dry-run FILE) [--batch N] [--key-env NAME] [--key-header NAME] [--ca FILE] [--timeout-ms N]";

/// Flags, each given at most once, every one with a value.
fn flags(args: &[String], allowed: &[&str]) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !allowed.contains(&a.as_str()) {
            return Err(format!("unknown argument {a}"));
        }
        let Some(v) = it.next() else {
            return Err(format!("{a} needs a value"));
        };
        if out.insert(a.clone(), v.clone()).is_some() {
            return Err(format!("{a} is given twice"));
        }
    }
    Ok(out)
}

fn need<'a>(f: &'a BTreeMap<String, String>, name: &str) -> Result<&'a str, String> {
    f.get(name)
        .map(String::as_str)
        .ok_or_else(|| format!("{name} is required"))
}

fn client(f: &BTreeMap<String, String>, header: &str) -> Result<Client, OmError> {
    let endpoint = Endpoint::parse(need(f, "--url").map_err(OmError::Invalid)?, "--url")?;
    let key = match f.get("--key-env") {
        Some(name) => Some((header.to_string(), Secret::from_env(name)?)),
        None => None,
    };
    let timeout = match f.get("--timeout-ms") {
        Some(t) => t
            .parse::<u64>()
            .ok()
            .filter(|t| (1..=600_000).contains(t))
            .ok_or_else(|| OmError::Invalid("--timeout-ms is 1 to 600000".into()))?,
        None => 30_000,
    };
    Client::new(
        endpoint,
        key,
        Duration::from_millis(timeout),
        f.get("--ca").map(Path::new),
    )
}

fn fail(site: &str, e: OmError) -> ExitCode {
    eprintln!("om-loop {site}: {e}");
    ExitCode::from(1)
}

fn usage(site: &str, why: &str, text: &str) -> ExitCode {
    eprintln!("om-loop {site}: {why}");
    eprintln!("{text}");
    ExitCode::from(2)
}

const ENDPOINT_FLAGS: [&str; 4] = ["--url", "--key-env", "--ca", "--timeout-ms"];

/// Runs `om-loop library` on the arguments after the word `library`.
pub fn library(args: &[String]) -> ExitCode {
    let Some((verb, rest)) = args.split_first() else {
        return usage("library", "a verb is required", LIBRARY_USAGE);
    };
    let site = format!("library {verb}");
    let mut allowed: Vec<&str> = match verb.as_str() {
        "query" => vec!["--collection", "--record", "--query", "--k", "--memory"],
        "submit" => vec![
            "--queue",
            "--role",
            "--source",
            "--date-read",
            "--receipt",
            "--text-file",
            "--key-env",
        ],
        "send" => vec!["--queue", "--role", "--collection"],
        "show" => vec!["--queue"],
        _ => return usage("library", &format!("unknown verb {verb}"), LIBRARY_USAGE),
    };
    if matches!(verb.as_str(), "query" | "send") {
        allowed.extend(ENDPOINT_FLAGS);
    }
    let f = match flags(rest, &allowed) {
        Ok(f) => f,
        Err(why) => return usage(&site, &why, LIBRARY_USAGE),
    };
    let result = match verb.as_str() {
        "query" => query(&f),
        "submit" => submit(&f),
        "send" => send(&f),
        _ => show(&f),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Bad::Usage(why)) => usage(&site, &why, LIBRARY_USAGE),
        Err(Bad::Refused(e)) => fail(&site, e),
    }
}

enum Bad {
    Usage(String),
    Refused(OmError),
}
impl From<OmError> for Bad {
    fn from(e: OmError) -> Bad {
        Bad::Refused(e)
    }
}
impl From<String> for Bad {
    fn from(s: String) -> Bad {
        Bad::Usage(s)
    }
}

fn query(f: &BTreeMap<String, String>) -> Result<(), Bad> {
    let record = PathBuf::from(need(f, "--record")?);
    let text = need(f, "--query")?;
    let collection = need(f, "--collection")?;
    let k = match f.get("--k") {
        Some(k) => k
            .parse::<u32>()
            .map_err(|_| "--k is a number".to_string())?,
        None => 8,
    };
    // The memory is opened before anything is asked, so a build without the
    // engine refuses before the network is used.
    let mut memory = match f.get("--memory") {
        Some(dir) => {
            let memory = om_memory::open(Path::new(dir))?;
            if let Some(entries) = memory.migrated() {
                eprintln!(
                    "om-loop library: warning: the memory had no ledger and was given one \
                     from what it holds; a loss before now cannot be seen \
                     (entries={entries}, dir={dir})"
                );
            }
            Some(memory)
        }
        None => None,
    };
    let lib = Library::new(client(f, KEY_HEADER)?, collection)?;
    let answer = lib.query(text, k)?;
    let (pull, path) = crate::pull::record(&record, &answer)?;
    println!(
        "pulled: library={} hits={} superseded={} answer={} pull={} record={}",
        hex(&answer.library),
        answer.hits.len(),
        answer.superseded.len(),
        hex(&answer.digest()),
        hex(&pull),
        path.display()
    );
    for h in &answer.hits {
        println!(
            "hit: point={} source={} read={} receipt={}",
            h.point.text(),
            h.source,
            h.date_read,
            hex(&h.receipt)
        );
    }
    if let Some(m) = memory.as_mut() {
        let (entries, new) = crate::pull::remember(m, &answer, pull)?;
        println!(
            "committed: entries={entries} new={new} receipt={}",
            hex(&pull)
        );
    }
    Ok(())
}

fn submit(f: &BTreeMap<String, String>) -> Result<(), Bad> {
    let role = Role::parse(need(f, "--role")?)?;
    let receipt = parse_hex(need(f, "--receipt")?)
        .ok_or_else(|| "--receipt is 64 lowercase hex characters".to_string())?;
    let text_file = need(f, "--text-file")?;
    let text = std::fs::read_to_string(text_file).map_err(|e| {
        OmError::Refused(format!(
            "om-hosted submit: cannot read the text file (path={text_file}, error=\"{e}\")"
        ))
    })?;
    let secret = match f.get("--key-env") {
        Some(name) => Some(Secret::from_env(name)?),
        None => None,
    };
    let secrets: Vec<&str> = secret.iter().map(|s| s.value()).collect();
    let entry = ResearchEntry::new(
        need(f, "--source")?,
        need(f, "--date-read")?,
        receipt,
        text.trim_end_matches('\n'),
        &secrets,
    )?;
    let mut q = Queue::open(Path::new(need(f, "--queue")?))?;
    let point = entry.point();
    let record = q.enqueue(role, entry)?;
    println!(
        "queued: point={} record={} head={}",
        point.text(),
        hex(&record),
        hex(&q.head())
    );
    Ok(())
}

fn send(f: &BTreeMap<String, String>) -> Result<(), Bad> {
    let role = Role::parse(need(f, "--role")?)?;
    if role != Role::Orchestrator {
        return Err(Bad::Refused(OmError::Refused(
            "om-hosted send: only the orchestrator sends to the library (role=agent)".into(),
        )));
    }
    let mut q = Queue::open(Path::new(need(f, "--queue")?))?;
    let lib = Library::new(client(f, KEY_HEADER)?, need(f, "--collection")?)?;
    let report = q.send(&lib)?;
    if report.collection_made {
        println!("made: collection={}", lib.collection());
    }
    for (p, older) in &report.sent {
        let older: Vec<String> = older.iter().map(|o| o.text()).collect();
        println!("sent: point={} supersedes=[{}]", p.text(), older.join(","));
    }
    for p in &report.present {
        println!(
            "present: point={} (already in the library; not sent)",
            p.text()
        );
    }
    for (p, why) in &report.failed {
        eprintln!("failed: point={} {why}", p.text());
    }
    println!(
        "queue: head={} pending={} sent={} present={} failed={}",
        hex(&q.head()),
        q.pending().len(),
        report.sent.len(),
        report.present.len(),
        report.failed.len()
    );
    if report.failed.is_empty() {
        Ok(())
    } else {
        Err(Bad::Refused(OmError::Refused(format!(
            "om-hosted send: some entries were not sent and stay pending; run send again (failed={})",
            report.failed.len()
        ))))
    }
}

fn show(f: &BTreeMap<String, String>) -> Result<(), Bad> {
    let q = Queue::read(Path::new(need(f, "--queue")?))?;
    for r in q.records() {
        let what = match &r.kind {
            Kind::Queued { role, entry } => format!(
                "queued role={role:?} point={} source={} read={} receipt={} content={}",
                entry.point().text(),
                entry.source(),
                entry.date_read(),
                hex(&entry.receipt()),
                hex(&entry.content_digest())
            ),
            Kind::Sent {
                entry,
                point,
                body,
                supersedes,
            } => format!(
                "sent content={} point={} body={} ({}) supersedes={}",
                hex(entry),
                point.text(),
                hex(body),
                q.body_path(body).display(),
                supersedes.len()
            ),
            Kind::Present { entry, point } => {
                format!("present content={} point={}", hex(entry), point.text())
            }
            Kind::Failed { entry, status } => {
                format!("failed content={} status={status}", hex(entry))
            }
        };
        println!("{} {} {what}", r.seq, hex(&r.digest));
    }
    println!("head={} pending={}", hex(&q.head()), q.pending().len());
    Ok(())
}

/// Runs `om-loop export` on the arguments after the word `export`.
pub fn export_command(args: &[String]) -> ExitCode {
    let mut allowed = vec!["--db", "--cursor", "--dry-run", "--batch", "--key-header"];
    allowed.extend(ENDPOINT_FLAGS);
    let f = match flags(args, &allowed) {
        Ok(f) => f,
        Err(why) => return usage("export", &why, EXPORT_USAGE),
    };
    let (Some(db), Some(cursor)) = (f.get("--db"), f.get("--cursor")) else {
        return usage("export", "--db and --cursor are required", EXPORT_USAGE);
    };
    let batch = match f.get("--batch").map(|b| b.parse::<usize>()) {
        None => DEFAULT_BATCH,
        Some(Ok(b)) if (1..=1024).contains(&b) => b,
        Some(_) => return usage("export", "--batch is 1 to 1024", EXPORT_USAGE),
    };
    let anchor_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
    let result = match (f.get("--url"), f.get("--dry-run")) {
        (Some(_), None) => {
            let header = f
                .get("--key-header")
                .map_or("authorization", String::as_str);
            match client(&f, header) {
                Ok(c) => export(
                    Path::new(db),
                    Target::Endpoint(&c),
                    Path::new(cursor),
                    anchor_ns,
                    batch,
                ),
                Err(e) => Err(e),
            }
        }
        (None, Some(out)) => {
            let out = PathBuf::from(out);
            let mut write = |body: &[u8]| -> Result<(), OmError> {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&out)
                    .map_err(|e| OmError::Refused(format!("om-hosted export: cannot open the dry-run file (path={}, error=\"{e}\")", out.display())))?;
                file.write_all(body)
                    .and_then(|()| file.write_all(b"\n"))
                    .map_err(|e| OmError::Refused(format!("om-hosted export: cannot write the dry-run file (path={}, error=\"{e}\")", out.display())))
            };
            export(
                Path::new(db),
                Target::DryRun(&mut write),
                Path::new(cursor),
                anchor_ns,
                batch,
            )
        }
        _ => {
            return usage(
                "export",
                "exactly one of --url and --dry-run is required",
                EXPORT_USAGE,
            )
        }
    };
    match result {
        Ok(r) => {
            println!(
                "exported: runs={} bytes={} spans_rejected={} already_sent={} not_closed={}",
                r.runs_sent, r.bytes_sent, r.spans_rejected, r.already_sent, r.not_closed
            );
            ExitCode::SUCCESS
        }
        Err(e) => fail("export", e),
    }
}
