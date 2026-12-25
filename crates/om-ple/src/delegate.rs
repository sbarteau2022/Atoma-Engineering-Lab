//! Subagents: the lead of a task hands scoped packets of work to other runs
//! of the same loop, which work at the same time in the same container.
//!
//! Provenance: written in this repository (packet PLE-2, 2026-12-22). No
//! source file is carried. The rules are those of the lab's dispatcher
//! (`om_harness_model::dispatch`): a packet states what it may write, two
//! packets of one group may not overlap, a child has no children, and what
//! comes back is checked against what was given out. What differs is the
//! tree: the dispatcher gives each child a copy of a code workspace and
//! merges by slice, and a task container has one file system and files that
//! do not merge, so here the children share it and ownership is by path.
//!
//! What is enforced and what is only reported: `write_file` and `edit_file`
//! refuse a path outside the packet's own. A command can still write
//! anywhere, so after a group ends the files of the working directory that
//! changed are listed from the container itself (at most 2000), and those
//! nobody owned are named to the lead. A change outside the working directory
//! is not listed.
//!
//! A child sees the whole task and its packet, never the lead's history. Its
//! model calls are reported to the evaluator like the lead's, so a run's cost
//! holds them.

use crate::plan::{run_agent, Desk};
use om_json::Node;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The most packets of one call, whatever the settings say. The evaluator
/// serves eight requests at once.
pub const MAX_PACKETS: u32 = 4;
/// Under this no packet is given out: a child would only spend the time.
const LEAST_LEFT: Duration = Duration::from_secs(300);
/// The most of one child's report the lead is given.
const REPORT_BYTES: usize = 6_000;
/// The most changed files listed.
const LISTED: usize = 60;

/// One scoped piece of work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    pub name: String,
    pub brief: String,
    /// Absolute paths, each a file or a directory with all it holds.
    pub owns: Vec<String>,
}

impl Packet {
    /// Where a child may always write.
    pub fn scratch(&self) -> String {
        format!("/tmp/packets/{}", self.name)
    }

    pub fn may_write(&self, path: &str) -> bool {
        self.owns.iter().any(|own| within(path, own)) || within(path, &self.scratch())
    }
}

/// `path` made absolute from `workdir`, with `.` and `..` worked out in the
/// text. A symbolic link is not followed.
pub fn absolute(workdir: &str, path: &str) -> String {
    let whole = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("{workdir}/{path}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in whole.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

fn within(path: &str, own: &str) -> bool {
    path == own
        || path
            .strip_prefix(own)
            .is_some_and(|rest| rest.starts_with('/') || own == "/")
}

/// The packets of a call, or why the group is refused.
fn packets(workdir: &str, args: &Node, most: u32) -> Result<Vec<Packet>, String> {
    let list = args
        .get("packets")
        .and_then(|m| m.value.as_array())
        .ok_or("the argument packets is missing")?;
    if list.is_empty() || list.len() > most as usize {
        return Err(format!(
            "give 1 to {most} packets; there were {}",
            list.len()
        ));
    }
    let mut out: Vec<Packet> = Vec::new();
    for packet in list {
        let text = |key: &str| {
            packet
                .get(key)
                .and_then(|m| m.value.as_str())
                .filter(|v| !v.trim().is_empty())
                .ok_or_else(|| format!("a packet has no {key}"))
        };
        let name = text("name")?;
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        if !name.chars().all(plain) {
            return Err(format!(
                "the packet name {name:?} holds more than letters, digits, - and _"
            ));
        }
        let mut owns = Vec::new();
        for entry in packet
            .get("owns")
            .and_then(|m| m.value.as_array())
            .into_iter()
            .flatten()
        {
            // A path that is not text is refused, not dropped: a dropped one
            // would leave the packet owning less than the lead gave it.
            let path = entry
                .as_str()
                .filter(|p| !p.trim().is_empty())
                .ok_or_else(|| format!("the packet {name:?} owns something that is not a path"))?;
            owns.push(absolute(workdir, path));
        }
        let packet = Packet {
            name: name.to_string(),
            brief: text("brief")?.to_string(),
            owns,
        };
        for other in &out {
            if other.name == packet.name {
                return Err(format!("two packets are named {name:?}"));
            }
            // A packet's scratch folder is its own too: no other packet may
            // own a path that holds it or lies in it.
            let mine: Vec<String> = packet
                .owns
                .iter()
                .cloned()
                .chain([packet.scratch()])
                .collect();
            let theirs: Vec<String> = other
                .owns
                .iter()
                .cloned()
                .chain([other.scratch()])
                .collect();
            for a in &mine {
                if let Some(b) = theirs.iter().find(|b| within(a, b) || within(b, a)) {
                    return Err(format!(
                        "the packets {:?} and {name:?} would both write {}; give each file one owner",
                        other.name,
                        if a.len() > b.len() { a } else { b }
                    ));
                }
            }
        }
        out.push(packet);
    }
    Ok(out)
}

/// `text` cut to `most` bytes at a character, saying so.
fn clip(text: &str, most: usize) -> String {
    if text.len() <= most {
        return text.to_string();
    }
    let at = (0..=most)
        .rev()
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(0);
    format!(
        "{}\n[cut: the report was {} bytes]",
        &text[..at],
        text.len()
    )
}

fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// The container's clock, to ask later what changed since.
fn now_in_container(desk: &Desk) -> Option<String> {
    let ran = desk.session.exec("date +%s.%N", 30).ok()?;
    let stamp = ran.output.trim().to_string();
    let good = !stamp.is_empty() && stamp.chars().all(|c| c.is_ascii_digit() || c == '.');
    (ran.exit_code == 0 && good).then_some(stamp)
}

/// The files of the working directory changed since `stamp`.
fn changed(desk: &Desk, stamp: &str) -> Option<BTreeSet<String>> {
    let find = format!(
        "find {} -type f -newermt @{stamp} | head -n 2000",
        quoted(&desk.task.workdir)
    );
    let ran = desk.session.exec(&find, 120).ok()?;
    (ran.exit_code == 0).then(|| {
        ran.output
            .lines()
            .map(|l| absolute(&desk.task.workdir, l))
            .collect()
    })
}

fn listed(files: &[&String]) -> String {
    let mut out: String = files.iter().take(LISTED).fold(String::new(), |mut s, f| {
        let _ = writeln!(s, "- {f}");
        s
    });
    if files.len() > LISTED {
        let _ = writeln!(out, "- and {} more", files.len() - LISTED);
    }
    out
}

/// Gives out the packets of a call and waits for every one. `ends` is when
/// the lead's own work ends.
pub fn delegate(desk: &Arc<Desk>, args: &Node, ends: Instant) -> Result<String, String> {
    let packets = packets(&desk.task.workdir, args, desk.settings.subagents)?;
    let left = ends.saturating_duration_since(Instant::now());
    if left < LEAST_LEFT {
        return Err("too little time is left to give work out; do it yourself".to_string());
    }
    let minutes = args
        .get("minutes")
        .and_then(|m| m.value.as_i64())
        .and_then(|m| u64::try_from(m).ok())
        .ok_or("the argument minutes is missing")?;
    // The lead keeps a third of the time to put the pieces together.
    let limit = Duration::from_secs(minutes * 60).min(left * 2 / 3);
    let stamp = now_in_container(desk);
    let ran: Vec<(&Packet, Result<String, String>)> = std::thread::scope(|scope| {
        let children: Vec<_> = packets
            .iter()
            .map(|p| (p, scope.spawn(move || run_agent(desk, Some(p), limit))))
            .collect();
        children
            .into_iter()
            .map(|(p, child)| {
                let ended = child.join().unwrap_or_else(|_| {
                    Err("the run broke off (a defect in the harness)".to_string())
                });
                (p, ended)
            })
            .collect()
    });

    let files = stamp.and_then(|stamp| changed(desk, &stamp));
    let mut out = String::new();
    for (packet, ended) in &ran {
        let (how, said) = match ended {
            Ok(said) => ("report", said),
            Err(why) => ("FAILED", why),
        };
        let _ = writeln!(
            out,
            "== {} {how} ==\n{}\n",
            packet.name,
            clip(said, REPORT_BYTES)
        );
    }
    match files {
        None => out.push_str("Which files changed could not be read; look yourself.\n"),
        Some(files) => {
            for packet in &packets {
                let own: Vec<&String> = files.iter().filter(|f| packet.may_write(f)).collect();
                let _ = writeln!(
                    out,
                    "Files of {} changed: {}\n{}",
                    packet.name,
                    own.len(),
                    listed(&own)
                );
            }
            let stray: Vec<&String> = files
                .iter()
                .filter(|f| !packets.iter().any(|p| p.may_write(f)))
                .collect();
            if !stray.is_empty() {
                let _ = writeln!(
                    out,
                    "Changed by a command though no packet owned them; check these:\n{}",
                    listed(&stray)
                );
            }
        }
    }
    out.push_str("A report is a claim. Check the numbers and files you build on before you do.");
    if ran.iter().all(|(_, ended)| ended.is_err()) {
        Err(out)
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(list: &str) -> Result<Vec<Packet>, String> {
        let args = format!("{{\"minutes\":5,\"packets\":{list}}}");
        packets("/app", &om_json::parse(args.as_bytes()).unwrap(), 3)
    }

    #[test]
    fn a_path_is_made_absolute_and_kept_inside_its_owner() {
        assert_eq!(absolute("/app", "out/../a//b/./c"), "/app/a/b/c");
        assert_eq!(absolute("/app", "/x/../../y"), "/y");
        assert!(within("/app/a/b", "/app/a"));
        assert!(!within("/app/ab", "/app/a"));
        let p = Packet {
            name: "loads".to_string(),
            brief: String::new(),
            owns: vec!["/app/loads".to_string()],
        };
        assert!(p.may_write("/app/loads/a.csv"));
        assert!(p.may_write("/tmp/packets/loads/x.py"));
        assert!(!p.may_write("/app/report.md"));
    }

    #[test]
    fn packets_that_would_write_the_same_file_are_refused() {
        let why = read(
            r#"[{"name":"a","brief":"x","owns":["out"]},{"name":"b","brief":"y","owns":["/app/out/t.csv"]}]"#,
        )
        .unwrap_err();
        assert!(why.contains("/app/out/t.csv"), "{why}");
        let good = read(
            r#"[{"name":"a","brief":"x","owns":["out/a"]},{"name":"b","brief":"y","owns":[]}]"#,
        )
        .unwrap();
        assert_eq!(good[0].owns, ["/app/out/a"]);
        assert!(good[1].owns.is_empty());
        assert!(read(r#"[{"name":"a b","brief":"x","owns":[]}]"#).is_err());
        assert!(
            read(r#"[{"name":"a","brief":"x","owns":[]},{"name":"a","brief":"x","owns":[]}]"#)
                .is_err()
        );
        assert!(read("[]").is_err());
        // An owned path that is not text is refused, not dropped.
        let why = read(r#"[{"name":"a","brief":"x","owns":["out",7]}]"#).unwrap_err();
        assert!(why.contains("not a path"), "{why}");
        assert!(read(r#"[{"name":"a","brief":"x","owns":[""]}]"#).is_err());
        // No packet may own another's scratch folder, or a folder holding it.
        for owns in [r#""/tmp/packets/b/x""#, r#""/tmp""#] {
            let why = read(&format!(
                r#"[{{"name":"a","brief":"x","owns":[{owns}]}},{{"name":"b","brief":"y","owns":[]}}]"#
            ))
            .unwrap_err();
            assert!(why.contains("/tmp/packets/b"), "{why}");
        }
    }

    #[test]
    fn a_long_report_is_cut_at_a_character() {
        assert_eq!(clip("short", 10), "short");
        assert!(clip("ééé", 3).starts_with("é\n[cut"));
    }
}
