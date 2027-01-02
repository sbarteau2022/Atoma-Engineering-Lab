//! `om-report index ROOT` (packet AGG-2, ONE_MIND.md §8.4.72): every report
//! that stands in one folder, each held to its record, in one table.
//!
//! The harness compiles a report beside each record it closes (packet
//! AGG-1): `NAME.report` at close, `NAME.report.govern-N` after each later
//! governed stage. This reads a folder of them and says, for each, what its
//! record is, whether the report still holds against it (`check`, byte for
//! byte), and the few facts a person compares across runs: agents, how many
//! closed, the merge, the decisions. It writes nothing; the same folder
//! gives the same lines.
//!
//! A report whose record is not beside it, or no longer gives the same
//! bytes, is listed with the reason and never left out.
//!
//! Provenance: written in this repository (packet AGG-2, 2026-12-25).

use om_seal::LoopRun;
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// What follows a record's name in its report's name.
const SUFFIX: &str = ".report";

/// The record a report folder's name stands beside, or `None` when the name
/// is not a report's. A name need not be UTF-8.
fn record_name(report: &OsStr) -> Option<&OsStr> {
    let name = report.as_bytes();
    let at = name
        .windows(SUFFIX.len())
        .rposition(|w| w == SUFFIX.as_bytes())?;
    let (record, rest) = (&name[..at], &name[at + SUFFIX.len()..]);
    let stage_ok = rest.is_empty()
        || rest
            .strip_prefix(b".govern-")
            .is_some_and(|n| !n.is_empty() && n.iter().all(u8::is_ascii_digit));
    (!record.is_empty() && stage_ok).then_some(OsStr::from_bytes(record))
}

fn text<'a>(node: &'a om_json::Node, key: &str) -> Option<&'a str> {
    node.get(key).and_then(|m| m.value.as_str())
}

/// A text of a report or a name of a folder, on one line and in one column.
fn plain(text: &str) -> String {
    text.replace(char::is_control, " ")
}

/// One line of facts from a report's `task.json`.
fn facts(report: &Path) -> Result<String, String> {
    let bytes =
        crate::bytes(&report.join("task.json")).map_err(|e| format!("no task.json ({e})"))?;
    let task = om_json::parse(&bytes).map_err(|e| format!("task.json: {e:?}"))?;
    let agents = task
        .get("agents")
        .and_then(|m| m.value.as_array())
        .ok_or("task.json has no agents")?;
    let closed = agents
        .iter()
        .filter(|a| {
            a.get("finished")
                .and_then(|m| m.value.as_bool())
                .unwrap_or(false)
        })
        .count();
    let merge = text(&task, "merge").unwrap_or("-");
    let decisions = match task.get("decisions").map(|m| &m.value) {
        // A task with no governed record says `{"absent": ...}`.
        Some(d) if d.get("record").is_some() => {
            let reviews = d
                .get("reviews")
                .and_then(|m| m.value.as_array())
                .map_or(0, <[_]>::len);
            let integrated = d
                .get("integrated")
                .and_then(|m| m.value.as_bool())
                .unwrap_or(false);
            let rolled = d
                .get("rollbacks")
                .and_then(|m| m.value.as_array())
                .and_then(|r| r.first())
                .map(|r| r.get("finished").and_then(|m| m.value.as_bool()));
            format!(
                "governed {} reviews={reviews} integrated={} rolled_back={}",
                text(d, "prereg").unwrap_or("?"),
                if integrated { "yes" } else { "no" },
                match rolled {
                    None => "no",
                    Some(Some(true)) => "yes",
                    Some(_) => "started",
                }
            )
        }
        _ => "ungoverned".to_string(),
    };
    Ok(format!(
        "head={} agents={} closed={closed} merge={merge} {decisions}",
        text(&task, "head").unwrap_or("?"),
        agents.len()
    ))
}

/// Whether a report was compiled with a server record (`--record`): the log
/// `agents/NAME.json` holds a text at `record.seal_body`, and the run NAME
/// beside the report was made to be sealed. The log alone is not believed:
/// it is part of what is being judged.
fn compiled_with_record(record: &Path, report: &Path) -> bool {
    let Ok(dir) = std::fs::read_dir(report.join("agents")) else {
        return false;
    };
    dir.filter_map(Result::ok).any(|e| {
        let file = e.file_name();
        let Some(name) = file.to_str().and_then(|n| n.strip_suffix(".json")) else {
            return false;
        };
        let claimed = crate::bytes(&e.path())
            .ok()
            .and_then(|bytes| om_json::parse(&bytes).ok())
            .is_some_and(|log| {
                let seal = log.get("record").and_then(|r| r.value.get("seal_body"));
                seal.is_some_and(|s| s.value.as_str().is_some())
            });
        // One run, or a slice of a dispatch.
        let slice = record.join("slices").join(name).join("run");
        claimed
            && [record, &slice]
                .iter()
                .any(|run| LoopRun::open(run).is_ok())
    })
}

/// The table of every report in `root`, one line each, in name order. Each is
/// checked with no server record. One compiled with `--record` that does not
/// hold without its records is listed as `needs-record`: whether it holds is
/// for `om-report check` with those records, which the folder does not name.
pub fn index(root: &Path) -> Result<String, String> {
    let mut names: Vec<OsString> = std::fs::read_dir(root)
        .map_err(|e| format!("cannot read {}: {e}", root.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name())
        .filter(|n| record_name(n).is_some())
        .collect();
    names.sort();
    let mut out = format!("reports: {}\n", names.len());
    for name in &names {
        let report = root.join(name);
        let record = root.join(record_name(name).unwrap_or_default());
        let folder = std::fs::symlink_metadata(&report).is_ok_and(|m| m.is_dir());
        let mut earlier = false;
        let holds = if !folder {
            "does-not-hold (it is not a folder)".to_string()
        } else if std::fs::symlink_metadata(&record).is_err() {
            "record-missing".to_string()
        } else {
            match crate::check(&record, &[], &report) {
                Ok(sums) => format!("holds sums={sums}"),
                Err(why) if why == om_task::EARLIER => {
                    earlier = true;
                    format!("earlier-form ({why})")
                }
                Err(_) if compiled_with_record(&record, &report) => {
                    "needs-record (compiled with --record; \
                     check it with `om-report check` and its server records)"
                        .to_string()
                }
                Err(why) => format!("does-not-hold ({why})"),
            }
        };
        // Nothing of a report of an earlier form was compared.
        let facts = match folder {
            true if earlier => "-".to_string(),
            true => facts(&report).unwrap_or_else(|why| format!("unread ({why})")),
            false => "unread".to_string(),
        };
        let shown = plain(&name.to_string_lossy());
        out += &format!("{shown}\t{}\t{}\n", plain(&holds), plain(&facts));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::record_name;
    use std::ffi::OsStr;

    #[test]
    fn report_names_and_their_records() {
        assert_eq!(
            record_name(OsStr::new("run.report")),
            Some(OsStr::new("run"))
        );
        assert_eq!(
            record_name(OsStr::new("task.report.govern-6")),
            Some(OsStr::new("task"))
        );
        assert_eq!(record_name(OsStr::new("a.report.b")), None);
        assert_eq!(record_name(OsStr::new("task.report.govern-")), None);
        assert_eq!(record_name(OsStr::new(".report")), None);
        assert_eq!(record_name(OsStr::new("run")), None);
    }
}
