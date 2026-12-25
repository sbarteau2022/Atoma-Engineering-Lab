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

use std::path::Path;

/// What follows a record's name in its report's name.
const SUFFIX: &str = ".report";

/// The record a report folder's name stands beside, or `None` when the name
/// is not a report's.
fn record_name(report: &str) -> Option<&str> {
    let (record, rest) = report.rsplit_once(SUFFIX)?;
    let stage_ok = rest.is_empty()
        || rest
            .strip_prefix(".govern-")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    (!record.is_empty() && stage_ok).then_some(record)
}

fn text<'a>(node: &'a om_json::Node, key: &str) -> Option<&'a str> {
    node.get(key).and_then(|m| m.value.as_str())
}

/// One line of facts from a report's `task.json`.
fn facts(report: &Path) -> Result<String, String> {
    let bytes =
        std::fs::read(report.join("task.json")).map_err(|e| format!("no task.json ({e})"))?;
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
        Some(d) if d.is_object() => {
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

/// The table of every report in `root`, one line each, in name order. Each is
/// checked with no server record, so one compiled with `--record` is listed
/// as not holding.
pub fn index(root: &Path) -> Result<String, String> {
    let mut names: Vec<String> = std::fs::read_dir(root)
        .map_err(|e| format!("cannot read {}: {e}", root.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| record_name(n).is_some())
        .collect();
    names.sort();
    let mut out = format!("reports: {}\n", names.len());
    for name in &names {
        let report = root.join(name);
        let record = root.join(record_name(name).unwrap_or_default());
        let holds = if std::fs::symlink_metadata(&record).is_err() {
            "record-missing".to_string()
        } else {
            match crate::check(&record, &[], &report) {
                Ok(sums) => format!("holds sums={sums}"),
                Err(why) => format!("does-not-hold ({})", why.replace('\n', " ")),
            }
        };
        let facts = facts(&report).unwrap_or_else(|why| format!("unread ({why})"));
        out += &format!("{name}\t{holds}\t{facts}\n");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::record_name;

    #[test]
    fn report_names_and_their_records() {
        assert_eq!(record_name("run.report"), Some("run"));
        assert_eq!(record_name("task.report.govern-6"), Some("task"));
        assert_eq!(record_name("a.report.b"), None);
        assert_eq!(record_name("task.report.govern-"), None);
        assert_eq!(record_name(".report"), None);
        assert_eq!(record_name("run"), None);
    }
}
