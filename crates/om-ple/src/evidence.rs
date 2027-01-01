//! Re-read a lead's delivery claims against the current artifacts. A matched
//! excerpt proves presence only. Engineering decisions need separate checks.
//! Provenance: written here for the PLE entry.
use crate::{board::Evidence, certify::Sources, delegate, plan::Desk, quantity};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{atomic::Ordering, Mutex};
use std::time::{Duration, Instant};

/// Only the latest successful lead call on each server. A later call (even
/// one that errors) invalidates the previous observation before dispatch.
#[derive(Default)]
pub(crate) struct Readbacks(Mutex<BTreeMap<String, (String, String)>>);
impl Readbacks {
    pub fn clear(&self, server: &str) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(server);
    }

    pub fn record(&self, server: &str, tool: &str, text: &str) {
        let mut held = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if held.len() < 32 && text.len() <= 128 * 1024 {
            held.insert(server.into(), (tool.into(), text.into()));
        }
    }

    fn latest(&self, id: &str) -> Result<String, String> {
        let (server, tool) = id.split_once('/').ok_or("Use mcp:SERVER/TOOL")?;
        let held = self.0.lock().unwrap_or_else(|p| p.into_inner());
        held.get(server)
            .filter(|(t, _)| t == tool)
            .map(|(_, s)| s.clone())
            .ok_or_else(|| {
                "Read back the saved record again with this application tool (under 128 KiB)".into()
            })
    }
}

fn extract(desk: &Desk, files: &[String], target: &str, end: Instant) -> Result<String, String> {
    if let Some(id) = target.strip_prefix("mcp:") {
        return desk.readbacks.latest(id);
    }
    let (name, member) = target.split_once('!').unwrap_or((target, ""));
    let path = crate::packet::absolute(&desk.task.workdir, name);
    let matches: Vec<_> = files
        .iter()
        .filter(|p| **p == path || (!name.contains('/') && p.rsplit('/').next() == Some(name)))
        .collect();
    let [path] = matches.as_slice() else {
        return Err("Name one unambiguous tracked deliverable".into());
    };
    let leaf = path.rsplit('/').next().unwrap_or_default();
    if leaf.is_empty() || member.contains('\0') {
        return Err("Expected a file".into());
    }
    let file = desk.session.read_whole(path).map_err(|e| e.to_string())?;
    if file.truncated {
        return Err("Incomplete evidence read".into());
    }
    if member.is_empty()
        && matches!(
            leaf.rsplit('.')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "txt" | "md" | "json" | "csv" | "py" | "html"
        )
    {
        if file.bytes.len() > 4 << 20 {
            return Err("Evidence text over 4 MiB".into());
        }
        return String::from_utf8(file.bytes).map_err(|e| e.to_string());
    }
    let readers = desk
        .settings
        .readers
        .as_ref()
        .ok_or("Document readers unavailable")?;
    let n = desk.documents.fetch_add(1, Ordering::Relaxed);
    let dir = desk.records.join(format!("claim-{n}"));
    let result = readers.inspect(&dir, leaf, &file.bytes, &format!("--excerpt={member}"), end);
    let _ = std::fs::remove_dir_all(dir);
    result
}

fn contains(text: &str, quote: &str) -> bool {
    let q = quote.split_whitespace().collect::<Vec<_>>().join(" ");
    let token = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | '−' | '+');
    !q.is_empty()
        && text.match_indices(&q).any(|(i, _)| {
            let before = &text[..i];
            let after = &text[i + q.len()..];
            !(q.starts_with(token) && before.ends_with(token)
                || q.ends_with(token) && after.starts_with(token)
                || q.starts_with(|c: char| c.is_ascii_digit()) && before.ends_with(['.', ','])
                || q.ends_with(|c: char| c.is_ascii_digit())
                    && after.starts_with(['.', ','])
                    && after.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        })
}

fn normalized(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// No task text or evidence target can add a path to the delivery inventory.
/// Group by target so only one document at a time is resident.
pub(crate) fn review(
    desk: &Desk,
    files: &[String],
    summary: Option<&str>,
    end: Instant,
) -> Vec<String> {
    let Some(report) = desk.board.sitrep() else {
        return vec![];
    };
    if report.evidence.is_empty() {
        return vec![];
    }
    let end = end.min(Instant::now() + Duration::from_secs(90));
    let mut sources = Sources::new(desk);
    let mut issues = Vec::new();
    let mut grouped: BTreeMap<&str, Vec<&Evidence>> = BTreeMap::new();
    let mut statuses = BTreeMap::new();
    let mut linked = BTreeSet::new();
    let books = delegate::books_of(desk, crate::board::LEAD);
    for e in &report.evidence {
        linked.insert(&e.requirement);
        if statuses
            .insert(&e.requirement, &e.status)
            .is_some_and(|v| v != &e.status)
        {
            issues.push(format!(
                "{}: conflicting dispositions across outputs",
                e.requirement
            ));
        }
        if e.status == "open" {
            issues.push(format!(
                "{}: unresolved decision; state limitations",
                e.requirement
            ))
        }
        grouped.entry(&e.target).or_default().push(e);
    }
    for (target, items) in grouped {
        if Instant::now() >= end {
            issues.push("Time limit: delivery evidence incomplete".to_string());
            break;
        }
        let result = if target == "final" {
            Ok(summary.map(normalized))
        } else {
            extract(desk, files, target, end).map(|s| Some(normalized(&s)))
        };
        let text = match result {
            Ok(text) => text,
            Err(why) => {
                issues.push(format!("{target}: {why}"));
                continue;
            }
        };
        for e in items {
            let mut check = || -> Result<(), String> {
                if text.as_deref().is_some_and(|t| !contains(t, &e.quote)) {
                    return Err(
                        "Quoted words absent. Reopen the latest output and reconcile.".into(),
                    );
                }
                if !e.given.is_empty() {
                    let g = report
                        .givens
                        .iter()
                        .find(|g| g.name == e.given)
                        .ok_or("Unknown given")?;
                    if !g.standing.certified() {
                        return Err(format!("Independently certify {}", g.name));
                    }
                    sources.verify_limit(g)?;
                }
                if !e.rule.is_empty() {
                    quantity::verify_rule(
                        e,
                        &report,
                        books.as_deref().map_err(Clone::clone)?,
                        &mut sources,
                    )?;
                }
                Ok(())
            };
            if let Err(why) = check() {
                issues.push(format!("{} ({target}): {why}", e.requirement))
            }
        }
    }
    for r in &report.requirements {
        if !linked.contains(&r.id) {
            issues.push(format!("{}: missing delivery evidence", r.id))
        }
    }
    issues
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stand;

    #[test]
    fn files_final_and_readback_are_rechecked() {
        let mut lab = stand::desk("Write memo.md");
        let path = lab.file("memo.md", b"Hold: 420 A");
        lab.change().deliverables = vec![path];
        lab.report(
            r#"{"objective":"Issue","environment":"task","open":["missing authorization"],
          "requirements":[{"id":"R","text":"issue","check":"readback"}],
          "evidence":[{"requirement":"R","status":"unmet","target":"memo.md","quote":"Hold: 420 A"},
          {"requirement":"R","status":"unmet","target":"final","quote":"Hold"},
          {"requirement":"R","status":"unmet","target":"mcp:app/get","quote":"status held"}]}"#,
        );
        let desk = &lab.desk;
        let check = |s| {
            review(
                desk,
                &desk.deliverables,
                s,
                Instant::now() + Duration::from_secs(10),
            )
        };
        desk.readbacks.record("app", "get", "status held");
        assert!(check(None).is_empty());
        assert!(check(Some("Hold.")).is_empty());
        assert_eq!(check(Some("Approve")).len(), 1);
        lab.file("memo.md", b"Hold: 4200 A");
        desk.readbacks.clear("app");
        assert_eq!(check(Some("Approve")).len(), 3);
        assert!(extract(desk, &desk.deliverables, "secret.md", Instant::now()).is_err());
        assert!(!contains("-420 A", "420 A"));
        assert!(!contains("3.5 A", "5 A"));
    }
}
