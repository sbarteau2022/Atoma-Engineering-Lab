//! What stands beside the chain of a harness run: the requests it kept and
//! the times of its model calls.
//!
//! Provenance: moved out of `crates/om-seal` (packet SEAL, 2026-12-24) on
//! 2026-12-28, so that a report needs no server (§8.4.78). No source file is
//! carried.

use om_ir::digest::Digest32;
use om_ir::OmError;
use om_times::{Side, Times};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("task: {what} ({detail})"))
}

/// The times log in `dir`, which must be `side`'s and stand beside `beside`;
/// `None` when it has none.
pub fn times_beside(dir: &Path, side: Side, beside: Digest32) -> Result<Option<Times>, OmError> {
    let Some(t) = om_times::read(dir)? else {
        return Ok(None);
    };
    if t.side != side || t.beside != beside {
        return Err(refuse(
            "times.log stands beside another record",
            format!(
                "dir={}, side={:?}, wanted_side={side:?}, beside={}, wanted={beside}",
                dir.display(),
                t.side,
                t.beside
            ),
        ));
    }
    Ok(Some(t))
}

/// The request files of a harness run's transcript, in the order of their
/// numbers: a name has three digits up to call 999 and more from there. A
/// number that is missing or a name that has none is refused.
pub fn requests(dir: &Path) -> Result<Vec<PathBuf>, OmError> {
    let at = dir.join("transcript");
    let bad = |e: std::io::Error| {
        let detail = format!("path={}, error=\"{e}\"", at.display());
        refuse("cannot list the transcript", detail)
    };
    let mut found = BTreeMap::new();
    for e in std::fs::read_dir(&at).map_err(bad)? {
        let path = e.map_err(bad)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if let Some(n) = name.strip_suffix("-request.json") {
            let n = n.parse().ok().filter(|k: &usize| format!("{k:03}") == n);
            let n = n.ok_or_else(|| {
                refuse(
                    "a request of the transcript has no number",
                    format!("path={}", path.display()),
                )
            })?;
            found.insert(n, path);
        }
    }
    if let Some((want, _)) = (1..).zip(found.keys()).find(|(want, n)| want != *n) {
        return Err(refuse(
            "a request of the transcript is missing",
            format!("path={}, number={want}", at.display()),
        ));
    }
    Ok(found.into_values().collect())
}

/// The times log of the harness run in `dir`, whose plan is `plan`. It must be
/// the one `run.txt` names, when that names one.
pub fn harness_times(dir: &Path, plan: Digest32) -> Result<Option<Times>, OmError> {
    let times = times_beside(dir, Side::Harness, plan)?;
    let head = times.as_ref().map(|t| t.head);
    as_named(dir, "times_head", head, "times.log")?;
    Ok(times)
}

/// The head `found` of the log `file` must be the one `run.txt` names under
/// `key`, when it names one: a run that did not close names none.
pub(crate) fn as_named(
    dir: &Path,
    key: &str,
    found: Option<Digest32>,
    file: &str,
) -> Result<(), OmError> {
    let facts = om_harness::run_facts(dir)?;
    let said = facts
        .iter()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(": "));
    let found = found.map(|head| head.to_string());
    match said {
        Some(said) if found.as_deref() != Some(said) => Err(refuse(
            &format!("{file} is not the one run.txt names: it was cut, changed or taken away"),
            format!(
                "dir={}, said={said}, found={}",
                dir.display(),
                found.as_deref().unwrap_or("none")
            ),
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::requests;

    #[test]
    fn requests_are_in_the_order_of_their_numbers_past_999() {
        let dir = std::env::temp_dir().join(format!("om-task-requests-{}", std::process::id()));
        let at = dir.join("transcript");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&at).unwrap();
        let name = |n: usize| at.join(format!("{n:03}-request.json"));
        for n in 1..=1002 {
            std::fs::write(name(n), "").unwrap();
        }
        std::fs::write(at.join("001-response.body"), "").unwrap();
        let want: Vec<_> = (1..=1002).map(name).collect();
        assert_eq!(requests(&dir).unwrap(), want);
        std::fs::remove_file(name(7)).unwrap();
        let e = requests(&dir).unwrap_err().to_string();
        assert!(e.contains("missing") && e.contains("number=7"), "{e}");
        std::fs::write(at.join("7-request.json"), "").unwrap();
        let e = requests(&dir).unwrap_err().to_string();
        assert!(e.contains("has no number"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
