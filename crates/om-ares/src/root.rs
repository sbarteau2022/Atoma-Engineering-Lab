//! `ARES_ROOT`: the runs an edge shows, and how one is read (packet EDGE-2,
//! ONE_MIND.md §3.4.2.1).
//!
//! ```text
//! ARES_ROOT/edge.log        what was done at the edge, by whom ([`crate::acts`])
//! ARES_ROOT/runs/FOLDER/    a run as om-loop left it, with its edge/events.log
//! ARES_ROOT/starts/ID/      what a run started here was given ([`crate::start`])
//! ```
//!
//! A closed run is shown only as the entry that added it, or that ended it,
//! fixed it: every reading
//! verifies its record from the first entry to the head file, holds the head
//! and the plan against `edge.log`, and holds the whole events log against
//! the record. Nothing is kept from one reading to the next, so a folder
//! that changes while the edge serves is refused from then on.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25). No
//! source file is carried.

use std::path::{Path, PathBuf};

use om_gate::{Principals, Role};

use crate::acts::{plain_folder, Acts, Added, NewRun};
use crate::record::{check_against, fill, read, Record};
use crate::view::{Digest, RunEvent};

pub const EDGE_LOG: &str = "edge.log";
pub const RUNS: &str = "runs";

/// A run read whole, every part verified.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loaded {
    pub record: Record,
    /// The events log's events, the `end` event last.
    pub events: Vec<RunEvent>,
}

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.root: {what} ({detail})")
}

/// The folder of a run: a plain name, and a directory and no link there.
pub(crate) fn folder(root: &Path, name: &str) -> Result<PathBuf, String> {
    if !plain_folder(name) {
        return Err(at(
            "a run's folder is named by letters, digits, '.', '_' and '-', at most 128, not \
             starting with '.'",
            format!("it stands in {RUNS}/ of the root and is never a path"),
        ));
    }
    let dir = root.join(RUNS).join(name);
    let found = std::fs::symlink_metadata(&dir).map_err(|e| {
        at(
            "the run's folder cannot be looked at",
            format!("{name}: {e}"),
        )
    })?;
    if !found.is_dir() {
        return Err(at("the run's folder is a link or no directory", name));
    }
    Ok(dir)
}

/// `record` is the one `act` named when it was written down.
pub(crate) fn is_the_one(record: &Record, act: &Added) -> Result<(), String> {
    if record.head != act.head || record.plan != act.plan {
        return Err(at(
            "the folder holds another run than the one that was added",
            format!("head={}, added={}", record.head, act.head),
        ));
    }
    Ok(())
}

/// The run `act` added, read and verified now.
pub fn load(root: &Path, act: &Added) -> Result<Loaded, String> {
    let dir = folder(root, &act.folder)?;
    let record = read(&dir)?;
    is_the_one(&record, act)?;
    let checked = check_against(&dir, &record)?;
    // The end is the record's last event, so a log that shows nothing less
    // than the record has its end.
    if checked.missing > 0 {
        return Err(at(
            "the run's events log is not finished",
            format!("shown={}, missing={}", checked.shown, checked.missing),
        ));
    }
    Ok(Loaded {
        record,
        events: checked.log.events,
    })
}

/// Adds the closed run in `root/runs/NAME`: fills its events log from its
/// record, checks the two, and writes the entry. `who` is a name of
/// `principals` whose role may start a run. Nobody proves here to be `who`:
/// whoever can run this can write the root.
pub fn add(
    root: &Path,
    principals: &Principals,
    who: &str,
    name: &str,
) -> Result<(Added, usize), String> {
    let Some(by) = principals.iter().find(|p| p.name() == who) else {
        return Err(at("the principals file has no such name", who));
    };
    if by.role() == Role::Viewer {
        return Err(at("a viewer adds no run", who));
    }
    om_private::keep(root)?;
    om_private::keep(&root.join(RUNS))?;
    let dir = folder(root, name)?;
    let mut acts = Acts::open(&root.join(EDGE_LOG))?;
    let torn = acts.torn();
    let record = read(&dir)?;
    // Asked before the run's folder is written to.
    acts.is_new(name, &record.head)?;
    fill(&dir)?;
    let act = acts.add(NewRun {
        principal: Digest(by.credential().digest().0),
        name: who.to_string(),
        head: record.head,
        plan: record.plan,
        folder: name.to_string(),
    })?;
    load(root, &act)?;
    Ok((act, torn))
}
