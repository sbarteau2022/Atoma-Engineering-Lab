//! One started run, from its entry in `edge.log` to its end (packet EDGE-5,
//! ONE_MIND.md §3.4.2.1).
//!
//! ```text
//! ROOT/starts/ID/plan.txt   the plan, as the library had it
//! ROOT/starts/ID/task.txt   the task
//! ROOT/starts/ID/said       what om-loop wrote; locked while its process lives
//! ROOT/starts/ID/cancel     made to ask the run to close
//! ROOT/runs/ID/             the run, made by om-loop
//! ```
//!
//! The thread that starts the process waits for it: on Linux the process is
//! killed when that thread ends, so an edge that is killed leaves none.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! source file is carried.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant};

use om_jail::tree;
use om_private::NotKept;

use crate::acts::{Added, How, Started};
use crate::plans::{command, keep_out, Plan};
use crate::record::{dispatch_finished, fill_from, read, Filled, Record};
use crate::root::{folder, is_the_one, RUNS};

pub const STARTS: &str = "starts";
/// How long a run that was asked to close may take before it is stopped.
pub const GRACE: Duration = Duration::from_secs(10);
/// Between two looks at a process.
const LOOK: Duration = Duration::from_millis(200);
/// How long an edge that starts waits for the process of an earlier one.
const SETTLE: Duration = Duration::from_secs(3);

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.start: {what} ({detail})")
}

fn place(root: &Path, run: &Started) -> PathBuf {
    root.join(STARTS).join(run.folder())
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    om_private::write_new_own(path, bytes).map_err(|e| {
        at(
            "cannot write a file of the start",
            format!("{}: {e}", path.display()),
        )
    })
}

/// Starts the process of `run`. It is given the files of the run's start, the
/// run's folder to make, the paths it must keep out (`--keep-out`), and of the
/// environment `PATH` and `TMPDIR`.
fn spawn(
    root: &Path,
    (program, keep): (&Path, &[PathBuf]),
    plan: &Plan,
    run: &Started,
    task: &str,
) -> Result<(Child, tree::Tree), String> {
    let runs = root.join(RUNS);
    om_private::keep(&root.join(STARTS))?;
    om_private::keep(&runs)?;
    let (place, out) = (place(root, run), runs.join(run.folder()));
    om_private::keep_empty(&place).map_err(|e| match e {
        NotKept::Holds => at("the start's folder holds something", place.display()),
        NotKept::Refused(why) => why,
    })?;
    // What stands there would be read as this run's record.
    if std::fs::symlink_metadata(&out).is_ok() {
        return Err(at("something stands at the run's folder", out.display()));
    }
    let [file, task_file] = ["plan.txt", "task.txt"].map(|f| place.join(f));
    write_new(&file, &plan.bytes)?;
    write_new(&task_file, task.as_bytes())?;
    let no = |e: std::io::Error| at("cannot start the program", e);
    let said = om_private::new_own(&place.join("said")).map_err(no)?;
    // The lock is on the open file, which the process shares: it stands until
    // the last of the two is gone.
    said.try_lock()
        .map_err(|e| at("cannot lock its words", e))?;
    let mut c = command(program);
    c.args(["template", "run"])
        .arg(&file)
        .arg("--out")
        .arg(&out)
        .arg("--cancel-file")
        .arg(place.join("cancel"));
    keep_out(&mut c, keep);
    c.arg(&task_file)
        .current_dir(&place)
        .stdout(said.try_clone().map_err(no)?)
        .stderr(said);
    tree::start(&mut c).map_err(no)
}

/// Runs `run` to its end on this thread, and says what ended it when it was
/// not the run itself. `look` is called each time it is looked at, and says
/// whether the edge stops. Then, and at its wall, it is asked to close; what
/// is there [`GRACE`] later is ended.
pub(crate) fn attend(
    root: &Path,
    program: (&Path, &[PathBuf]),
    plan: &Plan,
    run: &Started,
    task: &str,
    mut look: impl FnMut() -> bool,
) -> (How, Option<String>) {
    let (mut child, mut all) = match spawn(root, program, plan, run, task) {
        Ok(started) => started,
        Err(why) => return (How::NotStarted, Some(why)),
    };
    let wall = Instant::now() + plan.wall;
    let mut asked: Option<(Instant, How)> = None;
    let mut why = None;
    let how = loop {
        let stop = look();
        match child.try_wait() {
            Ok(None) => {}
            Ok(Some(status)) => {
                if let Some((_, how)) = asked {
                    break how;
                }
                why = (!status.success()).then(|| at("the program failed", status));
                break How::NotClosed;
            }
            Err(e) => {
                why = Some(at("cannot wait for the program", e));
                break How::NotClosed;
            }
        }
        match asked {
            Some((since, how)) if since.elapsed() >= GRACE => break how,
            Some(_) => {}
            None => {
                let now = Instant::now();
                let how = match (now >= wall, stop) {
                    (true, _) => Some(How::Wall),
                    (_, true) => Some(How::EdgeStopped),
                    _ => None,
                };
                if let Some(how) = how {
                    asked = Some((now, how));
                    why = write_new(&place(root, run).join("cancel"), b"").err();
                }
            }
        }
        std::thread::sleep(LOOK);
    };
    // Also after it ended by itself: what it left running is ended.
    let ended = all.end(&mut child, tree::END_BOUND);
    (how, why.or(ended.err()))
}

/// The run's record, and its events log filled; a coordinated run whose
/// dispatch did not finish has none, whatever its coordinator wrote. It is
/// what makes it a run like one that was added. A log that could not be
/// filled does not undo the record: the run closed, and the next edge that
/// starts fills it ([`refill`]). What went wrong is given beside it.
pub(crate) fn whole(root: &Path, run: &Started) -> Result<(Record, Option<String>), String> {
    let dir = folder(root, &run.folder())?;
    let record = read(&dir)?;
    dispatch_finished(&dir)?;
    let unfilled = fill_from(&dir, &record.events).err();
    Ok((record, unfilled))
}

/// Finishes the events log of a started run whose record is still the one
/// `act` names; another's is not written to.
pub(crate) fn refill(root: &Path, act: &Added) -> Result<Filled, String> {
    let dir = folder(root, &act.folder)?;
    let record = read(&dir)?;
    is_the_one(&record, act)?;
    fill_from(&dir, &record.events)
}

/// What ended a run whose edge is gone, when its record does not say: found
/// at the next start. A process of it that is still there refuses the start.
pub(crate) fn left(root: &Path, run: &Started) -> Result<How, String> {
    let path = place(root, run).join("said");
    let said = match File::open(&path) {
        Ok(f) => f,
        // It is made just before the process.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(How::NotStarted),
        Err(e) => return Err(at("cannot look at a run left behind", e)),
    };
    let since = Instant::now();
    loop {
        match said.try_lock() {
            Ok(()) => return Ok(How::EdgeStopped),
            Err(TryLockError::Error(e)) => return Err(at("cannot look at a run left behind", e)),
            Err(TryLockError::WouldBlock) if since.elapsed() < SETTLE => std::thread::sleep(LOOK),
            Err(TryLockError::WouldBlock) => {
                return Err(at(
                    "a run that an earlier edge started is still going; stop its om-loop first",
                    format!("run={}", run.folder()),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{Digest, RunId};

    fn root(tag: &str) -> (PathBuf, Started) {
        let d = std::env::temp_dir().join(format!("om-ares-start-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        om_private::keep(&d).unwrap();
        let run = Started {
            seq: 0,
            principal: Digest([1; 32]),
            name: "ann".into(),
            run: RunId([7; 32]),
            library: Digest([2; 32]),
            request: Digest([3; 32]),
            program: Digest([4; 32]),
            ended: None,
        };
        (d, run)
    }

    fn plan() -> Plan {
        Plan {
            name: "one".into(),
            digest: Digest([2; 32]),
            bytes: b"a plan".to_vec(),
            wall: Duration::from_secs(30),
            coordinated: false,
            seat: false,
        }
    }

    /// Its record would be read as this run's.
    #[test]
    fn what_stands_at_a_runs_place_starts_nothing() {
        for at in [RUNS, STARTS] {
            let (root, run) = root(at);
            let there = root.join(at).join(run.folder());
            om_private::keep(&root.join(at)).unwrap();
            om_private::keep(&there).unwrap();
            std::fs::write(there.join("loop.log"), b"x").unwrap();
            let program = Path::new("/usr/bin/true");
            let (how, why) = attend(&root, (program, &[]), &plan(), &run, "x", || false);
            assert_eq!(how, How::NotStarted);
            assert!(why.unwrap().contains(&run.folder()));
            assert_eq!(std::fs::read_dir(&there).unwrap().count(), 1);
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn what_an_earlier_edge_left_is_told_from_what_still_goes() {
        let (root, run) = root("left");
        assert_eq!(left(&root, &run), Ok(How::NotStarted));
        om_private::keep(&root.join(STARTS)).unwrap();
        om_private::keep(&place(&root, &run)).unwrap();
        assert_eq!(left(&root, &run), Ok(How::NotStarted));
        let said = om_private::new_own(&place(&root, &run).join("said")).unwrap();
        said.try_lock().unwrap();
        let why = left(&root, &run).unwrap_err();
        assert!(why.contains("still going") && why.contains(&run.folder()));
        drop(said);
        assert_eq!(left(&root, &run), Ok(How::EdgeStopped));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A program of these lines, in the root.
    fn program(root: &Path, lines: &str) -> PathBuf {
        let at = root.join("program");
        std::fs::write(&at, format!("#!/bin/sh\n{lines}\n")).unwrap();
        let may = <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700);
        std::fs::set_permissions(&at, may).unwrap();
        at
    }

    #[test]
    fn a_run_that_ends_by_itself_says_why_only_when_it_failed() {
        for (tag, program, failed) in [
            ("good", "/usr/bin/true", false),
            ("bad", "/usr/bin/false", true),
        ] {
            let (root, run) = root(tag);
            let program = (Path::new(program), &[][..]);
            let (how, why) = attend(&root, program, &plan(), &run, "x", || false);
            assert_eq!(how, How::NotClosed);
            assert_eq!(
                why.is_some_and(|w| w.contains("the program failed")),
                failed
            );
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    /// It is asked to close, by the file it was given, and has time to.
    #[test]
    fn a_run_asked_to_close_is_waited_for() {
        let (root, run) = root("asked");
        let closed = root.join("closed");
        let lines = format!(
            "while [ ! -e \"$7\" ]; do sleep 0.05; done\nsleep 0.5\ntouch '{}'",
            closed.display()
        );
        let program = program(&root, &lines);
        let (how, why) = attend(&root, (&program, &[]), &plan(), &run, "x", || true);
        assert_eq!((how, why), (How::EdgeStopped, None));
        assert!(closed.is_file());
        std::fs::remove_dir_all(root).unwrap();
    }

    /// At its wall, and ten seconds after it was asked in vain.
    #[test]
    fn a_run_that_does_not_close_is_stopped_after_its_grace() {
        let (root, run) = root("grace");
        let program = program(&root, "exec sleep 60");
        let plan = Plan {
            wall: Duration::ZERO,
            ..plan()
        };
        let since = Instant::now();
        let (how, why) = attend(&root, (&program, &[]), &plan, &run, "x", || false);
        assert_eq!((how, why), (How::Wall, None));
        let took = since.elapsed();
        assert!(took >= Duration::from_secs(10) && took < Duration::from_secs(40));
        std::fs::remove_dir_all(root).unwrap();
    }

    /// An earlier edge's process that ends soon after this one starts is
    /// waited for; what cannot be looked at is no run that never started.
    #[test]
    fn a_process_that_is_about_to_end_is_waited_for() {
        let (root, run) = root("settle");
        om_private::keep(&root.join(STARTS)).unwrap();
        std::fs::write(place(&root, &run), b"no folder").unwrap();
        assert!(left(&root, &run).unwrap_err().contains("cannot look"));
        std::fs::remove_file(place(&root, &run)).unwrap();
        om_private::keep(&place(&root, &run)).unwrap();
        let said = om_private::new_own(&place(&root, &run).join("said")).unwrap();
        said.try_lock().unwrap();
        let goes = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            said.unlock().unwrap();
        });
        assert_eq!(left(&root, &run), Ok(How::EdgeStopped));
        goes.join().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
