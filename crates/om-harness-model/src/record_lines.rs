//! Lines the commands of `om-loop` write into their own records about the
//! folder a command keeps and about who can read a credential it holds
//! (packet HARDEN-1, second review, findings HV2-2 to HV2-8).
//!
//! Provenance: written in this repository 2026-12-24, packet HARDEN-1. No
//! source file is carried.
//!
//! The single run (`main.rs`), the dispatcher, the arms runner and the kit
//! trial say these things in the same words, so the words are here once.

use om_private::{Again, Held, Kept, Lost};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// What `om_private::hide_from_other_processes` answered in `main`.
static HIDDEN: OnceLock<bool> = OnceLock::new();

/// Keeps what `om_private::hide_from_other_processes` answered, for
/// the credential lines (second review, finding HV2-7). `main` calls it
/// once, first thing; a second call changes nothing.
pub fn note_hidden(hidden: bool) {
    let _ = HIDDEN.set(hidden);
}

/// Whether this process is hidden from the other processes of its user.
/// False when nothing was noted, so a caller that never asked the system
/// does not claim it.
pub fn is_hidden() -> bool {
    HIDDEN.get().copied().unwrap_or(false)
}

/// The record line of a folder that stood open to other accounts when the
/// command took it and was closed then (second review, finding HV2-5).
pub const STOOD_OPEN: &str = "run-folder: stood open to other accounts before this run and was closed at its start (mode 0700); an account that had it open then can still read what it held\n";

/// What a command cannot say of its folder when it ends. Each is an error of
/// the command, whatever else it did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unkept {
    /// The folder is closed, and its name is not safe to use, for this
    /// reason ([`om_private::Lost::Name`]).
    Name(String),
    /// The folder could not be closed.
    Open(String),
}

impl Unkept {
    /// The error of a command that ends with it: `folder` says whose folder
    /// it is, and `record` which file holds its lines.
    pub fn error(&self, folder: &str, record: &str) -> String {
        match self {
            Unkept::Name(why) => format!(
                "{folder} is closed to other accounts, but its name is not safe to use (see {record}): {why}"
            ),
            Unkept::Open(why) => {
                format!("{folder} is not closed to other accounts (see {record}): {why}")
            }
        }
    }
}

/// The record lines of a look at a folder, empty when nothing had changed,
/// and what the command cannot say of it.
pub type Look = (String, Option<Unkept>);

/// Looks at a command's folder again when the command ends, and closes it
/// if a command it started opened it. A command whose answer holds an
/// [`Unkept`] does not report success.
///
/// Review findings HC-5 and JW-3: the jail does not govern a file's mode
/// (Landlock has no such right), and the folder belongs to the user the
/// model's commands run as, so one command (`chmod 755 ..`) opens it while
/// the run is going. The folder is therefore looked at again when the run
/// ends, before `run.txt` is written, and the record says that other
/// accounts could read what it held meanwhile.
///
/// Second review, finding HV2-3: the check is
/// [`om_private::keep_again`], which closes the folder whatever was
/// done to its mode. `keep` refused a folder with the sticky bit set
/// (`chmod 1777 ..`) as a shared directory and left it open. Finding HV2-4:
/// the dispatcher, the arms runner and the kit trial ask the same of their
/// own folder and of a stopped child's.
///
/// Final review, J-12: the folder is asked through what the command has
/// held since it took it ([`om_private::Held::keep_again`]). A command that
/// opened the folder and took this account's right to enter the directory
/// above kept the check by name from looking, and the folder stayed open.
/// Now it is closed first; when its name is lost all the same, the line says
/// both ([`Unkept::Name`]) and the command still reports no success.
pub fn folder_at_the_end(out: &mut Held) -> Look {
    look(out, OPENED_DURING, MADE_AT_THE_END, None)
}

/// The record line of a folder the end check found open and closed.
const OPENED_DURING: &str = "run-folder: opened to other accounts during the run (a command changed its mode); closed again at the end (mode 0700). What it held was readable by them meanwhile.\n";

/// The record line of a folder the end check did not find at its name.
const MADE_AT_THE_END: &str =
    "run-folder: moved away or removed during the run and made again at the end (mode 0700)\n";

/// One look at a folder, which closes it. `opened` is the line of a folder
/// that stood open, `made` the line of one that was gone from its name; a
/// folder that was both gets both. `before` is what an earlier look could
/// not say of it: that stands, and a name that was lost then is not said a
/// second time.
fn look(out: &mut Held, opened: &str, made: &str, before: Option<Unkept>) -> Look {
    let or_nothing = |said: bool, line: &str| {
        if said {
            line.to_string()
        } else {
            String::new()
        }
    };
    let (line, unkept) = match out.keep_again() {
        Ok(Again::Stood) => (String::new(), None),
        Ok(Again::Closed) => (opened.to_string(), None),
        Ok(Again::Made { was_open }) => (or_nothing(was_open, opened) + made, None),
        Err(Lost::Name { was_open, why }) => {
            let mut line = or_nothing(was_open, opened);
            if !matches!(before, Some(Unkept::Name(_))) {
                line.push_str(&format!(
                    "run-folder: closed to other accounts (mode 0700), but its name is not safe to use: {why}\n"
                ));
            }
            (line, Some(Unkept::Name(why)))
        }
        Err(Lost::Open(why)) => (
            format!("run-folder: NOT closed to other accounts: {why}\n"),
            Some(Unkept::Open(why)),
        ),
    };
    match unkept {
        Some(Unkept::Open(_)) => (line, unkept),
        _ => (line, before.or(unkept)),
    }
}

/// Where a command writes in its folder once it was looked at: under its
/// name, or, when the name is not safe to use, by the way that does not go
/// by it ([`om_private::Held::way`]). What a command wrote by name then went
/// to whatever stood there, and an ordinary user who may not enter the way
/// had no record at all. Where the system gives no such way, nothing is
/// written, and the error says so.
fn way(out: &Held, unkept: Option<&Unkept>) -> Result<PathBuf, String> {
    match unkept {
        Some(Unkept::Name(why)) => out.way().ok_or_else(|| {
            format!(
                "nothing more is written into the folder {}: its name is not safe to use, and this system gives no other way to it: {why}",
                out.dir().display()
            )
        }),
        _ => Ok(out.dir().to_path_buf()),
    }
}

/// The end check of a child's run folder, asked by the command that started
/// the child (second review, finding HV2-4). A child that ends by itself
/// closes its own folder; one that was stopped at its wall, or ended by a
/// signal or a panic, did not get to. `name` is the folder's path under the
/// parent's own, and the line names it: `run-folder of NAME: ...`, in the
/// words of [`folder_at_the_end`]. Empty when the folder stood closed.
fn child_folder_at_the_end(dir: &mut Held, name: &str) -> String {
    of(name, &folder_at_the_end(dir).0)
}

/// The run-folder lines `lines`, said of the folder `name` under the
/// command's own.
fn of(name: &str, lines: &str) -> String {
    lines
        .split_inclusive('\n')
        .map(|line| match line.strip_prefix("run-folder:") {
            Some(rest) => format!("run-folder of {name}:{rest}"),
            None => line.to_string(),
        })
        .collect()
}

/// What a command that starts runs says about the credential they hold
/// (second review, finding HV2-8): the dispatcher, the arms runner and the
/// kit trial print nothing of their own, and each child's warning went to a
/// file. The warning is printed here once, on this command's standard
/// error, when the children would print it; the line is the children's
/// ([`Reach::line`]) and goes into this command's own record. Empty when
/// the runs name no credential.
pub fn children_s_reach(command: &str, reach: &Reach) -> String {
    let (line, warn) = reach.line();
    if warn {
        eprint!("om-loop {command}: warning: its runs: {line}");
    }
    line
}

/// The record line of a run's folder that was opened again after the end
/// check and closed at the second look, right before the record was
/// written (review of the second round's fixes, finding H4-6).
pub const OPENED_AGAIN: &str = "run-folder: opened to other accounts again after the run's loop, while its record was written; closed again (mode 0700). What it held was readable by them meanwhile.\n";

/// The record line of a run's folder that was gone from its name at the
/// second look.
const MADE_AFTER_THE_LOOP: &str = "run-folder: moved away or removed after the run's loop, while its record was written, and made again (mode 0700)\n";

/// What a run needs to finish its folder when it leaves in an error
/// (second review, finding HV2-1). The single run puts one beside its
/// folder as soon as the folder is taken.
#[derive(Debug)]
pub struct FolderEnd {
    /// The run's folder, held since the run took it.
    pub out: Held,
    /// The record lines known when the folder was taken: the paths given to
    /// the jail and who can read the credential.
    pub lines: String,
    /// [`STOOD_OPEN`] for a folder that stood open before the run, or
    /// nothing.
    pub before: &'static str,
    /// What the end check answered, once it has run.
    pub checked: Option<Look>,
    /// What the second look answered, once it has run
    /// ([`FolderEnd::before_the_record`]).
    pub again: Option<Look>,
    /// `run.txt` was written.
    pub recorded: bool,
}

impl FolderEnd {
    /// The end check ([`folder_at_the_end`]), run once: the first call
    /// closes the folder and every call gives that answer. A run asks right
    /// after its loop ends, before the first write that follows: the close
    /// gives the owner its own rights back, so those writes can succeed.
    pub fn check(&mut self) -> Look {
        let out = &mut self.out;
        self.checked
            .get_or_insert_with(|| folder_at_the_end(out))
            .clone()
    }

    /// The second look, right before the run's record is written (review
    /// of the second round's fixes, finding H4-6). The end check stands
    /// before the transcript, the replay and the judges, because its close
    /// gives the owner its rights back for those writes. A process the run
    /// started that outlives the loop can change the folder's mode after
    /// it, and the record said nothing. So the folder is asked once more
    /// ([`om_private::keep_again`]), once: a folder that was opened
    /// again is closed and the record gets one more line
    /// ([`OPENED_AGAIN`]); one that cannot be closed, or whose name is lost,
    /// gets its line, and the run reports it as its error. A folder whose
    /// name the end check found lost is asked again too: it is closed
    /// through what the run holds, whatever its name does. One that could
    /// not be closed is not asked again: the record says so already.
    ///
    /// Gives both answers: the end check's line and then this look's, and
    /// what the run cannot say of its folder.
    pub fn before_the_record(&mut self) -> Look {
        let (first, unkept) = self.check();
        if matches!(unkept, Some(Unkept::Open(_))) {
            return (first, unkept);
        }
        let out = &mut self.out;
        let (second, unkept) = self
            .again
            .get_or_insert_with(|| look(out, OPENED_AGAIN, MADE_AFTER_THE_LOOP, unkept))
            .clone();
        (format!("{first}{second}"), unkept)
    }

    /// Where the run writes in its folder after its last look at it: by its
    /// name, or by the way the run holds when the name is not safe to use.
    pub fn way(&self) -> Result<PathBuf, String> {
        let last = self.again.as_ref().or(self.checked.as_ref());
        way(&self.out, last.and_then(|(_, unkept)| unkept.as_ref()))
    }

    /// Finishes the folder of a run that ended in the error `why`, and
    /// gives the error to report. The folder is closed if it was not yet,
    /// and what the check found is said on standard error. When the plan
    /// was written and no record was, a short `run.txt` is written: that
    /// the run ended in an error, the error on one line, and the lines of
    /// the jail's paths, the credential and the folder. A dispatcher reads
    /// it as a failed child (`outcome: none`, the `error:` line, no
    /// `log_head:`). An error before the plan was written leaves no record,
    /// so a second try into the same folder still works. Nothing is written
    /// through a name that already stands. A record that cannot be written
    /// is added to the error, which stays the run's own.
    ///
    /// Finding H4-6: the folder is looked at a second time here as well
    /// ([`FolderEnd::before_the_record`]), so an error that came after the
    /// end check does not leave a folder that was opened since.
    pub fn after_error(mut self, why: String) -> String {
        let (line, _) = self.before_the_record();
        for said in line.lines() {
            eprintln!("om-loop: {said}");
        }
        let Ok(out) = self.way() else {
            return why;
        };
        let stands = |name: &str| std::fs::symlink_metadata(out.join(name)).is_ok();
        if self.recorded || !stands("plan.bin") || stands("run.txt") {
            return why;
        }
        let text = format!(
            "outcome: none (the run ended in an error before its record was written)\nerror: {}\n{}{}{line}",
            why.replace(['\n', '\r'], " "),
            self.lines,
            self.before,
        );
        let record = out.join("run.txt");
        let written = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&record)
            .and_then(|mut file| std::io::Write::write_all(&mut file, text.as_bytes()));
        match written {
            Ok(()) => why,
            Err(e) => format!(
                "{why}; and the record of this error could not be written to {}: {e}",
                record.display()
            ),
        }
    }
}

/// The line a command keeps for its record when it found its own folder
/// open before it started a run, and closed it (review of the second
/// round's fixes, finding H4-1).
pub const OPENED_BEFORE_A_RUN: &str = "run-folder: opened to other accounts during the run (a command changed its mode); closed again before the next run was started (mode 0700). What it held was readable by them meanwhile.\n";

/// The line a command keeps when its folder was gone from its name before it
/// started a run.
const MADE_BEFORE_A_RUN: &str = "run-folder: moved away or removed while its runs were going and made again, empty (mode 0700)\n";

/// The line a command says on its way out of a folder that was gone from its
/// name after its end check.
const MADE_AT_THE_WAY_OUT: &str =
    "run-folder: moved away or removed after the command's end check and made again (mode 0700)\n";

/// The line a command says on its way out of a folder that was opened after
/// its end check. No record holds it: the record stands by then.
pub const OPENED_AT_THE_WAY_OUT: &str = "run-folder: opened to other accounts again after the command's end check; closed again on its way out (mode 0700). What it held was readable by them meanwhile.\n";

/// The folder of a command that starts runs (the arms runner, the kit
/// trial, the dispatcher), from when the command takes it to the command's
/// last way out. Review of the second round's fixes, finding H4-1.
///
/// A run's command can open the folder while the command is going (`chmod
/// 777` on its path; no jail governs a mode). The folder of the next run is
/// made with [`om_private::keep`], which refuses under a directory
/// every account can write: one such command ended an arms run early, with
/// its folder left open and no record. So the command closes its own folder
/// again before each run it starts ([`CommandFolder::before_a_run`]), and
/// its way out is one place ([`CommandFolder::to_the_end`]) that closes the
/// folder and says every line no record holds.
///
/// The directories between the folder and a run's (a cell of an arms run, an
/// arm of a trial, `slices` of a dispatch) are the command's own too, and a
/// run's command reaches them the same way: `chmod 777` one directory lower
/// ended the command as before. They are closed again as well
/// ([`CommandFolder::run`]), and once more at the end.
#[derive(Debug)]
pub struct CommandFolder {
    /// The folder, held since the command took it.
    out: Held,
    /// The directories between the command's folder and its runs' folders
    /// that the command has kept, each after the one it stands in.
    between_them: Vec<PathBuf>,
    /// The folders of the runs that are going, each held since the command
    /// made it: a run that is stopped cannot close its own.
    runs: Vec<Held>,
    /// The lines of the runs' own folders, as each end check found them.
    children: String,
    /// One line for each time the folder, or a directory between it and a
    /// run's, was found open before a run.
    between: String,
    /// What was lost before a run, which stops the command.
    lost: Option<Unkept>,
    /// What the end check answered, once it has run.
    checked: Option<Look>,
    /// The command's record stands, with these lines in it.
    recorded: bool,
}

impl CommandFolder {
    /// The folder `out`, which the command has just made closed or found
    /// empty and closed.
    pub fn taken(out: &Path) -> Result<CommandFolder, String> {
        Ok(CommandFolder {
            out: om_private::hold(out)?.0,
            between_them: Vec::new(),
            runs: Vec::new(),
            children: String::new(),
            between: String::new(),
            lost: None,
            checked: None,
            recorded: false,
        })
    }

    /// The folder's path.
    pub fn out(&self) -> &Path {
        self.out.dir()
    }

    /// The path of `dir` under the command's folder, as a line names it.
    fn name_of(&self, dir: &Path) -> String {
        let under = dir.strip_prefix(self.out.dir()).unwrap_or(dir);
        under.display().to_string()
    }

    /// Makes the folder of the next run closed ([`om_private::keep`]) and
    /// holds it until the run is asked for ([`CommandFolder::child`]).
    ///
    /// The directories between the command's folder and `dir` come first,
    /// each after the one it stands in: kept the first time, and closed
    /// again whatever a command did to its mode each time after that, with
    /// a line for the command's record. A folder that is held already (its
    /// start state was copied into it, and now the run is started) is asked
    /// again and not held twice.
    pub fn run(&mut self, dir: &Path) -> Result<(), String> {
        let mut above: Vec<PathBuf> = (dir.ancestors().skip(1))
            .take_while(|above| above.starts_with(self.out.dir()) && *above != self.out.dir())
            .map(Path::to_path_buf)
            .collect();
        above.reverse();
        for above in above {
            if self.between_them.contains(&above) {
                if om_private::keep_again(&above)? == Kept::Closed {
                    let line = of(&self.name_of(&above), OPENED_BEFORE_A_RUN);
                    self.between.push_str(&line);
                }
            } else {
                om_private::keep(&above)?;
                self.between_them.push(above);
            }
        }
        let Some(at) = self.runs.iter().position(|run| run.dir() == dir) else {
            self.runs.push(om_private::hold(dir)?.0);
            return Ok(());
        };
        match self.runs[at].keep_again() {
            Ok(Again::Stood) => {}
            Ok(Again::Closed) => {
                let line = of(&self.name_of(dir), OPENED_BEFORE_A_RUN);
                self.between.push_str(&line);
            }
            Ok(Again::Made { .. }) => {
                return Err(format!(
                    "the run's folder {} was moved away or removed after its start state was copied into it",
                    dir.display()
                ))
            }
            Err(Lost::Name { why, .. } | Lost::Open(why)) => return Err(why),
        }
        Ok(())
    }

    /// Closes the command's folder again, right before the folder of the
    /// next run or child is made. A folder that stood closed costs one
    /// look. One that a command had opened is closed, the command goes on,
    /// and a line is kept for its record ([`OPENED_BEFORE_A_RUN`]). A
    /// folder that was moved away or removed and made again, one whose name
    /// is lost and one that cannot be closed end the command with an error
    /// that says so.
    ///
    /// With runs in parallel a command that is still going can open the
    /// folder again between this close and the making of the run's folder.
    /// That making then refuses, and the command ends in that error with
    /// its folder closed on the way out. The close is not tried in a loop.
    pub fn before_a_run(&mut self) -> Result<(), String> {
        let (line, lost) = look(&mut self.out, OPENED_BEFORE_A_RUN, MADE_BEFORE_A_RUN, None);
        self.between.push_str(&line);
        self.lost = lost;
        if self.lost.is_some() {
            return Err(
                "no further run is started: the command's folder could not be kept closed under its name before it"
                    .to_string(),
            );
        }
        if line.ends_with(MADE_BEFORE_A_RUN) {
            return Err(format!(
                "the command's folder {} was moved away or removed while its runs were going and has been made again, empty (mode 0700): what the runs wrote is not in it, so no further run is started. Start the command again into a new folder.",
                self.out.dir().display()
            ));
        }
        Ok(())
    }

    /// The end check of a run's own folder ([`child_folder_at_the_end`]),
    /// asked by the command once the run ended or was stopped. The line is
    /// returned for the command's record and kept for a way out that
    /// writes none.
    pub fn child(&mut self, dir: &Path, name: &str) -> String {
        let line = self.stopped(dir, name);
        self.children.push_str(&line);
        line
    }

    /// [`CommandFolder::child`] on a way out that says the line beside its
    /// own error: it is not kept. A run whose folder was never made has
    /// nothing to close.
    pub fn stopped(&mut self, dir: &Path, name: &str) -> String {
        match self.runs.iter().position(|run| run.dir() == dir) {
            Some(at) => child_folder_at_the_end(&mut self.runs.swap_remove(at), name),
            None => String::new(),
        }
    }

    /// The lines of the runs' own folders so far, for the command's record.
    pub fn children(&self) -> &str {
        &self.children
    }

    /// The end check of the command's folder, run once: the first call
    /// closes the folder and every call gives that answer. The text is the
    /// folder's own lines for the command's record: the lines kept before a
    /// run, then the end check's, then those of the directories between the
    /// folder and its runs'. A name that was lost before a run stays lost;
    /// the folder is closed all the same.
    pub fn at_the_end(&mut self) -> Look {
        if self.checked.is_none() {
            let (mut line, unkept) = match self.lost.take() {
                lost @ Some(Unkept::Open(_)) => (String::new(), lost),
                lost => look(&mut self.out, OPENED_DURING, MADE_AT_THE_END, lost),
            };
            for above in &self.between_them {
                let name = self.name_of(above);
                match om_private::keep_again(above) {
                    Ok(Kept::Stood) => {}
                    Ok(Kept::Closed) => line.push_str(&of(&name, OPENED_DURING)),
                    Ok(Kept::Made) => line.push_str(&of(&name, MADE_AT_THE_END)),
                    // The command's own folder has said it already.
                    Err(_) if unkept.is_some() => {}
                    // Not the command's error: its own folder is closed, and
                    // no other account passes it.
                    Err(why) => line.push_str(&format!(
                        "run-folder of {name}: NOT closed to other accounts: {why}\n"
                    )),
                }
            }
            self.checked = Some((format!("{}{line}", self.between), unkept));
        }
        self.checked.clone().unwrap_or_default()
    }

    /// Where the command writes in its folder after the end check: by its
    /// name, or by the way the command holds when the name is not safe to
    /// use.
    pub fn way(&self) -> Result<PathBuf, String> {
        let unkept = self
            .checked
            .as_ref()
            .and_then(|(_, unkept)| unkept.as_ref());
        way(&self.out, unkept)
    }

    /// The command's record was written with the lines in it.
    pub fn recorded(&mut self) {
        self.recorded = true;
    }

    /// What a command's way out gives: its result, and the run-folder lines
    /// that stand in no record. The end check runs here if it had not, and
    /// the folder is asked a last time, through what the command holds: what
    /// a run started can open it after the end check. The folder of a run
    /// that was never asked for is asked for here. When no record holds the
    /// lines, what the command cannot say of its folder is added to its
    /// error, which stays its first; a command that had no error gets this
    /// one. When a record holds them, only what was found since is said.
    fn leave<T>(mut self, result: Result<T, String>) -> (Result<T, String>, String) {
        let (own, unkept) = self.at_the_end();
        let mut late = String::new();
        for mut run in std::mem::take(&mut self.runs) {
            let name = self.name_of(run.dir());
            late.push_str(&child_folder_at_the_end(&mut run, &name));
        }
        let said = self.recorded && unkept.is_some();
        let unkept = match unkept {
            open @ Some(Unkept::Open(_)) => open,
            before => {
                let (opened, made) = (OPENED_AT_THE_WAY_OUT, MADE_AT_THE_WAY_OUT);
                let (line, unkept) = look(&mut self.out, opened, made, before);
                late.push_str(&line);
                unkept
            }
        };
        let unsaid = if self.recorded {
            late
        } else {
            format!("{}{own}{late}", self.children)
        };
        let result = match unkept {
            Some(unkept) if !said => {
                let folder = format!("the command's folder {}", self.out.dir().display());
                let lost = unkept.error(&folder, "standard error");
                Err(match result {
                    Err(first) => format!("{first}; and {lost}"),
                    Ok(_) => lost,
                })
            }
            _ => result,
        };
        (result, unsaid)
    }

    /// Runs the body of the command `command` and finishes its folder on
    /// every way out (finding H4-1). The body puts its folder into the slot
    /// as soon as it has taken it. Every `?` of the body, before the end
    /// check or between the check and the write of the record, then comes
    /// through here: the folder is closed, and each run-folder line that
    /// stands in no record is printed on standard error, `om-loop COMMAND:
    /// run-folder: ...`, before the caller prints the error.
    pub fn to_the_end<T>(
        command: &str,
        body: impl FnOnce(&mut Option<CommandFolder>) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut slot = None;
        let result = body(&mut slot);
        let Some(folder) = slot else {
            return result;
        };
        let (result, unsaid) = folder.leave(result);
        for line in unsaid.lines() {
            eprintln!("om-loop {command}: {line}");
        }
        result
    }
}

/// Review finding JW-6. The MCP server is started with a cleared
/// environment and the configured one, in `OUT/work`, with no Landlock
/// domain, every capability of the run's user and the network. What one of
/// its tools does with the model's arguments happens outside the shell's
/// jail, and its working directory is the one the jailed shell writes. The
/// server is the operator's choice and pinned by hash; a jail of its own is
/// owed (ONE_MIND.md §8.4.48).
pub const MCP_CONFINEMENT: &str = "mcp-confinement: os=none cwd=work (the server runs outside the shell's jail, as this user, with the network; the jailed shell writes its working directory)\n";

/// The `mcp-confinement:` line of a run, from what the run has (second
/// review, finding HV2-11). [`MCP_CONFINEMENT`] spoke of a jailed shell for
/// every run. It stays, byte for byte, for a run that has one. A run whose
/// shell has no jail (`--unjailed-shell`) and a run with no shell
/// (`--no-executor`, `--no-builtin-tools`, `--work-plans`) say that there
/// is no jailed shell. `shell`: the run has the shell tool. The line is
/// written into `run.txt` only; no plan and no digest holds it.
/// The confinement line of a run whose MCP tools are an endpoint's (packet
/// MCP-HTTP): nothing runs here, and that URL is the tools' whole egress.
pub const MCP_REMOTE: &str =
    "mcp-confinement: remote (the tools are served at mcp_url; nothing of the server runs on this machine, and that URL is the only place they reach)\n";

pub fn mcp_confinement(shell: bool, unjailed: bool) -> String {
    let about_the_shell = match (shell, unjailed) {
        (true, false) => return MCP_CONFINEMENT.to_string(),
        (true, true) => {
            "its shell has no jail either (--unjailed-shell) and writes the same working directory"
        }
        (false, _) => "it has no shell tool",
    };
    format!(
        "mcp-confinement: os=none cwd=work (the server runs with no jail, as this user, with the network; there is no jailed shell in this run: {about_the_shell})\n"
    )
}

/// The options that name a run's credentials, in the one order every
/// record lists them: `--api-key-env` first, then `--key-env`. Review of
/// the second round's fixes, finding H4-7: a run's own record listed them
/// in this order and the line of the command that started it in the order
/// of the template, so the two lines could differ in the order of the
/// names. Both are built here.
pub fn credentials_named(api_key_env: Option<&str>, key_env: Option<&str>) -> Vec<String> {
    let mut named = Vec::new();
    if let Some(var) = api_key_env {
        named.push(format!("--api-key-env {var}"));
    }
    if let Some(var) = key_env {
        named.push(format!("--key-env {var}"));
    }
    named
}

/// What decides who can read a credential a run holds: the options that
/// name it, whose run it is, and what the run starts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reach {
    /// The options that name a credential, each as `--api-key-env VAR`.
    pub named: Vec<String>,
    /// The run is root's.
    pub root: bool,
    /// The process is hidden from the other processes of its user
    /// ([`is_hidden`]).
    pub hidden: bool,
    /// The run has the shell tool.
    pub shell: bool,
    /// `--unjailed-shell`.
    pub unjailed: bool,
    /// `--jail-v1-shell`, the jail that limits files only.
    pub first_jail: bool,
    /// The run has work plans or a kit's tools.
    pub plans: bool,
    /// The run has a gate, whose command has no jail.
    pub gate: bool,
    /// The run starts an MCP server, which has no jail.
    pub mcp: bool,
}

impl Reach {
    /// The reach of a run started with a dispatch template's arguments
    /// (`crate::dispatch::Template::child_args`), by the user and from the
    /// kind of process this one is. A template gives no gate and no MCP
    /// server; the arms runner and the kit trial set `gate` and `plans` for
    /// what they add.
    ///
    /// Finding H4-7: the names are listed as the child lists them
    /// ([`credentials_named`]), whatever their order in the template; an
    /// option given twice counts once, with its last value, as the child
    /// reads it.
    pub fn of_template(args: &[String]) -> Reach {
        let mut reach = Reach {
            root: om_private::user() == Some(0),
            hidden: is_hidden(),
            shell: true,
            ..Reach::default()
        };
        let (mut api_key_env, mut key_env) = (None, None);
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--api-key-env" => api_key_env = it.next().map(String::as_str).or(api_key_env),
                "--key-env" => key_env = it.next().map(String::as_str).or(key_env),
                "--unjailed-shell" => reach.unjailed = true,
                "--jail-v1-shell" => reach.first_jail = true,
                "--no-executor" => reach.shell = false,
                "--work-plans" => (reach.shell, reach.plans) = (false, true),
                other if crate::dispatch::VALUE_OPTIONS.contains(&other) => {
                    it.next();
                }
                _ => {}
            }
        }
        reach.named = credentials_named(api_key_env, key_env);
        reach
    }

    /// The variables the run names as credentials, without the options.
    pub fn variables(&self) -> Vec<String> {
        self.named
            .iter()
            .filter_map(|n| n.split_once(' ').map(|(_, var)| var.to_string()))
            .collect()
    }

    /// The `credential-reach:` line of a record, and whether the operator
    /// is warned at the start as well. Empty, with no warning, when the run
    /// names no credential.
    ///
    /// Review findings HC-3 and JW-2: `--api-key-env` and `--key-env` name
    /// variables of the process's environment, and the token is in its
    /// memory for the whole run. A hidden process (not dumpable) is closed
    /// to the other processes of its user, not to root: when the run is
    /// root's, what it starts that keeps root's capabilities reads the
    /// token whatever the process sets. That is the shell, a work plan's
    /// steps and a kit's tools under `--jail-v1-shell` or
    /// `--unjailed-shell`, the gate's command and the MCP server. The
    /// second jail drops every capability, and its commands are refused
    /// (measured 2026-12-24, kernel 6.18).
    ///
    /// Second review. Finding HV2-7: the line said "not dumpable" on a
    /// system that has no such switch; there it now says the process is not
    /// hidden. Finding HV2-2: the variable also stands in the environment
    /// of the process that started this one, which this process cannot
    /// change, and an ordinary user's command with no jail reads it there
    /// (`/proc/<parent>/environ`). Such a run names those commands and is
    /// warned. The first jail is not named as a reader for an ordinary
    /// user.
    ///
    /// Review of the second round's fixes, finding H4-9. The reason this
    /// text gave for that ("it has no capability to read another process
    /// with") is not the rule that holds: an ordinary user needs no
    /// capability to read a process of the same user that is not hidden,
    /// and the process that started this one is such a process. What was
    /// measured (2026-12-24, kernel 6.18.44, as an ordinary user, with the
    /// key in the environment of the process that started the run): a
    /// command in the first jail read that process's `/proc/<pid>/status`
    /// and was refused its `/proc/<pid>/environ`, and a command in the
    /// default jail got the same two answers. The look did not show which
    /// rule of the kernel refuses. The likely one is that a process inside
    /// a Landlock domain may not read the memory or the environment of a
    /// process outside it, whoever owns it; both jails are such domains.
    pub fn line(&self) -> (String, bool) {
        if self.named.is_empty() {
            return (String::new(), false);
        }
        let named = self.named.join(", ");
        let mut readers = Vec::new();
        if self.shell && self.unjailed {
            readers.push("the shell (--unjailed-shell)");
        } else if self.shell && self.first_jail && self.root {
            readers.push("the shell (--jail-v1-shell)");
        }
        if self.plans && self.first_jail && self.root {
            readers.push("a work plan's steps and a kit's tools (--jail-v1-shell)");
        }
        if self.gate {
            readers.push("the gate's command (no jail)");
        }
        if self.mcp {
            readers.push("the MCP server (no jail)");
        }
        let readers_text = readers.join("; ");
        if self.root {
            if readers.is_empty() {
                return (
                    format!("credential-reach: {named}: held by a process run as root; nothing this run starts keeps the capabilities that read it\n"),
                    false,
                );
            }
            return (
                format!("credential-reach: {named}: held by a process run as root, and what keeps root's capabilities can read it from this process: {readers_text}. Run as an ordinary user, or in the default jail with no gate and no MCP server.\n"),
                true,
            );
        }
        if !self.hidden {
            return (
                format!("credential-reach: {named}: held by a process that is not hidden on this system (it has no switch that closes a process to the others of its user), so every process of this user can read the variable from it, and root can. Run it on Linux, or as a user that runs nothing else.\n"),
                true,
            );
        }
        if readers.is_empty() {
            return (
                format!("credential-reach: {named}: held by a process no other process of this user can read (not dumpable); root can\n"),
                false,
            );
        }
        (
            format!("credential-reach: {named}: held by a process no other process of this user can read (not dumpable); root can. The process that started this one may still hold the variable, and what this run starts with no jail can read it there: {readers_text}. Give the key in a variable only this process holds, or run with the default jail and no gate and no MCP server.\n"),
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn named() -> Reach {
        Reach {
            named: vec!["--api-key-env K".to_string()],
            hidden: true,
            shell: true,
            ..Reach::default()
        }
    }

    /// The line an ordinary user's run in the default jail wrote before the
    /// second review: it stays byte for byte, and warns nobody.
    const TODAY: &str = "credential-reach: --api-key-env K: held by a process no other process of this user can read (not dumpable); root can\n";

    #[test]
    fn a_run_that_names_no_credential_writes_no_line() {
        let all = Reach {
            named: Vec::new(),
            unjailed: true,
            gate: true,
            mcp: true,
            ..named()
        };
        assert_eq!(all.line(), (String::new(), false));
        assert_eq!(Reach { root: true, ..all }.line(), (String::new(), false));
    }

    /// Second review, finding HV2-2: an ordinary user's run with a command
    /// that has no jail names it and warns; the default jail and the first
    /// jail keep the line of before.
    #[test]
    fn an_ordinary_user_s_line_names_what_runs_with_no_jail() {
        assert_eq!(named().line(), (TODAY.to_string(), false));
        let first = Reach {
            first_jail: true,
            plans: true,
            ..named()
        };
        assert_eq!(first.line(), (TODAY.to_string(), false));
        for (reach, readers) in [
            (
                Reach {
                    unjailed: true,
                    ..named()
                },
                "the shell (--unjailed-shell)",
            ),
            (
                Reach {
                    gate: true,
                    ..named()
                },
                "the gate's command (no jail)",
            ),
            (
                Reach {
                    mcp: true,
                    ..named()
                },
                "the MCP server (no jail)",
            ),
            (
                Reach {
                    unjailed: true,
                    gate: true,
                    mcp: true,
                    ..named()
                },
                "the shell (--unjailed-shell); the gate's command (no jail); the MCP server (no jail)",
            ),
        ] {
            let (line, warn) = reach.line();
            assert_eq!(
                line,
                format!("credential-reach: --api-key-env K: held by a process no other process of this user can read (not dumpable); root can. The process that started this one may still hold the variable, and what this run starts with no jail can read it there: {readers}. Give the key in a variable only this process holds, or run with the default jail and no gate and no MCP server.\n")
            );
            assert!(warn, "{line}");
        }
        // A run with no shell has no unjailed shell to name.
        let no_shell = Reach {
            shell: false,
            unjailed: true,
            ..named()
        };
        assert_eq!(no_shell.line(), (TODAY.to_string(), false));
    }

    /// Second review, finding HV2-7: a process the system did not hide says
    /// so, whatever the run starts, and never says "not dumpable".
    #[test]
    fn a_process_that_is_not_hidden_says_every_process_of_the_user_can_read_it() {
        for reach in [
            Reach {
                hidden: false,
                ..named()
            },
            Reach {
                hidden: false,
                unjailed: true,
                gate: true,
                ..named()
            },
        ] {
            let (line, warn) = reach.line();
            assert_eq!(
                line,
                "credential-reach: --api-key-env K: held by a process that is not hidden on this system (it has no switch that closes a process to the others of its user), so every process of this user can read the variable from it, and root can. Run it on Linux, or as a user that runs nothing else.\n"
            );
            assert!(warn && !line.contains("not dumpable"), "{line}");
        }
        // Nothing was noted in this test process, so it does not claim to be
        // hidden.
        assert!(!is_hidden());
    }

    /// The root lines of the first review stay byte for byte.
    #[test]
    fn root_s_lines_are_the_first_review_s() {
        let root = Reach {
            root: true,
            ..named()
        };
        assert_eq!(
            root.line(),
            (
                "credential-reach: --api-key-env K: held by a process run as root; nothing this run starts keeps the capabilities that read it\n"
                    .to_string(),
                false
            )
        );
        let open = Reach {
            first_jail: true,
            plans: true,
            gate: true,
            mcp: true,
            named: vec!["--api-key-env K".to_string(), "--key-env L".to_string()],
            ..root.clone()
        };
        assert_eq!(
            open.line(),
            (
                "credential-reach: --api-key-env K, --key-env L: held by a process run as root, and what keeps root's capabilities can read it from this process: the shell (--jail-v1-shell); a work plan's steps and a kit's tools (--jail-v1-shell); the gate's command (no jail); the MCP server (no jail). Run as an ordinary user, or in the default jail with no gate and no MCP server.\n"
                    .to_string(),
                true
            )
        );
        let unjailed = Reach {
            unjailed: true,
            hidden: false,
            ..root
        };
        let (line, warn) = unjailed.line();
        assert!(
            warn && line
                .contains("can read it from this process: the shell (--unjailed-shell). Run as"),
            "{line}"
        );
    }

    /// Second review, finding HV2-8: what a template's arguments say of the
    /// children's reach. A value is never taken for an option.
    #[test]
    fn a_template_s_arguments_give_the_children_s_reach() {
        let args = |list: &[&str]| -> Vec<String> { list.iter().map(|s| s.to_string()).collect() };
        let plain = Reach::of_template(&args(&["--model", "--unjailed-shell", "--max-turns", "3"]));
        assert!(
            plain.named.is_empty() && plain.shell && !plain.unjailed,
            "{plain:?}"
        );
        let keyed = Reach::of_template(&args(&[
            "--api-key-env",
            "A_KEY",
            "--library",
            "http://127.0.0.1:1/",
            "--key-env",
            "L_KEY",
            "--unjailed-shell",
        ]));
        assert_eq!(keyed.named, ["--api-key-env A_KEY", "--key-env L_KEY"]);
        assert_eq!(keyed.variables(), ["A_KEY", "L_KEY"]);
        assert!(keyed.shell && keyed.unjailed && !keyed.first_jail && !keyed.gate && !keyed.mcp);
        let plans = Reach::of_template(&args(&["--work-plans", "--jail-v1-shell"]));
        assert!(!plans.shell && plans.plans && plans.first_jail, "{plans:?}");
        let none = Reach::of_template(&args(&["--no-executor"]));
        assert!(!none.shell && !none.plans, "{none:?}");
        // What the command that starts such runs writes into its own
        // record is the runs' own line, and nothing when no key is named.
        assert_eq!(children_s_reach("dispatch", &plain), "");
        assert_eq!(children_s_reach("dispatch", &keyed), keyed.line().0);
        assert!(keyed
            .line()
            .0
            .starts_with("credential-reach: --api-key-env A_KEY, --key-env L_KEY: "));
    }

    /// Review of the second round's fixes, finding H4-7. A template that
    /// gives `--key-env` before `--api-key-env` gave a line with the names
    /// in that order, and each child's own record listed them the other
    /// way. The line is now the one a child would write. The control is a
    /// template in the child's order: the same line.
    #[test]
    fn a_template_s_credentials_are_listed_in_the_order_a_child_lists_them() {
        let args = |list: &[&str]| -> Vec<String> { list.iter().map(|s| s.to_string()).collect() };
        // What a child given both options lists in its own record.
        let child = credentials_named(Some("A_KEY"), Some("L_KEY"));
        assert_eq!(child, ["--api-key-env A_KEY", "--key-env L_KEY"]);
        let library = ["--library", "http://127.0.0.1:1/"];
        let child_s_order = Reach::of_template(&args(
            &[
                &["--api-key-env", "A_KEY"],
                &library[..],
                &["--key-env", "L_KEY"],
            ]
            .concat(),
        ));
        let other_order = Reach::of_template(&args(
            &[
                &["--key-env", "L_KEY"],
                &library[..],
                &["--api-key-env", "A_KEY"],
            ]
            .concat(),
        ));
        assert_eq!(child_s_order.named, child);
        assert_eq!(other_order.named, child);
        assert_eq!(other_order.line(), child_s_order.line());
        assert!(other_order
            .line()
            .0
            .starts_with("credential-reach: --api-key-env A_KEY, --key-env L_KEY: "));
        // One name alone, and none.
        assert_eq!(credentials_named(Some("A"), None), ["--api-key-env A"]);
        assert_eq!(credentials_named(None, Some("L")), ["--key-env L"]);
        assert_eq!(credentials_named(None, None), Vec::<String>::new());
        // An option given twice: a child takes its last value, and so does
        // the line.
        let twice = Reach::of_template(&args(&["--api-key-env", "A", "--api-key-env", "B"]));
        assert_eq!(twice.named, ["--api-key-env B"]);
    }

    /// A new closed folder of this test process's own, and how to read a
    /// mode.
    #[cfg(unix)]
    fn folder(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("om-record-lines-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        om_private::keep(&dir).unwrap();
        dir
    }

    #[cfg(unix)]
    fn mode(d: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(d).unwrap().permissions().mode() & 0o7777
    }

    #[cfg(unix)]
    fn set(d: &Path, to: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(d, std::fs::Permissions::from_mode(to)).unwrap();
    }

    #[cfg(unix)]
    fn held(dir: &Path) -> Held {
        om_private::hold(dir).unwrap().0
    }

    #[cfg(unix)]
    fn end_of(out: &Path) -> FolderEnd {
        FolderEnd {
            out: held(out),
            lines: "shell-grants: read=[] write=[]\ncredential-reach: K\n".to_string(),
            before: STOOD_OPEN,
            checked: None,
            again: None,
            recorded: false,
        }
    }

    /// Second review, finding HV2-1: a run that ends in an error after its
    /// plan was written and before its record leaves a short record, with
    /// the folder closed; the check runs once; and a run that has a record,
    /// or no plan yet, gets none.
    #[cfg(unix)]
    #[test]
    fn a_run_that_ends_in_an_error_leaves_its_folder_closed_and_a_short_record() {
        let dir = folder("error");
        std::fs::write(dir.join("plan.bin"), b"plan").unwrap();
        let end = end_of(&dir);
        set(&dir, 0o755);
        let why = end.after_error("cannot write x:\nNot a directory".to_string());
        assert_eq!(why, "cannot write x:\nNot a directory");
        assert_eq!(mode(&dir), 0o700);
        let text = std::fs::read_to_string(dir.join("run.txt")).unwrap();
        assert_eq!(
            text,
            format!(
                "outcome: none (the run ended in an error before its record was written)\nerror: cannot write x: Not a directory\nshell-grants: read=[] write=[]\ncredential-reach: K\n{STOOD_OPEN}run-folder: opened to other accounts during the run (a command changed its mode); closed again at the end (mode 0700). What it held was readable by them meanwhile.\n"
            )
        );
        // A record stands: it is not written again, whatever the answer.
        let again = end_of(&dir).after_error("second".to_string());
        assert_eq!(again, "second");
        assert_eq!(std::fs::read_to_string(dir.join("run.txt")).unwrap(), text);
        // The run wrote its own record: none is written over it.
        std::fs::remove_file(dir.join("run.txt")).unwrap();
        let mut recorded = end_of(&dir);
        recorded.recorded = true;
        assert_eq!(recorded.after_error("third".to_string()), "third");
        assert!(!dir.join("run.txt").exists());
        // A link planted at the record's name is not written through.
        let elsewhere = dir.join("elsewhere");
        std::os::unix::fs::symlink(&elsewhere, dir.join("run.txt")).unwrap();
        assert_eq!(end_of(&dir).after_error("fourth".to_string()), "fourth");
        assert!(!elsewhere.exists());
        std::fs::remove_file(dir.join("run.txt")).unwrap();
        // No plan yet: no record, so a second try into the folder works.
        std::fs::remove_file(dir.join("plan.bin")).unwrap();
        let end = end_of(&dir);
        set(&dir, 0o755);
        assert_eq!(end.after_error("fifth".to_string()), "fifth");
        assert_eq!(mode(&dir), 0o700, "the folder is closed all the same");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        // The check runs once: what it answered first is what it answers.
        let mut once = end_of(&dir);
        set(&dir, 0o755);
        let first = once.check();
        assert!(
            first.0.starts_with("run-folder: opened to other accounts"),
            "{first:?}"
        );
        set(&dir, 0o755);
        assert_eq!(once.check(), first);
        assert_eq!(mode(&dir), 0o755, "the second call looked again");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Review of the second round's fixes, finding H4-6: the second look,
    /// right before the record is written. A folder opened again after the
    /// end check is closed and said so in one more line; a folder nothing
    /// was done to gets no second line (the control). The look runs once, a
    /// run that ends in an error takes it too, and a folder the end check
    /// could not close is not asked again.
    #[cfg(unix)]
    #[test]
    fn the_second_look_before_the_record_closes_a_folder_opened_after_the_end_check() {
        let dir = folder("second-look");
        // The control: nothing was done to the folder after the end check.
        let mut end = end_of(&dir);
        assert_eq!(end.check(), (String::new(), None));
        assert_eq!(end.before_the_record(), (String::new(), None));
        assert_eq!(end.again, Some((String::new(), None)));

        // Opened during the run, closed by the end check, opened again.
        let mut end = end_of(&dir);
        set(&dir, 0o755);
        assert_eq!(end.check(), (OPENED_AT_THE_END.to_string(), None));
        set(&dir, 0o755);
        let both = end.before_the_record();
        assert_eq!(both, (format!("{OPENED_AT_THE_END}{OPENED_AGAIN}"), None));
        assert_eq!(
            OPENED_AGAIN,
            "run-folder: opened to other accounts again after the run's loop, while its record was written; closed again (mode 0700). What it held was readable by them meanwhile.\n"
        );
        assert_eq!(mode(&dir), 0o700);
        // The second look runs once.
        set(&dir, 0o755);
        assert_eq!(end.before_the_record(), both);
        assert_eq!(mode(&dir), 0o755, "the folder was looked at a third time");

        // A run that ends in an error after its end check: the short record
        // carries both lines, and the folder is closed.
        std::fs::write(dir.join("plan.bin"), b"plan").unwrap();
        let mut end = end_of(&dir);
        set(&dir, 0o755);
        assert_eq!(end.check(), (OPENED_AT_THE_END.to_string(), None));
        set(&dir, 0o755);
        assert_eq!(end.after_error("a late error".to_string()), "a late error");
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(
            std::fs::read_to_string(dir.join("run.txt")).unwrap(),
            format!(
                "outcome: none (the run ended in an error before its record was written)\nerror: a late error\nshell-grants: read=[] write=[]\ncredential-reach: K\n{STOOD_OPEN}{OPENED_AT_THE_END}{OPENED_AGAIN}"
            )
        );

        // Removed after the end check: made again, and said so.
        let mut end = end_of(&dir);
        end.check();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            end.before_the_record(),
            (
                "run-folder: moved away or removed after the run's loop, while its record was written, and made again (mode 0700)\n"
                    .to_string(),
                None
            )
        );
        assert_eq!(mode(&dir), 0o700);

        // A name that is lost at the second look is said in a line of its own
        // and the run's error.
        let (mut end, mut unasked) = (end_of(&dir), end_of(&dir));
        end.check();
        std::fs::remove_dir(&dir).unwrap();
        std::fs::write(&dir, b"").unwrap();
        let (line, not_closed) = end.before_the_record();
        assert!(
            line.starts_with(NAME_LOST) && not_closed.is_some(),
            "{line}"
        );
        // A name that was lost at the end check is said once, and stays the
        // run's error.
        let first = unasked.check();
        assert!(matches!(first.1, Some(Unkept::Name(_))), "{first:?}");
        assert_eq!(unasked.before_the_record(), first);
        std::fs::remove_file(&dir).unwrap();
        // A folder that could not be closed is not asked again.
        let dir = folder("second-look-open");
        let mut end = end_of(&dir);
        end.checked = Some((
            "a line\n".to_string(),
            Some(Unkept::Open("why".to_string())),
        ));
        assert_eq!(end.before_the_record(), end.check());
        assert_eq!(end.again, None);
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A record that cannot be written is added to the run's own error and
    /// does not take its place.
    ///
    /// Review of the second round's fixes, finding H4-6, changed the first
    /// half of this test on purpose. A folder that lost its owner's right
    /// to write after the end check used to be the case: the second look
    /// now gives the right back, and the short record is written. A record
    /// still cannot be written where the owner's right to write is taken
    /// after the second look. Root writes whatever a mode says, so that half
    /// needs an ordinary user. And nothing is written through a link that
    /// stands at the name of a folder that is gone.
    #[cfg(unix)]
    #[test]
    fn a_record_that_cannot_be_written_is_added_to_the_run_s_error() {
        let dir = folder("unwritten");
        std::fs::write(dir.join("plan.bin"), b"plan").unwrap();
        let mut end = end_of(&dir);
        assert_eq!(end.check(), (String::new(), None));
        set(&dir, 0o500);
        assert_eq!(
            end.after_error("the run's own error".to_string()),
            "the run's own error"
        );
        assert_eq!(mode(&dir), 0o700);
        let text = std::fs::read_to_string(dir.join("run.txt")).unwrap();
        assert!(
            text.ends_with(&format!("{STOOD_OPEN}{OPENED_AGAIN}")),
            "{text}"
        );
        std::fs::remove_dir_all(&dir).unwrap();

        let dir = folder("unwritten-link");
        let real = folder("unwritten-real");
        std::fs::write(real.join("plan.bin"), b"plan").unwrap();
        let mut end = end_of(&dir);
        assert_eq!(end.check(), (String::new(), None));
        std::fs::remove_dir(&dir).unwrap();
        std::os::unix::fs::symlink(&real, &dir).unwrap();
        let why = end.after_error("the run's own error".to_string());
        assert_eq!(why, "the run's own error");
        assert!(!real.join("run.txt").exists());
        std::fs::remove_file(&dir).unwrap();
        std::fs::remove_dir_all(&real).unwrap();

        if om_private::user() == Some(0) {
            eprintln!(
                "NOT CHECKED (root): a short record that cannot be written is added to the run's \
                 error. Root writes into a folder whatever its mode; run this test as an ordinary \
                 user to check it."
            );
            return;
        }
        let dir = folder("unwritten-late");
        std::fs::write(dir.join("plan.bin"), b"plan").unwrap();
        let mut end = end_of(&dir);
        assert_eq!(end.before_the_record(), (String::new(), None));
        set(&dir, 0o500);
        let why = end.after_error("the run's own error".to_string());
        set(&dir, 0o700);
        assert!(
            why.starts_with(
                "the run's own error; and the record of this error could not be written to "
            ) && why.contains("run.txt"),
            "{why}"
        );
        assert!(!dir.join("run.txt").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    fn taken(dir: &Path) -> CommandFolder {
        CommandFolder::taken(dir).unwrap()
    }

    /// How the line of a closed folder whose name is lost begins.
    #[cfg(unix)]
    const NAME_LOST: &str =
        "run-folder: closed to other accounts (mode 0700), but its name is not safe to use: ";

    /// The end check's line for a folder a command had opened.
    #[cfg(unix)]
    const OPENED_AT_THE_END: &str = "run-folder: opened to other accounts during the run (a command changed its mode); closed again at the end (mode 0700). What it held was readable by them meanwhile.\n";

    /// Review of the second round's fixes, finding H4-1, part (a): before a
    /// run is started the command's folder is closed again, whatever a
    /// command did to its mode, and a line is kept for each time. A folder
    /// that stood closed gives no line (the control). A folder that was
    /// removed, and one that cannot be closed, stop the command.
    #[cfg(unix)]
    #[test]
    fn a_command_s_folder_is_closed_again_before_a_run_and_the_line_is_kept() {
        let dir = folder("before-a-run");
        let mut kept = taken(&dir);
        assert_eq!(kept.out(), dir);
        assert_eq!(kept.before_a_run(), Ok(()));
        assert_eq!(kept.at_the_end(), (String::new(), None));

        let mut kept = taken(&dir);
        for opened in [0o777, 0o755] {
            set(&dir, opened);
            assert_eq!(kept.before_a_run(), Ok(()), "{opened:o}");
            assert_eq!(mode(&dir), 0o700, "{opened:o}");
        }
        assert_eq!(
            OPENED_BEFORE_A_RUN,
            "run-folder: opened to other accounts during the run (a command changed its mode); closed again before the next run was started (mode 0700). What it held was readable by them meanwhile.\n"
        );
        // The kept lines stand before the end check's line, and the end
        // check runs once.
        set(&dir, 0o755);
        let first = kept.at_the_end();
        assert_eq!(
            first,
            (
                format!("{OPENED_BEFORE_A_RUN}{OPENED_BEFORE_A_RUN}{OPENED_AT_THE_END}"),
                None
            )
        );
        set(&dir, 0o755);
        assert_eq!(kept.at_the_end(), first);
        assert_eq!(mode(&dir), 0o755, "the second call looked again");

        // Removed and made again: the command stops, and the folder stands
        // closed.
        let mut kept = taken(&dir);
        std::fs::remove_dir(&dir).unwrap();
        let why = kept.before_a_run().unwrap_err();
        assert!(
            why.starts_with("the command's folder ")
                && why.contains(" was moved away or removed while its runs were going")
                && why.contains("Start the command again into a new folder."),
            "{why}"
        );
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(
            kept.leave(Err::<(), _>(why.clone())),
            (Err(why), MADE_BEFORE_A_RUN.to_string())
        );
        // Moved away while it stood open: both are said, and the folder
        // that was moved is closed.
        let mut kept = taken(&dir);
        let away = dir.with_extension("away");
        set(&dir, 0o755);
        std::fs::rename(&dir, &away).unwrap();
        let why = kept.before_a_run().unwrap_err();
        assert!(why.contains(" was moved away or removed "), "{why}");
        assert_eq!((mode(&away), mode(&dir)), (0o700, 0o700));
        assert_eq!(
            kept.leave(Err::<(), _>(why)).1,
            format!("{OPENED_BEFORE_A_RUN}{MADE_BEFORE_A_RUN}")
        );
        std::fs::remove_dir(&away).unwrap();

        // A name that holds something else: the command stops, and the way
        // out adds it to the error, said once.
        let mut kept = taken(&dir);
        std::fs::remove_dir(&dir).unwrap();
        std::fs::write(&dir, b"").unwrap();
        let why = kept.before_a_run().unwrap_err();
        assert_eq!(
            why,
            "no further run is started: the command's folder could not be kept closed under its name before it"
        );
        let (result, unsaid) = kept.leave(Err::<(), _>(why.clone()));
        let said = result.unwrap_err();
        assert!(
            said.starts_with(&format!(
                "{why}; and the command's folder {} is closed to other accounts, but its name is not safe to use (see standard error): ",
                dir.display()
            )),
            "{said}"
        );
        assert!(
            unsaid.starts_with(NAME_LOST) && unsaid.lines().count() == 1,
            "{unsaid}"
        );
        std::fs::remove_file(&dir).unwrap();
    }

    /// Finding H4-1, part (b): a command's way out. An error before the end
    /// check closes the folder and gives every line back; an error after
    /// the check gives the lines back; once the record stands nothing is
    /// given back (the control); and a folder whose name is lost is added to
    /// the command's first error. The way out looks at the folder once more,
    /// and at the folder of a run that was never asked for: what is open is
    /// closed and said, also when the record stands.
    #[cfg(unix)]
    #[test]
    fn a_command_s_way_out_closes_its_folder_and_gives_back_the_lines_no_record_holds() {
        let dir = folder("way-out");
        let run = dir.join("run-a");
        let first = || Err::<(), String>("the command's first error".to_string());
        let child_line = "run-folder of cell/run-a: opened to other accounts during the run (a command changed its mode); closed again at the end (mode 0700). What it held was readable by them meanwhile.\n";

        // Before the end check: a run's folder, a close before a run, and
        // the folder open when the command leaves.
        let mut kept = taken(&dir);
        kept.run(&run).unwrap();
        assert_eq!(mode(&run), 0o700);
        set(&run, 0o755);
        assert_eq!(kept.child(&run, "cell/run-a"), child_line);
        // Asked for once: the run ended, and nothing holds its folder.
        assert_eq!(kept.child(&run, "cell/run-a"), "");
        // On a way out that says the line itself it is not kept as well.
        kept.run(&run).unwrap();
        set(&run, 0o755);
        assert_eq!(kept.stopped(&run, "cell/run-a"), child_line);
        assert_eq!(kept.children(), child_line);
        assert_eq!(mode(&run), 0o700);
        set(&dir, 0o777);
        kept.before_a_run().unwrap();
        set(&dir, 0o755);
        let (result, unsaid) = kept.leave(first());
        assert_eq!(result, first());
        assert_eq!(
            unsaid,
            format!("{child_line}{OPENED_BEFORE_A_RUN}{OPENED_AT_THE_END}")
        );
        assert_eq!(mode(&dir), 0o700);

        // After the end check, before the record: the lines are given
        // back, and the folder is closed a last time.
        let mut kept = taken(&dir);
        set(&dir, 0o755);
        assert_eq!(kept.at_the_end(), (OPENED_AT_THE_END.to_string(), None));
        set(&dir, 0o750);
        assert_eq!(
            kept.leave(first()),
            (
                first(),
                format!("{OPENED_AT_THE_END}{OPENED_AT_THE_WAY_OUT}")
            )
        );
        assert_eq!(mode(&dir), 0o700, "the way out left the folder open");
        assert_eq!(
            OPENED_AT_THE_WAY_OUT,
            "run-folder: opened to other accounts again after the command's end check; closed again on its way out (mode 0700). What it held was readable by them meanwhile.\n"
        );

        // The record stands: nothing is left to say, whatever the result.
        for result in [Ok(()), first()] {
            let mut kept = taken(&dir);
            set(&dir, 0o755);
            kept.at_the_end();
            kept.recorded();
            assert_eq!(kept.leave(result.clone()), (result, String::new()));
        }
        // What was opened since is said on the way out: the folder, and a
        // run's that the command never asked for. A name that was lost
        // since is the error of a command that had none.
        let mut kept = taken(&dir);
        kept.run(&run).unwrap();
        kept.at_the_end();
        kept.recorded();
        set(&run, 0o777);
        set(&dir, 0o755);
        assert_eq!(
            kept.leave(Ok(())),
            (
                Ok(()),
                format!("{}{OPENED_AT_THE_WAY_OUT}", of("run-a", OPENED_AT_THE_END))
            )
        );
        assert_eq!((mode(&dir), mode(&run)), (0o700, 0o700));
        let mut kept = taken(&dir);
        kept.at_the_end();
        kept.recorded();
        let away = dir.with_extension("away");
        std::fs::rename(&dir, &away).unwrap();
        std::fs::write(&dir, b"").unwrap();
        let (result, unsaid) = kept.leave(Ok(()));
        assert!(result
            .unwrap_err()
            .contains(" is closed to other accounts, but its name is not safe to use "));
        assert!(unsaid.starts_with(NAME_LOST), "{unsaid}");
        std::fs::remove_file(&dir).unwrap();
        std::fs::rename(&away, &dir).unwrap();
        // A command whose folder stood closed has nothing to say.
        let kept = taken(&dir);
        assert_eq!(kept.leave(Ok(7)), (Ok(7), String::new()));

        // A folder whose name is lost and that stands in no record: added
        // to the first error, and the error of a command that had none.
        let (one, two) = (taken(&dir), taken(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::write(&dir, b"").unwrap();
        let not_closed = format!(
            "the command's folder {} is closed to other accounts, but its name is not safe to use (see standard error): ",
            dir.display()
        );
        let (result, unsaid) = one.leave(first());
        let said = result.unwrap_err();
        assert!(
            said.starts_with(&format!("the command's first error; and {not_closed}")),
            "{said}"
        );
        assert!(unsaid.starts_with(NAME_LOST), "{unsaid}");
        let (result, _) = two.leave(Ok(()));
        assert!(result.unwrap_err().starts_with(&not_closed));
        std::fs::remove_file(&dir).unwrap();

        // The whole way: a body that took its folder and left in an error
        // has it closed; a body that took none gets its result back.
        let dir = folder("way-out-whole");
        let left = CommandFolder::to_the_end("test", |slot| {
            *slot = Some(CommandFolder::taken(&dir)?);
            set(&dir, 0o777);
            first()
        });
        assert_eq!(left, first());
        assert_eq!(mode(&dir), 0o700);
        set(&dir, 0o755);
        assert_eq!(CommandFolder::to_the_end("test", |_| first()), first());
        assert_eq!(mode(&dir), 0o755);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The directories between a command's folder and its runs' are closed
    /// again before each run and at the end, as the folder is, whatever was
    /// done to their mode, and each line names its directory: under one that
    /// every account can write the next run's folder was refused. A
    /// directory the command itself had made open gives no line. And a
    /// run's folder is held once, however often it is named.
    #[cfg(unix)]
    #[test]
    fn the_directories_between_a_command_s_folder_and_its_runs_are_closed_again() {
        let dir = folder("between");
        let (slices, a, b) = (
            dir.join("slices"),
            dir.join("slices/a"),
            dir.join("slices/b"),
        );
        std::fs::create_dir_all(&a).unwrap();
        set(&slices, 0o755);
        let mut kept = taken(&dir);
        kept.before_a_run().unwrap();
        kept.run(&a.join("run")).unwrap();
        assert_eq!([mode(&slices), mode(&a), mode(&a.join("run"))], [0o700; 3]);
        for opened in [0o777, 0o1777, 0o077] {
            set(&slices, opened);
            kept.before_a_run().unwrap();
            kept.run(&b.join("run")).unwrap();
            assert_eq!(mode(&slices), 0o700, "{opened:o}");
        }
        assert_eq!(kept.runs.len(), 2, "a run's folder is held twice");
        set(&b.join("run"), 0o755);
        kept.run(&b.join("run")).unwrap();
        assert_eq!(kept.child(&b.join("run"), "slices/b/run"), "");
        assert_eq!(kept.child(&a.join("run"), "slices/a/run"), "");
        assert!(kept.runs.is_empty());
        set(&slices, 0o755);
        set(&b, 0o777);
        let before = |name: &str| of(name, OPENED_BEFORE_A_RUN);
        let after = |name: &str| of(name, OPENED_AT_THE_END);
        assert_eq!(
            kept.at_the_end(),
            (
                [
                    before("slices"),
                    before("slices"),
                    before("slices"),
                    before("slices/b/run"),
                    after("slices"),
                    after("slices/b"),
                ]
                .concat(),
                None
            )
        );
        assert_eq!([mode(&slices), mode(&b)], [0o700; 2]);

        // A run's folder that was taken away between its two uses is not
        // taken for the one that was filled.
        kept.run(&a.join("run")).unwrap();
        std::fs::remove_dir(a.join("run")).unwrap();
        let why = kept.run(&a.join("run")).unwrap_err();
        assert!(
            why.contains(" was moved away or removed after its start state"),
            "{why}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Second review, finding HV2-11: the line speaks of a jailed shell only
    /// for a run that has one, and that run's line is the one of before.
    #[test]
    fn the_mcp_line_speaks_of_a_jailed_shell_only_where_there_is_one() {
        assert_eq!(mcp_confinement(true, false), MCP_CONFINEMENT);
        assert_eq!(
            MCP_CONFINEMENT,
            "mcp-confinement: os=none cwd=work (the server runs outside the shell's jail, as this user, with the network; the jailed shell writes its working directory)\n"
        );
        assert_eq!(
            mcp_confinement(true, true),
            "mcp-confinement: os=none cwd=work (the server runs with no jail, as this user, with the network; there is no jailed shell in this run: its shell has no jail either (--unjailed-shell) and writes the same working directory)\n"
        );
        for unjailed in [false, true] {
            assert_eq!(
                mcp_confinement(false, unjailed),
                "mcp-confinement: os=none cwd=work (the server runs with no jail, as this user, with the network; there is no jailed shell in this run: it has no shell tool)\n"
            );
        }
    }

    /// Second review, finding HV2-3: the end check closes a folder whatever
    /// was done to its mode, and says so only when something was.
    #[cfg(unix)]
    #[test]
    fn the_end_check_closes_a_folder_whatever_was_done_to_its_mode() {
        let dir = folder("end");
        let mut run = held(&dir);
        assert_eq!(folder_at_the_end(&mut run), (String::new(), None));
        for opened in [0o755, 0o1777, 0o077, 0o500] {
            set(&dir, opened);
            let (line, not_closed) = folder_at_the_end(&mut run);
            assert!(
                line.starts_with("run-folder: opened to other accounts during the run")
                    && not_closed.is_none(),
                "{opened:o}: {line}"
            );
            assert_eq!(mode(&dir), 0o700, "{opened:o}");
        }
        // A child's folder, asked by the command that started the child
        // (finding HV2-4): the same words, and the line names the folder.
        assert_eq!(child_folder_at_the_end(&mut run, "slices/a/run"), "");
        set(&dir, 0o755);
        assert_eq!(
            child_folder_at_the_end(&mut run, "slices/a/run"),
            "run-folder of slices/a/run: opened to other accounts during the run (a command changed its mode); closed again at the end (mode 0700). What it held was readable by them meanwhile.\n"
        );
        assert_eq!(mode(&dir), 0o700);
        std::fs::remove_dir(&dir).unwrap();
        let (line, not_closed) = folder_at_the_end(&mut run);
        assert_eq!((line.as_str(), not_closed), (MADE_AT_THE_END, None));
        // One that stood open when it was taken away: both are said.
        set(&dir, 0o755);
        let away = dir.with_extension("away");
        std::fs::rename(&dir, &away).unwrap();
        let (line, _) = folder_at_the_end(&mut run);
        assert_eq!(line, format!("{OPENED_AT_THE_END}{MADE_AT_THE_END}"));
        assert_eq!(mode(&away), 0o700);
        std::fs::remove_dir(&away).unwrap();
        assert_eq!(mode(&dir), 0o700);
        std::fs::remove_dir(&dir).unwrap();
        // Something else at the name: the caller is told.
        std::fs::write(&dir, b"").unwrap();
        let (line, not_closed) = folder_at_the_end(&mut run);
        assert!(
            line.starts_with(NAME_LOST) && not_closed.is_some(),
            "{line}"
        );
        std::fs::remove_file(&dir).unwrap();
    }

    /// Final review, J-12. A command opens a folder and takes this account's
    /// right to enter the directory above it. The run's folder, a command's
    /// folder and a stopped run's are closed all the same, each line says
    /// that it stood open and that its name is lost, and none is a success.
    #[cfg(unix)]
    #[test]
    fn a_folder_whose_name_was_taken_away_is_closed_and_its_command_fails() {
        let top = folder("name-taken");
        let dir = top.join("command");
        let run = dir.join("run");
        // `ask` runs while the name cannot be looked at (or, as root, while
        // the directory above can be written by every account).
        let taken_away = |of: &Path, ask: &mut dyn FnMut() -> Look| {
            let above = of.parent().unwrap();
            set(of, 0o777);
            set(above, 0o077);
            let answer = ask();
            set(above, 0o700);
            assert_eq!(mode(of), 0o700, "{} stayed open", of.display());
            answer
        };
        let lost = |opened: &str, line: &str| {
            let rest = line
                .strip_prefix(opened)
                .unwrap_or_else(|| panic!("{line}"));
            assert!(
                rest.starts_with(NAME_LOST) && rest.lines().count() == 1,
                "{line}"
            );
        };

        let mut command = taken(&dir);
        command.run(&run).unwrap();
        let mut end = end_of(&run);
        let (line, why) = taken_away(&run, &mut || end.check());
        lost(OPENED_AT_THE_END, &line);
        assert!(matches!(why, Some(Unkept::Name(_))));
        // The second look closes the folder all the same, and does not say
        // a second time that the name is lost. The run's error stays the
        // first look's, though the name leads there again.
        set(&run, 0o755);
        let both = end.before_the_record();
        assert_eq!(both, (format!("{line}{OPENED_AGAIN}"), why));
        assert_eq!(mode(&run), 0o700);
        // What is written from then on goes to the folder that is held, by
        // a way that is not its name.
        let written_by = end.way().ok();
        assert_ne!(written_by.as_deref(), Some(run.as_path()));
        if let Some(way) = written_by {
            std::fs::write(way.join("said"), b"").unwrap();
            assert!(run.join("said").is_file());
        }
        assert_eq!(end_of(&run).way().as_deref(), Ok(run.as_path()));

        let (line, _) = taken_away(&run, &mut || (command.stopped(&run, "cell/run"), None));
        for said in line.lines() {
            assert!(said.starts_with("run-folder of cell/run: "), "{line}");
        }
        lost(
            &OPENED_AT_THE_END.replace("run-folder:", "run-folder of cell/run:"),
            &line.replacen("run-folder of cell/run: closed", "run-folder: closed", 1),
        );

        let mut stopped = Ok(());
        let (line, why) = taken_away(&dir, &mut || {
            stopped = command.before_a_run();
            // An ordinary user reaches the folder by its name only while the
            // directory above lets it.
            set(&top, 0o700);
            set(&dir, 0o755);
            set(&top, 0o077);
            command.at_the_end()
        });
        // The end check closed the folder again after the name was lost.
        let (before, opened) = line.split_at(line.len() - OPENED_AT_THE_END.len());
        lost(OPENED_BEFORE_A_RUN, before);
        assert_eq!(opened, OPENED_AT_THE_END);
        assert!(matches!(why, Some(Unkept::Name(_))));
        assert!(stopped
            .unwrap_err()
            .starts_with("no further run is started: "));
        assert_ne!(command.way().ok().as_deref(), Some(dir.as_path()));
        assert!(command.leave(Ok(())).0.is_err());
        std::fs::remove_dir_all(&top).unwrap();
    }
}
