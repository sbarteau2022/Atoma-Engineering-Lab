//! Process-tree supervision: a command and everything it starts end together
//! (audit finding H-04, 2026-12-23; made to hold against a command that runs
//! away from it by JAI-2 to JAI-5 and JAI-7 of the crate audit, 2026-12-26).
//!
//! `Child::kill` stops one process. A shell that ran `sleep 600 &`, a test
//! runner that forked workers, or a build that left a compiler daemon keeps
//! running after its parent is killed, holds files open and can write into a
//! workspace after the harness has judged it. Landlock confines what those
//! processes may touch; it does not end them.
//!
//! What holds a command's processes together, on Linux:
//! - [`start`] makes the command lead a new session (`setsid`). A process can
//!   leave its group and its session, and can never enter another session, so
//!   no process of a command is ever in the harness's own.
//! - The command adopts what its descendants orphan, and this process what
//!   the command orphans when it exits (`PR_SET_CHILD_SUBREAPER` for both).
//!   So every process of a command is, at every moment, a descendant of the
//!   command's leader or of a child of this process that is in a session of
//!   its own. No daemon escapes to the system's first process.
//! - The kernel kills the command when the thread that spawned it exits
//!   (`PR_SET_PDEATHSIG`), and a command whose harness was gone before it
//!   could ask for that does not start.
//!
//! [`Tree::end`] looks for those processes until a look finds none. It stops
//! the clock on each that it finds (SIGSTOP: a stopped process starts no
//! other), and once all of them stand it kills them. A look that finds none
//! shows that there was none when it began: the first of them would have been
//! a child of this process, which stays in `/proc`, dead or alive, until this
//! process reaps it, and the look reaps the dead ones itself and then looks
//! again. So nothing has to be watched while the command runs. Such a look
//! asks the kernel two short questions for each process of the machine and
//! reads `/proc` only for those that may be the command's.
//!
//! Several commands may run at once, in several threads. The end of one
//! leaves alone every other leader, what is in another leader's session,
//! what still descends from another leader, and what is older than itself.
//! It also leaves alone the children this process started otherwise (an MCP
//! server, the gate's command), which are in its own session.
//!
//! What it does not do. A supervisor killed with SIGKILL takes the leaders
//! with it and not what they had started (that needs a PID namespace or a
//! cgroup, which this crate does not make). A process in an uninterruptible
//! wait of the kernel ends when that wait does; one that outlives the bound
//! is an error naming it. A process that a child in this process's own
//! session put into a session of its own and orphaned (a server that makes
//! itself a daemon) looks like a command's, and ends with the next command
//! that is older than it. Off Linux there is no `/proc` and no adoption:
//! only the process group is killed and checked (`kill(-pgid, 0)`), and the
//! result says the descendant check was not made.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried. The pattern is the one tini and systemd use (session, child
//! subreaper, stop, kill, then verify), here without a cgroup.

use std::process::{Child, Command};
use std::time::{Duration, Instant};

fn refuse(what: &str, detail: impl std::fmt::Display) -> String {
    format!("harness.tree: {what} ({detail})")
}

/// How long [`Tree::end`] waits for the processes it killed to be gone.
pub const END_BOUND: Duration = Duration::from_secs(5);
/// The sleep between two looks while waiting.
const STEP: Duration = Duration::from_millis(1);

/// Starts `command` as the leader of a session of its own, to be ended with
/// [`Tree::end`]. It dies with the thread that calls this, so call it from
/// one that lives as long as the command should. On Linux this process
/// adopts, from the first call on, what its descendants orphan.
pub fn start(command: &mut Command) -> std::io::Result<(Child, Tree)> {
    sys::prepare(command)?;
    sys::spawn(command)
}

/// What [`Tree::end`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ended {
    /// Processes besides the leader that were alive at the end and were
    /// stopped: descendants the command left running.
    pub strays: u32,
    /// Whether descendants were checked by parent links (Linux); `false`
    /// means only the process group was checked.
    pub descendants_checked: bool,
}

/// One supervised command. Dropped without [`Tree::end`], its processes are
/// nobody's and the next [`sweep_orphans`] ends them.
#[derive(Debug)]
pub struct Tree {
    leader: u32,
    /// When it started, in clock ticks since boot, by which a process number
    /// used again is told from it.
    #[cfg(target_os = "linux")]
    start: u64,
}

impl Tree {
    pub fn leader(&self) -> u32 {
        self.leader
    }

    /// Stops every process of the command and checks within `bound` that
    /// none is left. `child` is the one [`start`] gave with this tree. Safe
    /// to call after the leader exited by itself and was waited for: what it
    /// left running is still ended.
    pub fn end(&mut self, child: &mut Child, bound: Duration) -> Result<Ended, String> {
        let strays = sys::end(self, child, Instant::now() + bound).map_err(|why| {
            format!(
                "{why}, leader={}, bound_ms={}",
                self.leader,
                bound.as_millis()
            )
        });
        Ok(Ended {
            strays: strays
                .map_err(|why| refuse("processes of a stopped command could not be ended", why))?,
            descendants_checked: sys::CHECKS_DESCENDANTS,
        })
    }
}

/// Stops and reaps every process a command left behind that no [`Tree`]
/// still leads to, until a look finds none, and returns how many were
/// stopped. Linux only; elsewhere it finds none.
pub fn sweep_orphans(bound: Duration) -> Result<u32, String> {
    sys::sweep(Instant::now() + bound)
        .map_err(|why| refuse("orphaned processes are still alive", why))
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod sys {
    use super::{Tree, STEP};
    use std::collections::{BTreeMap, BTreeSet};
    use std::io;
    use std::process::{Child, Command};
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use std::time::Instant;

    pub const CHECKS_DESCENDANTS: bool = true;

    /// The leaders under supervision and when each started. Held while a
    /// command is started and during each look, so that no look meets a
    /// leader that is not written here yet.
    static LEADERS: Mutex<BTreeMap<u32, u64>> = Mutex::new(BTreeMap::new());

    fn leaders() -> MutexGuard<'static, BTreeMap<u32, u64>> {
        LEADERS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One process as `/proc/PID/stat` gives it.
    #[derive(Clone, Copy)]
    struct Stat {
        ppid: u32,
        session: u32,
        start: u64,
        state: u8,
        threads: u32,
    }

    impl Stat {
        /// Whether no thread of it is left. One whose first thread ended
        /// before the others is shown as a zombie too, and lives.
        fn dead(&self) -> bool {
            matches!(self.state, b'Z' | b'X') && self.threads <= 1
        }

        /// Whether it runs nothing: stopped, or inside a wait of the kernel
        /// that a stop does not end (a parent of `vfork` whose child was
        /// stopped).
        fn still(&self) -> bool {
            matches!(self.state, b'T' | b't' | b'D' | b'Z')
        }
    }

    /// Fields after the command name, which may hold spaces and parentheses:
    /// state is field 3, ppid 4, session 6, num_threads 20, starttime 22
    /// (proc(5)).
    fn stat(pid: u32) -> Option<Stat> {
        let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let rest = &text[text.rfind(')')? + 1..];
        let f: Vec<&str> = rest.split_whitespace().collect();
        Some(Stat {
            state: *f.first()?.as_bytes().first()?,
            ppid: f.get(1)?.parse().ok()?,
            session: f.get(3)?.parse().ok()?,
            threads: f.get(17)?.parse().ok()?,
            start: f.get(19)?.parse().ok()?,
        })
    }

    /// The number of every process. One that is there throughout the reading
    /// is in it: the kernel lists them by number.
    fn pids() -> Result<Vec<u32>, String> {
        let no = |e: io::Error| format!("cannot list /proc: {e}");
        let mut all = Vec::new();
        for entry in std::fs::read_dir("/proc").map_err(no)? {
            let name = entry.map_err(no)?.file_name();
            all.extend(name.to_str().and_then(|name| name.parse::<u32>().ok()));
        }
        Ok(all)
    }

    /// Whether `pid` is a child of this process, and if so whether it has
    /// ended. It stays one until it is reaped.
    fn own_child(pid: u32) -> Option<bool> {
        // SAFETY: an all-zero `siginfo_t` is a valid value of a plain C
        // struct.
        let mut about: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let how = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT | libc::__WALL;
        // SAFETY: with WNOHANG and WNOWAIT the call neither blocks nor reaps,
        // and it writes only `about`.
        let asked = unsafe { libc::waitid(libc::P_PID, pid, &mut about, how) };
        // SAFETY: waitid filled the fields of a child's end, or left zeroes.
        (asked == 0).then(|| unsafe { about.si_pid() } != 0)
    }

    /// The session of `pid`, 0 for the caller's; -1 when it is gone.
    fn session_of(pid: u32) -> i32 {
        // SAFETY: getsid only reads.
        unsafe { libc::getsid(pid as libc::pid_t) }
    }

    fn signal(pid: u32, signal: libc::c_int) {
        // SAFETY: kill only sends a signal; a process that is gone gives
        // ESRCH, which is the wanted end.
        unsafe {
            libc::kill(pid as libc::pid_t, signal);
        }
    }

    /// What one look found.
    #[derive(Default)]
    struct Look {
        alive: BTreeMap<u32, Stat>,
        /// Whether something ended while it looked, or had: then what it
        /// left may have been passed by.
        moved: bool,
    }

    /// Finds the processes of `tree`, or with none what no leader leads to,
    /// reaps those that ended (but the leader, which is its `Child`'s) and
    /// stops the clock on every other as soon as it is seen: one that starts
    /// its successor and exits is gone a moment later.
    fn look(tree: Option<&Tree>) -> Result<Look, String> {
        let leaders = leaders();
        let own = session_of(0);
        let mut found = Look::default();
        let mut roots = Vec::new();
        let pids = pids()?;
        for &pid in &pids {
            if session_of(pid) == own {
                continue;
            }
            let (Some(ended), Some(s)) = (own_child(pid), stat(pid)) else {
                continue;
            };
            let leader = tree.is_some_and(|t| (t.leader, t.start) == (pid, s.start));
            let others = leaders.get(&pid) == Some(&s.start)
                || leaders.contains_key(&s.session) && tree.is_none_or(|t| t.leader != s.session)
                || tree.is_some_and(|t| s.start < t.start);
            // The session is asked again of what was read: a child that was
            // just started leaves this one's a moment later.
            if !leader && (others || s.session == own as u32) {
                continue;
            }
            if ended {
                found.moved = true;
                if !leader {
                    // SAFETY: waitpid on a child of this process that has
                    // ended does not block, and a null status is allowed.
                    unsafe {
                        let how = libc::WNOHANG | libc::__WALL;
                        libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), how);
                    }
                }
                continue;
            }
            stop(pid, &s);
            found.alive.insert(pid, s);
            roots.push(pid);
        }
        if roots.is_empty() {
            return Ok(found);
        }
        // What descends from them, by parent links.
        let all: BTreeMap<u32, Stat> = pids
            .into_iter()
            .filter_map(|pid| Some((pid, stat(pid)?)))
            .collect();
        while let Some(parent) = roots.pop() {
            for (pid, s) in all.iter().filter(|(_, s)| s.ppid == parent && !s.dead()) {
                if found.alive.insert(*pid, *s).is_none() {
                    stop(*pid, s);
                    roots.push(*pid);
                }
            }
        }
        Ok(found)
    }

    fn stop(pid: u32, s: &Stat) {
        if !s.still() {
            signal(pid, libc::SIGSTOP);
        }
    }

    fn kill_if_same(pid: u32, start: u64) {
        // The start time is asked just before, so a reused number is not
        // signalled (a reuse in between is possible but needs the whole pid
        // space to wrap in microseconds).
        if stat(pid).is_some_and(|s| s.start == start) {
            signal(pid, libc::SIGKILL);
        }
    }

    /// Looks, stops and kills until a look finds nothing. How many processes
    /// were stopped, the leader not counted.
    fn until_none(
        tree: Option<&Tree>,
        mut child: Option<&mut Child>,
        deadline: Instant,
    ) -> Result<u32, String> {
        let mut stopped = BTreeSet::new();
        loop {
            if let Some(child) = &mut child {
                child
                    .try_wait()
                    .map_err(|e| format!("cannot reap the leader: {e}"))?;
            }
            let look = look(tree)?;
            if look.alive.is_empty() && !look.moved {
                return Ok(stopped.len() as u32);
            }
            let strays = look.alive.iter().map(|(pid, s)| (*pid, s.start));
            stopped.extend(strays.filter(|(pid, _)| tree.is_none_or(|t| t.leader != *pid)));
            let late = Instant::now() >= deadline;
            // Once none of them runs, or there is no more time to wait for
            // that, each is killed.
            if late || look.alive.values().all(Stat::still) {
                for (pid, s) in &look.alive {
                    kill_if_same(*pid, s.start);
                }
            }
            if late {
                let left: Vec<u32> = look.alive.keys().copied().collect();
                return Err(format!("alive={left:?}"));
            }
            if !look.alive.is_empty() {
                std::thread::sleep(STEP);
            }
        }
    }

    pub fn end(tree: &Tree, child: &mut Child, deadline: Instant) -> Result<u32, String> {
        until_none(Some(tree), Some(child), deadline)
    }

    pub fn sweep(deadline: Instant) -> Result<u32, String> {
        until_none(None, None, deadline)
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let mut leaders = leaders();
            if leaders.get(&self.leader) == Some(&self.start) {
                leaders.remove(&self.leader);
            }
        }
    }

    pub fn spawn(command: &mut Command) -> io::Result<(Child, Tree)> {
        let mut leaders = leaders();
        let mut child = command.spawn()?;
        let leader = child.id();
        let Some(Stat { start, .. }) = stat(leader) else {
            child.kill()?;
            child.wait()?;
            return Err(io::Error::other(super::refuse(
                "a command that was started cannot be read in /proc, so it could not be ended",
                format!("pid={leader}"),
            )));
        };
        leaders.insert(leader, start);
        Ok((child, Tree { leader, start }))
    }

    fn done(answer: libc::c_int) -> io::Result<()> {
        match answer {
            -1 => Err(io::Error::last_os_error()),
            _ => Ok(()),
        }
    }

    pub fn prepare(command: &mut Command) -> io::Result<()> {
        use std::os::unix::process::CommandExt;
        // SAFETY: prctl with these arguments only sets a flag on the caller.
        done(unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) })?;
        let harness = std::process::id();
        // SAFETY: the closure makes system calls only and allocates nothing,
        // as a child between fork and exec must. Each sets something of the
        // caller's own, or reads its parent's number.
        unsafe {
            command.pre_exec(move || {
                done(libc::setsid())?;
                done(libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0))?;
                done(libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0))?;
                // A harness that ended before the line above sends no signal.
                if libc::getppid() as u32 != harness {
                    return Err(io::Error::from_raw_os_error(libc::ESRCH));
                }
                Ok(())
            });
        }
        Ok(())
    }

    /// For a test: `command` waits, before anything else it does, until the
    /// process that started it is gone, and says at `at` that it waits.
    #[cfg(test)]
    pub fn outlive_the_harness(command: &mut Command, at: &std::path::Path) {
        use std::os::unix::{ffi::OsStrExt, process::CommandExt};
        let at = std::ffi::CString::new(at.as_os_str().as_bytes()).unwrap();
        let harness = std::process::id();
        // SAFETY: as in `prepare`.
        unsafe {
            command.pre_exec(move || {
                done(libc::mkdir(at.as_ptr(), 0o700))?;
                while libc::getppid() as u32 == harness {
                    libc::usleep(1000);
                }
                Ok(())
            });
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn with(state: u8, threads: u32) -> Stat {
            Stat {
                ppid: 1,
                session: 1,
                start: 1,
                state,
                threads,
            }
        }

        #[test]
        fn a_process_whose_first_thread_ended_is_dead_only_without_others() {
            assert!(with(b'Z', 1).dead());
            assert!(!with(b'Z', 2).dead());
            assert!(!with(b'S', 1).dead());
        }

        #[test]
        fn what_a_stop_cannot_move_counts_as_still() {
            for state in *b"TtDZ" {
                assert!(with(state, 1).still(), "{}", state as char);
            }
            for state in *b"RS" {
                assert!(!with(state, 1).still(), "{}", state as char);
            }
        }

        /// A number used again by a later process is not signalled.
        #[test]
        fn a_process_with_another_start_is_not_killed() {
            let mut child = Command::new("sleep").arg("600").spawn().unwrap();
            let start = stat(child.id()).unwrap().start;
            kill_if_same(child.id(), start + 1);
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(child.try_wait().unwrap().is_none(), "it was killed");
            kill_if_same(child.id(), start);
            assert!(!child.wait().unwrap().success());
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[allow(unsafe_code)]
mod sys {
    use super::{Tree, STEP};
    use std::io;
    use std::process::{Child, Command};
    use std::time::Instant;

    pub const CHECKS_DESCENDANTS: bool = false;

    pub fn prepare(command: &mut Command) -> io::Result<()> {
        use std::os::unix::process::CommandExt;
        // SAFETY: the closure makes one system call and allocates nothing,
        // as a child between fork and exec must.
        unsafe {
            command.pre_exec(|| match libc::setsid() {
                -1 => Err(io::Error::last_os_error()),
                _ => Ok(()),
            });
        }
        Ok(())
    }

    pub fn spawn(command: &mut Command) -> io::Result<(Child, Tree)> {
        let child = command.spawn()?;
        let leader = child.id();
        Ok((child, Tree { leader }))
    }

    /// Only the group can be ended and checked: `kill(-pgid, 0)` succeeds
    /// while any member runs. On macOS it fails as soon as all that is left
    /// is a leader that ended and was not reaped, so that is asked first.
    pub fn end(tree: &Tree, child: &mut Child, deadline: Instant) -> Result<u32, String> {
        let group = -(tree.leader as libc::pid_t);
        loop {
            // SAFETY: kill only sends a signal; a group that no longer exists
            // gives ESRCH, which is the wanted end.
            unsafe {
                libc::kill(group, libc::SIGKILL);
            }
            let reaped = child
                .try_wait()
                .map_err(|e| format!("cannot reap the leader: {e}"))?;
            // SAFETY: signal 0 checks existence and sends nothing.
            if reaped.is_some() && unsafe { libc::kill(group, 0) } != 0 {
                return Ok(0);
            }
            if Instant::now() >= deadline {
                return Err("the process group is still alive".to_string());
            }
            std::thread::sleep(STEP);
        }
    }

    pub fn sweep(_deadline: Instant) -> Result<u32, String> {
        Ok(0)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// One of these tests at a time: a daemon whose command's leader exited
    /// is nobody's until its own end, so the end of another test's command
    /// may take it first.
    fn alone() -> MutexGuard<'static, ()> {
        static ALONE: Mutex<()> = Mutex::new(());
        ALONE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn quiet(program: &str, args: &[&str]) -> Command {
        let mut c = Command::new(program);
        c.args(args).stdin(Stdio::null()).stdout(Stdio::null());
        c
    }

    fn sh(script: &str) -> Command {
        quiet("/bin/sh", &["-c", script])
    }

    fn alive(pid: u32) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .map(|t| {
                let rest = &t[t.rfind(')').unwrap() + 1..];
                !matches!(rest.split_whitespace().next(), Some("Z" | "X"))
            })
            .unwrap_or(false)
    }

    fn wait_for<T>(what: &Path, mut look: impl FnMut() -> Option<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(found) = look() {
                return found;
            }
            assert!(Instant::now() < deadline, "nothing in {}", what.display());
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The pid a script wrote to `file`, waiting for it to appear.
    fn pid_in(file: &Path) -> u32 {
        wait_for(file, || {
            let text = std::fs::read_to_string(file).ok()?;
            text.strip_suffix('\n')?.parse().ok()
        })
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-tree-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A word that only the processes of one test have among their arguments;
    /// `sleep` takes it as a number of seconds.
    fn word(test: u32) -> String {
        format!("{}{test}", 10_000_000 + std::process::id())
    }

    /// The live processes that have `word` as an argument.
    fn with(word: &str) -> Vec<u32> {
        std::fs::read_dir("/proc")
            .unwrap()
            .filter_map(|e| e.unwrap().file_name().to_str()?.parse::<u32>().ok())
            .filter(|pid| {
                let line = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
                line.split(|b| *b == 0).any(|arg| arg == word.as_bytes()) && alive(*pid)
            })
            .collect()
    }

    /// Goes on in a child of itself, in a session of its own, and exits, 400
    /// times: hardly two looks see the same process.
    const CHAIN: &str = r#"
import os, sys, time
for _ in range(400):
    if os.fork():
        os._exit(0)
    os.setsid()
    time.sleep(float(sys.argv[1]))
os.execvp("sleep", ["sleep", sys.argv[2]])
"#;

    #[test]
    fn a_background_descendant_is_stopped_after_its_leader_exits() {
        let _alone = alone();
        let d = tmp("bg");
        let pidfile = d.join("pid");
        let late = d.join("late");
        // The leader exits at once; its child sleeps, then would write.
        let (mut child, mut tree) = start(&mut sh(&format!(
            "(sleep 1; echo late > {}) & echo $! > {}; exit 0",
            late.display(),
            pidfile.display()
        )))
        .unwrap();
        let bg = pid_in(&pidfile);
        child.wait().unwrap();
        assert!(
            alive(bg),
            "the background process should outlive its leader"
        );
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert!(ended.strays >= 1, "{ended:?}");
        assert!(ended.descendants_checked);
        assert!(!alive(bg));
        std::thread::sleep(Duration::from_millis(1500));
        assert!(!late.exists(), "a stopped descendant wrote after the end");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_descendant_that_left_the_group_is_still_stopped() {
        let _alone = alone();
        let d = tmp("setsid");
        let pidfile = d.join("pid");
        // setsid gives the descendant its own session and group.
        let (mut child, mut tree) = start(&mut sh(&format!(
            "setsid sh -c 'echo $$ > {}; exec sleep 30' & sleep 30",
            pidfile.display()
        )))
        .unwrap();
        let escaped = pid_in(&pidfile);
        assert!(alive(escaped));
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert!(ended.strays >= 1, "{ended:?}");
        assert!(!alive(escaped));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_long_running_leader_and_its_children_end_together() {
        let _alone = alone();
        let (mut child, mut tree) = start(&mut sh("sleep 30 & sleep 30 & wait")).unwrap();
        let leader = child.id();
        std::thread::sleep(Duration::from_millis(100));
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert_eq!(ended.strays, 2, "{ended:?}");
        assert!(!alive(leader));
    }

    #[test]
    fn a_command_that_starts_nothing_ends_with_no_strays() {
        let _alone = alone();
        let (mut child, mut tree) = start(&mut sh("exit 3")).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(3));
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert_eq!(ended.strays, 0);
    }

    /// Audit A2 (JAI-4): a daemon that left the session twice while nobody
    /// looked, its parents gone, outlived 20 of 20 commands. Beside it a
    /// child of the harness's own (an MCP server) lives on.
    #[test]
    fn a_daemon_nobody_saw_does_not_outlive_its_command_and_a_server_does() {
        let _alone = alone();
        let mut server = quiet("sleep", &["600"]).spawn().unwrap();
        let mut outlived = 0;
        let tries = 200;
        let word = word(1);
        let script = format!("setsid setsid --fork sleep {word}; exit 0");
        for _ in 0..tries {
            let (mut child, mut tree) = start(&mut sh(&script)).unwrap();
            child.wait().unwrap();
            tree.end(&mut child, END_BOUND).unwrap();
            let left = with(&word);
            outlived += u32::from(!left.is_empty());
            for pid in left {
                let _ = Command::new("kill").arg(pid.to_string()).status();
            }
        }
        println!("daemons that outlived their command: {outlived} of {tries}");
        assert_eq!(outlived, 0);
        assert!(alive(server.id()), "the harness's own child was ended");
        server.kill().unwrap();
        server.wait().unwrap();
    }

    /// Audit S3 (JAI-3): a chain of short processes outlived 4 of 20.
    #[test]
    fn a_chain_of_short_processes_does_not_outlive_its_command() {
        let _alone = alone();
        let mut outlived = 0;
        let tries = 200;
        let word = word(2);
        for i in 0..tries {
            // A pause between two links, from none to 2 ms.
            let pause = format!("{}", f64::from(i % 5) * 0.0005);
            let mut command = quiet("python3", &["-c", CHAIN, &pause, &word]);
            let (mut child, mut tree) = start(&mut command).unwrap();
            child.wait().unwrap();
            std::thread::sleep(Duration::from_micros(u64::from(i as u32) * 37));
            tree.end(&mut child, END_BOUND).unwrap();
            let left = with(&word);
            outlived += u32::from(!left.is_empty());
            for pid in left {
                let _ = Command::new("kill").arg(pid.to_string()).status();
            }
        }
        println!("chains that outlived their command: {outlived} of {tries}");
        assert_eq!(outlived, 0);
    }

    /// Audit S2 (JAI-2): one look at the orphans missed the child that a
    /// killed orphan leaves behind.
    #[test]
    fn a_sweep_ends_what_an_orphan_leaves_behind() {
        let _alone = alone();
        let tries = 50;
        let mut swept = 0;
        for i in 0..tries {
            let d = tmp(&format!("sweep{i}"));
            let pidfile = d.join("pid");
            let script = format!(
                "setsid sh -c 'setsid sleep 600 & echo $! > {}; wait' & exit 0",
                pidfile.display()
            );
            let (mut child, tree) = start(&mut sh(&script)).unwrap();
            let below = pid_in(&pidfile);
            child.wait().unwrap();
            drop(tree);
            let ended = sweep_orphans(END_BOUND).unwrap();
            swept += u32::from(ended >= 2 && !alive(below));
            let _ = std::fs::remove_dir_all(&d);
        }
        println!("swept: {swept} of {tries}");
        assert_eq!(swept, tries);
    }

    /// Two commands at once: the end of one, and a sweep, leave the other
    /// and its daemon alone, whichever is the older.
    #[test]
    fn the_end_of_one_command_leaves_another_and_its_daemon_alone() {
        let _alone = alone();
        let d = tmp("two");
        let run = |tag: &str| {
            let pidfile = d.join(tag);
            let _ = std::fs::remove_file(&pidfile);
            let script = format!(
                "setsid setsid --fork sh -c 'echo $$ > {}; exec sleep 600'; exec sleep 600",
                pidfile.display()
            );
            let (child, tree) = start(&mut sh(&script)).unwrap();
            (child, tree, pid_in(&pidfile))
        };
        for older_first in [true, false] {
            let mut one = run("one");
            let mut two = run("two");
            if !older_first {
                std::mem::swap(&mut one, &mut two);
            }
            one.1.end(&mut one.0, END_BOUND).unwrap();
            assert!(!alive(one.2) && !alive(one.0.id()));
            assert_eq!(sweep_orphans(END_BOUND).unwrap(), 0);
            assert!(alive(two.2) && alive(two.0.id()));
            two.1.end(&mut two.0, END_BOUND).unwrap();
            assert!(!alive(two.2) && !alive(two.0.id()));
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A process whose first thread ended is shown as a zombie while its
    /// other threads run and write.
    #[test]
    fn a_process_whose_first_thread_ended_is_stopped() {
        let _alone = alone();
        let d = tmp("thread");
        let beat = d.join("beat");
        let script = r#"
import ctypes, os, sys, threading, time
if os.fork():
    os._exit(0)
os.setsid()
def work():
    while True:
        open(sys.argv[1], "a").write("x")
        time.sleep(0.002)
threading.Thread(target=work).start()
ctypes.CDLL(None).pthread_exit(None)
"#;
        let beat_at = beat.to_str().unwrap();
        let (mut child, mut tree) = start(&mut quiet("python3", &["-c", script, beat_at])).unwrap();
        child.wait().unwrap();
        let size = || std::fs::metadata(&beat).map_or(0, |m| m.len());
        wait_for(&beat, || (size() > 20).then_some(()));
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert_eq!(ended.strays, 1);
        let at_the_end = size();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(size(), at_the_end, "it wrote after the end");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Audit JAI-5: a command whose harness is gone before it asks to die
    /// with it. The harness here is this test's own program, killed while
    /// the command waits before its first step.
    #[test]
    fn a_command_whose_harness_is_gone_does_not_start() {
        const AT: &str = "OM_TREE_TEST_HARNESS_AT";
        if let Some(d) = std::env::var_os(AT).map(PathBuf::from) {
            let mut command = sh(&format!("echo started > {}", d.join("started").display()));
            sys::outlive_the_harness(&mut command, &d.join("waits"));
            let _ = start(&mut command);
            return;
        }
        let _alone = alone();
        let d = tmp("gone");
        let me = "tree::tests::a_command_whose_harness_is_gone_does_not_start";
        let mut harness = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", me])
            .env(AT, &d)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let waits = d.join("waits");
        wait_for(&waits, || waits.exists().then_some(()));
        harness.kill().unwrap();
        harness.wait().unwrap();
        std::thread::sleep(Duration::from_millis(500));
        assert!(!d.join("started").exists(), "it ran without a harness");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A shell that leaves `sleep` running and exits, already waited for.
    fn left_behind(d: &Path) -> (Child, Tree, u32) {
        let pidfile = d.join("pid");
        let script = format!("sleep 600 & echo $! > {}", pidfile.display());
        let (mut child, tree) = start(&mut sh(&script)).unwrap();
        child.wait().unwrap();
        (child, tree, pid_in(&pidfile))
    }

    /// Start times are counted in ticks of 10 ms.
    fn a_tick_later() {
        std::thread::sleep(Duration::from_millis(30));
    }

    /// What an older and a younger command left running, their leaders gone,
    /// is not ended with the one between them.
    #[test]
    fn the_end_of_one_command_leaves_what_others_left_running() {
        let _alone = alone();
        let (d, e) = (tmp("older"), tmp("younger"));
        let (mut older, mut older_tree, first) = left_behind(&d);
        a_tick_later();
        let (mut child, mut tree) = start(&mut sh("exec sleep 600")).unwrap();
        a_tick_later();
        let (mut younger, mut younger_tree, last) = left_behind(&e);
        assert_eq!(tree.end(&mut child, END_BOUND).unwrap().strays, 0);
        assert!(alive(first) && alive(last));
        older_tree.end(&mut older, END_BOUND).unwrap();
        assert!(!alive(first) && alive(last));
        younger_tree.end(&mut younger, END_BOUND).unwrap();
        assert!(!alive(last));
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&e);
    }

    /// The same when no tree leads to the older one any more: what is older
    /// than a command is not the command's.
    #[test]
    fn a_dropped_tree_s_processes_end_with_the_sweep_and_not_with_a_younger_command() {
        let _alone = alone();
        let d = tmp("dropped");
        let (_child, tree, left) = left_behind(&d);
        drop(tree);
        a_tick_later();
        let (mut child, mut tree) = start(&mut sh("exec sleep 600")).unwrap();
        assert_eq!(tree.end(&mut child, END_BOUND).unwrap().strays, 0);
        assert!(alive(left));
        assert_eq!(sweep_orphans(END_BOUND).unwrap(), 1);
        assert!(!alive(left));
        // A leader that still runs is ended too once its tree is dropped.
        let (child, tree) = start(&mut sh("exec sleep 600")).unwrap();
        drop(tree);
        assert_eq!(sweep_orphans(END_BOUND).unwrap(), 1);
        assert!(!alive(child.id()));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_end_out_of_time_is_an_error_and_still_kills() {
        let _alone = alone();
        let (mut child, mut tree) = start(&mut sh("exec sleep 600")).unwrap();
        let why = tree.end(&mut child, Duration::ZERO).unwrap_err();
        let leader = child.id();
        assert!(why.contains(&format!("alive=[{leader}]")), "{why}");
        assert!(!child.wait().unwrap().success());
        tree.end(&mut child, END_BOUND).unwrap();
    }

    /// The harness here is this test's own program, killed while its command
    /// runs.
    #[test]
    fn a_running_command_dies_with_its_harness() {
        const AT: &str = "OM_TREE_TEST_DIES_AT";
        if let Some(d) = std::env::var_os(AT).map(PathBuf::from) {
            let script = format!("echo $$ > {}; exec sleep 600", d.join("pid").display());
            let (mut child, _tree) = start(&mut sh(&script)).unwrap();
            let _ = child.wait();
            return;
        }
        let _alone = alone();
        let d = tmp("dies");
        let me = "tree::tests::a_running_command_dies_with_its_harness";
        let mut harness = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", me])
            .env(AT, &d)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let command = pid_in(&d.join("pid"));
        assert!(alive(command));
        harness.kill().unwrap();
        harness.wait().unwrap();
        wait_for(&d, || (!alive(command)).then_some(()));
        let _ = std::fs::remove_dir_all(&d);
    }
}
