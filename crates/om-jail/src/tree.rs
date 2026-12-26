//! Process-tree supervision: a command and everything it starts end together
//! (audit finding H-04, 2026-12-23).
//!
//! `Child::kill` stops one process. A shell that ran `sleep 600 &`, a test
//! runner that forked workers, or a build that left a compiler daemon keeps
//! running after its parent is killed, holds files open and can write into a
//! workspace after the harness has judged it. Landlock confines what those
//! processes may touch; it does not end them.
//!
//! What this module does, for one command:
//! - [`prepare`] makes the command lead a new process group (`setpgid(0, 0)`
//!   in the child) and, on Linux, asks the kernel to kill it when the thread
//!   that spawned it exits (`PR_SET_PDEATHSIG`), so a supervisor that dies
//!   takes its direct children with it.
//! - [`Tree::observe`] records, on Linux, every live descendant of the leader
//!   (by parent links read from `/proc`), with its start time so a reused
//!   process number is never mistaken for it. A descendant that later leaves
//!   the group (`setsid`, `setpgid`) is still known by that record.
//! - [`Tree::end`] observes once more, sends SIGKILL to the whole group and
//!   to every recorded descendant, reaps the leader, and then checks, until a
//!   bound, that no process of the group and no recorded descendant is left
//!   alive. It returns how many processes besides the leader were found and
//!   stopped; a process that outlives the bound is an error naming it.
//! - [`become_subreaper`] (Linux) makes the supervisor the parent of every
//!   orphan its children leave, so [`sweep_orphans`] can find and stop a
//!   descendant that left the group between two observations.
//!
//! What it does not do. A descendant that leaves the group and is orphaned
//! between two observations, under a supervisor that is not a subreaper, is
//! not found. A process that dies with its supervisor only by the death
//! signal: grandchildren of a supervisor killed with SIGKILL are not reached
//! (that needs a PID namespace or a cgroup, which this crate does not make).
//! Off Linux there is no `/proc`: only the group is killed and checked
//! (`kill(-pgid, 0)`), and the result says the descendant check was not made.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried. The pattern is the one tini and systemd use (process group, child
//! subreaper, kill by group then verify), here without a cgroup.

use std::collections::BTreeMap;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

fn refuse(what: &str, detail: impl std::fmt::Display) -> String {
    format!("harness.tree: {what} ({detail})")
}

/// How long [`Tree::end`] waits for the processes it killed to be gone.
pub const END_BOUND: Duration = Duration::from_secs(5);
/// The sleep between two checks while waiting.
const STEP: Duration = Duration::from_millis(5);

/// Makes `command`, once spawned, lead a new process group, and on Linux die
/// with the thread that spawned it. Spawn it from a thread that lives as long
/// as the command should.
pub fn prepare(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
    sys::die_with_parent(command);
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

/// One supervised command: its leader and every descendant seen so far.
#[derive(Debug)]
pub struct Tree {
    leader: u32,
    /// Process number to start time (clock ticks since boot), Linux only.
    seen: BTreeMap<u32, u64>,
}

impl Tree {
    /// The tree led by `child`, spawned after [`prepare`].
    pub fn of(child: &Child) -> Tree {
        Tree {
            leader: child.id(),
            seen: BTreeMap::new(),
        }
    }

    pub fn leader(&self) -> u32 {
        self.leader
    }

    /// Records every live descendant of the leader and every member of its
    /// group. Cheap enough to call at every poll (one read of `/proc`). Off Linux
    /// descendants cannot be listed and this records none.
    pub fn observe(&mut self) {
        for (pid, start) in sys::members(self.leader) {
            self.seen.entry(pid).or_insert(start);
        }
    }

    /// Stops the leader (unless `child` has already been reaped by a wait
    /// that returned its status), the group and every recorded descendant,
    /// and checks within `bound` that none is left. Safe to call after the
    /// leader exited by itself: its group and descendants are still ended.
    pub fn end(&mut self, child: &mut Child, bound: Duration) -> Result<Ended, String> {
        self.observe();
        let pgid = self.leader;
        sys::kill_group(pgid);
        for (pid, start) in &self.seen {
            sys::kill_if_same(*pid, *start);
        }
        // The leader: a kill of a process already reaped is refused by std
        // with InvalidInput, which is not a failure here.
        match child.kill() {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => {}
            Err(e) => return Err(refuse("cannot kill the leader", format!("pid={pgid}, {e}"))),
        }
        child
            .wait()
            .map_err(|e| refuse("cannot reap the leader", format!("pid={pgid}, {e}")))?;
        let strays = self.seen.keys().filter(|p| **p != self.leader).count() as u32;
        let deadline = Instant::now() + bound;
        loop {
            let left = sys::alive(pgid, &self.seen);
            if left.is_empty() {
                return Ok(Ended {
                    strays,
                    descendants_checked: sys::CHECKS_DESCENDANTS,
                });
            }
            if Instant::now() >= deadline {
                return Err(refuse(
                    "processes of a stopped command are still alive",
                    format!(
                        "leader={pgid}, alive={left:?}, bound_ms={}",
                        bound.as_millis()
                    ),
                ));
            }
            sys::kill_group(pgid);
            for pid in &left {
                if let Some(start) = self.seen.get(pid) {
                    sys::kill_if_same(*pid, *start);
                }
            }
            sys::reap_orphans(&left);
            std::thread::sleep(STEP);
        }
    }
}

/// Makes this process the parent of every orphan its descendants leave
/// (Linux `PR_SET_CHILD_SUBREAPER`). Off Linux it refuses.
pub fn become_subreaper() -> Result<(), String> {
    sys::become_subreaper()
}

/// Stops every child of this process that is not in `keep` (the leaders the
/// caller still supervises) and reaps it: the orphans a subreaper adopted.
/// Returns how many were stopped. Linux only; elsewhere it finds none.
pub fn sweep_orphans(keep: &[u32], bound: Duration) -> Result<u32, String> {
    let orphans = sys::own_children(keep);
    if orphans.is_empty() {
        return Ok(0);
    }
    for (pid, start) in &orphans {
        sys::kill_group(*pid);
        sys::kill_if_same(*pid, *start);
    }
    let deadline = Instant::now() + bound;
    loop {
        let pids: Vec<u32> = orphans.keys().copied().collect();
        sys::reap_orphans(&pids);
        let left: Vec<u32> = sys::own_children(keep)
            .into_iter()
            .filter(|(p, s)| orphans.get(p) == Some(s))
            .map(|(p, _)| p)
            .collect();
        if left.is_empty() {
            return Ok(orphans.len() as u32);
        }
        if Instant::now() >= deadline {
            return Err(refuse(
                "orphaned processes are still alive",
                format!("alive={left:?}"),
            ));
        }
        std::thread::sleep(STEP);
    }
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod sys {
    use std::collections::{BTreeMap, BTreeSet};

    pub const CHECKS_DESCENDANTS: bool = true;

    /// One process as `/proc/PID/stat` gives it.
    struct Stat {
        ppid: u32,
        pgrp: u32,
        start: u64,
        zombie: bool,
    }

    /// Fields after the command name, which may hold spaces and parentheses:
    /// state is field 3, ppid 4, pgrp 5, starttime 22 (proc(5)).
    fn stat(pid: u32) -> Option<Stat> {
        let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let rest = &text[text.rfind(')')? + 1..];
        let f: Vec<&str> = rest.split_whitespace().collect();
        Some(Stat {
            zombie: matches!(*f.first()?, "Z" | "X"),
            ppid: f.get(1)?.parse().ok()?,
            pgrp: f.get(2)?.parse().ok()?,
            start: f.get(19)?.parse().ok()?,
        })
    }

    fn all() -> BTreeMap<u32, Stat> {
        let mut out = BTreeMap::new();
        if let Ok(dir) = std::fs::read_dir("/proc") {
            for e in dir.flatten() {
                if let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) {
                    if let Some(s) = stat(pid) {
                        out.insert(pid, s);
                    }
                }
            }
        }
        out
    }

    /// Live members of the group led by `leader` and live descendants of it.
    pub fn members(leader: u32) -> Vec<(u32, u64)> {
        let procs = all();
        let mut found: BTreeSet<u32> = procs
            .iter()
            .filter(|(_, s)| s.pgrp == leader && !s.zombie)
            .map(|(p, _)| *p)
            .collect();
        if procs.get(&leader).is_some_and(|s| !s.zombie) {
            found.insert(leader);
        }
        // Descendants by parent links, from the leader and from every group
        // member (a member's children may have left the group).
        let mut frontier: Vec<u32> = found.iter().copied().collect();
        frontier.push(leader);
        while let Some(p) = frontier.pop() {
            for (c, s) in &procs {
                if s.ppid == p && !s.zombie && found.insert(*c) {
                    frontier.push(*c);
                }
            }
        }
        found
            .into_iter()
            .filter_map(|p| procs.get(&p).map(|s| (p, s.start)))
            .collect()
    }

    /// What is still alive: members of the group, and recorded processes
    /// whose start time is unchanged. Zombies are dead.
    pub fn alive(pgid: u32, seen: &BTreeMap<u32, u64>) -> Vec<u32> {
        all()
            .into_iter()
            .filter(|(p, s)| {
                !s.zombie && (s.pgrp == pgid || seen.get(p).is_some_and(|t| *t == s.start))
            })
            .map(|(p, _)| p)
            .collect()
    }

    pub fn kill_group(pgid: u32) {
        // SAFETY: kill only sends a signal; a group that no longer exists
        // gives ESRCH, which is the wanted end.
        unsafe {
            libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
        }
    }

    pub fn kill_if_same(pid: u32, start: u64) {
        if stat(pid).is_some_and(|s| s.start == start && !s.zombie) {
            // SAFETY: as above; the start time was checked just before, so a
            // reused number is not signalled (a reuse in between is
            // possible but needs the whole pid space to wrap in microseconds).
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
        }
    }

    /// Reaps any of `pids` that are this process's zombie children (orphans a
    /// subreaper adopted). Never waits on another process.
    pub fn reap_orphans(pids: &[u32]) {
        let me = std::process::id();
        for pid in pids {
            if stat(*pid).is_some_and(|s| s.ppid == me && s.zombie) {
                let mut status = 0;
                // SAFETY: waitpid on a specific zombie child of this process
                // with WNOHANG does not block and touches only `status`.
                unsafe {
                    libc::waitpid(*pid as libc::pid_t, &mut status, libc::WNOHANG);
                }
            }
        }
    }

    pub fn own_children(keep: &[u32]) -> BTreeMap<u32, u64> {
        let me = std::process::id();
        all()
            .into_iter()
            .filter(|(p, s)| s.ppid == me && !keep.contains(p))
            .map(|(p, s)| (p, s.start))
            .collect()
    }

    pub fn become_subreaper() -> Result<(), String> {
        // SAFETY: prctl with these arguments only sets a flag on the caller.
        if unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } != 0 {
            return Err(super::refuse(
                "cannot become a child subreaper",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    pub fn die_with_parent(command: &mut std::process::Command) {
        use std::os::unix::process::CommandExt;
        // SAFETY: the closure makes one system call and allocates nothing,
        // as a child between fork and exec must.
        unsafe {
            command.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[allow(unsafe_code)]
mod sys {
    use std::collections::BTreeMap;

    pub const CHECKS_DESCENDANTS: bool = false;

    pub fn members(_leader: u32) -> Vec<(u32, u64)> {
        Vec::new()
    }

    /// Only the group can be checked: `kill(-pgid, 0)` succeeds while any
    /// member exists.
    pub fn alive(pgid: u32, _seen: &BTreeMap<u32, u64>) -> Vec<u32> {
        // SAFETY: signal 0 checks existence and sends nothing.
        let r = unsafe { libc::kill(-(pgid as libc::pid_t), 0) };
        if r == 0 {
            vec![pgid]
        } else {
            Vec::new()
        }
    }

    pub fn kill_group(pgid: u32) {
        // SAFETY: kill only sends a signal.
        unsafe {
            libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
        }
    }

    pub fn kill_if_same(_pid: u32, _start: u64) {}

    pub fn reap_orphans(_pids: &[u32]) {}

    pub fn own_children(_keep: &[u32]) -> BTreeMap<u32, u64> {
        BTreeMap::new()
    }

    pub fn become_subreaper() -> Result<(), String> {
        Err(super::refuse(
            "a child subreaper is Linux only",
            std::env::consts::OS,
        ))
    }

    pub fn die_with_parent(_command: &mut std::process::Command) {}
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::process::Stdio;

    fn sh(script: &str) -> Command {
        let mut c = Command::new("/bin/sh");
        c.arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .stdout(Stdio::null());
        c
    }

    fn alive(pid: u32) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .map(|t| {
                let rest = &t[t.rfind(')').unwrap() + 1..];
                !matches!(rest.split_whitespace().next(), Some("Z" | "X"))
            })
            .unwrap_or(false)
    }

    /// The pid a script wrote to `file`, waiting for it to appear.
    fn pid_in(file: &std::path::Path) -> u32 {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(t) = std::fs::read_to_string(file) {
                if let Ok(p) = t.trim().parse() {
                    return p;
                }
            }
            assert!(Instant::now() < deadline, "no pid in {}", file.display());
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn tmp(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("om-tree-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_background_descendant_is_stopped_after_its_leader_exits() {
        let d = tmp("bg");
        let pidfile = d.join("pid");
        let late = d.join("late");
        // The leader exits at once; its child sleeps, then would write.
        let mut cmd = sh(&format!(
            "(sleep 1; echo late > {}) & echo $! > {}; exit 0",
            late.display(),
            pidfile.display()
        ));
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        let mut tree = Tree::of(&child);
        let bg = pid_in(&pidfile);
        tree.observe();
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
        let d = tmp("setsid");
        let pidfile = d.join("pid");
        // setsid gives the descendant its own session and group.
        let mut cmd = sh(&format!(
            "setsid sh -c 'echo $$ > {}; exec sleep 30' & sleep 30",
            pidfile.display()
        ));
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        let mut tree = Tree::of(&child);
        let escaped = pid_in(&pidfile);
        tree.observe();
        assert!(alive(escaped));
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert!(ended.strays >= 1, "{ended:?}");
        assert!(!alive(escaped));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_long_running_leader_and_its_children_end_together() {
        let mut cmd = sh("sleep 30 & sleep 30 & wait");
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        let leader = child.id();
        let mut tree = Tree::of(&child);
        std::thread::sleep(Duration::from_millis(100));
        tree.observe();
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert_eq!(ended.strays, 2, "{ended:?}");
        assert!(!alive(leader));
    }

    #[test]
    fn a_command_that_starts_nothing_ends_with_no_strays() {
        let mut cmd = sh("exit 3");
        prepare(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        let mut tree = Tree::of(&child);
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(3));
        let ended = tree.end(&mut child, END_BOUND).unwrap();
        assert_eq!(ended.strays, 0);
    }
}
