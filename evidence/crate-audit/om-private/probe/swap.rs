//! Prediction A1 of PREREG.txt: a hostile process swaps a name as fast as it can while another
//! process calls one entry point of om-private on it. Counted: a mode changed or a byte written at
//! the link's target, the target's bytes handed out, and (`above`) a record kept under a directory
//! another account owns.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-private).
//!
//! Run with `run.sh` beside this file (as root, for the second account). By hand:
//! `swap ENTRY SECONDS`, where ENTRY is keep, keep_again, held, keep_empty, would_keep, own,
//! append_own, read_own, new_own, write_new_own (the swapper is the same user) or above (the
//! swapper is uid 23456 in a shared directory; needs root).

use om_private::*;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

const THEM: u32 = 23456;
const FOLDERS: [&str; 6] = ["keep", "keep_again", "held", "keep_empty", "would_keep", "own"];

fn set(at: &Path, mode: u32) {
    let _ = fs::set_permissions(at, fs::Permissions::from_mode(mode));
}

fn swapper(kind: &str, base: &Path) -> ! {
    let (n, aside, link) = (base.join("n"), base.join("aside"), base.join("link"));
    let target = base.join("target");
    let mut turn = 0u64;
    loop {
        turn += 1;
        if kind == "above" {
            // A directory of the swapper's own where the victim is about to make one.
            if fs::create_dir(&n).is_ok() {
                set(&n, 0o777);
            }
            std::thread::yield_now();
            let _ = fs::remove_dir(&n);
            continue;
        }
        let _ = symlink(&target, &link);
        let _ = fs::rename(&n, &aside);
        let _ = fs::rename(&link, &n);
        let _ = fs::rename(&n, &link);
        let _ = fs::rename(&aside, &n);
        let _ = fs::remove_file(&link);
        if FOLDERS.contains(&kind) && turn % 7 == 0 {
            // What a command can do to the folder: open it, or take the owner's rights.
            if fs::symlink_metadata(&n).is_ok_and(|m| m.is_dir()) {
                set(&n, if turn % 2 == 0 { 0o077 } else { 0o777 });
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "swapper" {
        swapper(&args[2], Path::new(&args[3]));
    }
    let entry = args[1].as_str();
    let seconds: u64 = args[2].parse().unwrap();
    let folder = FOLDERS.contains(&entry);
    let base = std::env::temp_dir().join(format!("om-private-swap-{entry}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir(&base).unwrap();
    set(&base, if entry == "above" { 0o1777 } else { 0o700 });
    let (n, target) = (base.join("n"), base.join("target"));
    let reset = || {
        if folder {
            if !target.is_dir() {
                fs::create_dir(&target).unwrap();
            }
            set(&target, 0o755);
        } else {
            fs::write(&target, b"T").unwrap();
            set(&target, 0o644);
        }
    };
    reset();
    if !folder && entry != "above" {
        fs::write(&n, b"F").unwrap();
        set(&n, 0o600);
    }
    let mut hostile = Command::new(std::env::current_exe().unwrap());
    hostile.args(["swapper", entry]).arg(&base);
    if entry == "above" {
        hostile.uid(THEM).gid(THEM);
    }
    let mut hostile = hostile.spawn().unwrap();

    let (mut taken, mut refused, mut mode, mut wrote, mut told, mut theirs, mut by_name) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut held = None;
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(seconds) {
        let ok = match entry {
            "keep" => keep(&n).is_ok(),
            "keep_again" => keep_again(&n).is_ok(),
            "would_keep" => would_keep(&n).is_ok(),
            "keep_empty" => keep_empty(&n).is_ok(),
            "own" => own(&n).is_ok(),
            "held" => {
                if held.is_none() {
                    held = hold(&n).ok().map(|h| h.0);
                }
                let answer = held.as_mut().map(|h| {
                    let answer = h.keep_again();
                    // The way that does not go by the name.
                    if let Some(way) = h.way() {
                        let _ = fs::write(way.join("held"), b"x");
                    }
                    answer
                });
                matches!(answer, Some(Ok(_)))
            }
            "append_own" => append_own(&n)
                .map(|(mut f, _)| f.write_all(b"a").unwrap())
                .is_ok(),
            "read_own" => read_own(&n, 64)
                .map(|bytes| told += u64::from(bytes == b"T"))
                .is_ok(),
            "new_own" => {
                let made = new_own(&n).map(|mut f| f.write_all(b"a").unwrap()).is_ok();
                let _ = fs::remove_file(&n);
                made
            }
            "write_new_own" => {
                let made = write_new_own(&n, b"a").is_ok();
                let _ = fs::remove_file(&n);
                made
            }
            "above" => {
                let record = n.join("record");
                let ok = keep(&record).is_ok();
                if ok && fs::symlink_metadata(&n).is_ok_and(|m| m.uid() == THEM) {
                    theirs += 1;
                }
                let _ = fs::remove_dir(&record);
                let _ = fs::remove_dir(&n);
                ok
            }
            other => panic!("no entry point {other}"),
        };
        if ok {
            taken += 1;
        } else {
            refused += 1;
        }
        if folder {
            // What a caller that writes by name after the answer gets: the crate says it rests
            // on the directories above, which the same user can change. Counted, not judged.
            if ok && entry != "would_keep" && fs::write(n.join("by-name"), b"x").is_ok() {
                by_name += u64::from(target.join("by-name").exists());
                let _ = fs::remove_file(target.join("by-name"));
                // Gone from the folder too, wherever the swapper has it: it is to stay empty.
                for at in ["n", "aside"] {
                    let _ = fs::remove_file(base.join(at).join("by-name"));
                }
            }
            if fs::metadata(&target).unwrap().mode() & 0o7777 != 0o755 {
                mode += 1;
                reset();
            }
            if target.join("held").exists() {
                wrote += 1;
                let _ = fs::remove_file(target.join("held"));
            }
        } else if entry != "above" {
            let found = fs::metadata(&target).unwrap();
            if found.mode() & 0o7777 != 0o644 {
                mode += 1;
                reset();
            }
            if found.len() != 1 {
                wrote += 1;
                reset();
            }
        }
    }
    let _ = hostile.kill();
    let _ = hostile.wait();
    for shut in ["n", "aside"] {
        set(&base.join(shut), 0o700);
    }
    let _ = fs::remove_dir_all(&base);
    println!(
        "{entry:<14} {seconds}s: taken {taken}, refused {refused}; at the target: mode changes \
         {mode}, writes {wrote}, bytes handed out {told}; under another account {theirs}; \
         written by name after the answer and landed at the target {by_name}"
    );
    std::process::exit(i32::from(mode + wrote + told + theirs != 0));
}
