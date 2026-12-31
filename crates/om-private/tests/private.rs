//! Directories and files only their owner's account can reach, against what
//! the independent review of HARDEN-1 showed a check of the mode alone lets
//! through (2026-12-24, findings SE-2, SE-3, SE-4, HC-1): another account's
//! directory, a link at the name, and the time between making a directory
//! and closing it.
//!
//! The second review (2026-12-24) added what the directory stands under
//! (SP-1, SP-2), what a name inside may be (SP-6), and the rule for a
//! directory a command changed while it was used (HV2-1, HV2-3).
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.
//!
//! A case this run cannot make says so on standard error in one form,
//! `NOT CHECKED (kind): ...`, so that a green run is not read as that case
//! having passed. The kinds: `not root` (run it as root), `root` (run it as
//! an ordinary user), `tool` (a program is missing), `machine` (this
//! machine does not allow what the case needs). `scripts/ci/root_tests.sh`
//! lists every such line and fails on `not root`.
//!
//! The directories of these tests stand under the temporary directory
//! (`TMPDIR`), and the rule on the directories above a folder is held on the
//! whole way there: under a temporary directory that another account owns,
//! or that every account can write without a sticky bit, these tests fail.
//!
//! Two rules need a second account to show. As root the tests make one (a
//! directory or file handed to uid 12345). As an ordinary user they use what
//! every machine has of another account's: the root directory. A case that
//! can be shown only as root says on standard error that it checked nothing
//! when it is not root, so a green run as an ordinary user is not read as
//! that case having passed.
//!
//! Three identities are supported: root with its capabilities, an ordinary
//! user, and uid 0 with every capability dropped. A uid 0 that holds some
//! capabilities and not the two that read past a mode (`CAP_DAC_OVERRIDE`,
//! `CAP_DAC_READ_SEARCH`) is not: `capable` asks for any capability at all,
//! and three tests fail there (final review, 2026-12-24).

use om_private::{
    append_own, hide_from_other_processes, hold, keep, keep_again, keep_empty, new_own, own,
    random_32, read_own, sync_parent, user, would_keep, write_new_own, Again, Kept, Lost, NotKept,
};
use std::fs;
use std::io::Write;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

const OTHER: u32 = 12345;

/// A new directory of this test's own, with a mode that does not depend on
/// the umask the tests were started under.
fn fresh(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-private-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    set(&dir, 0o755);
    dir
}

/// A directory made with a mode the test names.
fn made(dir: &Path, with: u32) {
    fs::create_dir(dir).unwrap();
    set(dir, with);
}

fn root() -> bool {
    user() == Some(0)
}

/// Whether this process holds a capability: uid 0 in a container started
/// with every capability dropped holds none, and can neither hand a
/// directory to another account nor read past a mode. A system that is not
/// Linux has no capabilities to drop: uid 0 is root whole there.
fn capable() -> bool {
    if cfg!(not(target_os = "linux")) {
        return root();
    }
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let line = status.lines().find_map(|l| l.strip_prefix("CapEff:"))?;
            u64::from_str_radix(line.trim(), 16).ok()
        })
        .is_some_and(|held| held != 0)
}

fn mode(path: &Path) -> u32 {
    fs::symlink_metadata(path).unwrap().mode() & 0o7777
}

fn set(path: &Path, to: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(to)).unwrap();
}

/// Says that a root-only case checked nothing, and whether to go on.
fn only_root(case: &str) -> bool {
    if root() && !capable() {
        eprintln!(
            "NOT CHECKED (machine): {case}. This process is uid 0 and holds no capability (a \
             container started with every capability dropped), so it cannot make the case."
        );
        return false;
    }
    if !root() {
        eprintln!(
            "NOT CHECKED (not root): {case}. Run this test as root to check it \
             (scripts/ci/root_tests.sh)."
        );
    }
    root()
}

#[test]
fn a_missing_directory_is_made_closed_and_never_stands_open() {
    let top = fresh("made");
    let dir = top.join("a/b/record");
    assert_eq!(keep(&dir), Ok(Kept::Made));
    assert_eq!(mode(&dir), 0o700);
    assert_eq!(fs::metadata(&dir).unwrap().uid(), user().unwrap());
    // The directories above are made for their owner alone to write; only
    // the record's is closed.
    for above in [top.join("a"), top.join("a/b")] {
        assert_eq!(mode(&above) & 0o022, 0, "{}", above.display());
    }
    assert_eq!(keep(&dir), Ok(Kept::Stood));
    // A trailing separator names the same directory.
    let slashed = PathBuf::from(format!("{}/", dir.display()));
    assert_eq!(keep(&slashed), Ok(Kept::Stood));
    fs::remove_dir_all(&top).unwrap();
}

/// What is written once (a record, a dispatch, a trial) takes a new or
/// empty directory, and a refusal for what it holds changes nothing.
#[test]
fn a_directory_that_holds_something_is_refused_with_its_mode_untouched() {
    let top = fresh("empty");
    let dir = top.join("record");
    assert_eq!(keep_empty(&dir), Ok(Kept::Made));
    assert_eq!(mode(&dir), 0o700);
    set(&dir, 0o755);
    assert_eq!(keep_empty(&dir), Ok(Kept::Closed));
    assert_eq!(mode(&dir), 0o700);
    // It holds something: refused, and the mode it had stays.
    fs::write(dir.join("earlier"), b"x").unwrap();
    set(&dir, 0o755);
    assert_eq!(keep_empty(&dir), Err(NotKept::Holds));
    assert_eq!(mode(&dir), 0o755, "a refusal changed the directory");
    // A hidden name counts: nothing is hidden from a record.
    fs::remove_file(dir.join("earlier")).unwrap();
    fs::write(dir.join(".hidden"), b"x").unwrap();
    assert_eq!(keep_empty(&dir), Err(NotKept::Holds));
    fs::remove_file(dir.join(".hidden")).unwrap();
    // The rules of `keep` reach through: a link is refused in its words.
    let link = top.join("link");
    std::os::unix::fs::symlink(&dir, &link).unwrap();
    match keep_empty(&link) {
        Err(NotKept::Refused(why)) => assert!(why.contains("the name is a link"), "{why}"),
        other => panic!("a link was taken: {other:?}"),
    }
    assert_eq!(mode(&dir), 0o755, "the link's target was changed");
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_directory_open_to_others_is_closed_and_a_closed_one_is_left() {
    let dir = fresh("closed");
    for open in [0o755, 0o750, 0o701, 0o777, 0o770] {
        set(&dir, open);
        assert_eq!(keep(&dir), Ok(Kept::Closed), "from {open:o}");
        assert_eq!(mode(&dir), 0o700, "from {open:o}");
    }
    // A directory nobody else can reach keeps the mode its owner gave it.
    // That holds for one its owner cannot list, which cannot be opened.
    for own in [0o500, 0o300, 0o000] {
        set(&dir, own);
        assert_eq!(keep(&dir), Ok(Kept::Stood), "{own:o}");
        assert_eq!(mode(&dir), own);
    }
    set(&dir, 0o700);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_link_at_the_name_is_refused_and_what_it_points_at_is_left_alone() {
    let top = fresh("link");
    let (target, link) = (top.join("target"), top.join("record"));
    fs::create_dir(&target).unwrap();
    set(&target, 0o755);
    std::os::unix::fs::symlink(&target, &link).unwrap();
    for name in [link.clone(), PathBuf::from(format!("{}/", link.display()))] {
        let refused = keep(&name).unwrap_err();
        assert!(refused.contains("the name is a link"), "{refused}");
        assert!(refused.contains("mode 0700"), "{refused}");
    }
    assert_eq!(mode(&target), 0o755, "the link's target was changed");
    // A link that points nowhere is not made into a directory.
    let dangling = top.join("dangling");
    std::os::unix::fs::symlink(top.join("nowhere"), &dangling).unwrap();
    let refused = keep(&dangling).unwrap_err();
    assert!(refused.contains("the name is a link"), "{refused}");
    assert!(!top.join("nowhere").exists());
    // A file at the name is not a directory.
    let file = top.join("file");
    fs::write(&file, b"x").unwrap();
    let refused = keep(&file).unwrap_err();
    assert!(refused.contains("not a directory"), "{refused}");
    let refused = keep(Path::new("")).unwrap_err();
    assert!(refused.contains("no directory is named"), "{refused}");
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_directory_of_another_account_is_refused_whatever_its_mode() {
    if root() && capable() {
        let top = fresh("other");
        for closed in [0o700, 0o755] {
            let dir = top.join(format!("m{closed:o}"));
            fs::create_dir(&dir).unwrap();
            set(&dir, closed);
            std::os::unix::fs::chown(&dir, Some(OTHER), None).unwrap();
            let refused = keep(&dir).unwrap_err();
            assert!(
                refused.contains("belongs to another account")
                    && refused.contains("owner uid 12345, this process uid 0"),
                "{refused}"
            );
            let after = fs::metadata(&dir).unwrap();
            assert_eq!((after.uid(), after.mode() & 0o7777), (OTHER, closed));
        }
        fs::remove_dir_all(&top).unwrap();
    } else if !root() {
        // The root directory is root's, and an ordinary user cannot change
        // it: the refusal is the owner's rule and nothing else.
        let refused = keep(Path::new("/")).unwrap_err();
        assert!(
            refused.contains("belongs to another account") && refused.contains("owner uid 0"),
            "{refused}"
        );
    } else {
        only_root("a directory of another account is refused whatever its mode");
    }
}

/// Found 2026-12-24 by a run of these tests as uid 0 without capabilities:
/// the root directory is uid 0's own and stood open, so the rule closed it,
/// and every other account of the machine was shut out. The root directory
/// is refused by name for uid 0 (an ordinary user is refused by the owner's
/// rule before). The look comes first and changes nothing, so a build
/// without the refusal fails here before anything is closed.
#[test]
fn the_root_directory_is_never_closed() {
    let top = Path::new("/");
    let before = mode(top);
    let why = if root() {
        "is the root directory"
    } else {
        "owner uid 0"
    };
    let refused = would_keep(top).unwrap_err();
    assert!(refused.contains(why), "{refused}");
    for refused in [keep(top), keep_again(top)] {
        let after = mode(top);
        if after != before {
            // Never leave the machine closed, whatever this test says.
            set(top, before);
        }
        let refused = refused.unwrap_err();
        assert!(refused.contains(why), "{refused}");
        assert_eq!(after, before);
    }
    // It holds something, which is refused before its mode is looked at.
    assert_eq!(keep_empty(top), Err(NotKept::Holds));
    assert_eq!(mode(top), before);
}

#[test]
fn a_shared_directory_is_refused_and_stays_shared() {
    let dir = fresh("sticky");
    set(&dir, 0o1777);
    let refused = keep(&dir).unwrap_err();
    assert!(refused.contains("a shared one"), "{refused}");
    assert_eq!(mode(&dir), 0o1777);
    // A directory of its own inside a shared one is the way through.
    let inside = dir.join("mine");
    assert_eq!(keep(&inside), Ok(Kept::Made));
    assert_eq!(mode(&inside), 0o700);
    set(&dir, 0o700);
    fs::remove_dir_all(&dir).unwrap();
}

/// Third pass of the second review: a caller that keeps several directories
/// looks at each first, so that a refusal comes before the first change.
/// The look answers as `keep` would and changes nothing; the control is
/// `keep` itself on the same directories afterwards.
#[test]
fn a_look_answers_as_keep_would_and_changes_nothing() {
    let base = fresh("look");
    set(&base, 0o700);
    let open = base.join("open");
    made(&open, 0o755);
    let shut = base.join("shut");
    made(&shut, 0o700);
    let shared = base.join("shared");
    made(&shared, 0o1777);
    let target = base.join("target");
    made(&target, 0o755);
    let link = base.join("link");
    symlink(&target, &link).unwrap();
    let missing = base.join("above").join("missing");

    assert_eq!(would_keep(&open), Ok(Kept::Closed));
    assert_eq!(mode(&open), 0o755, "a look closed the directory");
    assert_eq!(would_keep(&shut), Ok(Kept::Stood));
    assert_eq!(would_keep(&missing), Ok(Kept::Made));
    assert!(
        fs::symlink_metadata(base.join("above")).is_err(),
        "a look made a directory"
    );
    let why = would_keep(&shared).unwrap_err();
    assert!(why.contains("sticky bit"), "{why}");
    assert_eq!(mode(&shared), 0o1777);
    let why = would_keep(&link).unwrap_err();
    assert!(why.contains("the name is a link"), "{why}");
    assert_eq!(mode(&target), 0o755, "a look went through the link");
    let why = would_keep(Path::new("")).unwrap_err();
    assert!(why.contains("no directory is named"), "{why}");

    // The control: `keep` gives the same answers, and does what the look
    // said would be done.
    assert_eq!(keep(&open), Ok(Kept::Closed));
    assert_eq!(mode(&open), 0o700);
    assert_eq!(keep(&shut), Ok(Kept::Stood));
    assert_eq!(keep(&missing), Ok(Kept::Made));
    assert_eq!(mode(&missing), 0o700);
    assert_eq!(keep(&shared).unwrap_err(), would_keep(&shared).unwrap_err());
    assert_eq!(keep(&link).unwrap_err(), would_keep(&link).unwrap_err());
    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn a_name_inside_is_held_to_no_link_and_this_account() {
    let top = fresh("own");
    assert_eq!(own(&top.join("nothing-here")), Ok(()));
    let dir = top.join("work");
    fs::create_dir(&dir).unwrap();
    assert_eq!(own(&dir), Ok(()));
    let file = top.join("file");
    fs::write(&file, b"x").unwrap();
    assert_eq!(own(&file), Ok(()));
    let link = top.join("transcript");
    std::os::unix::fs::symlink(&dir, &link).unwrap();
    for name in [link.clone(), PathBuf::from(format!("{}/", link.display()))] {
        let refused = own(&name).unwrap_err();
        assert!(refused.contains("the name is a link"), "{refused}");
    }
    // Second review, SP-6. A second name for a file keeps this account as
    // its owner, and what is written through one name changes the other.
    let second = top.join("second");
    fs::hard_link(&file, &second).unwrap();
    for name in [&file, &second] {
        let refused = own(name).unwrap_err();
        assert!(refused.contains("a second name (2 names)"), "{refused}");
    }
    fs::remove_file(&second).unwrap();
    assert_eq!(own(&file), Ok(()));
    // A pipe keeps nothing that is written to it, and a device is not this
    // account's to write a record to.
    let pipe = top.join("pipe");
    assert!(Command::new("mkfifo")
        .arg(&pipe)
        .status()
        .unwrap()
        .success());
    let refused = own(&pipe).unwrap_err();
    assert!(
        refused.contains("neither a directory nor a regular file"),
        "{refused}"
    );
    let refused = own(Path::new("/dev/null")).unwrap_err();
    let why = if root() {
        "neither a directory nor a regular file"
    } else {
        // The device is root's, so the owner rule refuses it first.
        eprintln!(
            "NOT CHECKED (not root): a device of this account's own is refused as a device. \
             Run this test as root to check it (scripts/ci/root_tests.sh)."
        );
        "owner uid 0"
    };
    assert!(refused.contains(why), "{refused}");
    if root() && capable() {
        std::os::unix::fs::chown(&dir, Some(OTHER), None).unwrap();
        let refused = own(&dir).unwrap_err();
        assert!(refused.contains("owner uid 12345"), "{refused}");
    } else if !root() {
        let refused = own(Path::new("/")).unwrap_err();
        assert!(refused.contains("owner uid 0"), "{refused}");
    } else {
        only_root("a name inside that belongs to another account is refused");
    }
    fs::remove_dir_all(&top).unwrap();
}

/// Second review, SP-1. A closed directory is only as private as the
/// directories above it: an account that can write one of them renames the
/// record away and puts its own directory at the name. A directory above
/// that every account can write is refused before anything is made or
/// changed; the same directory with its sticky bit, which keeps each name
/// for its owner, is taken (it is what `/tmp` is).
#[test]
fn a_directory_above_that_every_account_can_write_is_refused_and_nothing_is_made() {
    let top = fresh("above-open");
    let open = top.join("open");
    made(&open, 0o777);
    let dir = open.join("a/record");
    let refused = keep(&dir).unwrap_err();
    assert!(
        refused.contains("a directory above it can be changed by another account")
            && refused.contains(&format!(
                "{} can be written by every account (mode 777, no sticky bit)",
                open.display()
            )),
        "{refused}"
    );
    assert!(!open.join("a").exists(), "a refusal made a directory");
    // A directory that stands there is refused with its mode untouched.
    let stands = open.join("stands");
    made(&stands, 0o755);
    assert!(keep(&stands).is_err());
    assert!(matches!(keep_empty(&stands), Err(NotKept::Refused(_))));
    assert_eq!(mode(&stands), 0o755, "a refusal changed the directory");
    // A directory this process used is closed first and refused then.
    let refused = keep_again(&stands).unwrap_err();
    assert!(
        refused.contains("can be written by every account"),
        "{refused}"
    );
    assert_eq!(
        mode(&stands),
        0o700,
        "the directory was left open at the end"
    );
    // Nothing stands at the name: there is nothing of this process's to
    // close first, so at the end too the refusal comes before anything is
    // made (review of the second round's fixes).
    let gone = open.join("b/gone");
    let refused = keep_again(&gone).unwrap_err();
    assert!(
        refused.contains("can be written by every account"),
        "{refused}"
    );
    assert!(
        !open.join("b").exists(),
        "a refusal at the end made a directory"
    );
    // A directory its owner cannot open is closed first too, and the
    // refusal for the directory above comes after (narrow review of the hand
    // fixes: a command's `chmod 777 ..; chmod 055 .` left the run's folder
    // open to every account). What follows shows that outcome in every
    // identity. It does not show the way there (a descriptor that needs no
    // right to read, no link followed, the owner asked before the mode is
    // set): the module's own test calls that way directly.
    if root() && capable() {
        eprintln!(
            "NOT CHECKED (root): a directory whose owner cannot open it is given back to its \
             owner first. Root opens a directory whatever its mode says, so that branch is \
             not taken here; an ordinary user's run takes it."
        );
    }
    for (name, with) in [
        ("shut", 0o077),
        ("no-r", 0o355),
        ("none", 0o055),
        ("others", 0o007),
    ] {
        let shut = open.join(name);
        made(&shut, with);
        let refused = keep_again(&shut).unwrap_err();
        assert!(
            refused.contains("can be written by every account"),
            "mode {with:o}: {refused}"
        );
        // A system that is not Linux has no descriptor to be had without a
        // right to read. The mode would be set by name there, which is not
        // done under a directory every account can write: left as it is.
        let closed = cfg!(target_os = "linux") || (root() && capable());
        assert_eq!(
            mode(&shut),
            if closed { 0o700 } else { with },
            "a directory of mode {with:o} at the end"
        );
        assert_eq!(closed, !refused.contains("left as it is"), "{refused}");
        set(&shut, 0o700);
    }
    // The control: the sticky bit keeps each name for its owner.
    set(&open, 0o1777);
    assert_eq!(keep(&dir), Ok(Kept::Made));
    assert_eq!(keep(&stands), Ok(Kept::Stood));
    assert_eq!(keep_again(&gone), Ok(Kept::Made));
    let shut = open.join("shut-under-sticky");
    made(&shut, 0o077);
    assert_eq!(keep_again(&shut), Ok(Kept::Closed));
    assert_eq!(mode(&shut), 0o700);
    // A group's right to write is not refused (the module text says why).
    set(&open, 0o775);
    assert_eq!(keep(&dir), Ok(Kept::Stood));
    fs::remove_dir_all(&top).unwrap();
}

/// Second review, SP-1. The way to the name is walked as the system walks
/// it: a link on the way is followed, and the directories its target passes
/// are held to the rule, whether the link is absolute, relative or passes
/// `..`.
#[test]
fn a_link_on_the_way_is_followed_and_what_it_passes_is_held_to_the_rule() {
    let top = fresh("above-link");
    let (open, fine) = (top.join("open"), top.join("fine"));
    made(&open, 0o777);
    made(&fine, 0o755);
    made(&top.join("a"), 0o755);
    symlink(&open, top.join("to-open")).unwrap();
    symlink("../open", top.join("a/up")).unwrap();
    symlink("fine", top.join("to-fine")).unwrap();
    for way in ["to-open/record", "a/up/record", "a/../open/record"] {
        let refused = keep(&top.join(way)).unwrap_err();
        assert!(
            refused.contains(&format!(
                "{} can be written by every account",
                open.display()
            )),
            "{way}: {refused}"
        );
        assert!(!open.join("record").exists(), "{way}");
    }
    // The control: a link to a directory of this account's own is passed.
    assert_eq!(keep(&top.join("to-fine/record")), Ok(Kept::Made));
    assert_eq!(mode(&fine.join("record")), 0o700);
    // A link that leads back to itself ends in a refusal, and one that
    // points nowhere does not make what it points at.
    symlink("loop", top.join("loop")).unwrap();
    let refused = keep(&top.join("loop/record")).unwrap_err();
    assert!(refused.contains("too many links"), "{refused}");
    symlink("nowhere", top.join("dangling")).unwrap();
    assert!(keep(&top.join("dangling/record")).is_err());
    assert!(!top.join("nowhere").exists());
    // Review of the second round's fixes. A link is its owner's to point
    // somewhere else, so one of another account's is refused like that
    // account's directory, whatever it points at today: here it stands in a
    // shared directory whose sticky bit keeps the name for that account, and
    // points at a directory the rule would take. `keep` and the look answer
    // the same, and nothing is made.
    if only_root("a link on the way that belongs to another account is refused") {
        let shared = top.join("shared");
        made(&shared, 0o1777);
        let theirs = shared.join("theirs");
        symlink(&fine, &theirs).unwrap();
        std::os::unix::fs::lchown(&theirs, Some(OTHER), None).unwrap();
        let record = theirs.join("second-record");
        for refused in [keep(&record), would_keep(&record), keep_again(&record)] {
            let refused = refused.unwrap_err();
            assert!(
                refused.contains(&format!(
                    "{} is a link that belongs to another account (owner uid 12345, this \
                     process uid 0), which can point it somewhere else",
                    theirs.display()
                )),
                "{refused}"
            );
        }
        assert!(
            !fine.join("second-record").exists(),
            "a refusal made a directory"
        );
        // The control: the same link as root's own is passed.
        std::os::unix::fs::lchown(&theirs, Some(0), None).unwrap();
        assert_eq!(would_keep(&record), Ok(Kept::Made));
        assert_eq!(keep(&record), Ok(Kept::Made));
        assert_eq!(mode(&fine.join("second-record")), 0o700);
    }
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_directory_above_that_another_account_owns_is_refused() {
    if !only_root("a directory above that belongs to another account is refused") {
        return;
    }
    let top = fresh("above-other");
    let theirs = top.join("theirs");
    made(&theirs, 0o755);
    let record = theirs.join("record");
    made(&record, 0o700);
    // The overflow user's id is an account like any other where the whole
    // machine's accounts are mapped, as here.
    #[cfg(target_os = "linux")]
    {
        std::os::unix::fs::chown(&theirs, Some(65534), None).unwrap();
        assert!(keep(&record).unwrap_err().contains("owner uid 65534"));
    }
    std::os::unix::fs::chown(&theirs, Some(OTHER), None).unwrap();
    for dir in [record.clone(), theirs.join("new/record")] {
        let refused = keep(&dir).unwrap_err();
        assert!(
            refused.contains(&format!(
                "{} belongs to another account (owner uid 12345, this process uid 0)",
                theirs.display()
            )),
            "{refused}"
        );
    }
    assert!(!theirs.join("new").exists(), "a refusal made a directory");
    // The control: the same directories with root's own above.
    std::os::unix::fs::chown(&theirs, Some(0), None).unwrap();
    assert_eq!(keep(&record), Ok(Kept::Stood));
    fs::remove_dir_all(&top).unwrap();
}

/// The helper of the two tests below: started again as its own process, it
/// says what [`keep`] answers for the directory it is given and whose the
/// directory above looks from there.
#[test]
fn helper_keeps_the_directory_it_is_given() {
    let Some(dir) = std::env::var_os("OM_PRIVATE_TEST_KEEP") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let above = dir.parent().and_then(|p| fs::metadata(p).ok());
    println!(
        "kept {:?} above-owner {:?}",
        keep(&dir),
        above.map(|m| m.uid())
    );
}

/// What the helper in the test program `test` printed, started by `program`
/// with `arguments` before the test program's own.
fn helper_keeps(
    program: &str,
    arguments: &[&str],
    test: &Path,
    dir: &Path,
) -> std::process::Output {
    Command::new(program)
        .args(arguments)
        .arg(test)
        .args([
            "--exact",
            "helper_keeps_the_directory_it_is_given",
            "--nocapture",
        ])
        .env("OM_PRIVATE_TEST_KEEP", dir)
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap()
}

/// Second review, SP-2. The directories made above the record took the
/// umask, so under a umask that leaves a right to write for everyone the
/// record stood below directories any account could rename it in. They are
/// made for their owner alone to write, whatever the umask would give, and
/// a umask that closes more still closes more. The umask is a process's, so
/// each case runs in a process of its own.
#[test]
fn directories_made_above_take_no_right_to_write_from_the_umask() {
    let top = fresh("parents");
    let test = std::env::current_exe().unwrap();
    for (umask, above) in [("000", 0o755), ("002", 0o755), ("077", 0o700)] {
        let dir = top.join(format!("u{umask}/a/record"));
        let script = format!("umask {umask}; exec \"$@\"");
        let out = helper_keeps("/bin/sh", &["-c", &script, "sh"], &test, &dir);
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("kept Ok(Made)"), "umask {umask}: {text}");
        for made in [
            top.join(format!("u{umask}")),
            top.join(format!("u{umask}/a")),
        ] {
            assert_eq!(mode(&made), above, "umask {umask}: {}", made.display());
        }
        assert_eq!(mode(&dir), 0o700, "umask {umask}");
    }
    fs::remove_dir_all(&top).unwrap();
}

/// A sandbox that gives a process a user namespace with one user in it
/// shows the machine's own directories as owned by nobody the process can
/// name (the kernel's overflow user). Such an owner is taken like root:
/// without that, the rule on the directories above would refuse every
/// directory in such a sandbox, the root directory first. The control is
/// the same directory seen from the machine's own namespace, where its
/// owner has an account and is refused.
#[cfg(target_os = "linux")]
#[test]
fn an_owner_outside_this_user_namespace_is_taken_like_root() {
    if !only_root("a directory above whose owner is outside this user namespace is passed") {
        return;
    }
    let unshare = ["/usr/bin/unshare", "/bin/unshare"]
        .into_iter()
        .find(|p| Path::new(p).exists());
    let Some(unshare) = unshare else {
        eprintln!(
            "NOT CHECKED (tool): unshare is not installed, so no user namespace was made and \
             an owner outside one was not shown."
        );
        return;
    };
    let top = fresh("above-outside");
    let theirs = top.join("theirs");
    made(&theirs, 0o755);
    let record = theirs.join("record");
    made(&record, 0o700);
    std::os::unix::fs::chown(&theirs, Some(OTHER), None).unwrap();
    let refused = keep(&record).unwrap_err();
    assert!(refused.contains("owner uid 12345"), "{refused}");
    // A namespace that holds root alone: uid 12345 has no account there.
    // It is started from a copy: root of that namespace may not enter a home
    // of another user that is closed to others, and the build may stand there.
    let test = top.join("program");
    fs::copy(std::env::current_exe().unwrap(), &test).unwrap();
    let out = helper_keeps(unshare, &["--user", "--map-root-user"], &test, &record);
    let text = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() {
        eprintln!(
            "NOT CHECKED (machine): this machine made no user namespace ({}), so an owner \
             outside one was not shown.",
            String::from_utf8_lossy(&out.stderr).trim()
        );
        fs::remove_dir_all(&top).unwrap();
        return;
    }
    let overflow = fs::read_to_string("/proc/sys/kernel/overflowuid").unwrap();
    assert!(
        text.contains(&format!(
            "kept Ok(Stood) above-owner Some({})",
            overflow.trim()
        )),
        "{text}"
    );
    fs::remove_dir_all(&top).unwrap();
}

/// Final review, 2026-12-24: what the end cannot close. A command that
/// opens the folder and then takes its owner's right to enter the directory
/// above (`chmod 777 .; chmod 077 ..`) leaves a name the rule cannot look
/// at. It is refused and nothing is changed: the folder stays open, and the
/// caller is the one that says so. Root enters a directory whatever its
/// mode says, closes the folder and refuses for the directory above.
#[test]
fn a_directory_whose_owner_cannot_enter_the_one_above_is_refused_and_left() {
    let top = fresh("above-shut");
    let dir = top.join("run");
    assert_eq!(keep(&dir), Ok(Kept::Made));
    set(&dir, 0o777);
    set(&top, 0o077);
    let refused = keep_again(&dir);
    set(&top, 0o755);
    let refused = refused.unwrap_err();
    if root() && capable() {
        eprintln!(
            "NOT CHECKED (root): a directory its owner cannot enter keeps the rule from the \
             folder under it. Root enters a directory whatever its mode says, so the folder \
             is closed here; an ordinary user's run shows the refusal that leaves it open."
        );
        assert!(
            refused.contains("can be written by every account"),
            "{refused}"
        );
        assert_eq!(mode(&dir), 0o700);
    } else {
        assert!(refused.contains("cannot look at the name"), "{refused}");
        assert_eq!(mode(&dir), 0o777, "the refusal changed the folder");
    }
    fs::remove_dir_all(&top).unwrap();
}

/// Second review, HV2-1 and HV2-3. A command a run started, as the run's
/// own user, can change the run folder's mode in ways the rule for the
/// start either refuses (a sticky bit) or leaves (a mode that keeps even
/// the owner out). At the end the folder is this process's own and is
/// closed again whatever its mode says.
#[test]
fn a_directory_a_command_changed_is_closed_again_whatever_its_mode_says() {
    let top = fresh("again");
    let dir = top.join("run");
    assert_eq!(keep(&dir), Ok(Kept::Made));
    assert_eq!(keep_again(&dir), Ok(Kept::Stood));
    for changed in [
        0o755, 0o777, 0o1700, 0o1777, 0o077, 0o000, 0o555, 0o500, 0o070, 0o2700,
    ] {
        set(&dir, changed);
        let expected = if changed == 0o2700 {
            // A set-group bit gives nobody a right: left as it is.
            Kept::Stood
        } else {
            Kept::Closed
        };
        assert_eq!(keep_again(&dir), Ok(expected), "from {changed:o}");
        assert_eq!(mode(&dir) & 0o1777, 0o700, "from {changed:o}");
        set(&dir, 0o700);
        assert_eq!(keep_again(&dir), Ok(Kept::Stood));
    }
    // The control: the rule for the start refuses the sticky bit and leaves
    // a mode that keeps the owner out, which is why the end has its own.
    set(&dir, 0o1700);
    assert!(keep(&dir).unwrap_err().contains("a shared one"));
    assert_eq!(mode(&dir), 0o1700);
    set(&dir, 0o500);
    assert_eq!(keep(&dir), Ok(Kept::Stood));
    assert_eq!(mode(&dir), 0o500);
    // Gone, it is made again; a link or a file at the name is refused and
    // what the link points at is left alone.
    set(&dir, 0o700);
    fs::remove_dir(&dir).unwrap();
    assert_eq!(keep_again(&dir), Ok(Kept::Made));
    assert_eq!(mode(&dir), 0o700);
    fs::remove_dir(&dir).unwrap();
    let elsewhere = top.join("elsewhere");
    made(&elsewhere, 0o755);
    symlink(&elsewhere, &dir).unwrap();
    let refused = keep_again(&dir).unwrap_err();
    assert!(refused.contains("the name is a link"), "{refused}");
    assert_eq!(mode(&elsewhere), 0o755, "the link's target was changed");
    fs::remove_file(&dir).unwrap();
    fs::write(&dir, b"x").unwrap();
    let refused = keep_again(&dir).unwrap_err();
    assert!(refused.contains("not a directory"), "{refused}");
    fs::remove_file(&dir).unwrap();
    // Another account's directory is not this process's to close.
    if only_root("a directory another account took is refused at the end") {
        made(&dir, 0o755);
        std::os::unix::fs::chown(&dir, Some(OTHER), None).unwrap();
        let refused = keep_again(&dir).unwrap_err();
        assert!(refused.contains("belongs to another account"), "{refused}");
        assert_eq!(mode(&dir), 0o755);
    }
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_file_of_ones_own_is_made_closed_and_an_open_one_is_closed() {
    let top = fresh("file");
    let log = top.join("auth.log");
    // Made closed: a file that is made with the umask and closed afterwards
    // ends with the same mode, and an account that opened it in between
    // reads everything appended later. The answer tells the two apart.
    let (mut file, kept) = append_own(&log).unwrap();
    assert_eq!(
        kept,
        Kept::Made,
        "a new file stood open before it was closed"
    );
    assert_eq!(mode(&log), 0o600);
    file.write_all(b"one").unwrap();
    drop(file);
    // Appending: what stood is kept.
    let (mut file, kept) = append_own(&log).unwrap();
    assert_eq!(kept, Kept::Stood);
    file.write_all(b"two").unwrap();
    drop(file);
    assert_eq!(fs::read(&log).unwrap(), b"onetwo");
    // A file of this account's that others can read is closed to them, and
    // the answer says that it stood open.
    for open in [0o644, 0o666, 0o640] {
        set(&log, open);
        assert_eq!(append_own(&log).unwrap().1, Kept::Closed, "from {open:o}");
        assert_eq!(mode(&log), 0o600, "from {open:o}");
    }
    fs::remove_dir_all(&top).unwrap();
}

/// A file whose word counts (who may sign in, a token): the reader closes
/// nothing, since what stood open may have been changed already.
#[test]
fn a_file_that_is_only_ones_own_is_read_and_an_open_one_is_refused_and_left() {
    let top = fresh("read-own");
    let file = top.join("who");
    // Letters: the path in a refusal holds this process's number, and a run
    // whose number began with 1234 read as a leak of a file of digits.
    fs::write(&file, b"QZXJK").unwrap();
    for closed in [0o600, 0o400, 0o700] {
        set(&file, closed);
        assert_eq!(read_own(&file, 5).unwrap(), b"QZXJK", "from {closed:o}");
    }
    assert_eq!(read_own(&file, usize::MAX >> 32).unwrap(), b"QZXJK");
    let refused = read_own(&file, 4).unwrap_err();
    assert!(
        refused.contains("more than 4 bytes") && !refused.contains("QZXJ"),
        "{refused}"
    );
    for right in [0o040, 0o020, 0o010, 0o004, 0o002, 0o001] {
        set(&file, 0o600 | right);
        let refused = read_own(&file, 5).unwrap_err();
        assert!(refused.contains("other accounts have a right"), "{refused}");
        assert_eq!(mode(&file), 0o600 | right);
    }
    set(&file, 0o600);
    let (link, second) = (top.join("link"), top.join("second"));
    symlink(&file, &link).unwrap();
    let refused = read_own(&link, 5).unwrap_err();
    assert!(refused.contains("a link is not followed"), "{refused}");
    fs::hard_link(&file, &second).unwrap();
    for name in [&file, &second] {
        let refused = read_own(name, 5).unwrap_err();
        assert!(refused.contains("has a second name"), "{refused}");
    }
    let refused = read_own(&top, 5).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    // A pipe nobody writes to does not hold the call.
    let pipe = top.join("pipe");
    let made = Command::new("mkfifo").arg("-m600").arg(&pipe).status();
    assert!(made.unwrap().success());
    let refused = read_own(&pipe, 5).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    let refused = read_own(&top.join("none"), 5).unwrap_err();
    assert!(refused.contains("cannot open the file"), "{refused}");
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_file_another_account_owns_is_not_read() {
    if !only_root("a file of another account is refused by read_own") {
        return;
    }
    let top = fresh("read-other");
    let file = top.join("who");
    fs::write(&file, b"theirs").unwrap();
    set(&file, 0o600);
    std::os::unix::fs::chown(&file, Some(OTHER), Some(OTHER)).unwrap();
    let refused = read_own(&file, 9).unwrap_err();
    assert!(
        refused.contains("belongs to another account") && !refused.contains("theirs"),
        "{refused}"
    );
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_new_file_is_closed_from_the_start_and_takes_no_name_that_stands() {
    let top = fresh("new-own");
    let file = top.join("token");
    let mut out = new_own(&file).unwrap();
    assert_eq!(mode(&file), 0o600);
    out.write_all(b"one").unwrap();
    let (dangling, target) = (top.join("dangling"), top.join("elsewhere"));
    symlink(&target, &dangling).unwrap();
    for name in [&file, &dangling, &top] {
        let refused = new_own(name).unwrap_err();
        assert_eq!(refused.kind(), std::io::ErrorKind::AlreadyExists);
    }
    assert_eq!(fs::read(&file).unwrap(), b"one");
    assert!(!target.exists());
    fs::remove_dir_all(&top).unwrap();
}

/// What a source of random bytes gives cannot be shown right by looking at
/// it; that it gives something else each time, and no run of zeros, can.
#[test]
fn drawn_bytes_are_never_drawn_twice() {
    let drawn: std::collections::HashSet<_> = (0..64).map(|_| random_32().unwrap()).collect();
    assert_eq!(drawn.len(), 64);
    let half = |b: &[u8; 32], i: usize| b[i * 16..][..16].iter().all(|b| *b == 0);
    assert!(drawn.iter().all(|b| !half(b, 0) && !half(b, 1)));
}

/// HARDEN-1 review, SE-4: the look at the name and the open are two calls,
/// and the name can change between them. Another thread puts a file and a
/// link to another file at the name in turn, as fast as it can, while the
/// record is opened again and again: whenever the open succeeds, the file
/// it holds is never the one the link points at. With the fix this cannot
/// fail (the open follows no link, whatever the look saw). Without it the
/// open goes through the link on some turn; that it would be caught here is
/// likely on a machine with two processors and is not certain, and the test
/// says how many turns it had.
#[test]
fn a_link_put_at_the_name_between_the_look_and_the_open_is_not_followed() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let top = fresh("file-race");
    let name = top.join("auth.log");
    let target = top.join("elsewhere.log");
    fs::write(&target, b"").unwrap();
    let elsewhere = fs::metadata(&target).unwrap().ino();
    let stop = Arc::new(AtomicBool::new(false));
    let swapper = std::thread::spawn({
        let (top, name, target, stop) = (top.clone(), name.clone(), target.clone(), stop.clone());
        move || {
            let (file, link) = (top.join("next-file"), top.join("next-link"));
            let mut turns = 0u64;
            while !stop.load(Ordering::Relaxed) {
                fs::write(&file, b"").unwrap();
                fs::rename(&file, &name).unwrap();
                std::os::unix::fs::symlink(&target, &link).unwrap();
                fs::rename(&link, &name).unwrap();
                turns += 1;
            }
            turns
        }
    });
    let (mut taken, mut refused) = (0u64, 0u64);
    // At least 1.2 s, and on a slow or loaded machine up to 30 s, until an
    // open was taken and one was refused: a fixed window can end before the
    // other thread had a turn.
    let started = std::time::Instant::now();
    let (least, most) = (
        std::time::Duration::from_millis(1200),
        std::time::Duration::from_secs(30),
    );
    while started.elapsed() < least || ((taken == 0 || refused == 0) && started.elapsed() < most) {
        match append_own(&name) {
            Ok((file, _)) => {
                taken += 1;
                assert_ne!(
                    file.metadata().unwrap().ino(),
                    elsewhere,
                    "the record was opened through a link (after {taken} opens)"
                );
            }
            Err(_) => refused += 1,
        }
    }
    stop.store(true, Ordering::Relaxed);
    let turns = swapper.join().unwrap();
    println!("the name changed {turns} times; {taken} opens, {refused} refusals");
    assert!(
        turns > 100 && taken > 0 && refused > 0,
        "the race was not run: turns={turns} taken={taken} refused={refused}"
    );
    assert_eq!(fs::read(&target).unwrap(), b"");
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_file_that_is_a_link_a_second_name_or_not_a_file_is_refused() {
    let top = fresh("file-refused");
    let target = top.join("elsewhere.log");
    fs::write(&target, b"").unwrap();
    let link = top.join("auth.log");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let refused = append_own(&link).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    // A link that points nowhere does not make the file it points at.
    let dangling = top.join("dangling.log");
    std::os::unix::fs::symlink(top.join("nowhere.log"), &dangling).unwrap();
    let refused = append_own(&dangling).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    assert!(!top.join("nowhere.log").exists());
    // A second name for the same file.
    let second = top.join("second.log");
    fs::hard_link(&target, &second).unwrap();
    let refused = append_own(&second).unwrap_err();
    assert!(refused.contains("a second name"), "{refused}");
    fs::remove_file(&second).unwrap();
    // With one name again it is taken. Its mode is set here and is not the
    // umask's (second review, TS-7): it stood open.
    set(&target, 0o644);
    assert_eq!(append_own(&target).unwrap().1, Kept::Closed);
    assert_eq!(mode(&target), 0o600);
    // A directory, a device and a pipe; the pipe does not hold the open.
    let refused = append_own(&top).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    let refused = append_own(Path::new("/dev/null")).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    let pipe = top.join("pipe.log");
    assert!(Command::new("mkfifo")
        .arg(&pipe)
        .status()
        .unwrap()
        .success());
    let refused = append_own(&pipe).unwrap_err();
    assert!(refused.contains("not a regular file"), "{refused}");
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_file_of_another_account_is_refused() {
    if !only_root("a file of another account is refused by append_own") {
        return;
    }
    let top = fresh("file-other");
    let log = top.join("auth.log");
    fs::write(&log, b"").unwrap();
    for open in [0o600, 0o666] {
        set(&log, open);
        std::os::unix::fs::chown(&log, Some(OTHER), None).unwrap();
        let refused = append_own(&log).unwrap_err();
        assert!(
            refused.contains("belongs to another account") && refused.contains("owner uid 12345"),
            "{refused}"
        );
        let after = fs::metadata(&log).unwrap();
        assert_eq!(
            (after.uid(), after.mode() & 0o7777, after.len()),
            (OTHER, open, 0)
        );
    }
    fs::remove_dir_all(&top).unwrap();
}

/// The helper of the test below: started again as its own process, it says
/// whether its memory can be read (`PR_GET_DUMPABLE`) before and after
/// hiding, then waits to be looked at until its standard input closes.
#[test]
fn helper_hides_itself_and_waits() {
    if std::env::var_os("OM_PRIVATE_TEST_HELPER").is_none() {
        return;
    }
    let hide = std::env::var_os("OM_PRIVATE_TEST_HIDE").is_some();
    if hide {
        // The answer is whether the process is hidden now: on Linux it is.
        assert_eq!(
            hide_from_other_processes(),
            Ok(cfg!(target_os = "linux")),
            "the helper is not hidden"
        );
    }
    println!("helper-ready");
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
}

/// A process that holds a credential in its environment hides it from the
/// other processes of its user. Shown from outside: a process of the same
/// user reads the environment of one that did not hide, and is refused by
/// one that did. Root reads both (it holds CAP_SYS_PTRACE), so as root only
/// the control is shown and the test says so.
#[cfg(target_os = "linux")]
#[test]
fn a_hidden_process_keeps_its_environment_from_its_users_other_processes() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    let exe = std::env::current_exe().unwrap();
    let mut seen = Vec::new();
    for hide in [false, true] {
        let mut helper = Command::new(&exe);
        helper
            .args(["--exact", "helper_hides_itself_and_waits", "--nocapture"])
            .env("OM_PRIVATE_TEST_HELPER", "1")
            .env("OM_PRIVATE_TEST_SECRET", "kept-from-others")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if hide {
            helper.env("OM_PRIVATE_TEST_HIDE", "1");
        }
        let mut helper = helper.spawn().unwrap();
        let mut lines = BufReader::new(helper.stdout.take().unwrap()).lines();
        assert!(
            lines.any(|l| l.unwrap().contains("helper-ready")),
            "the helper did not start"
        );
        let read = fs::read(format!("/proc/{}/environ", helper.id()));
        seen.push(match &read {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                assert!(text.contains("OM_PRIVATE_TEST_SECRET=kept-from-others"));
                "read"
            }
            Err(e) => {
                assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied, "{e}");
                "refused"
            }
        });
        drop(helper.stdin.take());
        assert!(helper.wait().unwrap().success());
    }
    if root() && capable() {
        assert_eq!(seen, ["read", "read"]);
        only_root_inverse("a hidden process refuses its own user's other processes");
    } else {
        assert_eq!(seen, ["read", "refused"]);
    }
}

/// Says that a case which needs an ordinary user checked nothing as root.
fn only_root_inverse(case: &str) {
    eprintln!(
        "NOT CHECKED (root): {case}; root reads every process. Run this test as an ordinary \
         user to check it."
    );
}

/// What a run holds from its start. A command opens the directory and takes
/// its owner's right to enter the one above, so nothing can be asked by name:
/// the directory is closed all the same, through what is held, and the answer
/// says that the name is lost. By name alone it stayed open to other accounts
/// (final review, 2026-12-24, J-12).
#[test]
fn a_held_directory_is_closed_also_when_its_name_cannot_be_looked_at() {
    let top = fresh("held");
    let dir = top.join("record");
    let (mut held, kept) = hold(&dir).unwrap();
    assert_eq!((held.dir(), kept), (dir.as_path(), Kept::Made));
    assert_eq!(held.keep_again(), Ok(Again::Stood));
    for left in [0o777, 0o1777, 0o077, 0o000] {
        set(&dir, left);
        set(&top, 0o077);
        let answer = held.keep_again();
        set(&top, 0o755);
        assert_eq!(mode(&dir), 0o700, "{left:o}");
        if capable() {
            // Root enters whatever the mode says, and finds that every
            // account can write the directory above.
            only_root_inverse("a held directory whose owner cannot enter the one above it");
        }
        match answer {
            Err(Lost::Name { was_open, why }) => {
                assert!(was_open, "{left:o}");
                let says = if capable() {
                    "can be changed by another account"
                } else {
                    "Permission denied"
                };
                assert!(why.contains(says), "{left:o}: {why}");
            }
            other => panic!("{left:o}: {other:?}"),
        }
    }
    // With the directory above whole again the same hold answers as before.
    assert_eq!(held.keep_again(), Ok(Again::Stood));
    set(&dir, 0o755);
    assert_eq!(held.keep_again(), Ok(Again::Closed));
    assert_eq!(mode(&dir), 0o700);
    fs::remove_dir_all(&top).unwrap();
}

/// A directory that a command moved away is closed where it stands now, and
/// what stands at the name is not taken for it.
#[test]
fn a_held_directory_that_was_moved_is_closed_where_it_stands() {
    let top = fresh("moved");
    let (dir, away) = (top.join("record"), top.join("away"));
    let (mut held, _) = hold(&dir).unwrap();

    // Moved, with another directory of this account's put at the name.
    set(&dir, 0o755);
    fs::rename(&dir, &away).unwrap();
    made(&dir, 0o755);
    match held.keep_again() {
        Err(Lost::Name { was_open, why }) => {
            assert!(was_open);
            assert!(why.contains("holds another directory"), "{why}");
        }
        other => panic!("another directory was taken for the held one: {other:?}"),
    }
    assert_eq!((mode(&away), mode(&dir)), (0o700, 0o700));

    // Moved, with nothing at the name: a new one is made there and held,
    // and the answer says that the one held before stood open.
    fs::remove_dir(&dir).unwrap();
    set(&away, 0o755);
    assert_eq!(held.keep_again(), Ok(Again::Made { was_open: true }));
    assert_eq!((mode(&away), mode(&dir)), (0o700, 0o700));
    assert_eq!(held.keep_again(), Ok(Again::Stood));
    set(&dir, 0o777);
    assert_eq!(held.keep_again(), Ok(Again::Closed));
    fs::remove_dir(&dir).unwrap();
    assert_eq!(held.keep_again(), Ok(Again::Made { was_open: false }));

    // A link at the name is not followed, and the held one is closed.
    set(&dir, 0o755);
    set(&away, 0o755);
    let held_now = top.join("held-now");
    fs::rename(&dir, &held_now).unwrap();
    symlink(&away, &dir).unwrap();
    match held.keep_again() {
        Err(Lost::Name {
            was_open: true,
            why,
        }) => assert!(why.contains("is a link"), "{why}"),
        other => panic!("a link was taken for the held directory: {other:?}"),
    }
    assert_eq!((mode(&held_now), mode(&away)), (0o700, 0o755));
    fs::remove_dir_all(&top).unwrap();
}

/// The way to a held directory leads to it whatever stands at its name:
/// with another directory put there, and with the owner's right to enter the
/// one above taken.
#[test]
fn the_way_to_a_held_directory_does_not_go_by_its_name() {
    let top = fresh("way");
    let (dir, away) = (top.join("record"), top.join("away"));
    let (held, _) = hold(&dir).unwrap();
    let Some(way) = held.way() else {
        if cfg!(target_os = "macos") {
            panic!("no way to a held directory: /.vol did not lead to it");
        }
        assert!(!cfg!(target_os = "linux") || fs::metadata("/proc/self/fd").is_err());
        eprintln!(
            "NOT CHECKED (machine): the way to a held directory. This system gives none \
             (/proc/self/fd)."
        );
        return;
    };
    fs::rename(&dir, &away).unwrap();
    made(&dir, 0o755);
    fs::write(way.join("said"), b"here").unwrap();
    assert_eq!(fs::read(away.join("said")).unwrap(), b"here");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    set(&top, 0o077);
    let written = fs::write(way.join("again"), b"there");
    let asked = held.way();
    set(&top, 0o755);
    // macOS asks for the right to enter the folders above even of a path by
    // inode: an owner who took it from itself has no way, and is told none.
    if cfg!(target_os = "macos") && !root() {
        let refused = written.unwrap_err();
        assert_eq!(refused.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(asked, None);
        fs::write(way.join("again"), b"there").unwrap();
    } else {
        written.unwrap_or_else(|e| panic!("{}: not written: {e}", way.display()));
    }
    assert_eq!(fs::read(away.join("again")).unwrap(), b"there");
    fs::remove_dir_all(&top).unwrap();
}

/// A hold starts under the rules of `keep`, and no program inherits it.
#[test]
fn a_hold_starts_as_keep_does_and_no_program_inherits_it() {
    let top = fresh("hold");
    let open = top.join("open");
    made(&open, 0o755);
    let (_held, kept) = hold(&open).unwrap();
    assert_eq!((kept, mode(&open)), (Kept::Closed, 0o700));
    let link = top.join("link");
    symlink(&open, &link).unwrap();
    assert!(hold(&link).unwrap_err().contains("is a link"));
    let shared = top.join("shared");
    made(&shared, 0o1777);
    assert!(hold(&shared).unwrap_err().contains("sticky bit"));
    assert_eq!(mode(&shared), 0o1777);

    if fs::metadata("/proc/self/fd").is_err() {
        eprintln!(
            "NOT CHECKED (machine): what a program inherits. This system has no /proc/self/fd."
        );
        return;
    }
    let lists = |of: &str| {
        let out = Command::new("ls").args(["-l", of]).output().unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let name = open.display().to_string();
    let mine = fs::read_dir("/proc/self/fd").unwrap().flatten();
    assert!(
        mine.into_iter()
            .any(|e| fs::read_link(e.path()).is_ok_and(|to| to == open)),
        "this process does not hold {name}, so the next line shows nothing"
    );
    assert!(!lists("/proc/self/fd").contains(&name));
    fs::remove_dir_all(&top).unwrap();
}

#[test]
fn a_file_written_whole_is_closed_and_a_name_that_is_taken_is_left_as_it_is() {
    let dir = fresh("write-new");
    let path = dir.join("record");
    write_new_own(&path, b"the bytes").unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"the bytes");
    assert_eq!(fs::metadata(&path).unwrap().mode() & 0o7777, 0o600);
    let taken = write_new_own(&path, b"others").unwrap_err();
    assert_eq!(taken.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&path).unwrap(), b"the bytes");
    // A link is a taken name too: neither it nor what it names is touched.
    let link = dir.join("link");
    symlink(dir.join("nowhere"), &link).unwrap();
    let taken = write_new_own(&link, b"others").unwrap_err();
    assert_eq!(taken.kind(), std::io::ErrorKind::AlreadyExists);
    assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
    assert!(!dir.join("nowhere").exists());
    fs::remove_dir_all(&dir).unwrap();
}

const PART: &str = "OM_PRIVATE_PART_WRITE";

/// The kernel stops the write part of the way: this test runs itself again
/// under a file size limit of one block, with the signal for it ignored, so
/// the write answers with an error. The child writes by a bare name, whose
/// parent directory is the working directory.
#[test]
fn a_write_that_fails_part_of_the_way_leaves_nothing_at_the_name() {
    if std::env::var_os(PART).is_some() {
        let e = write_new_own(Path::new("record"), &[7; 1 << 16]).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(libc::EFBIG), "{e}");
        assert!(
            fs::symlink_metadata("record").is_err(),
            "a part file stayed"
        );
        // A write within the limit takes the name.
        write_new_own(Path::new("record"), b"ok").unwrap();
        return;
    }
    let dir = fresh("part-write");
    let out = Command::new("sh")
        .args(["-c", "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\""])
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_write_that_fails_part_of_the_way_leaves_nothing_at_the_name",
        ])
        .env(PART, "1")
        .current_dir(&dir)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && said.contains("1 passed"), "{said}");
    assert_eq!(fs::read(dir.join("record")).unwrap(), b"ok");
    fs::remove_dir_all(&dir).unwrap();
}

/// An account that makes and removes a directory of its own, in a shared
/// directory, where the record's parent is about to be made. The rule on
/// the directories above looked while nothing stood there; a record that
/// then went into the other account's directory was answered for.
#[test]
fn a_parent_another_account_slips_in_while_it_is_made_is_refused() {
    if !only_root("a parent put there by another account while the record is made") {
        return;
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    let top = fresh("slip");
    set(&top, 0o1777);
    let (parent, aside) = (top.join("parent"), top.join("aside"));
    let record = parent.join("record");
    let stop = AtomicBool::new(false);
    let (mut taken, mut refused, mut theirs) = (0u32, 0u32, 0u32);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                // Made aside and moved in, so that it is theirs when it appears.
                let _ = fs::create_dir(&aside);
                let _ = std::os::unix::fs::chown(&aside, Some(OTHER), None);
                let _ = fs::rename(&aside, &parent);
                std::thread::yield_now();
                let _ = fs::remove_dir(&parent);
            }
        });
        let started = std::time::Instant::now();
        while started.elapsed() < std::time::Duration::from_secs(3) && theirs == 0 {
            match keep(&record) {
                Ok(_) => {
                    taken += 1;
                    theirs += u32::from(fs::metadata(&parent).is_ok_and(|m| m.uid() == OTHER));
                }
                Err(_) => refused += 1,
            }
            let _ = fs::remove_dir(&record);
            let _ = fs::remove_dir(&parent);
        }
        stop.store(true, Ordering::Relaxed);
    });
    println!("{taken} taken, {refused} refused");
    assert_eq!(
        theirs, 0,
        "a record was kept under another account's directory"
    );
    assert!(taken > 0 && refused > 0, "the race was not run");
    fs::remove_dir_all(&top).unwrap();
}

/// Random bytes come from the system call, not from a file: a process that
/// can open no more files still draws.
#[test]
#[allow(unsafe_code)]
fn bytes_are_drawn_by_a_process_that_can_open_nothing() {
    if std::env::var_os("OM_PRIVATE_NO_FILES").is_some() {
        let mut files = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit fills the one struct it is given.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut files) },
            0
        );
        let before = files.rlim_cur;
        files.rlim_cur = 0;
        // SAFETY: setrlimit reads the one struct it is given.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &files) }, 0);
        assert!(fs::File::open("/").is_err());
        let drawn = random_32();
        // Put back: the end of a thread may load a library.
        files.rlim_cur = before;
        // SAFETY: as above.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &files) }, 0);
        assert_ne!(drawn.unwrap(), [0; 32]);
        return;
    }
    let out = again(
        "bytes_are_drawn_by_a_process_that_can_open_nothing",
        "OM_PRIVATE_NO_FILES",
    );
    assert!(out.contains("1 passed"), "{out}");
}

/// This test program started again for one test, with `flag` set, and what
/// it said.
fn again(test: &str, flag: &str) -> String {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(flag, "1")
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// A umask that takes an owner's right leaves a made directory with a mode
/// to set again. It is still the one that was made: a hold that made it
/// takes it, and does not call it another directory.
#[test]
fn a_directory_made_again_is_the_one_held_whatever_the_umask_took() {
    if std::env::var_os("OM_PRIVATE_UMASK").is_some() {
        let top = fresh("umask");
        let dir = top.join("record");
        let (mut held, _) = hold(&dir).unwrap();
        fs::remove_dir(&dir).unwrap();
        // SAFETY: umask sets this process's mask and cannot fail.
        #[allow(unsafe_code)]
        unsafe {
            libc::umask(0o277)
        };
        assert_eq!(held.keep_again(), Ok(Again::Made { was_open: false }));
        assert_eq!(mode(&dir), 0o700);
        fs::remove_dir_all(&top).unwrap();
        return;
    }
    let out = again(
        "a_directory_made_again_is_the_one_held_whatever_the_umask_took",
        "OM_PRIVATE_UMASK",
    );
    assert!(out.contains("1 passed"), "{out}");
}

/// An access list can give one account, by name, the right to write a
/// directory above, and the mode then shows it as a group's: the account can
/// move the record away and put its own directory there.
#[cfg(target_os = "linux")]
#[test]
fn a_directory_above_that_an_access_list_lets_another_account_write_is_refused() {
    let top = fresh("acl-above");
    let above = top.join("above");
    made(&above, 0o700);
    let dir = above.join("record");
    let me = user().unwrap();
    // An account that is not this one, also when the tests run as `OTHER`.
    let them = if me == OTHER { OTHER + 1 } else { OTHER };
    for (named, may, taken) in [
        (them, 7, false),
        (them, 5, true),
        (me, 7, true),
        (0, 7, true),
    ] {
        if !give_access(&above, named, may) {
            eprintln!("NOT CHECKED (machine): this file system keeps no access lists.");
            return;
        }
        let answer = keep(&dir);
        match answer {
            Ok(_) => assert!(taken, "uid {named} may {may} was taken"),
            Err(why) => {
                assert!(!taken, "uid {named} may {may}: {why}");
                assert!(why.contains("access list"), "{why}");
                assert!(!dir.exists(), "a refusal made a directory");
            }
        }
        let _ = fs::remove_dir(&dir);
    }
    fs::remove_dir_all(&top).unwrap();
}

/// Sets on `dir` the list: owner all, `uid` by name `may`, group and others
/// nothing, mask all.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn give_access(dir: &Path, uid: u32, may: u16) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let mut list = 2u32.to_le_bytes().to_vec();
    for (tag, perm, id) in [
        (0x01u16, 7u16, u32::MAX),
        (0x02, may, uid),
        (0x04, 0, u32::MAX),
        (0x10, 7, u32::MAX),
        (0x20, 0, u32::MAX),
    ] {
        list.extend(tag.to_le_bytes());
        list.extend(perm.to_le_bytes());
        list.extend(id.to_le_bytes());
    }
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
    // SAFETY: both strings end in a zero byte and the length is the list's.
    unsafe {
        libc::setxattr(
            path.as_ptr(),
            c"system.posix_acl_access".as_ptr(),
            list.as_ptr().cast(),
            list.len(),
            0,
        ) == 0
    }
}

/// The list's mask, which the mode shows as the group's rights, can take the
/// write away again, and a sticky directory keeps each name for its owner.
#[cfg(target_os = "linux")]
#[test]
fn an_access_list_that_lets_nobody_move_a_name_is_taken() {
    let top = fresh("acl-idle");
    let above = top.join("above");
    made(&above, 0o700);
    if !give_access(&above, OTHER + 1, 7) {
        eprintln!("NOT CHECKED (machine): this file system keeps no access lists.");
        return;
    }
    assert!(keep(&above.join("record")).is_err());
    for (with, name) in [(0o750, "masked"), (0o1770, "sticky")] {
        set(&above, with);
        assert_eq!(keep(&above.join(name)), Ok(Kept::Made), "{name}");
    }
    fs::remove_dir_all(&top).unwrap();
}

/// A directory its owner cannot open and others can is not called kept.
#[test]
fn a_directory_shut_to_its_owner_and_open_to_others_is_not_kept() {
    let top = fresh("shut-open");
    for with in [0o040, 0o007] {
        let dir = top.join(format!("{with:o}"));
        made(&dir, with);
        if root() && capable() {
            // Root opens it whatever its mode says.
            assert_eq!(keep(&dir), Ok(Kept::Closed));
        } else {
            let refused = keep(&dir).unwrap_err();
            assert!(refused.contains("cannot open"), "{refused}");
            assert_eq!(mode(&dir), with);
        }
        set(&dir, 0o700);
    }
    fs::remove_dir_all(&top).unwrap();
}

/// What cannot be looked at or made is refused for what it is.
#[test]
fn a_name_that_cannot_be_reached_is_refused_by_its_own_reason() {
    let top = fresh("unreached");
    let file = top.join("file");
    fs::write(&file, b"").unwrap();
    let under = file.join("record");
    assert!(own(&under).unwrap_err().contains("cannot look at the name"));
    assert!(append_own(&under).is_err());
    assert!(sync_parent(&under.join("name")).is_err());
    sync_parent(Path::new("a-bare-name")).unwrap();
    #[cfg(target_os = "linux")]
    {
        let refused = keep(Path::new("/proc/om-private")).unwrap_err();
        assert!(refused.contains("cannot make the directory"), "{refused}");
    }
    fs::remove_dir_all(&top).unwrap();
}

/// macOS: an access list gives rights the mode does not show, and a
/// directory's list is passed on to what is made in it. A list that only
/// denies (the system puts one on a user's own folders) gives nothing.
#[cfg(target_os = "macos")]
mod access_lists {
    use super::*;

    const ALLOW: &str = "everyone allow read";
    const INHERITED: &str = "everyone allow list,search,read,file_inherit,directory_inherit";

    fn chmod_a(entry: &str, path: &Path) {
        let done = Command::new("chmod").args(["+a", entry]).arg(path).status();
        assert!(done.unwrap().success(), "chmod +a {entry}");
    }

    fn lists(path: &Path) -> bool {
        let out = Command::new("ls")
            .args(["-lde"])
            .arg(path)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).contains(" allow ")
    }

    #[test]
    fn a_list_on_a_kept_directory_is_cleared_and_one_that_denies_is_left() {
        let top = fresh("acl-dir");
        let dir = top.join("record");
        made(&dir, 0o700);
        chmod_a("everyone deny delete", &dir);
        assert_eq!(keep(&dir), Ok(Kept::Stood));
        chmod_a(ALLOW, &dir);
        assert_eq!(would_keep(&dir), Ok(Kept::Closed));
        assert!(lists(&dir), "a look changed the list");
        assert_eq!(keep(&dir), Ok(Kept::Closed));
        assert!(!lists(&dir));
        chmod_a(ALLOW, &dir);
        let (mut held, kept) = hold(&dir).unwrap();
        assert_eq!(kept, Kept::Closed);
        chmod_a(ALLOW, &dir);
        assert_eq!(held.keep_again(), Ok(Again::Closed));
        assert!(!lists(&dir));
        // The list lets everyone read, so also the owner whose mode does not:
        // the directory opens and is closed like any other.
        chmod_a(ALLOW, &dir);
        set(&dir, 0o000);
        assert_eq!(keep(&dir), Ok(Kept::Closed));
        assert!(!lists(&dir));
        // One that gives a right and not that of reading: the directory does
        // not open, and its list is asked for by name.
        chmod_a("everyone allow add_file", &dir);
        set(&dir, 0o000);
        if !root() {
            let refused = keep(&dir).unwrap_err();
            assert!(refused.contains("cannot open"), "{refused}");
            assert!(lists(&dir), "a refusal changed the list");
            assert_eq!(keep_again(&dir), Ok(Kept::Closed));
            assert!(!lists(&dir));
        }
        set(&dir, 0o700);
        fs::remove_dir_all(&top).unwrap();
    }

    #[test]
    fn what_is_made_under_an_inherited_list_ends_closed_or_refused() {
        let top = fresh("acl-inherit");
        chmod_a(INHERITED, &top);
        let dir = top.join("record");
        assert_eq!(keep(&dir), Ok(Kept::Made));
        assert!(!lists(&dir));
        chmod_a(INHERITED, &dir);
        let token = dir.join("token");
        let refused = new_own(&token).unwrap_err();
        assert!(refused.to_string().contains("access list"), "{refused}");
        assert!(!token.exists(), "a refused file stayed");
        assert!(write_new_own(&token, b"x").is_err());
        assert!(!token.exists());
        let log = dir.join("log");
        assert_eq!(append_own(&log).unwrap().1, Kept::Closed);
        assert!(!lists(&log));
        chmod_a(ALLOW, &log);
        let refused = read_own(&log, 8).unwrap_err();
        assert!(refused.contains("other accounts have a right"), "{refused}");
        assert!(lists(&log), "a read changed the list");
        fs::remove_dir_all(&top).unwrap();
    }
}
