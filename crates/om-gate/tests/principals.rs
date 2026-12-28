//! The file of principals: what it refuses, how a line is added to it, and
//! what it never prints.
//!
//! Provenance: written in this repository (2026-12-25, packet GATE).

use om_gate::{issue, CredentialDigest, Principals, Role, TokenAt, FILE_HEADER};
use om_ir::digest::hex;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};

/// The bounds of a token, and of a file of 256 lines at their longest.
const MIN_TOKEN_BYTES: usize = 32;
const MAX_TOKEN_BYTES: usize = 512;
const MAX_FILE_BYTES: usize = 27_409;
const TOKEN: &str = "a-token-that-stands-0123456789-0123456789";
const LONG_NAME: &str = "0123456789-abcdefghijklmnopqrstuvwxyz";

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("om-gate-who-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Dir(dir)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// A file of this account's own with this mode.
    fn put(&self, name: &str, text: impl AsRef<[u8]>, mode: u32) -> PathBuf {
        let at = self.at(name);
        fs::write(&at, text).unwrap();
        fs::set_permissions(&at, fs::Permissions::from_mode(mode)).unwrap();
        at
    }

    fn names(&self) -> Vec<String> {
        let all = fs::read_dir(&self.0).unwrap();
        let mut all: Vec<_> = all
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        all.sort();
        all
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mode(at: &Path) -> u32 {
    fs::symlink_metadata(at).unwrap().permissions().mode() & 0o7777
}

fn digest(token: &str) -> String {
    hex(&CredentialDigest::of(token.as_bytes()).digest().0)
}

fn file(lines: &[String]) -> String {
    let mut text = format!("{FILE_HEADER}\n");
    for line in lines {
        text += line;
        text.push('\n');
    }
    text
}

fn drawn_to(at: &Path) -> TokenAt {
    TokenAt::New(at.to_path_buf())
}

fn held_in(at: &Path) -> TokenAt {
    TokenAt::Stands(at.to_path_buf())
}

fn parse(text: &str) -> Result<Principals, String> {
    Principals::parse(text.as_bytes())
}

#[test]
fn gate_a_principals_file_is_read_whole_or_refused_with_its_line() {
    let (a, b) = (digest("a"), digest("b"));
    let right = |role: &str, name: &str| parse(&file(&[format!("{role} {name} {a}")]));
    let p = right("operator", "ci.runner_2-a").unwrap();
    let p = p.iter().next().unwrap();
    assert_eq!((p.role(), p.name()), (Role::Operator, "ci.runner_2-a"));
    assert_eq!(p.credential(), CredentialDigest::of(b"a"));
    let longest = "a".repeat(32);
    assert!(right("viewer", &longest).is_ok() && right("owner", "7").is_ok());

    let whole = file(&[format!("viewer one {a}")]);
    for (text, why) in [
        (String::new(), "its last line has no newline"),
        (whole.trim_end().into(), "its last line has no newline"),
        (
            whole.replace("v1", "v2"),
            "its first line is not `om-principals v1`",
        ),
        (
            whole.replace("\nviewer", "\r\nviewer"),
            "its first line is not",
        ),
        (format!(" {whole}"), "its first line is not"),
        (file(&[]), "it names nobody"),
    ] {
        assert!(parse(&text).unwrap_err().contains(why), "{text:?}");
    }
    // The bad line is the third in the file; it holds a word that no refusal
    // may repeat.
    for line in [
        String::new(),
        "# secret-word".into(),
        format!("Operator secret-word {b}"),
        format!("admin secret-word {b}"),
        format!("operator  secret-word {b}"),
        format!("operator secret-word {b} "),
        format!(" operator secret-word {b}"),
        format!("operator\tsecret-word {b}"),
        format!("operator secret-word\r {b}"),
        format!("operator Secret-word {b}"),
        format!("operator .secret-word {b}"),
        format!("operator {}secret-word {b}", "a".repeat(22)),
        format!("operator secret-word {}", b.to_uppercase()),
        format!("operator secret-word {}", &b[1..]),
        format!("operator secret-word {b}0"),
        format!("operator secret-word {}g", &b[1..]),
        format!("operator sécret-word {b}"),
        format!("operator {b}"),
        "secret-word".into(),
    ] {
        let why = parse(&file(&[format!("viewer one {a}"), line.clone()])).unwrap_err();
        assert!(
            why.starts_with("line 3 is not `role name digest`"),
            "{line:?}: {why}"
        );
        assert!(
            !why.contains("ecret-word") && !why.contains(&b[1..]),
            "{why}"
        );
    }
    let two = |second: String| parse(&file(&[format!("viewer one {a}"), second])).unwrap_err();
    let why = two(format!("owner one {b}"));
    assert!(
        why.starts_with("line 3: another line has this name"),
        "{why}"
    );
    let why = two(format!("owner two {a}"));
    assert!(
        why.starts_with("line 3: another line has this credential"),
        "{why}"
    );
}

#[test]
fn gate_256_principals_and_no_more() {
    let many = |n: usize| -> Vec<String> {
        (0..n)
            .map(|i| format!("operator {i:a>32} {}", digest(&i.to_string())))
            .collect()
    };
    let most = file(&many(256));
    assert_eq!(most.len(), MAX_FILE_BYTES);
    assert_eq!(parse(&most).unwrap().iter().len(), 256);
    let why = parse(&file(&many(257))).unwrap_err();
    assert!(
        why.starts_with("line 258: more than 256 principals"),
        "{why}"
    );
    let dir = Dir::new("many");
    let at = dir.put("who", &most, 0o600);
    assert_eq!(Principals::read(&at).unwrap().iter().len(), 256);
    // A full file takes no other line, and no token is left behind.
    let why = issue(&at, Role::Viewer, "z", &drawn_to(&dir.at("token"))).unwrap_err();
    assert!(
        why.to_string().contains("more than 256 principals"),
        "{why}"
    );
    let at = dir.put("who", format!("{most}\n"), 0o600);
    let why = Principals::read(&at).unwrap_err().to_string();
    assert!(why.contains("too long to be what is asked for"), "{why}");
    assert_eq!(dir.names(), ["who"]);
}

/// The file is an authority: one that others can read or could have written
/// is not it.
#[test]
fn gate_a_principals_file_others_can_reach_is_refused_and_left_alone() {
    let dir = Dir::new("reach");
    let text = file(&[format!("viewer one {}", digest("a"))]);
    for open in [0o640, 0o604, 0o620, 0o602, 0o610, 0o601, 0o644, 0o666] {
        let at = dir.put("who", &text, open);
        assert!(Principals::read(&at).is_err(), "{open:o}");
        assert_eq!(mode(&at), open);
        let new = dir.at("token");
        assert!(issue(&at, Role::Viewer, "two", &drawn_to(&new)).is_err());
        assert_eq!(fs::read_to_string(&at).unwrap(), text);
    }
    let at = dir.put("who", &text, 0o400);
    assert!(Principals::read(&at).is_ok());
    let link = dir.at("link");
    symlink(&at, &link).unwrap();
    assert!(Principals::read(&link).is_err());
    fs::hard_link(&at, dir.at("second")).unwrap();
    assert!(Principals::read(&at).is_err());
    let why = Principals::read(&dir.at("none")).unwrap_err().to_string();
    assert!(why.contains("none"), "{why}");
    assert!(Principals::read(&dir.0).is_err());
    assert_eq!(dir.names(), ["link", "second", "who"]);
}

#[test]
fn gate_issue_makes_the_file_then_adds_to_it() {
    let dir = Dir::new("issue");
    let (who, first, stands) = (dir.at("who"), dir.at("first"), dir.at("stands"));
    let issued = issue(&who, Role::Operator, "ci", &drawn_to(&first)).unwrap();
    assert_eq!((mode(&who), mode(&first)), (0o600, 0o600));
    let token = fs::read_to_string(&first).unwrap();
    let token = token.strip_suffix('\n').unwrap();
    assert!(token.len() == 64 && token.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(issued, 1);

    // A token that stands already, with and without its newline; and the same
    // file, its name written with a separator at the end.
    dir.put("stands", format!("{TOKEN}\n"), 0o600);
    let slash = PathBuf::from(format!("{}/", who.display()));
    let issued = issue(&slash, Role::Viewer, "wall", &held_in(&stands)).unwrap();
    assert_eq!(issued, 2);
    dir.put("bare", format!("{TOKEN}-2"), 0o400);
    issue(&who, Role::Owner, "stand-in", &held_in(&dir.at("bare"))).unwrap();
    let text = fs::read_to_string(&who).unwrap();
    let want = file(&[
        format!("operator ci {}", digest(token)),
        format!("viewer wall {}", digest(TOKEN)),
        format!("owner stand-in {}", digest(&format!("{TOKEN}-2"))),
    ]);
    assert_eq!(text, want);
    assert!(!text.contains(token) && !text.contains(TOKEN));
    assert_eq!(Principals::read(&who).unwrap().iter().len(), 3);
    assert_eq!(mode(&who), 0o600);
    // The shortest and the longest there are.
    for (name, len) in [("short", MIN_TOKEN_BYTES), ("long", MAX_TOKEN_BYTES)] {
        let at = dir.put("edge", "x".repeat(len) + "\n", 0o600);
        issue(&who, Role::Viewer, name, &held_in(&at)).unwrap();
        fs::remove_file(&at).unwrap();
    }
    // Another token each time.
    issue(&who, Role::Viewer, "second", &drawn_to(&dir.at("other"))).unwrap();
    assert_ne!(
        fs::read(dir.at("other")).unwrap(),
        fs::read(&first).unwrap()
    );
    assert_eq!(dir.names(), ["bare", "first", "other", "stands", "who"]);
}

/// A refusal leaves everything as it was: no line, no token, no lock.
#[test]
fn gate_issue_refused_leaves_nothing_behind() {
    let dir = Dir::new("refused");
    let (who, token) = (dir.at("who"), dir.at("token"));
    issue(&who, Role::Operator, "ci", &drawn_to(&token)).unwrap();
    let (before, drawn) = (fs::read(&who).unwrap(), fs::read(&token).unwrap());
    let new = dir.at("new");
    let short = dir.put("short", "x".repeat(MIN_TOKEN_BYTES - 1), 0o600);
    let over = dir.put("over", "x".repeat(MAX_TOKEN_BYTES + 1), 0o600);
    let long = dir.put("long", "x".repeat(MAX_TOKEN_BYTES + 2), 0o600);
    let two_lines = dir.put("two-lines", format!("{TOKEN}\n\n"), 0o600);
    let spaced = dir.put("spaced", format!("{TOKEN} x"), 0o600);
    let open = dir.put("open", TOKEN, 0o644);
    let empty = dir.put("empty", "", 0o600);
    let accent = dir.put("accent", format!("{TOKEN}\u{e9}"), 0o600);
    let all = dir.names();
    let named_token = PathBuf::from(TOKEN);
    let no_folder = Path::new(TOKEN).join("x");
    let cases: Vec<(&str, TokenAt, &str)> = vec![
        ("ci", drawn_to(&new), "another line has this name"),
        ("Ci", drawn_to(&new), "a name is 1 to 32"),
        // A token given in the place of the name.
        (LONG_NAME, drawn_to(&new), "a name is 1 to 32"),
        ("", drawn_to(&new), "a name is 1 to 32"),
        (
            "two",
            drawn_to(&token),
            "the file for the new token cannot be made (File exists",
        ),
        (
            "two",
            drawn_to(&who),
            "the new token needs a file of its own",
        ),
        // A token typed where its file belongs: a name with a `/` in it.
        ("two", drawn_to(&no_folder), "its name is not printed"),
        ("two", held_in(&token), "another line has this credential"),
        ("two", held_in(&short), "need one line of 32 to 512"),
        ("two", held_in(&over), "need one line of 32 to 512"),
        ("two", held_in(&long), "too long"),
        ("two", held_in(&two_lines), "need one line of 32 to 512"),
        ("two", held_in(&spaced), "need one line of 32 to 512"),
        (
            "two",
            held_in(&open),
            "other accounts have a right on the file",
        ),
        ("two", held_in(&empty), "need one line of 32 to 512"),
        ("two", held_in(&accent), "need one line of 32 to 512"),
        ("two", held_in(&dir.0), "not a regular file"),
        ("two", held_in(&named_token), "its name is not printed"),
        ("two", held_in(&who), "need one line of 32 to 512"),
    ];
    for (name, at, why) in cases {
        let got = issue(&who, Role::Viewer, name, &at)
            .unwrap_err()
            .to_string();
        assert!(got.contains(why), "{at:?}: {got}");
        assert!(
            !got.contains(TOKEN) && !got.contains("xxxx") && !got.contains(LONG_NAME),
            "{got}"
        );
        assert_eq!(
            (fs::read(&who).unwrap(), dir.names()),
            (before.clone(), all.clone())
        );
    }
    assert_eq!(fs::read(&token).unwrap(), drawn);
}

/// `FILE.new` is the lock. What stands there is somebody's, and stays.
#[test]
fn gate_issue_waits_for_nobody_and_takes_no_lock_that_stands() {
    let dir = Dir::new("lock");
    let who = dir.at("who");
    let token = dir.at("token");
    let lock = dir.put("who.new", "a call at work", 0o600);
    let why = issue(&who, Role::Viewer, "a", &drawn_to(&token)).unwrap_err();
    let why = why.to_string();
    assert!(why.contains("another call is at work on"), "{why}");
    assert_eq!(fs::read(&lock).unwrap(), b"a call at work");
    assert_eq!(dir.names(), ["who.new"]);
    fs::remove_file(&lock).unwrap();
    // The token cannot be put at the name of the file or of its lock, however
    // that is written, and through a linked folder it is not written over.
    let folder = dir.at("folder");
    symlink(&dir.0, &folder).unwrap();
    let slash = |at: &Path| PathBuf::from(format!("{}/", at.display()));
    let own = "the new token needs a file of its own";
    for (at, says) in [
        (who.clone(), own),
        (slash(&who), own),
        (lock.clone(), own),
        (
            folder.join("who"),
            "or the file given for the token is this one",
        ),
        (
            slash(&folder.join("who")),
            "or the file given for the token is this one",
        ),
        (folder.join("who.new"), "File exists"),
    ] {
        let why = issue(&who, Role::Viewer, "a", &drawn_to(&at)).unwrap_err();
        assert!(why.to_string().contains(says), "{}: {why}", at.display());
        assert_eq!(dir.names(), ["folder"], "{}", at.display());
    }
    // Sixteen calls at once: every line that was promised is in the file.
    let kept: Vec<String> = std::thread::scope(|s| {
        let calls: Vec<_> = (0..16)
            .map(|i| {
                let (who, token) = (&who, dir.at(&format!("t{i}")));
                s.spawn(move || {
                    let name = format!("n{i}");
                    let got = issue(who, Role::Viewer, &name, &drawn_to(&token));
                    assert_eq!(got.is_ok(), token.exists());
                    got.is_ok().then_some(name)
                })
            })
            .collect();
        calls
            .into_iter()
            .filter_map(|c| c.join().unwrap())
            .collect()
    });
    assert!(!kept.is_empty());
    let names: Vec<String> = Principals::read(&who)
        .unwrap()
        .iter()
        .map(|p| p.name().to_string())
        .collect();
    assert_eq!(names.len(), kept.len());
    assert!(kept.iter().all(|n| names.contains(n)));
    assert!(!lock.exists());
}

/// The line stands and the folder it is in cannot be synced: the refusal says
/// that the line was added, and that the token drawn for it stands too.
#[test]
fn gate_a_line_whose_folder_is_not_synced_says_what_stands() {
    let dir = Dir::new("unsynced");
    let shut = dir.at("shut");
    fs::create_dir(&shut).unwrap();
    let mode = |m: u32| fs::set_permissions(&shut, fs::Permissions::from_mode(m)).unwrap();
    // Names can be made in it, and it cannot be opened to be read or synced.
    mode(0o300);
    if fs::File::open(&shut).is_ok() {
        mode(0o700);
        eprintln!(
            "NOT CHECKED (root): a line whose folder cannot be synced. Root opens every folder; \
             run as an ordinary user to check it."
        );
        return;
    }
    let (who, new, old) = (
        shut.join("who"),
        dir.at("new"),
        dir.put("old", TOKEN, 0o600),
    );
    let drawn = issue(&who, Role::Viewer, "a", &drawn_to(&new)).unwrap_err();
    let held = issue(&who, Role::Viewer, "b", &held_in(&old)).unwrap_err();
    mode(0o700);
    let added = "the line is added, but its folder was not synced";
    let token = "the token drawn for it is in the file given for that";
    for (why, says_token) in [(drawn.to_string(), true), (held.to_string(), false)] {
        assert!(why.contains(added), "{why}");
        assert_eq!(why.contains(token), says_token, "{why}");
    }
    assert_eq!(Principals::read(&who).unwrap().iter().count(), 2);
    assert!(new.exists());
}

/// In a folder where files can be made and not removed, `issue` names what it
/// left, and does not print the name given for the token.
#[cfg(target_os = "linux")]
#[test]
fn gate_issue_that_cannot_clean_up_says_so_without_the_name_of_the_token() {
    use std::os::unix::fs::MetadataExt;
    let dir = Dir::new("append");
    let case = "a refused call whose files cannot be removed again";
    if fs::metadata(&dir.0).unwrap().uid() != 0 {
        eprintln!("NOT CHECKED (not root): {case}. Run as root (scripts/ci/root_tests.sh).");
        return;
    }
    let folder = dir.at("folder");
    fs::create_dir(&folder).unwrap();
    fs::set_permissions(&folder, fs::Permissions::from_mode(0o700)).unwrap();
    let chattr = |how: &str| {
        std::process::Command::new("chattr")
            .arg(how)
            .arg(&folder)
            .output()
    };
    match chattr("+a") {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            let why = String::from_utf8_lossy(&out.stderr).into_owned();
            eprintln!("NOT CHECKED (machine): {case}. The folder takes no `chattr +a`: {why}");
            return;
        }
        Err(e) => {
            eprintln!("NOT CHECKED (tool): {case}. `chattr` did not start: {e}");
            return;
        }
    }
    // A token typed where the name of its file belongs.
    let who = folder.join("who");
    let got = issue(&who, Role::Viewer, "a", &drawn_to(&folder.join(TOKEN)));
    let left = fs::read_dir(&folder).unwrap().count();
    assert!(chattr("-a").unwrap().status.success());
    let why = got.unwrap_err().to_string();
    assert_eq!(left, 2, "{why}");
    for left in [
        "who.new could not be removed again: remove it",
        "; the file given for the new token could not be removed again: remove it",
    ] {
        assert!(why.contains(left), "{why}");
    }
    assert!(!why.contains(TOKEN), "{why}");
}
