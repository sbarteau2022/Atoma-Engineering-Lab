//! The bounded reader: what is not a regular file, is reached by a link or is
//! over the bound is refused by name, and an open does not wait.
//!
//! Provenance: written in this repository (2027-01-02, moved with the reader
//! from `crates/om-harness/src/files.rs`).

use om_private::{open_regular, open_to_read, read_regular};
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-private-read-{}-{tag}", std::process::id()));
    fs::remove_dir_all(&d).ok();
    fs::create_dir_all(&d).unwrap();
    d
}

/// The words of the refusal, from a thread of its own: an open that waits for
/// a pipe's other end fails the test instead of holding it.
fn refused(path: &Path, write: bool) -> String {
    let path = path.to_path_buf();
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let opened = if write {
            open_regular(&path, OpenOptions::new().append(true), 100)
        } else {
            open_to_read(&path, 100)
        };
        tell.send(opened.map(|_| ()).unwrap_err().to_string()).ok();
    });
    told.recv_timeout(Duration::from_secs(20))
        .expect("the open does not wait")
}

#[test]
fn what_is_not_a_regular_file_is_refused_and_named() {
    let d = dir("kinds");
    fs::write(d.join("file"), b"x").unwrap();
    std::os::unix::fs::symlink(d.join("file"), d.join("link")).unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(d.join("pipe"))
        .status();
    assert!(made.unwrap().success());
    let _socket = std::os::unix::net::UnixListener::bind(d.join("socket")).unwrap();
    fs::create_dir(d.join("folder")).unwrap();
    for (name, path) in [
        ("a link", d.join("link")),
        ("a pipe", d.join("pipe")),
        ("a socket", d.join("socket")),
        ("a folder", d.join("folder")),
        ("a device", PathBuf::from("/dev/zero")),
    ] {
        for write in [false, true] {
            assert_eq!(
                refused(&path, write),
                format!("not a regular file: it is {name}"),
                "write={write}"
            );
        }
    }
    assert_eq!(
        read_regular(&d.join("nothing"), 100).unwrap_err().kind(),
        ErrorKind::NotFound
    );
    // A regular file's own failure is passed on: here an open told neither
    // to read nor to write.
    assert_eq!(
        open_regular(&d.join("file"), &mut OpenOptions::new(), 100)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_file_named_as_a_folder_is_not_opened() {
    let d = dir("slash");
    fs::write(d.join("file"), b"x").unwrap();
    std::os::unix::fs::symlink(d.join("file"), d.join("link")).unwrap();
    for name in ["file/", "file/.", "file//", "link/"] {
        let path = d.join("").into_os_string().into_string().unwrap() + name;
        for write in [false, true] {
            let why = refused(Path::new(&path), write);
            assert!(why.starts_with("Not a directory"), "{name}: {why}");
        }
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_file_is_read_up_to_the_bound_and_no_further() {
    let d = dir("bound");
    let path = d.join("file");
    fs::write(&path, [7; 101]).unwrap();
    assert_eq!(
        read_regular(&path, 100).unwrap_err().to_string(),
        "the file is longer than any this crate reads: len=101, limit=100"
    );
    assert_eq!(read_regular(&path, 101).unwrap(), [7; 101]);
    assert_eq!(read_regular(&path, u64::MAX).unwrap(), [7; 101]);
    fs::remove_dir_all(d).unwrap();
}

/// What a second writer of the same bytes does to a reader: the file is
/// replaced by a whole one, again and again, while it is read.
#[test]
fn a_file_renamed_into_place_while_it_is_read_is_read_all_the_same() {
    let d = dir("renamed");
    let (path, next) = (d.join("file"), d.join("next"));
    fs::write(&path, b"whole").unwrap();
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                fs::write(&next, b"whole").unwrap();
                fs::rename(&next, &path).unwrap();
            }
        });
        let wrong: Vec<_> = (0..20_000)
            .map(|_| read_regular(&path, 100).map_err(|e| e.to_string()))
            .filter(|r| r.as_deref() != Ok(b"whole".as_slice()))
            .collect();
        done.store(true, Ordering::Relaxed);
        assert_eq!(wrong, Vec::<Result<Vec<u8>, String>>::new());
    });
    fs::remove_dir_all(d).unwrap();
}
