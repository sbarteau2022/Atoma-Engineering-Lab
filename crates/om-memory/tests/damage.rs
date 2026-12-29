//! Provenance: written in this repository (2026-12-29, finding MEM-1 of the
//! crate audit). Every file of a memory folder is damaged four ways, one
//! damage to one copy, and each copy must answer as the whole folder did or
//! refuse; a folder that answers with less, or other, than was committed
//! fails the test.
//!
//! The size is 60 entries unless `OM_MEMORY_SWEEP_N` names another; the
//! audit's sweep is 2,000.
#![cfg(feature = "edge")]

mod common;

use common::{corpus_query_of, corpus_text, digest_of, TempDir};
use om_ir::digest::Digest32;
use om_ir::OmError;
use om_memory::{open, Entry, Memory};
use std::path::{Path, PathBuf};

fn entry(i: u64) -> Entry {
    Entry::new(
        corpus_text(i),
        digest_of("receipt", i / 10),
        vec![digest_of("source", i)],
    )
    .unwrap()
}

/// Every file under `dir`, relative to it, in order.
fn files(dir: &Path, under: &Path, found: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir.join(under)).unwrap() {
        let e = e.unwrap();
        let name = under.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            files(dir, &name, found);
        } else {
            found.push(name);
        }
    }
    found.sort();
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let target = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy(&e.path(), &target);
        } else {
            copy_file(&e.path(), &target);
        }
    }
}

/// Copies a file leaving blocks of zeros as holes. The engine makes its files
/// large and mostly empty, and a refused folder stays open (and on the disk)
/// until the process ends.
fn copy_file(from: &Path, to: &Path) {
    use std::io::{Seek, SeekFrom, Write};
    let bytes = std::fs::read(from).unwrap();
    let mut file = std::fs::File::create(to).unwrap();
    for block in bytes.chunks(4096) {
        if block.iter().all(|b| *b == 0) {
            file.seek(SeekFrom::Current(4096)).unwrap();
        } else {
            file.write_all(block).unwrap();
        }
    }
    file.set_len(bytes.len() as u64).unwrap();
    // The ledger is refused if others can read it, so the mode goes along.
    file.set_permissions(std::fs::metadata(from).unwrap().permissions())
        .unwrap();
}

const DAMAGES: [&str; 4] = ["first bytes set", "a bit flipped", "cut in half", "emptied"];

/// [`copy_file`]'s holes and mode for bytes changed in memory.
fn write_sparse(path: &Path, bytes: &[u8]) {
    let part = path.with_extension("part");
    std::fs::write(&part, bytes).unwrap();
    std::fs::set_permissions(&part, std::fs::metadata(path).unwrap().permissions()).unwrap();
    copy_file(&part, path);
    std::fs::remove_file(part).unwrap();
}

fn damage(path: &Path, how: &str) {
    let mut bytes = std::fs::read(path).unwrap();
    match how {
        "first bytes set" => {
            let n = bytes.len().min(64);
            bytes[..n].fill(0xff);
        }
        "a bit flipped" => {
            let middle = bytes.len() / 2;
            if let Some(b) = bytes.get_mut(middle) {
                *b ^= 0x10;
            }
        }
        "cut in half" => bytes.truncate(bytes.len() / 2),
        _ => bytes.clear(),
    }
    write_sparse(path, &bytes);
}

/// What the whole folder says: the count and one answer digest per question.
fn answers(memory: &Memory, n: u64) -> Result<(usize, Vec<Digest32>), OmError> {
    let mut digests = Vec::new();
    // Every entry is asked for by its own words.
    for i in 0..n {
        let text = corpus_text(i);
        digests.push(memory.recall(&corpus_query_of(&text), 10)?.digest());
    }
    Ok((memory.len()?, digests))
}

/// A copy with nothing damaged answers as the whole folder does: without this
/// every refusal below could be the copy's doing.
fn check_the_copy(whole: &Path, expected: &(usize, Vec<Digest32>), n: u64) {
    let dir = TempDir::new("control");
    copy(whole, dir.path());
    let memory = open(dir.path()).unwrap();
    assert_eq!(&answers(&memory, n).unwrap(), expected);
}

#[test]
fn no_damaged_folder_answers_with_a_silent_loss() {
    let n: u64 = std::env::var("OM_MEMORY_SWEEP_N")
        .map(|v| v.parse().unwrap())
        .unwrap_or(60);
    let whole = TempDir::new("sweep-whole");
    let expected = {
        let mut memory = open(whole.path()).unwrap();
        for i in 0..n {
            memory.commit(&entry(i)).unwrap();
        }
        drop(memory);
        let memory = open(whole.path()).unwrap();
        answers(&memory, n).unwrap()
    };
    check_the_copy(whole.path(), &expected, n);
    let mut names = Vec::new();
    files(whole.path(), Path::new(""), &mut names);
    let (mut refused_open, mut refused_later, mut right) = (0, 0, 0);
    let mut wrong = Vec::new();
    for name in &names {
        for how in DAMAGES {
            let dir = TempDir::new("sweep-copy");
            copy(whole.path(), dir.path());
            damage(&dir.path().join(name), how);
            let memory = match open(dir.path()) {
                Ok(memory) => memory,
                Err(e) => {
                    println!("sweep {how}: {}: refused at open: {e:?}", name.display());
                    refused_open += 1;
                    continue;
                }
            };
            match answers(&memory, n) {
                Ok(found) if found == expected => match memory.verify() {
                    Ok(checked) if checked == n as usize => right += 1,
                    Ok(checked) => wrong.push(format!(
                        "{how}: {}: verify counted {checked}",
                        name.display()
                    )),
                    Err(e) => {
                        println!("sweep {how}: {}: refused later: {e:?}", name.display());
                        refused_later += 1;
                    }
                },
                Ok((len, digests)) => {
                    let other = digests.iter().zip(&expected.1).filter(|(a, b)| a != b);
                    wrong.push(format!(
                        "{how}: {}: len {len}, {} answers differ, verify {:?}",
                        name.display(),
                        other.count(),
                        memory.verify()
                    ));
                }
                Err(e) => {
                    println!("sweep {how}: {}: refused later: {e:?}", name.display());
                    refused_later += 1;
                }
            }
        }
    }
    println!(
        "sweep entries={n} files={} damages={} right={right} refused_open={refused_open} \
         refused_later={refused_later} wrong={}",
        names.len(),
        names.len() * DAMAGES.len(),
        wrong.len()
    );
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One flipped bit in the stored BM25 vectors can take an entry out of an
/// answer while every entry, and the count, stay as they were. `open` compares
/// each stored vector with its summary's.
///
/// 40 flips, or about 600 with `OM_MEMORY_SWEEP_N` set (the audit's run).
#[test]
fn no_flipped_bit_of_the_stored_vectors_changes_an_answer_without_a_refusal() {
    let (n, offsets, bits): (u64, usize, &[u8]) = if std::env::var_os("OM_MEMORY_SWEEP_N").is_some()
    {
        (40, 150, &[0x01, 0x80])
    } else {
        (20, 20, &[0x80])
    };
    let whole = TempDir::new("flip-whole");
    let expected = {
        let mut memory = open(whole.path()).unwrap();
        for i in 0..n {
            memory.commit(&entry(i)).unwrap();
        }
        drop(memory);
        answers(&open(whole.path()).unwrap(), n).unwrap()
    };
    check_the_copy(whole.path(), &expected, n);
    let mut names = Vec::new();
    files(whole.path(), Path::new(""), &mut names);
    names.retain(|p| {
        let p = p.to_string_lossy();
        p.contains("vector_storage-text/store")
            && (p.ends_with("page_0.dat") || p.ends_with("tracker.dat"))
    });
    assert_eq!(names.len(), 2);
    let (mut flips, mut refused, mut right, mut wrong) = (0, 0, 0, Vec::new());
    for name in &names {
        let base = std::fs::read(whole.path().join(name)).unwrap();
        // The files are made large and filled from the start.
        let used = base.iter().rposition(|b| *b != 0).map_or(0, |p| p + 1);
        for at in (0..used).step_by((used / offsets).max(1)) {
            for bit in bits {
                let dir = TempDir::new("flip-copy");
                copy(whole.path(), dir.path());
                let mut bytes = base.clone();
                bytes[at] ^= bit;
                write_sparse(&dir.path().join(name), &bytes);
                flips += 1;
                match open(dir.path()).and_then(|memory| answers(&memory, n)) {
                    Ok(found) if found == expected => right += 1,
                    Ok(_) => wrong.push(format!("{}: byte {at} bit {bit}", name.display())),
                    Err(_) => refused += 1,
                }
            }
        }
    }
    println!(
        "flips={flips} right={right} refused={refused} wrong={}",
        wrong.len()
    );
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(refused > 0, "no flip reached the vectors");
}
