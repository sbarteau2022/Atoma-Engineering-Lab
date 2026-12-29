//! Provenance: written in this repository (packet MEM-1, 2026-12-18). Helpers
//! shared by the integration tests of `om-memory`: a temporary directory that
//! removes itself, digests of small numbers, and a corpus drawn from an
//! integer recurrence (splitmix64) so every run reads the same texts.
#![allow(dead_code)] // each test file uses some of these, none uses all

use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A fresh directory under the system temp dir, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(label: &str) -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("om-memory-test-{}-{n}-{label}", std::process::id()));
        if path.exists() {
            std::fs::remove_dir_all(&path).expect("remove a stale test directory");
        }
        TempDir(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// SHA-256 of a label and a number: a stable digest for a receipt or a source.
pub fn digest_of(label: &str, n: u64) -> Digest32 {
    let mut h = Sha256::new();
    h.update(label.as_bytes());
    h.update([0u8]);
    h.update(n.to_be_bytes());
    Digest32(h.finalize().into())
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49FB_1331_11EB);
    z ^ (z >> 31)
}

const ONSETS: [&str; 16] = [
    "b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "ch", "sh",
];
const VOWELS: [&str; 4] = ["a", "e", "i", "o"];

/// Word number `n` of a vocabulary of 4,096 words, three syllables each.
pub fn word(n: u64) -> String {
    let n = n % 4096;
    let mut out = String::new();
    for shift in [0, 4, 8] {
        let s = (n >> shift) & 0xf;
        out.push_str(ONSETS[s as usize]);
        out.push_str(VOWELS[(s as usize + shift) % 4]);
    }
    out
}

/// The text of corpus entry `i`: 14 words, each drawn with a skew toward the
/// low end of the vocabulary so some terms are common and most are rare.
pub fn corpus_text(i: u64) -> String {
    let mut state = i.wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(7);
    let mut words = Vec::with_capacity(14);
    for _ in 0..14 {
        let r = splitmix(&mut state) % 4096;
        let skewed = r * r / 4096;
        words.push(word(skewed));
    }
    words.join(" ")
}

/// A query of three corpus words: the words of entry `i` at positions 0, 3, 7.
pub fn corpus_query(i: u64) -> String {
    let text = corpus_text(i);
    let w: Vec<&str> = text.split(' ').collect();
    format!("{} {} {}", w[0], w[3], w[7])
}

/// A query of the first three words of a text, for tests that hold an entry.
pub fn corpus_query_of(text: &str) -> String {
    let w: Vec<&str> = text.split(' ').collect();
    w.iter().take(3).copied().collect::<Vec<_>>().join(" ")
}

/// Resident set size of this process in kB (Linux), 0 elsewhere.
pub fn rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

/// The identity record the builds of folder version 1 wrote.
pub const V1_IDENTITY: &str = "om-memory-identity\nschema=1\nconfig_digest=\
    087ab16a090a6b63b4d99db00d0ae42b50429df1c898eb294322004e4d830db3\n";

/// Turns the folder at `dir` into one of version 1, which is version 2 without
/// the ledger.
pub fn make_v1(dir: &Path) {
    std::fs::remove_file(dir.join("om-memory.ledger")).expect("there is a ledger");
    std::fs::write(dir.join("om-memory.identity"), V1_IDENTITY).expect("written");
}

/// Writes `bytes` at `at` into the file at `path` without cutting it, so a
/// process that has the file mapped sees them.
pub fn overwrite(path: &Path, at: u64, bytes: &[u8]) {
    use std::io::{Seek, SeekFrom, Write};
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("the file opens");
    file.seek(SeekFrom::Start(at)).expect("seek");
    file.write_all(bytes).expect("written");
}
