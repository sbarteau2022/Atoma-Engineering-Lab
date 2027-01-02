//! The engineering library: public documents and practice notes, searched by
//! words in a Qdrant Edge shard of this process (`om-memory`).
//!
//! `om-ple library PASSAGES FOLDER` makes the shard once, when the entry is
//! installed. A run never writes there: its disk may be read-only, and one
//! process owns a shard, so the first search copies the shard into a folder of
//! its own under the temporary directory and opens the copy. Where anything of
//! this fails the tool says so and the run goes on without it.
//!
//! What comes back is a page's own words with the document, edition and page.
//! It is general reading. The task's documents govern, and the answer says so
//! each time, for a citation of a document a project does not hold is a fault.
//!
//! The engine is behind the feature `library`; without it no tool is offered.
//!
//! Provenance: written in this repository (2027-01-02). No source file is
//! carried. The passages' sources are in `library/sources.json`.

/// The fields of practice the passages are filed under. `all` fits each.
pub const DOMAINS: [&str; 4] = ["civil", "structural", "electrical", "mechanical"];

/// Whether this build can search a library.
pub const BUILT: bool = cfg!(feature = "library");

#[cfg(not(feature = "library"))]
pub fn search(_: &std::path::Path, _: &str, _: Option<&str>) -> Result<String, String> {
    Err("this build holds no library".to_string())
}

#[cfg(feature = "library")]
pub use shelf::{make, search};

#[cfg(feature = "library")]
mod shelf {
    use crate::packet::clip;
    use om_harness::sha256;
    use om_memory::{open, Entry, Memory};
    use std::fmt::Write as _;
    use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// The most a PASSAGES file may unpack to.
    const MOST_BYTES: usize = 64 << 20;
    /// Hits asked of the engine, before those of other fields are left out.
    const ASKED: usize = 80;
    const NOTES: usize = 2;
    const PAGES: usize = 4;
    const PASSAGE_BYTES: usize = 2_000;
    /// Parts the head of an entry (field, title, edition, place, address).
    const PART: &str = " | ";

    const HEAD: &str = "General references, not this project's documents. Use them for method and to know what to look for. The task's own documents and the editions they adopt govern; take values from those, and cite a document only if the task holds it or adopts it.";

    /// The open shard and the folder it was copied from.
    static OPEN: Mutex<Option<(PathBuf, Memory)>> = Mutex::new(None);

    fn text<'a>(row: &'a serde_json::Value, key: &str) -> Result<&'a str, String> {
        row[key]
            .as_str()
            .ok_or_else(|| format!("a passage has no {key}"))
    }

    /// Makes the shard at `folder`, which must not exist. Gives how many
    /// passages it holds.
    pub fn make(passages: &Path, folder: &Path) -> Result<usize, String> {
        let packed = std::fs::read(passages).map_err(|e| format!("{}: {e}", passages.display()))?;
        let bytes = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&packed, MOST_BYTES)
            .map_err(|e| format!("{}: {e}", passages.display()))?;
        std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        if std::fs::read_dir(folder).is_ok_and(|mut d| d.next().is_some()) {
            return Err(format!("{} is not empty", folder.display()));
        }
        let receipt = sha256(&packed);
        let mut shard = open(folder).map_err(|e| e.to_string())?;
        for line in bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            let row: serde_json::Value = serde_json::from_slice(line).map_err(|e| e.to_string())?;
            let parts = ["domain", "title", "edition", "where", "url"]
                .map(|key| text(&row, key).map(|t| t.replace(PART, " ")));
            let head = parts.into_iter().collect::<Result<Vec<_>, _>>()?.join(PART);
            let entry = format!("{head}\n{}", text(&row, "text")?);
            let source = sha256(text(&row, "url")?.as_bytes());
            let entry = Entry::new(entry, receipt, vec![source]).map_err(|e| e.to_string())?;
            shard.commit(&entry).map_err(|e| e.to_string())?;
        }
        shard.optimize().map_err(|e| e.to_string())?;
        shard.flush().map_err(|e| e.to_string())?;
        shard.len().map_err(|e| e.to_string())
    }

    /// Copies the shard for this account alone: `om-memory` refuses one that
    /// another account could change, and the installed one is open to read.
    fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::DirBuilder::new().mode(0o700).create(to)?;
        for item in std::fs::read_dir(from)? {
            let item = item?;
            let target = to.join(item.file_name());
            if item.file_type()?.is_dir() {
                copy(&item.path(), &target)?;
            } else {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&target)?;
                std::io::copy(&mut std::fs::File::open(item.path())?, &mut file)?;
            }
        }
        Ok(())
    }

    /// The best passages for `query`, of `domain` where one is named.
    pub fn search(folder: &Path, query: &str, domain: Option<&str>) -> Result<String, String> {
        let mut held = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        if held.as_ref().is_none_or(|(of, _)| of != folder) {
            let own = std::env::temp_dir().join(format!("om-ple-library-{}", std::process::id()));
            // Left by this process only, for another folder or a failed open.
            let _ = std::fs::remove_dir_all(&own);
            copy(folder, &own).map_err(|e| format!("the library cannot be opened: {e}"))?;
            let shard = open(&own).map_err(|e| format!("the library cannot be opened: {e}"))?;
            *held = Some((folder.to_path_buf(), shard));
        }
        let Some((_, shard)) = held.as_ref() else {
            return Err("the library is not open".to_string());
        };
        let answer = shard.recall(query, ASKED).map_err(|e| e.to_string())?;
        let (mut notes, mut pages) = (0, 0);
        let mut out = HEAD.to_string();
        for hit in answer.hits() {
            let (head, body) = hit.entry.summary().split_once('\n').unwrap_or_default();
            let parts: Vec<&str> = head.split(PART).collect();
            let [field, title, edition, place, address] = parts[..] else {
                continue;
            };
            if domain.is_some_and(|d| field != d && field != "all") {
                continue;
            }
            let (count, most) = if place == "note" {
                (&mut notes, NOTES)
            } else {
                (&mut pages, PAGES)
            };
            if *count == most {
                continue;
            }
            *count += 1;
            let _ = write!(out, "\n\n## {title} ({edition}), {place}");
            if !address.is_empty() {
                let _ = write!(out, "\n{address}");
            }
            let _ = write!(out, "\n{}", clip(body, PASSAGE_BYTES));
        }
        if notes + pages == 0 {
            return Err(
                "the library holds nothing on that; use other words, or leave the domain out"
                    .to_string(),
            );
        }
        Ok(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// As install.sh leaves it: other accounts may read it.
        fn open_to_read(at: &Path) {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = if at.is_dir() { 0o755 } else { 0o644 };
            std::fs::set_permissions(at, std::fs::Permissions::from_mode(mode)).unwrap();
            if at.is_dir() {
                for item in std::fs::read_dir(at).unwrap() {
                    open_to_read(&item.unwrap().path());
                }
            }
        }

        #[test]
        fn the_library_answers_by_field_and_says_what_governs() {
            let root = std::env::temp_dir().join(format!("om-ple-lib-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            let row = |domain: &str, title: &str, place: &str, text: &str| {
                serde_json::json!({"domain": domain, "title": title, "edition": "2026",
                    "where": place, "url": "https://example.org/a.pdf", "text": text})
                .to_string()
            };
            let rows = [
                row(
                    "civil",
                    "Soil manual",
                    "PDF page 9",
                    "Settlement of footings on clay.",
                ),
                row(
                    "electrical",
                    "Cable manual",
                    "PDF page 3",
                    "Settlement of a cable trench.",
                ),
                row(
                    "all",
                    "Practice note: margin",
                    "note",
                    "Keep a margin on settlement limits.",
                ),
            ]
            .join("\n");
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(rows.as_bytes(), 6);
            let (file, shard) = (root.join("p.z"), root.join("shard"));
            std::fs::write(&file, packed).unwrap();
            assert_eq!(make(&file, &shard).unwrap(), 3);
            assert!(make(&file, &shard).unwrap_err().contains("not empty"));
            open_to_read(&shard);
            let all = search(&shard, "settlement", None).unwrap();
            assert!(all.contains("Soil manual (2026), PDF page 9") && all.contains("Cable manual"));
            let civil = search(&shard, "settlement", Some("civil")).unwrap();
            assert!(civil.contains("Soil manual") && civil.contains("margin"));
            assert!(
                !civil.contains("Cable manual")
                    && civil.contains("documents and the editions they adopt govern")
            );
            assert!(search(&shard, "zirconium", None).is_err());
            assert!(search(&root.join("none"), "settlement", None).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
