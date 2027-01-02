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
//! A search is a lexical walk. BM25 gives the pages; each passage is placed in
//! a well of the Whitehead tile by the rule `om-place 1` (the span it is of its
//! document, ONE_MIND.md §3.7.25 Part 4), its cell and its document's cell are
//! terms of the entry, and a second recall on the document's cell gives the
//! passages that lie nearest to the best pages, of which the better ones by
//! BM25 are added. `@CELL` as the query reads on from a passage. In this chart
//! the nearest passages are the ones before and after: the address is a key
//! that says so, and no measure of meaning.
//!
//! There is no dense vector here, as `om-memory` rules. Whether one would help
//! is open: on 75 questions in the manuals' own words BM25 found the page among
//! four for 58 and a dense model (bge-small) for 51, and on rewordings of them
//! 23, against 31 for both merged. Ask in the words a manual would use.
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
    use om_mind::place::{address, text_cell, Place};
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    use std::os::unix::fs::{DirBuilderExt as _, OpenOptionsExt as _};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// The most a PASSAGES file may unpack to.
    const MOST_BYTES: usize = 64 << 20;
    /// Hits asked of the engine, before those of other fields are left out.
    const ASKED: usize = 200;
    /// More than the passages of the longest document.
    const WHOLE: usize = 4_000;
    /// Pages walked from, and passages added from beside them.
    const SEEDS: usize = 2;
    const WALKED: usize = 2;
    const WALKED_BYTES: usize = 1_200;
    const NOTES: usize = 2;
    const PAGES: usize = 4;
    const PASSAGE_BYTES: usize = 2_000;
    /// Parts the head of an entry (field, title, edition, place, address).
    const PART: &str = " | ";

    const HEAD: &str = "General references, not this project's documents. Use them for method and to know what to look for. The task's own documents and the editions they adopt govern; take values from those, and cite a document only if the task holds it or adopts it. To read on before and after a passage, ask for its @ address.";

    /// The open shard and the folder it was copied from.
    static OPEN: Mutex<Option<(PathBuf, Memory)>> = Mutex::new(None);

    fn text<'a>(row: &'a serde_json::Value, key: &str) -> Result<&'a str, String> {
        row[key]
            .as_str()
            .ok_or_else(|| format!("a passage has no {key}"))
    }

    /// A cell of a well as one term of the index.
    fn term((corner, octave, [x, y]): (u8, i32, [i64; 2])) -> String {
        format!("w{corner}o{}x{x}y{y}", -octave)
    }

    /// Octaves below the line's unit that a span of the rule can lie.
    const DEEPEST: u32 = 32;

    /// A cell's term as where it lies along the line and how high, both in
    /// units of 2^-[`DEEPEST`]. All of one document lie at one place across.
    fn point(term: &str) -> Option<(i128, i128)> {
        let (_, rest) = term.strip_prefix('w')?.split_once('o')?;
        let (octave, rest) = rest.split_once('x')?;
        let (along, across) = rest.split_once('y')?;
        across.parse::<i64>().ok()?;
        let up = DEEPEST.checked_sub(octave.parse().ok()?)?;
        Some((i128::from(along.parse::<i64>().ok()?) << up, 1 << up))
    }

    /// Which of two points of one chart is nearer to a third: cosh of the
    /// distance is 1 + (dx² + dh²) / (2 h h'), compared without a division.
    fn nearer(to: (i128, i128), a: (i128, i128), b: (i128, i128)) -> std::cmp::Ordering {
        let far = |p: (i128, i128)| (p.0 - to.0).pow(2) + (p.1 - to.1).pow(2);
        (far(a) * b.1).cmp(&(far(b) * a.1))
    }

    /// The cells of each passage and of its document, in the order given.
    fn cells(rows: &[serde_json::Value]) -> Result<Vec<[String; 2]>, String> {
        let name = |row| -> Result<String, String> {
            let (url, title) = (text(row, "url")?, text(row, "title")?);
            let edition = text(row, "edition")?;
            Ok(format!("{url} {title} {edition}/full"))
        };
        let size = |row| text(row, "text").map(|t| t.len().max(1) as u64);
        let mut whole: BTreeMap<String, u64> = BTreeMap::new();
        for row in rows {
            *whole.entry(name(row)?).or_default() += size(row)?;
        }
        let mut at: BTreeMap<String, u64> = BTreeMap::new();
        let mut out = Vec::new();
        for row in rows {
            let id = name(row)?;
            let start = *at.entry(id.clone()).or_default();
            let end = start + size(row)?;
            at.insert(id.clone(), end);
            let of = whole[&id];
            let document = term(text_cell(&id)?);
            let place = Place::Text { id, start, end, of };
            let well = address(&om_ir::digest::Digest32::ZERO, &place)?.well;
            let well = well.ok_or("a passage has no place")?;
            out.push([term(well.key()), document]);
        }
        Ok(out)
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
        let rows = bytes
            .split(|b| *b == b'\n')
            .filter(|l| !l.is_empty())
            .map(|line| serde_json::from_slice(line).map_err(|e| e.to_string()))
            .collect::<Result<Vec<serde_json::Value>, _>>()?;
        for (row, [cell, document]) in rows.iter().zip(cells(&rows)?) {
            let parts = ["domain", "title", "edition", "where", "url"]
                .map(|key| text(row, key).map(|t| t.replace(PART, " ")));
            let mut parts = parts.into_iter().collect::<Result<Vec<_>, _>>()?;
            parts.extend([cell, document]);
            let head = parts.join(PART);
            let entry = format!("{head}\n{}", text(row, "text")?);
            let source = sha256(text(row, "url")?.as_bytes());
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
        if let Some(cell) = query.trim().strip_prefix('@') {
            return read_on(shard, cell);
        }
        let answer = shard.recall(query, ASKED).map_err(|e| e.to_string())?;
        let found: Vec<Passage> = answer
            .hits()
            .iter()
            .filter_map(|hit| Passage::read(hit.entry.summary()))
            .filter(|p| domain.is_none_or(|d| p.field == d || p.field == "all"))
            .collect();
        let (notes, pages): (Vec<&Passage>, Vec<&Passage>) =
            found.iter().partition(|p| p.place == "note");
        if found.is_empty() {
            return Err(
                "the library holds nothing on that; use other words, or leave the domain out"
                    .to_string(),
            );
        }
        let mut shown: Vec<&Passage> = Vec::new();
        shown.extend(notes.into_iter().take(NOTES));
        shown.extend(pages.iter().take(PAGES));
        let mut out = HEAD.to_string();
        for p in &shown {
            p.put(&mut out, PASSAGE_BYTES);
        }
        // The walk: what lies beside the best pages, the better by BM25 first.
        let mut beside: Vec<Passage> = Vec::new();
        for seed in pages.iter().take(SEEDS) {
            beside.extend(around(shard, &seed.cell, &seed.document, 2)?);
        }
        let rank = |p: &Passage| found.iter().position(|f| f.cell == p.cell);
        beside.retain(|p| !shown.iter().any(|s| s.cell == p.cell) && rank(p).is_some());
        beside.sort_by_key(|p| rank(p));
        beside.dedup_by(|a, b| a.cell == b.cell);
        for p in beside.iter().take(WALKED) {
            p.put(&mut out, WALKED_BYTES);
        }
        Ok(out)
    }

    /// A stored passage by its parts.
    #[derive(Clone, Debug)]
    struct Passage {
        field: String,
        title: String,
        edition: String,
        place: String,
        url: String,
        cell: String,
        document: String,
        body: String,
    }

    impl Passage {
        fn read(entry: &str) -> Option<Passage> {
            let (head, body) = entry.split_once('\n')?;
            let parts: Vec<&str> = head.split(PART).collect();
            let [field, title, edition, place, url, cell, document] = parts[..] else {
                return None;
            };
            Some(Passage {
                field: field.into(),
                title: title.into(),
                edition: edition.into(),
                place: place.into(),
                url: url.into(),
                cell: cell.into(),
                document: document.into(),
                body: body.into(),
            })
        }

        fn put(&self, out: &mut String, most: usize) {
            let _ = write!(
                out,
                "\n\n## {} ({}), {} @{}",
                self.title, self.edition, self.place, self.cell
            );
            if !self.url.is_empty() {
                let _ = write!(out, "\n{}", self.url);
            }
            let _ = write!(out, "\n{}", clip(&self.body, most));
        }
    }

    /// The `most` passages of the document's cell nearest to the cell, its own
    /// left out, the nearest first.
    fn around(
        shard: &Memory,
        cell: &str,
        document: &str,
        most: usize,
    ) -> Result<Vec<Passage>, String> {
        let Some(here) = point(cell) else {
            return Err(format!("@{cell} is no address of a passage"));
        };
        let answer = shard.recall(document, WHOLE).map_err(|e| e.to_string())?;
        let mut near: Vec<((i128, i128), Passage)> = answer
            .hits()
            .iter()
            .filter_map(|hit| Passage::read(hit.entry.summary()))
            .filter(|p| p.document == document && p.cell != cell)
            .filter_map(|p| Some((point(&p.cell)?, p)))
            .collect();
        near.sort_by(|a, b| nearer(here, a.0, b.0).then_with(|| a.1.cell.cmp(&b.1.cell)));
        Ok(near.into_iter().take(most).map(|(_, p)| p).collect())
    }

    /// A passage by its address, with what stands before and after it.
    fn read_on(shard: &Memory, cell: &str) -> Result<String, String> {
        let cell = cell.trim();
        let none = || format!("no passage is at @{cell}; copy the address from an answer");
        point(cell).ok_or_else(none)?;
        let answer = shard.recall(cell, 4).map_err(|e| e.to_string())?;
        let own = answer
            .hits()
            .iter()
            .filter_map(|hit| Passage::read(hit.entry.summary()))
            .find(|p| p.cell == cell)
            .ok_or_else(none)?;
        let mut all = around(shard, cell, &own.document, 2)?;
        all.push(own);
        all.sort_by_key(|p| point(&p.cell).map_or(0, |at| at.0));
        let mut out = HEAD.to_string();
        for p in &all {
            p.put(&mut out, PASSAGE_BYTES);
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
                    "civil",
                    "Soil manual",
                    "PDF page 10",
                    "Settlement continues: measure it with plates.",
                ),
                row(
                    "civil",
                    "Soil manual",
                    "PDF page 11",
                    "Drain the clay before loading it.",
                ),
                row(
                    "civil",
                    "Soil manual",
                    "PDF page 12",
                    "Records of the work are kept.",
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
            assert_eq!(make(&file, &shard).unwrap(), 6);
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
            // The address of a passage gives it with what stands around it.
            let page = |said: &str, n: u32| said.find(&format!("PDF page {n} @"));
            let drained = search(&shard, "drain clay before", None).unwrap();
            let at = drained.split("PDF page 11 @").nth(1).unwrap();
            let at = format!("@{}", at.lines().next().unwrap());
            let on = search(&shard, &at, None).unwrap();
            assert!(
                page(&on, 10) < page(&on, 11) && page(&on, 11) < page(&on, 12),
                "{on}"
            );
            assert!(page(&on, 10).is_some() && page(&on, 9).is_none(), "{on}");
            assert!(search(&shard, "@w0o3x1y1", None).is_err());
            assert!(search(&shard, "@nonsense", None).is_err());
            assert!(search(&shard, "zirconium", None).is_err());
            assert!(search(&root.join("none"), "settlement", None).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}
