//! Provenance: written in this repository (2026-12-29, finding MEM-1). The
//! ledger through the public API: what is refused when the shard does not add
//! up to it, when it is damaged, and how a folder of version 1 gets one.
#![cfg(feature = "edge")]

mod common;

use common::{corpus_text, digest_of, make_v1, overwrite, TempDir, V1_IDENTITY};
use om_ir::OmError;
use om_memory::{
    open, Entry, Memory, IDENTITY_FILE, LEDGER_FILE, NEXT_FILE, SHARD_DIR, TEXT_VECTOR,
};
use qdrant_edge::external::serde_json::Value;
use qdrant_edge::{
    EdgeShard, PointId, PointInsertOperations, PointOperations, PointStruct,
    RetrieveRequestBuilder, UpdateOperation, Vector, VectorInternal, VectorStructInternal, Vectors,
    WithPayloadInterface, WithVector,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn entry(i: u64) -> Entry {
    Entry::new(
        corpus_text(i),
        digest_of("receipt", i / 10),
        vec![digest_of("source", i)],
    )
    .unwrap()
}

fn filled(dir: &Path, entries: std::ops::Range<u64>) {
    let mut memory = open(dir).unwrap();
    for i in entries {
        memory.commit(&entry(i)).unwrap();
    }
}

fn message(err: &OmError) -> String {
    match err {
        OmError::Refused(m) | OmError::Invalid(m) => m.clone(),
        other => format!("{other:?}"),
    }
}

/// Writes a record as the crate does: for this account only.
fn put(path: &Path, bytes: &[u8]) {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = std::fs::remove_file(path);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .unwrap();
    file.write_all(bytes).unwrap();
}

fn refusal(dir: &Path) -> String {
    message(&open(dir).unwrap_err())
}

/// Every file under `dir` with its bytes.
fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut found = BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            found.extend(files(&p));
        } else {
            found.insert(p.clone(), std::fs::read(&p).unwrap());
        }
    }
    found
}

fn point_id(e: &Entry) -> PointId {
    PointId::Uuid(qdrant_edge::external::uuid::Uuid::from_bytes(e.id().0))
}

/// Changes the shard behind the back of the crate.
fn behind(dir: &Path, operation: PointOperations) {
    let shard = EdgeShard::load(&dir.join(SHARD_DIR), None).unwrap();
    shard
        .update(UpdateOperation::PointOperation(operation))
        .unwrap();
}

#[test]
fn a_shard_that_lost_or_gained_an_entry_is_refused_with_both_counts() {
    for (lose, what, found) in [
        (true, "entries are missing", "found=19, wanted=20"),
        (false, "were not committed", "found=20, wanted=19"),
    ] {
        let temp = TempDir::new("behind");
        let dir = temp.path();
        filled(dir, 0..20);
        if lose {
            behind(
                dir,
                PointOperations::DeletePoints {
                    ids: vec![point_id(&entry(7))],
                },
            );
        } else {
            // The ledger as it was before the last commit.
            let early = TempDir::new("early");
            filled(early.path(), 0..19);
            std::fs::copy(early.path().join(LEDGER_FILE), dir.join(LEDGER_FILE)).unwrap();
        }
        let text = refusal(dir);
        assert!(text.contains(what), "{text}");
        assert!(text.contains(found), "{text}");
        let name = dir.canonicalize().unwrap().display().to_string();
        assert!(text.contains(&name), "{text}");
    }
}

#[test]
fn the_ledger_of_another_folder_is_refused_at_the_same_count() {
    let (one, other) = (TempDir::new("one"), TempDir::new("other"));
    filled(one.path(), 0..10);
    filled(other.path(), 10..20);
    std::fs::copy(other.path().join(LEDGER_FILE), one.path().join(LEDGER_FILE)).unwrap();
    let text = refusal(one.path());
    assert!(text.contains("changed or replaced"), "{text}");
    assert!(text.contains("found=10, wanted=10"), "{text}");
}

#[test]
fn a_changed_or_cut_field_of_the_ledger_and_a_missing_ledger_are_refused() {
    let temp = TempDir::new("fields");
    let dir = temp.path();
    filled(dir, 0..5);
    let path = dir.join(LEDGER_FILE);
    let whole = std::fs::read(&path).unwrap();
    // Magic, version, count, sum, check.
    let fields = [0usize..16, 16..20, 20..28, 28..60, 60..92];
    assert_eq!(whole.len(), 92);
    for file in [LEDGER_FILE, NEXT_FILE] {
        for field in fields.clone() {
            let mut flipped = whole.clone();
            flipped[field.end - 1] ^= 1;
            for (how, bytes) in [
                ("flipped", flipped),
                ("cut inside", whole[..field.start + 1].to_vec()),
                ("cut before", whole[..field.start].to_vec()),
            ] {
                put(&dir.join(file), &bytes);
                let before = files(dir);
                let text = refusal(dir);
                assert!(
                    text.contains("ledger is not accepted"),
                    "{how} {field:?}: {text}"
                );
                assert!(text.contains(&format!("file={file}")), "{text}");
                assert!(!text.contains("other accounts"), "{text}");
                assert!(
                    before == files(dir),
                    "{how} {field:?}: something was written"
                );
            }
        }
        put(&dir.join(file), &[whole.clone(), vec![0]].concat());
        assert!(refusal(dir).contains("too long"), "{file}");
        put(&path, &whole);
        let _ = std::fs::remove_file(dir.join(NEXT_FILE));
    }
    assert_eq!(open(dir).unwrap().verify().unwrap(), 5);
    std::fs::remove_file(&path).unwrap();
    assert!(refusal(dir).contains("the ledger is missing"));
}

#[test]
fn a_folder_without_its_shard_is_refused_and_nothing_is_made() {
    let temp = TempDir::new("no-shard");
    filled(temp.path(), 0..3);
    std::fs::remove_dir_all(temp.path().join(SHARD_DIR)).unwrap();
    assert!(refusal(temp.path()).contains("found=0, wanted=3"));
    assert!(!temp.path().join(SHARD_DIR).exists());
}

#[test]
fn a_ledger_of_entries_without_a_record_or_a_shard_is_not_written_over() {
    let temp = TempDir::new("no-record");
    filled(temp.path(), 0..3);
    std::fs::remove_dir_all(temp.path().join(SHARD_DIR)).unwrap();
    std::fs::remove_file(temp.path().join(IDENTITY_FILE)).unwrap();
    let before = files(temp.path());
    assert!(refusal(temp.path()).contains("no identity record"));
    assert!(before == files(temp.path()));
}

/// The payload is as committed; the terms a search reads are another text's.
#[test]
fn stored_search_terms_that_are_not_the_summarys_are_refused() {
    let temp = TempDir::new("terms");
    let dir = temp.path();
    filled(dir, 0..5);
    let other = TempDir::new("terms-other");
    filled(other.path(), 5..6);
    let read = |dir: &Path, e: &Entry| {
        let shard = EdgeShard::load(&dir.join(SHARD_DIR), None).unwrap();
        let request = RetrieveRequestBuilder::new(vec![point_id(e)])
            .with_payload(WithPayloadInterface::Bool(true))
            .with_vector(WithVector::Bool(true))
            .build();
        shard.retrieve(request).unwrap().remove(0)
    };
    let swapped = |mine: qdrant_edge::Record| {
        let theirs = read(other.path(), &entry(5));
        PointStruct::new(
            mine.id,
            Vectors(theirs.vector.unwrap()),
            Value::Object(mine.payload.unwrap().0),
        )
    };
    let point = swapped(read(dir, &entry(2)));
    behind(
        dir,
        PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![point.into()])),
    );
    let text = refusal(dir);
    assert!(text.contains("changed or replaced"), "{text}");
    // A version 1 folder has no ledger to hold them against: the summary does.
    let old = TempDir::new("terms-v1");
    let dir = old.path();
    filled(dir, 0..5);
    make_v1(dir);
    behind(
        dir,
        PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![swapped(read(
            dir,
            &entry(2),
        ))
        .into()])),
    );
    let text = refusal(dir);
    assert!(text.contains("search terms"), "{text}");
    assert!(text.contains(&entry(2).id().to_string()), "{text}");
    // No vector at all, as a damaged bitmap of deleted vectors gives. A
    // refused folder keeps the engine's lock until the process ends, so
    // another one.
    let bare = TempDir::new("terms-none");
    let dir = bare.path();
    filled(dir, 0..5);
    let none = PointStruct::new(
        point_id(&entry(2)),
        Vectors::new_named(Vec::<(String, Vector)>::new()),
        Value::Object(read(dir, &entry(2)).payload.unwrap().0),
    );
    behind(
        dir,
        PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![none.into()])),
    );
    assert!(refusal(dir).contains("search terms"));
}

/// Damage that comes while the memory is open: `recall` and `verify` check
/// what they read.
#[test]
fn a_summary_changed_under_an_open_memory_is_an_error() {
    let temp = TempDir::new("under");
    let victim = Entry::new(
        "quokka marmalade observatory",
        digest_of("receipt", 1),
        vec![],
    )
    .unwrap();
    let mut memory = open(temp.path()).unwrap();
    memory.commit(&entry(1)).unwrap();
    memory.commit(&victim).unwrap();
    let mut changed = 0;
    for (path, bytes) in files(temp.path()) {
        if !path.to_string_lossy().contains("payload_storage") {
            continue;
        }
        if let Some(at) = bytes.windows(6).position(|w| w == b"quokka") {
            overwrite(&path, at as u64, b"quokkb");
            changed += 1;
        }
    }
    assert_eq!(changed, 1);
    let err = memory.recall("observatory", 3).unwrap_err();
    assert!(message(&err).contains("stored SHA-256"), "{err:?}");
    let err = memory.verify().unwrap_err();
    assert!(message(&err).contains("stored SHA-256"), "{err:?}");
    assert!(message(&err).contains("found=2, wanted=2"), "{err:?}");
}

#[test]
fn verify_compares_with_the_ledger_and_a_memory_that_fails_it_is_not_used() {
    let temp = TempDir::new("verify");
    let early = TempDir::new("verify-early");
    filled(early.path(), 0..4);
    let mut memory = open(temp.path()).unwrap();
    for i in 0..5 {
        memory.commit(&entry(i)).unwrap();
    }
    assert_eq!(memory.verify().unwrap(), 5);
    let ledger = temp.path().join(LEDGER_FILE);
    let whole = std::fs::read(&ledger).unwrap();
    std::fs::remove_file(&ledger).unwrap();
    assert!(message(&memory.verify().unwrap_err()).contains("missing"));
    std::fs::copy(early.path().join(LEDGER_FILE), &ledger).unwrap();
    let text = message(&memory.verify().unwrap_err());
    assert!(text.contains("were not committed"), "{text}");
    assert!(text.contains("found=5, wanted=4"), "{text}");
    put(&ledger, &whole);
    let err = memory.recall(&corpus_text(1), 3).unwrap_err();
    assert!(message(&err).contains("not used again"), "{err:?}");
}

#[test]
fn after_a_write_that_did_not_finish_only_an_open_settles() {
    let temp = TempDir::new("unfinished");
    let dir = temp.path();
    let mut memory = open(dir).unwrap();
    memory.commit(&entry(1)).unwrap();
    // The ledger to be cannot be written: the shard is not touched.
    let tmp = dir.join(format!("{NEXT_FILE}.tmp"));
    std::fs::create_dir(&tmp).unwrap();
    let err = memory.commit(&entry(2)).unwrap_err();
    assert!(message(&err).contains("cannot be written"), "{err:?}");
    std::fs::remove_dir(&tmp).unwrap();
    memory.commit(&entry(2)).unwrap();
    // The ledger cannot be renamed into place: the shard has the entry.
    let ledger = dir.join(LEDGER_FILE);
    let before = std::fs::read(&ledger).unwrap();
    std::fs::remove_file(&ledger).unwrap();
    std::fs::create_dir(&ledger).unwrap();
    let err = memory.commit(&entry(3)).unwrap_err();
    assert!(message(&err).contains("cannot be written"), "{err:?}");
    for err in [
        memory.commit(&entry(4)).unwrap_err(),
        memory.withdraw(digest_of("receipt", 0)).unwrap_err(),
        memory.verify().unwrap_err(),
        memory.recall(&corpus_text(1), 3).unwrap_err(),
    ] {
        assert!(message(&err).contains("did not finish"), "{err:?}");
    }
    drop(memory);
    std::fs::remove_dir(&ledger).unwrap();
    put(&ledger, &before);
    let memory = open(dir).unwrap();
    assert_eq!(memory.verify().unwrap(), 3);
    assert!(!dir.join(NEXT_FILE).exists());
}

fn answers(memory: &Memory) -> Vec<om_ir::digest::Digest32> {
    (0..30)
        .map(|i| memory.recall(&corpus_text(i), 5).unwrap().digest())
        .collect()
}

#[test]
fn a_version_1_folder_is_migrated_and_says_so_once() {
    let temp = TempDir::new("migrate");
    let dir = temp.path();
    filled(dir, 0..30);
    let (before, ledger) = {
        let memory = open(dir).unwrap();
        assert_eq!(memory.migrated(), None);
        (
            answers(&memory),
            std::fs::read(dir.join(LEDGER_FILE)).unwrap(),
        )
    };
    make_v1(dir);
    let memory = open(dir).unwrap();
    assert_eq!(memory.migrated(), Some(30));
    assert_eq!(memory.verify().unwrap(), 30);
    assert_eq!(answers(&memory), before);
    drop(memory);
    assert!(std::fs::read(dir.join(LEDGER_FILE)).unwrap() == ledger);
    assert_eq!(open(dir).unwrap().migrated(), None);
}

#[test]
fn a_version_1_folder_with_a_damaged_entry_is_not_migrated() {
    let temp = TempDir::new("migrate-bad");
    let dir = temp.path();
    filled(dir, 0..5);
    make_v1(dir);
    let shard = EdgeShard::load(&dir.join(SHARD_DIR), None).unwrap();
    let request = RetrieveRequestBuilder::new(vec![point_id(&entry(2))])
        .with_payload(WithPayloadInterface::Bool(true))
        .with_vector(WithVector::Bool(true))
        .build();
    let record = shard.retrieve(request).unwrap().remove(0);
    drop(shard);
    let mut payload = record.payload.unwrap().0;
    payload.insert("summary".to_string(), Value::from("another text"));
    let point = PointStruct::new(
        record.id,
        Vectors(record.vector.unwrap()),
        Value::Object(payload),
    );
    behind(
        dir,
        PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![point.into()])),
    );
    assert!(refusal(dir).contains("stored SHA-256"));
    assert!(!dir.join(LEDGER_FILE).exists());
    assert_eq!(
        std::fs::read_to_string(dir.join(IDENTITY_FILE)).unwrap(),
        V1_IDENTITY
    );
}

#[test]
fn a_folder_of_a_newer_version_is_refused_and_left_as_it_is() {
    use std::os::unix::fs::PermissionsExt;
    let temp = TempDir::new("newer");
    let dir = temp.path();
    filled(dir, 0..3);
    std::fs::write(
        dir.join(IDENTITY_FILE),
        "om-memory-identity\nschema=3\nmore\n",
    )
    .unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    let before = files(dir);
    let text = refusal(dir);
    assert!(text.contains("newer version"), "{text}");
    assert!(before == files(dir));
    let mode = std::fs::metadata(dir).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o755);
}

/// The engine's token id is 31 bits of a hash, and two words of this summary
/// share one. Which of their counts the engine keeps changes from one
/// embedding to the next, so the stored vector is not one an open can make
/// again.
const TWO_WORDS_ONE_ID: &str = "ref6188 ref12754 ref12754 ref12754 about glaze";

#[test]
fn a_summary_with_two_words_under_one_id_is_kept_and_withdrawn() {
    let temp = TempDir::new("collide");
    let dir = temp.path();
    let pair = Entry::new(TWO_WORDS_ONE_ID, digest_of("receipt", 1), vec![]).unwrap();
    {
        let mut memory = open(dir).unwrap();
        assert!(!memory.commit(&pair).unwrap().already_present);
    }
    for round in 0..20 {
        let mut memory = open(dir).unwrap_or_else(|e| panic!("open {round}: {e:?}"));
        assert_eq!(memory.verify().unwrap(), 1, "open {round}");
        assert_eq!(memory.recall("glaze", 1).unwrap().hits().len(), 1);
        memory.optimize().unwrap();
        assert_eq!(memory.verify().unwrap(), 1, "open {round}, optimized");
    }
    let mut memory = open(dir).unwrap();
    assert_eq!(memory.withdraw(pair.receipt()).unwrap(), 1);
    drop(memory);
    assert!(open(dir).unwrap().is_empty().unwrap());
}

#[test]
fn a_version_1_folder_with_two_words_under_one_id_is_migrated_every_time() {
    let pair = Entry::new(TWO_WORDS_ONE_ID, digest_of("receipt", 1), vec![]).unwrap();
    for round in 0..20 {
        let temp = TempDir::new("collide-v1");
        let dir = temp.path();
        open(dir).unwrap().commit(&pair).unwrap();
        make_v1(dir);
        let memory = open(dir).unwrap_or_else(|e| panic!("round {round}: {e:?}"));
        assert_eq!(memory.migrated(), Some(1), "round {round}");
        assert_eq!(memory.verify().unwrap(), 1);
    }
}

#[test]
fn a_version_1_value_that_no_embedding_gives_is_refused() {
    let temp = TempDir::new("value-v1");
    let dir = temp.path();
    let pair = Entry::new(TWO_WORDS_ONE_ID, digest_of("receipt", 1), vec![]).unwrap();
    open(dir).unwrap().commit(&pair).unwrap();
    make_v1(dir);
    let shard = EdgeShard::load(&dir.join(SHARD_DIR), None).unwrap();
    let request = RetrieveRequestBuilder::new(vec![point_id(&pair)])
        .with_payload(WithPayloadInterface::Bool(true))
        .with_vector(WithVector::Bool(true))
        .build();
    let record = shard.retrieve(request).unwrap().remove(0);
    drop(shard);
    let Some(VectorStructInternal::Named(mut named)) = record.vector else {
        panic!("named vectors");
    };
    let Some(VectorInternal::Sparse(mut terms)) = named.remove(TEXT_VECTOR) else {
        panic!("a sparse vector");
    };
    terms.values[0] = f32::from_bits(terms.values[0].to_bits() ^ 1);
    let point = PointStruct::new(
        record.id,
        Vectors::new_named([(TEXT_VECTOR, Vector::from(terms))]),
        Value::Object(record.payload.unwrap().0),
    );
    behind(
        dir,
        PointOperations::UpsertPoints(PointInsertOperations::PointsList(vec![point.into()])),
    );
    assert!(refusal(dir).contains("search terms"));
}
