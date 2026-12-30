//! Provenance: written in this repository (2026-12-30, the planted faults of
//! the ledger's build). What only the inside of the store can set up: a shard
//! or a ledger changed under an open memory.

use super::*;
use crate::open;

struct Temp(PathBuf);

impl Temp {
    fn new(label: &str) -> Temp {
        let path =
            std::env::temp_dir().join(format!("om-memory-store-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Temp(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn entry(i: u64) -> Entry {
    Entry::new(format!("finding number{i}"), Digest32([1; 32]), vec![]).unwrap()
}

fn lose(memory: &Memory, i: u64) {
    let ids = vec![point_id(entry(i).id())];
    memory
        .shard
        .update(UpdateOperation::PointOperation(
            PointOperations::DeletePoints { ids },
        ))
        .unwrap();
}

fn refusal(memory: &Memory) -> String {
    memory.verify().unwrap_err().to_string()
}

/// `verify` asks two things of the shard: the ledger on disk, and the one
/// this memory wrote. Either alone refuses.
#[test]
fn verify_refuses_a_shard_and_a_ledger_that_parted_or_moved_together() {
    for moved_together in [false, true] {
        let temp = Temp::new(if moved_together { "together" } else { "parted" });
        let mut memory = open(&temp.0).unwrap();
        memory.commit(&entry(1)).unwrap();
        memory.commit(&entry(2)).unwrap();
        lose(&memory, 2);
        if moved_together {
            let left = memory.scan("test", false).unwrap();
            ledger::replace(&memory.dir, LEDGER_FILE, &left.encode()).unwrap();
        }
        let e = refusal(&memory);
        assert!(e.contains("does not hold what the ledger records"), "{e}");
        assert!(refusal(&memory).contains("not used again"));
    }
}

#[test]
fn optimize_says_that_it_changed_something() {
    let temp = Temp::new("optimize");
    let mut memory = open(&temp.0).unwrap();
    // Enough deleted points in a segment for the engine to rewrite it.
    let ids: Vec<Uuid> = (1..=3000u128).map(Uuid::from_u128).collect();
    let terms = memory.bm25.embed_document("kiln glaze");
    let points = ids
        .iter()
        .map(|id| {
            PointStruct::new(
                PointId::Uuid(*id),
                Vectors::new_named([(TEXT_VECTOR, Vector::from(terms.clone()))]),
                Value::Object(Map::new()),
            )
            .into()
        })
        .collect();
    let gone = ids[..2000].iter().map(|id| PointId::Uuid(*id)).collect();
    for operation in [
        PointOperations::UpsertPoints(PointInsertOperations::PointsList(points)),
        PointOperations::DeletePoints { ids: gone },
    ] {
        memory
            .shard
            .update(UpdateOperation::PointOperation(operation))
            .unwrap();
    }
    assert!(memory.optimize().unwrap());
    assert!(!memory.optimize().unwrap());
}

/// The settings this crate leaves to the engine (tokenizer, stopwords,
/// stemmer, token lengths) and the ones it states, seen in one embedding: a
/// new engine version that changes any of them fails here.
#[test]
fn one_text_is_embedded_as_it_was() {
    let made = bm25_model()
        .unwrap()
        .embed_document("The Glazes were CRACKING in the café's kilns, a glaze upon x-ray 42");
    let bits: Vec<u32> = made.values.iter().map(|v| v.to_bits()).collect();
    let ids = vec![
        264_913_072,
        605_818_632,
        847_107_811,
        1_050_319_643,
        1_103_569_633,
        1_135_041_482,
        1_972_015_671,
        2_027_852_620,
    ];
    // Seven terms once and one twice ("glaze").
    let mut weights = vec![0x3fd377ed; 8];
    weights[2] = 0x3ff18bf2;
    assert_eq!((made.indices, bits), (ids, weights));
}
