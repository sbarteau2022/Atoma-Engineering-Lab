//! What a damaged, shared or half-written mind must still do, one test a
//! fault of the crate audit (`.10x/notes/SITREP.md`).
//!
//! Run: `cargo test -p om-mind --features surreal --test faults`.
//!
//! Provenance: written in this repository for the crate audit (2026-12-29).

#![cfg(feature = "surreal")]

use om_ir::digest::Digest32;
use om_mind::bucket::bucket_of;
use om_mind::command::{parse, run};
use om_mind::store::Store;
use om_mind::sync::{sync, SyncReport};
use om_mind::withdraw::withdraw;
use om_mind::{
    Address, Atom, AtomClass, BetaCounts, Link, LinkKind, Mind, MindConfig, MintAtom, Record,
    Table, Trajectory, Withdrawal,
};
use std::path::{Path, PathBuf};

/// A fresh directory, removed when the value goes.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("om-mind-faults-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }

    fn cfg(&self, name: &str, home: Option<&str>) -> MindConfig {
        MindConfig {
            dir: self.0.join(name),
            home: home.map(str::to_string),
        }
    }

    fn url(&self, name: &str) -> String {
        format!("surrealkv://{}", self.0.join(name).display())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn d(b: u8) -> Digest32 {
    Digest32([b; 32])
}

fn text(payload: String) -> MintAtom {
    MintAtom {
        class: AtomClass::Text,
        payload: payload.into_bytes(),
        address: Address::UNPLACED,
    }
}

fn batch(tag: &str, n: usize) -> Vec<MintAtom> {
    (0..n).map(|i| text(format!("{tag}-{i}"))).collect()
}

fn open(cfg: &MindConfig) -> Mind {
    Mind::open(cfg).unwrap().0
}

/// The local store of the mind at `cfg`, while no mind has it open.
fn local(cfg: &MindConfig) -> Store {
    Store::open(&format!("surrealkv://{}", cfg.dir.join("store").display())).unwrap()
}

/// Overwrites one row's bytes and not its bucket's summary.
fn corrupt_row(s: &Store, table: Table, id: &Digest32, body: Vec<u8>) {
    let q = format!("UPDATE type::record('{}', $k) SET body = $y;", table.name());
    s.raw(&q, &id.to_string(), &body).unwrap();
}

fn drop_summaries(s: &Store, table: Table) {
    let q = format!("DELETE summary WHERE tab = {};", table.code());
    s.raw(&q, "", &[]).unwrap();
}

fn corrupt_summary(s: &Store, table: Table, bucket: u8) {
    let q = format!(
        "UPSERT type::record('summary', $k) SET key = $k, tab = {}, body = $y;",
        table.code()
    );
    let key = format!("{}-{bucket:03}", table.name());
    s.raw(&q, &key, b"damaged").unwrap();
}

/// `atom`'s encoding with one byte of its placement changed: it still decodes,
/// its summary no longer matches.
fn bent(atom: &Atom) -> Vec<u8> {
    let mut body = atom.encode();
    let at = body.len() - 5;
    body[at] ^= 1;
    body
}

/// An atom of run `run` whose id falls in `bucket`, not yet minted.
fn in_bucket(run: Digest32, receipt: Digest32, bucket: u8) -> MintAtom {
    (0..)
        .map(|i| text(format!("same-bucket-{i}")))
        .find(|m| {
            let a = Atom {
                class: m.class,
                payload: om_mind::sha256(&m.payload),
                payload_len: m.payload.len() as u64,
                run,
                receipt,
                address: m.address,
            };
            bucket_of(&a.id()) == bucket
        })
        .unwrap()
}

/// Every `payload` file under the mind's `blobs/`.
fn blobs(dir: &Path) -> usize {
    std::fs::read_dir(dir.join("blobs"))
        .unwrap()
        .map(|d| std::fs::read_dir(d.unwrap().path()).unwrap().count())
        .sum()
}

#[test]
fn a_damaged_row_does_not_cost_the_unsent_atoms_of_its_bucket() {
    let s = Scratch::new("mnd1");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let (sent, unsent) = {
        let mut m = open(&cfg);
        let sent = m.mint(d(1), d(2), &batch("sent", 1), false).unwrap()[0];
        m.write_behind().unwrap();
        let more = in_bucket(d(1), d(2), bucket_of(&sent));
        (sent, m.mint(d(1), d(2), &[more], false).unwrap()[0])
    };
    let atom = *open(&s.cfg("a", None)).view().atom(&sent).unwrap();
    corrupt_row(&local(&cfg), Table::Atom, &sent, bent(&atom));
    let m = open(&cfg);
    assert!(m.view().atom(&unsent).is_some(), "the unsent atom is gone");
    assert!(m.view().atom(&sent).is_some(), "the home's copy is served");
}

#[test]
fn a_damaged_withdrawal_not_yet_sent_still_holds() {
    let s = Scratch::new("mnd2");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let w = Withdrawal {
        run: d(1),
        receipt: d(3),
    };
    {
        let mut m = open(&cfg);
        m.mint(d(1), d(2), &batch("w", 2), false).unwrap();
        m.write_behind().unwrap();
        m.withdraw(w).unwrap();
    }
    let id = Record::Withdrawal(w).id();
    corrupt_row(&local(&cfg), Table::Withdrawal, &id, b"damaged".to_vec());
    for _ in 0..2 {
        let mut m = open(&cfg);
        assert!(
            m.mint(d(1), d(2), &batch("again", 1), false).is_err(),
            "a withdrawn run mints again"
        );
        assert_eq!(m.view().atom_count(), 0, "its atoms are back");
    }
}

#[test]
fn rows_without_their_summaries_are_refused_and_not_dropped_in_silence() {
    let s = Scratch::new("mnd3");
    let cfg = s.cfg("a", None);
    let ids = open(&cfg).mint(d(1), d(2), &batch("s", 5), false).unwrap();
    drop_summaries(&local(&cfg), Table::Atom);
    let (m, rep) = Mind::open(&cfg).unwrap();
    for id in &ids {
        let named = rep
            .refused
            .iter()
            .any(|r| r.table == Table::Atom && r.bucket == bucket_of(id));
        assert!(m.view().atom(id).is_some() || named, "{id} is lost unnamed");
    }
    // A home that holds them gives them back.
    let home = s.url("home");
    let cfg = s.cfg("b", Some(&home));
    let ids = {
        let mut m = open(&cfg);
        let ids = m.mint(d(1), d(2), &batch("t", 5), false).unwrap();
        m.write_behind().unwrap();
        ids
    };
    drop_summaries(&local(&cfg), Table::Atom);
    let (m, rep) = Mind::open(&cfg).unwrap();
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(ids.iter().all(|id| m.view().atom(id).is_some()));
}

#[test]
fn a_withdrawal_erases_the_payloads_no_other_atom_names() {
    let s = Scratch::new("mnd4");
    let cfg = s.cfg("a", None);
    let mut m = open(&cfg);
    let both = text("said by both".to_string());
    m.mint(
        d(1),
        d(2),
        &[both.clone(), text("only one".to_string())],
        false,
    )
    .unwrap();
    let kept = m.mint(d(3), d(4), &[both], false).unwrap()[0];
    assert_eq!(blobs(&cfg.dir), 2);
    m.withdraw(Withdrawal {
        run: d(1),
        receipt: d(5),
    })
    .unwrap();
    assert_eq!(blobs(&cfg.dir), 1, "the withdrawn text still reads");
    let a = *m.view().atom(&kept).unwrap();
    assert_eq!(m.payload(&a).unwrap(), b"said by both");
}

#[test]
fn an_erasure_a_crash_left_undone_is_finished_at_the_next_open() {
    let s = Scratch::new("mnd4-crash");
    let cfg = s.cfg("a", None);
    open(&cfg).mint(d(1), d(2), &batch("c", 3), false).unwrap();
    // The withdrawal reaches the disk and the process stops there.
    let w = Withdrawal {
        run: d(1),
        receipt: d(5),
    };
    withdraw(&local(&cfg), &w, &cfg.dir).unwrap();
    assert_eq!(blobs(&cfg.dir), 3);
    drop(open(&cfg));
    assert_eq!(blobs(&cfg.dir), 0);
}

#[test]
fn an_erasure_planned_for_a_withdrawal_that_never_landed_erases_nothing() {
    let s = Scratch::new("mnd4-early");
    let cfg = s.cfg("a", None);
    open(&cfg).mint(d(1), d(2), &batch("c", 3), false).unwrap();
    let plan: String = (0..3)
        .map(|i| format!("{}\n", om_mind::sha256(format!("c-{i}").as_bytes())))
        .collect();
    std::fs::write(cfg.dir.join("erase"), plan).unwrap();
    let m = open(&cfg);
    assert_eq!(blobs(&cfg.dir), 3);
    assert_eq!(m.view().atom_count(), 3);
    assert!(!cfg.dir.join("erase").exists());
}

#[test]
fn a_clone_says_how_many_payloads_it_lacks_and_refuses_each_by_name() {
    let s = Scratch::new("mnd5");
    let home = s.url("home");
    let id = {
        let mut m = open(&s.cfg("a", Some(&home)));
        let id = m.mint(d(1), d(2), &batch("p", 3), false).unwrap()[0];
        m.write_behind().unwrap();
        id
    };
    let dir = s.0.join("b").display().to_string();
    let args = |v: &[&str]| parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
    let said = run("open", &args(&["--dir", &dir, "--home", &home])).unwrap();
    assert!(said.contains(&"payloads_missing 3".to_string()), "{said:?}");
    let m = open(&s.cfg("b", None));
    let e = m
        .payload(m.view().atom(&id).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("no payload file") && e.contains(&id.to_string()),
        "{e}"
    );
    // A copy that has them does not mention it.
    let dir = s.0.join("a").display().to_string();
    let said = run("open", &args(&["--dir", &dir])).unwrap();
    assert!(
        !said.iter().any(|l| l.starts_with("payloads_missing")),
        "{said:?}"
    );
}

#[test]
fn a_damaged_row_is_repaired_from_a_home_whose_summary_is_equal() {
    let s = Scratch::new("mnd6");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let id = {
        let mut m = open(&cfg);
        let id = m.mint(d(1), d(2), &batch("r", 1), false).unwrap()[0];
        m.write_behind().unwrap();
        id
    };
    let atom = *open(&s.cfg("a", None)).view().atom(&id).unwrap();
    corrupt_row(&local(&cfg), Table::Atom, &id, bent(&atom));
    let (m, rep) = Mind::open(&cfg).unwrap();
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(m.view().atom(&id), Some(&atom));
}

#[test]
fn a_damaged_withdrawal_does_not_close_the_mind() {
    let s = Scratch::new("mnd7");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let w = Withdrawal {
        run: d(1),
        receipt: d(3),
    };
    let kept = {
        let mut m = open(&cfg);
        m.mint(d(1), d(2), &batch("w", 2), false).unwrap();
        let kept = m.mint(d(4), d(5), &batch("k", 1), false).unwrap()[0];
        m.withdraw(w).unwrap();
        m.write_behind().unwrap();
        kept
    };
    let id = Record::Withdrawal(w).id();
    corrupt_row(&local(&cfg), Table::Withdrawal, &id, b"damaged".to_vec());
    // Without the home: it serves the rest and writes nothing new.
    {
        let mut m = open(&s.cfg("a", None));
        assert!(m.view().atom(&kept).is_some());
        let e = m.mint(d(1), d(2), &batch("again", 1), false).unwrap_err();
        assert!(e.to_string().contains("withdrawal"), "{e}");
    }
    // With the home: repaired.
    let (mut m, rep) = Mind::open(&cfg).unwrap();
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(m.view().is_withdrawn(&d(1)));
    m.mint(d(6), d(7), &batch("new", 1), false).unwrap();
}

#[test]
fn a_write_into_a_refused_bucket_is_refused() {
    let s = Scratch::new("mnd8");
    let cfg = s.cfg("a", None);
    let id = open(&cfg).mint(d(1), d(2), &batch("b", 1), false).unwrap()[0];
    let atom = *open(&cfg).view().atom(&id).unwrap();
    corrupt_row(&local(&cfg), Table::Atom, &id, bent(&atom));
    let mut m = open(&cfg);
    let more = in_bucket(d(1), d(2), bucket_of(&id));
    let e = m.mint(d(1), d(2), &[more], false).unwrap_err().to_string();
    assert!(
        e.contains(&format!("atom bucket {}", bucket_of(&id))),
        "{e}"
    );
}

#[test]
fn two_writers_of_one_store_lose_no_call_and_keep_the_summaries_true() {
    let s = Scratch::new("mnd9");
    let store = Store::open(&s.url("shared")).unwrap();
    std::thread::scope(|scope| {
        for t in 0..2u8 {
            let store = &store;
            scope.spawn(move || {
                for i in 0..300u32 {
                    let a = Atom {
                        class: AtomClass::Text,
                        payload: om_mind::sha256(&i.to_le_bytes()),
                        payload_len: 4,
                        run: d(t + 1),
                        receipt: d(9),
                        address: Address::UNPLACED,
                    };
                    store.apply(&[Record::Atom(a)], &[]).unwrap();
                }
            });
        }
    });
    let sums = store.summaries(Table::Atom).unwrap();
    let mut rows = 0;
    for (b, sum) in sums.iter().enumerate() {
        let held = store.bucket_rows(Table::Atom, b as u8).unwrap();
        rows += held.len();
        let true_sum = om_mind::bucket::Summary::of(held.iter().map(|(_, v)| v.as_slice()));
        assert_eq!(*sum, true_sum, "bucket {b}");
    }
    assert_eq!(rows, 600);
}

fn link(from: Digest32, to: Digest32, version: u64) -> Link {
    Link {
        from,
        to,
        kind: LinkKind::Follows,
        run: d(1),
        receipt: d(2),
        belief: BetaCounts::PRIOR,
        version,
    }
}

#[test]
fn a_link_named_twice_is_served_once_and_a_lower_version_is_refused() {
    let s = Scratch::new("mnd10");
    let cfg = s.cfg("a", None);
    let mut m = open(&cfg);
    let ids = m.mint(d(1), d(2), &batch("l", 2), false).unwrap();
    let l = link(ids[0], ids[1], 3);
    m.link_all(&[l, l]).unwrap();
    assert_eq!(m.view().link_count(), 1);
    let e = m.link(link(ids[0], ids[1], 2)).unwrap_err().to_string();
    assert!(e.contains("version"), "{e}");
    assert_eq!(m.view().out_links(&ids[0])[0].version, 3);
}

#[test]
fn a_damaged_summary_at_the_home_refuses_one_bucket_and_not_the_open() {
    let s = Scratch::new("home-summary");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let id = {
        let mut m = open(&cfg);
        let id = m.mint(d(1), d(2), &batch("h", 1), false).unwrap()[0];
        m.write_behind().unwrap();
        id
    };
    corrupt_summary(&Store::open(&home).unwrap(), Table::Atom, bucket_of(&id));
    let (m, _) = Mind::open(&cfg).unwrap();
    assert!(m.view().atom(&id).is_some());
    let mut fresh = Mind::open(&s.cfg("b", Some(&home))).unwrap().1;
    let om_mind::HomeState::Cloned(report) = &mut fresh.home else {
        panic!("{:?}", fresh.home)
    };
    assert_eq!(report.refused.len(), 1, "{report:?}");
}

#[test]
fn a_damaged_row_keeps_every_noted_payload_until_it_is_repaired() {
    let s = Scratch::new("erase-waits");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let said = || text("said by both".to_string());
    let kept = {
        let mut m = open(&cfg);
        m.mint(d(1), d(2), &[said()], false).unwrap();
        let kept = m.mint(d(3), d(4), &[said()], false).unwrap()[0];
        m.write_behind().unwrap();
        kept
    };
    corrupt_row(&local(&cfg), Table::Atom, &kept, b"damaged".to_vec());
    let mut alone = open(&s.cfg("a", None));
    alone
        .withdraw(Withdrawal {
            run: d(1),
            receipt: d(5),
        })
        .unwrap();
    drop(alone);
    drop(open(&s.cfg("a", None)));
    assert!(cfg.dir.join("erase").exists(), "the note was dropped");
    let (m, report) = Mind::open(&cfg).unwrap();
    assert_eq!(report.payloads_missing, 0);
    let a = *m.view().atom(&kept).unwrap();
    assert_eq!(m.payload(&a).unwrap(), b"said by both");
    assert!(!cfg.dir.join("erase").exists());
}

#[test]
fn an_unreadable_line_of_the_erase_note_erases_nothing() {
    let s = Scratch::new("erase-line");
    let cfg = s.cfg("a", None);
    open(&cfg).mint(d(1), d(2), &batch("c", 1), false).unwrap();
    std::fs::write(cfg.dir.join("erase"), "not a digest\n").unwrap();
    let e = Mind::open(&cfg).unwrap_err().to_string();
    assert!(e.contains("line 1 of the note"), "{e}");
    // A note that cannot be read at all is not an empty one.
    std::fs::write(cfg.dir.join("erase"), [0xff]).unwrap();
    assert!(Mind::open(&cfg).is_err());
    assert_eq!(blobs(&cfg.dir), 1);
    assert!(cfg.dir.join("erase").exists());
}

#[test]
fn a_payload_that_cannot_be_removed_is_an_error() {
    let s = Scratch::new("erase-fails");
    let cfg = s.cfg("a", None);
    let mut m = open(&cfg);
    m.mint(d(1), d(2), &batch("c", 1), false).unwrap();
    let path = om_mind::blob::Blobs::open(&cfg.dir.join("blobs"))
        .unwrap()
        .path(&om_mind::sha256(b"c-0"));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let w = Withdrawal {
        run: d(1),
        receipt: d(5),
    };
    assert!(m.withdraw(w).is_err());
    assert!(cfg.dir.join("erase").exists(), "the note was dropped");
}

#[test]
fn a_row_the_source_replaces_at_an_equal_version_is_a_conflict() {
    let s = Scratch::new("conflict");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let (moved, broken) = {
        let mut m = open(&cfg);
        let moved = m.mint(d(1), d(2), &batch("here", 1), false).unwrap()[0];
        let more = in_bucket(d(1), d(2), bucket_of(&moved));
        let broken = m.mint(d(1), d(2), &[more], false).unwrap()[0];
        m.write_behind().unwrap();
        (moved, broken)
    };
    let mut atom = *open(&s.cfg("a", None)).view().atom(&moved).unwrap();
    atom.address.phase = [7, 7];
    {
        let store = local(&cfg);
        store.apply(&[Record::Atom(atom)], &[]).unwrap();
        corrupt_row(&store, Table::Atom, &broken, b"damaged".to_vec());
    }
    let (_, report) = Mind::open(&cfg).unwrap();
    let om_mind::HomeState::Cloned(rep) = report.home else {
        panic!("{:?}", report.home)
    };
    assert_eq!(rep.conflicts.len(), 1, "{rep:?}");
    assert_eq!(rep.conflicts[0].id, moved);
}

#[test]
fn a_withdrawal_that_takes_the_damaged_row_away_brings_the_bucket_back() {
    let s = Scratch::new("back-atom");
    let cfg = s.cfg("a", None);
    let (gone, stays) = {
        let mut m = open(&cfg);
        let gone = m.mint(d(1), d(2), &batch("g", 1), false).unwrap()[0];
        let more = in_bucket(d(3), d(4), bucket_of(&gone));
        (gone, m.mint(d(3), d(4), &[more], false).unwrap()[0])
    };
    corrupt_row(&local(&cfg), Table::Atom, &gone, b"damaged".to_vec());
    let mut m = open(&cfg);
    assert!(m.view().atom(&stays).is_none());
    m.withdraw(Withdrawal {
        run: d(1),
        receipt: d(5),
    })
    .unwrap();
    assert!(m.view().atom(&stays).is_some(), "not served again");
    let more = in_bucket(d(6), d(7), bucket_of(&gone));
    m.mint(d(6), d(7), &[more], false).unwrap();
    drop(m);
    assert!(Mind::open(&cfg).unwrap().1.refused.is_empty());
}

#[test]
fn a_damaged_withdrawal_written_again_opens_the_mind_to_writes() {
    let s = Scratch::new("back-withdrawal");
    let cfg = s.cfg("a", None);
    let w = Withdrawal {
        run: d(1),
        receipt: d(5),
    };
    open(&cfg).withdraw(w).unwrap();
    let id = Record::Withdrawal(w).id();
    corrupt_row(&local(&cfg), Table::Withdrawal, &id, b"damaged".to_vec());
    let mut m = open(&cfg);
    let e = m.mint(d(6), d(7), &batch("n", 1), false).unwrap_err();
    assert!(e.to_string().contains("withdraw that run again"), "{e}");
    m.withdraw(w).unwrap();
    m.mint(d(6), d(7), &batch("n", 1), false).unwrap();
    drop(m);
    assert!(Mind::open(&cfg).unwrap().1.refused.is_empty());
}

#[test]
fn a_source_written_while_it_is_read_is_not_refused() {
    let s = Scratch::new("busy-source");
    let from = Store::open(&s.url("from")).unwrap();
    let to = Store::open(&s.url("to")).unwrap();
    let done = std::sync::atomic::AtomicBool::new(false);
    let refused = std::thread::scope(|scope| {
        scope.spawn(|| {
            for i in 0..300u32 {
                let a = Atom {
                    class: AtomClass::Text,
                    payload: om_mind::sha256(&i.to_le_bytes()),
                    payload_len: 4,
                    run: d(1),
                    receipt: d(9),
                    address: Address::UNPLACED,
                };
                from.apply(&[Record::Atom(a)], &[]).unwrap();
            }
            done.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let mut refused = Vec::new();
        while !done.load(std::sync::atomic::Ordering::SeqCst) {
            refused.extend(om_mind::sync::sync(&from, &to).unwrap().refused);
        }
        refused
    });
    assert!(
        refused.is_empty(),
        "{}: {:?}",
        refused.len(),
        refused.first()
    );
}

#[test]
fn the_second_read_of_the_home_names_nothing_twice() {
    let s = Scratch::new("twice");
    let home = s.url("home");
    let cfg = s.cfg("a", Some(&home));
    let (here, there) = {
        let mut m = open(&cfg);
        let here = m.mint(d(1), d(2), &batch("here", 1), false).unwrap()[0];
        let there = (0..)
            .map(|i| {
                m.mint(d(1), d(2), &batch(&format!("t{i}"), 1), false)
                    .unwrap()[0]
            })
            .find(|t| bucket_of(t) != bucket_of(&here))
            .unwrap();
        m.write_behind().unwrap();
        (here, there)
    };
    corrupt_summary(&Store::open(&home).unwrap(), Table::Atom, bucket_of(&there));
    corrupt_row(&local(&cfg), Table::Atom, &here, b"damaged".to_vec());
    let (m, report) = Mind::open(&cfg).unwrap();
    assert!(m.view().atom(&here).is_some());
    let om_mind::HomeState::Cloned(rep) = report.home else {
        panic!("{:?}", report.home)
    };
    // The home's bucket and the local one, each once.
    assert_eq!(rep.refused.len(), 2, "{rep:?}");
    assert_eq!(rep.merged, 1, "{rep:?}");
}

#[cfg(unix)]
#[test]
fn a_mind_directory_reached_by_a_link_opens() {
    let s = Scratch::new("linked");
    drop(open(&s.cfg("real", None)));
    std::os::unix::fs::symlink(s.0.join("real"), s.0.join("link")).unwrap();
    open(&s.cfg("link", None))
        .mint(d(1), d(2), &batch("l", 1), false)
        .unwrap();
}

fn atom(seed: &str, run: u8) -> Atom {
    Atom {
        class: AtomClass::Text,
        payload: om_mind::sha256(seed.as_bytes()),
        payload_len: seed.len() as u64,
        run: d(run),
        receipt: d(9),
        address: Address::UNPLACED,
    }
}

/// `n` atoms whose ids fall in one bucket.
fn neighbours(n: usize) -> Vec<Atom> {
    let first = atom("neighbour", 1);
    let bucket = bucket_of(&first.id());
    let rest = (0..)
        .map(|i| atom(&format!("neighbour-{i}"), 1))
        .filter(|a| bucket_of(&a.id()) == bucket);
    std::iter::once(first).chain(rest).take(n).collect()
}

/// The atom at another placement version: the same id, other bytes.
fn placed(mut a: Atom, version: u32, phase: u32) -> Record {
    a.address.version = version;
    a.address.phase = [phase, 0];
    Record::Atom(a)
}

fn held(s: &Store, r: &Record) -> Option<Vec<u8>> {
    let id = r.id();
    let rows = s.bucket_rows(r.table(), bucket_of(&id)).unwrap();
    let key = id.to_string();
    rows.into_iter().find(|(k, _)| *k == key).map(|(_, v)| v)
}

#[test]
fn a_record_that_fails_its_check_or_shares_an_id_is_not_written() {
    let s = Scratch::new("unchecked");
    let store = Store::open(&s.url("a")).unwrap();
    let no_receipt = [
        Record::Atom(Atom {
            receipt: Digest32::ZERO,
            ..atom("x", 1)
        }),
        Record::Trajectory(Trajectory {
            run: d(1),
            receipt: Digest32::ZERO,
            atoms: vec![d(2)],
        }),
        Record::Withdrawal(Withdrawal {
            run: d(1),
            receipt: Digest32::ZERO,
        }),
    ];
    for r in no_receipt {
        let e = store.apply(std::slice::from_ref(&r), &[]).unwrap_err();
        assert!(e.to_string().contains("receipt"), "{e}");
        assert_eq!(held(&store, &r), None);
    }
    let a = atom("x", 1);
    let e = store
        .apply(&[placed(a, 1, 1), placed(a, 1, 2)], &[])
        .unwrap_err();
    assert!(e.to_string().contains("under one id"), "{e}");
    assert_eq!(held(&store, &Record::Atom(a)), None);
    store
        .apply(&[placed(a, 1, 1), placed(a, 1, 1)], &[])
        .unwrap();
    assert!(held(&store, &Record::Atom(a)).is_some());
}

#[test]
fn a_store_of_another_schema_version_is_refused() {
    let s = Scratch::new("schema");
    let url = s.url("a");
    Store::open(&url)
        .unwrap()
        .raw("UPDATE meta:mind SET schema = 2;", "", &[])
        .unwrap();
    let e = Store::open(&url).unwrap_err().to_string();
    assert!(e.contains("schema version 2"), "{e}");
}

#[test]
fn a_load_counts_the_buckets_it_read_and_the_store_its_calls() {
    let s = Scratch::new("counts");
    let cfg = s.cfg("a", None);
    let ids = open(&cfg).mint(d(1), d(2), &batch("n", 5), false).unwrap();
    let buckets: std::collections::BTreeSet<u8> = ids.iter().map(bucket_of).collect();
    let (mut m, rep) = Mind::open(&cfg).unwrap();
    assert_eq!(rep.buckets_read, buckets.len());
    let before = m.store_calls();
    assert!(before > 1, "{before}");
    m.mint(d(1), d(2), &batch("o", 1), false).unwrap();
    assert!(m.store_calls() > before);
    drop(m);
    // A refusal names the copy it is about.
    corrupt_row(&local(&cfg), Table::Atom, &ids[0], b"damaged".to_vec());
    let why = &Mind::open(&cfg).unwrap().1.refused[0].reason;
    let url = format!("local surrealkv://{}", cfg.dir.join("store").display());
    assert!(why.starts_with(&url), "{why}");
}

/// Makes every write of an atom row fail, saying `said`.
fn atom_writes_throw(s: &Store, said: &str) {
    let q =
        format!("DEFINE EVENT OVERWRITE stop ON TABLE atom WHEN true THEN {{ THROW '{said}' }};");
    s.raw(&q, "", &[]).unwrap();
}

#[test]
fn a_write_is_tried_again_only_while_another_writer_moves_it() {
    let s = Scratch::new("tries");
    let from = Store::open(&s.url("from")).unwrap();
    let to = Store::open(&s.url("to")).unwrap();
    let r = Record::Atom(atom("x", 1));
    from.apply(std::slice::from_ref(&r), &[]).unwrap();
    // The text of a moved summary is what the store's own guard throws.
    let (done, heard) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for (said, again) in [("the disk said no", false), ("om-mind summary moved", true)] {
            atom_writes_throw(&to, said);
            for by_sync in [false, true] {
                let before = to.calls();
                let e = if by_sync {
                    sync(&from, &to).unwrap_err()
                } else {
                    to.apply(std::slice::from_ref(&r), &[]).unwrap_err()
                };
                let calls = to.calls() - before;
                assert!(e.to_string().contains(said), "{e}");
                // 64 tries of several calls each, against one try.
                assert_eq!(calls >= 64, again, "sync={by_sync} {said}: {calls}");
            }
        }
        done.send(()).unwrap();
    });
    heard
        .recv_timeout(std::time::Duration::from_secs(120))
        .expect("every write gave up");
}

#[test]
fn a_sync_takes_a_higher_version_and_names_an_equal_one_that_differs() {
    let s = Scratch::new("versions");
    let from = Store::open(&s.url("from")).unwrap();
    let to = Store::open(&s.url("to")).unwrap();
    let [same, higher, lower, equal, new]: [Atom; 5] = neighbours(5).try_into().unwrap();
    from.apply(
        &[
            placed(same, 1, 0),
            placed(higher, 2, 0),
            placed(lower, 1, 0),
            placed(equal, 1, 1),
            placed(new, 1, 0),
        ],
        &[],
    )
    .unwrap();
    to.apply(
        &[
            placed(same, 1, 0),
            placed(higher, 1, 0),
            placed(lower, 2, 0),
            placed(equal, 1, 2),
        ],
        &[],
    )
    .unwrap();
    let rep = sync(&from, &to).unwrap();
    assert_eq!(rep.records_written, 2, "{rep:?}");
    let conflicts: Vec<Digest32> = rep.conflicts.iter().map(|c| c.id).collect();
    assert_eq!(conflicts, [equal.id()]);
    for want in [
        placed(higher, 2, 0),
        placed(lower, 2, 0),
        placed(equal, 1, 2),
        placed(new, 1, 0),
    ] {
        assert_eq!(held(&to, &want), Some(want.encode()), "{want:?}");
    }
}

#[test]
fn a_sync_names_what_a_damaged_bucket_loses_and_keeps_unchecked() {
    let s = Scratch::new("damaged-target");
    let from = Store::open(&s.url("from")).unwrap();
    let to = Store::open(&s.url("to")).unwrap();
    let [shared, new, own, broken]: [Atom; 4] = neighbours(4).try_into().unwrap();
    let rec = Record::Atom;
    from.apply(&[rec(shared), rec(new)], &[]).unwrap();
    to.apply(&[rec(shared), rec(own), rec(broken)], &[])
        .unwrap();
    corrupt_row(&to, Table::Atom, &broken.id(), b"damaged".to_vec());
    let why = |rep: SyncReport| rep.refused[0].reason.clone();
    let said = why(sync(&from, &to).unwrap());
    let lost = format!("rows neither holds whole: {};", broken.id());
    assert!(said.contains(&lost), "{said}");
    assert!(said.contains("kept unchecked: 1)"), "{said}");
    assert_eq!(held(&to, &rec(broken)), None);
    assert!(held(&to, &rec(own)).is_some() && held(&to, &rec(new)).is_some());

    // A damaged withdrawal stays, beside others of its bucket or not.
    let order = |receipt: Digest32| Withdrawal { run: d(7), receipt };
    let first = Record::Withdrawal(order(d(1)));
    let second = (0..)
        .map(|i: u32| order(om_mind::sha256(&i.to_le_bytes())))
        .map(Record::Withdrawal)
        .find(|w| bucket_of(&w.id()) == bucket_of(&first.id()))
        .unwrap();
    to.apply(std::slice::from_ref(&first), &[]).unwrap();
    corrupt_row(&to, Table::Withdrawal, &first.id(), b"damaged".to_vec());
    from.apply(std::slice::from_ref(&second), &[]).unwrap();
    sync(&from, &to).unwrap();
    assert_eq!(held(&to, &first), Some(b"damaged".to_vec()));
    assert!(held(&to, &second).is_some());
}

#[test]
fn a_mint_makes_a_trajectory_only_when_asked_and_only_through_atoms() {
    let s = Scratch::new("trajectory");
    let cfg = s.cfg("a", None);
    let mut m = open(&cfg);
    assert!(m.mint(d(1), d(2), &[], true).unwrap().is_empty());
    m.mint(d(1), d(2), &batch("t", 2), false).unwrap();
    assert_eq!(m.view().trajectory_count(), 0);
}

#[test]
fn a_link_may_be_written_again_at_the_version_held() {
    let s = Scratch::new("relink");
    let cfg = s.cfg("a", None);
    let mut m = open(&cfg);
    let ids = m.mint(d(1), d(2), &batch("l", 2), false).unwrap();
    m.link(link(ids[0], ids[1], 3)).unwrap();
    m.link(link(ids[0], ids[1], 3)).unwrap();
    assert_eq!(m.view().link_count(), 1);
}

#[test]
fn a_withdrawal_is_read_from_its_bytes_and_not_from_the_run_column() {
    let s = Scratch::new("column");
    let from = Store::open(&s.url("from")).unwrap();
    let to = Store::open(&s.url("to")).unwrap();
    let a = atom("x", 1);
    let w = Record::Withdrawal(Withdrawal {
        run: a.run,
        receipt: d(5),
    });
    to.apply(&[Record::Atom(a), w.clone()], &[]).unwrap();
    to.raw("UPDATE withdrawal SET run = $k;", &d(8).to_string(), &[])
        .unwrap();
    assert_eq!(sync(&from, &to).unwrap().withdrawn_removed, 1);
    assert_eq!(held(&to, &Record::Atom(a)), None);
}

#[test]
fn export_writes_the_text_atoms_and_no_other_class() {
    let s = Scratch::new("classes");
    let cfg = s.cfg("a", None);
    let weights = MintAtom {
        class: AtomClass::Weight,
        ..text("weights".to_string())
    };
    let words = [text("words".to_string()), text("more words".to_string())];
    let mut atoms = vec![weights];
    atoms.extend(words);
    open(&cfg).mint(d(1), d(2), &atoms, false).unwrap();
    let (dir, out) = (cfg.dir.display(), s.0.join("out").display().to_string());
    let args = ["--dir", &dir.to_string(), "--out", &out].map(str::to_string);
    let said = run("export", &parse(&args).unwrap()).unwrap();
    assert_eq!(said[0], "exported 2");
}

/// A server that takes the connection and then says nothing.
#[cfg(feature = "surreal-ws")]
#[test]
fn a_home_that_never_answers_is_given_up_on() {
    use om_mind::HomeState;

    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let home = format!("ws://{}", server.local_addr().unwrap());
    let held = std::thread::spawn(move || server.incoming().next().map(|c| c.ok()));
    let s = Scratch::new("silent");
    let (said, heard) = std::sync::mpsc::channel();
    let cfg = s.cfg("a", Some(&home));
    std::thread::spawn(move || said.send(Mind::open(&cfg).map(|(_, rep)| rep.home)));
    let home = heard
        .recv_timeout(om_mind::store::HOME_WAIT * 3)
        .expect("open returned")
        .unwrap();
    assert!(
        matches!(&home, HomeState::Unreachable(why) if why.contains("did not answer")),
        "{home:?}"
    );
    drop(held);
}
