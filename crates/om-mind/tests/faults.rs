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
use om_mind::withdraw::withdraw;
use om_mind::{
    Address, Atom, AtomClass, BetaCounts, Link, LinkKind, Mind, MindConfig, MintAtom, Record,
    Table, Withdrawal,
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
    local(&cfg)
        .corrupt_row_for_test(Table::Atom, &sent, bent(&atom))
        .unwrap();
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
    local(&cfg)
        .corrupt_row_for_test(Table::Withdrawal, &id, b"damaged".to_vec())
        .unwrap();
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
    local(&cfg).drop_summaries_for_test(Table::Atom).unwrap();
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
    local(&cfg).drop_summaries_for_test(Table::Atom).unwrap();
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
    local(&cfg)
        .corrupt_row_for_test(Table::Atom, &id, bent(&atom))
        .unwrap();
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
    local(&cfg)
        .corrupt_row_for_test(Table::Withdrawal, &id, b"damaged".to_vec())
        .unwrap();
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
    local(&cfg)
        .corrupt_row_for_test(Table::Atom, &id, bent(&atom))
        .unwrap();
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
    Store::open(&home)
        .unwrap()
        .corrupt_summary_for_test(Table::Atom, bucket_of(&id))
        .unwrap();
    let (m, _) = Mind::open(&cfg).unwrap();
    assert!(m.view().atom(&id).is_some());
    let mut fresh = Mind::open(&s.cfg("b", Some(&home))).unwrap().1;
    let om_mind::HomeState::Cloned(report) = &mut fresh.home else {
        panic!("{:?}", fresh.home)
    };
    assert_eq!(report.refused.len(), 1, "{report:?}");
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
