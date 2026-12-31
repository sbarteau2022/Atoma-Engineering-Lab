//! The MIND-1 gates (ONE_MIND.md §3.5.4), each a test against real embedded
//! SurrealKV stores. The home in these tests is a second embedded store
//! reached through the same client; a live SurrealDB server is owed (§3.5.4
//! holes).
//!
//! Run: `cargo test -p om-mind --features surreal --test gates`.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22) for the
//! gates of ONE_MIND.md §3.5.4.

#![cfg(feature = "surreal")]

use om_ir::digest::Digest32;
use om_mind::bucket::bucket_of;
use om_mind::store::Store;
use om_mind::sync::sync;
use om_mind::{
    Address, AtomClass, BetaCounts, HomeState, Link, LinkKind, Mind, MindConfig, MintAtom, Table,
    Withdrawal,
};
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("om-mind-gates-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn d(b: u8) -> Digest32 {
    Digest32([b; 32])
}

fn batch(tag: &str, n: usize) -> Vec<MintAtom> {
    (0..n)
        .map(|i| MintAtom {
            class: AtomClass::Text,
            payload: format!("{tag}-{i}").into_bytes(),
            address: Address::UNPLACED,
        })
        .collect()
}

fn kv(dir: &std::path::Path) -> String {
    format!("surrealkv://{}", dir.display())
}

/// Overwrites one row's bytes and not its bucket's summary.
fn corrupt_row(s: &Store, table: Table, id: &Digest32, body: Vec<u8>) {
    let q = format!("UPDATE type::record('{}', $k) SET body = $y;", table.name());
    s.raw(&q, &id.to_string(), &body).unwrap();
}

/// Deletes one row and leaves its bucket's summary.
fn drop_row(s: &Store, table: Table, id: &Digest32) {
    let q = format!("DELETE type::record('{}', $k);", table.name());
    s.raw(&q, &id.to_string(), &[]).unwrap();
}

/// MIND-G3 and persistence: a minted atom survives close and reopen with the
/// same bytes, id and payload, and the view digest is unchanged.
#[test]
fn g3_a_minted_atom_replays_to_the_same_bytes_after_reopen() {
    let dir = scratch("g3");
    let cfg = MindConfig {
        dir: dir.clone(),
        home: None,
    };
    let (ids, digest, enc) = {
        let (mut m, rep) = Mind::open(&cfg).unwrap();
        assert_eq!(rep.home, HomeState::NotConfigured);
        assert_eq!(rep.atoms, 0);
        let ids = m.mint(d(1), d(2), &batch("a", 5), true).unwrap();
        let enc = m.view().atom(&ids[0]).unwrap().encode();
        (ids, m.view().digest(), enc)
    };
    let (m, rep) = Mind::open(&cfg).unwrap();
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(rep.atoms, 5);
    assert_eq!(rep.trajectories, 1);
    assert_eq!(rep.digest, digest);
    let a = m.view().atom(&ids[0]).unwrap();
    assert_eq!(a.encode(), enc);
    assert_eq!(a.id(), ids[0]);
    assert_eq!(m.payload(a).unwrap(), b"a-0");
    let _ = std::fs::remove_dir_all(&dir);
}

/// MIND-G1: with the home unreachable the mind serves exactly what it last
/// synced, and says the home was unreachable.
#[test]
fn g1_cold_start_with_the_home_unreachable_serves_the_local_copy() {
    let dir = scratch("g1");
    let home_dir = scratch("g1-home");
    let home_url = kv(&home_dir.join("db"));
    let digest = {
        let (mut m, _) = Mind::open(&MindConfig {
            dir: dir.clone(),
            home: Some(home_url.clone()),
        })
        .unwrap();
        m.mint(d(1), d(2), &batch("g1", 20), true).unwrap();
        let wb = m.write_behind().unwrap();
        assert!(wb.refused.is_empty());
        m.view().digest()
    };
    // The home is now an address nothing answers at.
    let (m, rep) = Mind::open(&MindConfig {
        dir: dir.clone(),
        home: Some("ws://127.0.0.1:9".to_string()),
    })
    .unwrap();
    match &rep.home {
        HomeState::Unreachable(why) => assert!(!why.is_empty()),
        other => panic!("expected Unreachable, got {other:?}"),
    }
    assert_eq!(rep.atoms, 20);
    assert_eq!(m.view().digest(), digest);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home_dir);
}

/// MIND-G2: a clone into an empty copy reproduces every summary; a resumed
/// clone reads only what differs; a corrupt home bucket is refused by name
/// and the rest still arrive.
#[test]
fn g2_clone_checks_resumes_and_refuses_a_corrupt_bucket() {
    let home_dir = scratch("g2-home");
    let a_dir = scratch("g2-a");
    let home_url = kv(&home_dir.join("db"));

    // Fill the home through a mind that writes behind to it.
    let ids = {
        let (mut m, _) = Mind::open(&MindConfig {
            dir: a_dir.clone(),
            home: Some(home_url.clone()),
        })
        .unwrap();
        let ids = m.mint(d(1), d(2), &batch("g2", 600), true).unwrap();
        for w in ids.windows(2).take(50) {
            m.link(Link {
                from: w[0],
                to: w[1],
                kind: LinkKind::Follows,
                run: d(1),
                receipt: d(2),
                belief: BetaCounts::PRIOR,
                version: 0,
            })
            .unwrap();
        }
        let wb = m.write_behind().unwrap();
        assert!(wb.refused.is_empty() && wb.conflicts.is_empty());
        ids
    };
    let home = Store::open(&home_url).unwrap();

    // A clean clone into an empty store reproduces every summary.
    let b_dir = scratch("g2-b");
    let b = Store::open(&kv(&b_dir.join("db"))).unwrap();
    let rep = sync(&home, &b).unwrap();
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    for t in Table::ALL {
        assert_eq!(home.summaries(t).unwrap(), b.summaries(t).unwrap(), "{t:?}");
    }
    // A second run reads nothing: every bucket is equal.
    let again = sync(&home, &b).unwrap();
    assert_eq!(again.merged, 0);
    assert_eq!(again.equal, 4 * 256);

    // Corrupt one home row (bytes changed, summary not) and drop another in
    // a different bucket.
    let bad = ids[0];
    let mut other = ids[1];
    for id in &ids {
        if bucket_of(id) != bucket_of(&bad) {
            other = *id;
            break;
        }
    }
    let mut body = Mind::open(&MindConfig {
        dir: a_dir.clone(),
        home: None,
    })
    .unwrap()
    .0
    .view()
    .atom(&bad)
    .unwrap()
    .encode();
    let last = body.len() - 5;
    body[last] ^= 0x01; // a phase byte: it still decodes, the summary is off
    corrupt_row(&home, Table::Atom, &bad, body);
    drop_row(&home, Table::Atom, &other);

    // A fresh clone: those two buckets are refused by name, the rest arrive.
    let c_dir = scratch("g2-c");
    let c = Store::open(&kv(&c_dir.join("db"))).unwrap();
    let rep = sync(&home, &c).unwrap();
    let refused: Vec<(Table, u8)> = rep.refused.iter().map(|r| (r.table, r.bucket)).collect();
    assert!(
        refused.contains(&(Table::Atom, bucket_of(&bad))),
        "{refused:?}"
    );
    assert!(
        refused.contains(&(Table::Atom, bucket_of(&other))),
        "{refused:?}"
    );
    assert_eq!(rep.refused.len(), 2, "{:?}", rep.refused);
    let hs = home.summaries(Table::Atom).unwrap();
    let cs = c.summaries(Table::Atom).unwrap();
    for bkt in 0..256usize {
        if bkt as u8 == bucket_of(&bad) || bkt as u8 == bucket_of(&other) {
            continue;
        }
        assert_eq!(hs[bkt], cs[bkt], "bucket {bkt}");
    }

    for p in [home_dir, a_dir, b_dir, c_dir] {
        let _ = std::fs::remove_dir_all(&p);
    }
}

/// MIND-G4: withdrawing run R removes exactly R's atoms, trajectories and the
/// links touching them; the other run's bytes are unchanged; a copy synced
/// afterwards loses them too.
#[test]
fn g4_withdrawal_removes_exactly_one_runs_records_everywhere() {
    let dir = scratch("g4");
    let home_dir = scratch("g4-home");
    let home_url = kv(&home_dir.join("db"));
    let cfg = MindConfig {
        dir: dir.clone(),
        home: Some(home_url.clone()),
    };
    let (mut m, _) = Mind::open(&cfg).unwrap();
    let keep = m.mint(d(10), d(11), &batch("keep", 30), true).unwrap();
    let drop = m.mint(d(20), d(21), &batch("drop", 30), true).unwrap();
    // A link from the kept run into the withdrawn run's atoms.
    m.link(Link {
        from: keep[0],
        to: drop[0],
        kind: LinkKind::Supports,
        run: d(10),
        receipt: d(11),
        belief: BetaCounts::PRIOR,
        version: 0,
    })
    .unwrap();
    m.link(Link {
        from: keep[0],
        to: keep[1],
        kind: LinkKind::Follows,
        run: d(10),
        receipt: d(11),
        belief: BetaCounts::PRIOR,
        version: 0,
    })
    .unwrap();
    // The home gets both runs first.
    m.write_behind().unwrap();
    let kept_bytes: Vec<Vec<u8>> = keep
        .iter()
        .map(|id| m.view().atom(id).unwrap().encode())
        .collect();

    let removed = m
        .withdraw(Withdrawal {
            run: d(20),
            receipt: d(22),
        })
        .unwrap();
    // 30 atoms, 1 trajectory, 1 link into them.
    assert_eq!(removed, 32);
    assert_eq!(m.view().atom_count(), 30);
    assert!(drop.iter().all(|id| m.view().atom(id).is_none()));
    assert_eq!(m.view().out_links(&keep[0]).len(), 1);
    for (id, b) in keep.iter().zip(&kept_bytes) {
        assert_eq!(&m.view().atom(id).unwrap().encode(), b);
    }
    // The home still holds run 20 until the next write-behind, which removes it.
    let wb = m.write_behind().unwrap();
    assert!(wb.withdrawn_removed >= 32, "{wb:?}");
    drop_mind(m);

    // A fresh copy cloned from the home has none of run 20.
    let fresh = scratch("g4-fresh");
    let (f, rep) = Mind::open(&MindConfig {
        dir: fresh.clone(),
        home: Some(home_url),
    })
    .unwrap();
    assert!(matches!(rep.home, HomeState::Cloned(_)));
    assert_eq!(f.view().atom_count(), 30);
    assert!(f.view().is_withdrawn(&d(20)));
    assert!(drop.iter().all(|id| f.view().atom(id).is_none()));
    for p in [dir, home_dir, fresh] {
        let _ = std::fs::remove_dir_all(&p);
    }
}

fn drop_mind(m: Mind) {
    drop(m);
}

/// MIND-G5: reads of the view make no store call.
#[test]
fn g5_view_reads_make_no_store_call() {
    let dir = scratch("g5");
    let (mut m, _) = Mind::open(&MindConfig {
        dir: dir.clone(),
        home: None,
    })
    .unwrap();
    let ids = m.mint(d(1), d(2), &batch("g5", 100), true).unwrap();
    let before = m.store_calls();
    let mut seen = 0usize;
    for i in 0..10_000usize {
        let id = &ids[i % ids.len()];
        if m.view().atom(id).is_some() {
            seen += 1;
        }
        seen += m.view().out_links(id).len();
        seen += m.view().atoms_of_run(&d(1)).len() / 100;
    }
    assert_eq!(m.store_calls(), before);
    assert_eq!(seen, 20_000);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A link's later version replaces the earlier one in the store and the view,
/// and a merge keeps the higher version.
#[test]
fn a_links_higher_version_wins() {
    let dir = scratch("ver");
    let (mut m, _) = Mind::open(&MindConfig {
        dir: dir.clone(),
        home: None,
    })
    .unwrap();
    let ids = m.mint(d(1), d(2), &batch("v", 2), false).unwrap();
    let mut l = Link {
        from: ids[0],
        to: ids[1],
        kind: LinkKind::Derives,
        run: d(1),
        receipt: d(2),
        belief: BetaCounts::PRIOR,
        version: 0,
    };
    m.link(l).unwrap();
    l.version = 1;
    l.belief.alpha.0 *= 3;
    m.link(l).unwrap();
    assert_eq!(m.view().link_count(), 1);
    assert_eq!(m.view().out_links(&ids[0])[0].version, 1);
    drop(m);
    let (m, _) = Mind::open(&MindConfig {
        dir: dir.clone(),
        home: None,
    })
    .unwrap();
    assert_eq!(m.view().out_links(&ids[0])[0].version, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `om-loop mind`: mint files, show one, open, withdraw, through the command.
#[test]
fn the_command_mints_shows_opens_and_withdraws() {
    use om_mind::command::{parse, run};
    let dir = scratch("cmd");
    let f1 = dir.join("one.txt");
    let f2 = dir.join("two.txt");
    std::fs::write(&f1, b"first").unwrap();
    std::fs::write(&f2, b"second").unwrap();
    let mind_dir = dir.join("mind").display().to_string();
    let run_hex = "0a".repeat(32);
    let rec_hex = "0b".repeat(32);
    let args = |v: &[&str]| parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();

    let out = run(
        "mint",
        &args(&[
            "--dir",
            &mind_dir,
            "--run",
            &run_hex,
            "--receipt",
            &rec_hex,
            "--class",
            "x",
            "--trajectory",
            &f1.display().to_string(),
            &f2.display().to_string(),
        ]),
    )
    .unwrap();
    assert_eq!(out.len(), 2);
    let id = out[0].strip_prefix("atom ").unwrap().to_string();

    let shown = run("show", &args(&["--dir", &mind_dir, "--atom", &id])).unwrap();
    assert!(shown.contains(&"class Text".to_string()), "{shown:?}");
    assert!(shown.contains(&format!("run {run_hex}")), "{shown:?}");

    let opened = run("open", &args(&["--dir", &mind_dir])).unwrap();
    assert!(opened.contains(&"home none".to_string()), "{opened:?}");
    assert!(opened.contains(&"atoms 2".to_string()), "{opened:?}");
    assert!(opened.contains(&"trajectories 1".to_string()), "{opened:?}");

    let gone = run(
        "withdraw",
        &args(&[
            "--dir",
            &mind_dir,
            "--run",
            &run_hex,
            "--receipt",
            &"0c".repeat(32),
        ]),
    )
    .unwrap();
    assert_eq!(gone, vec!["removed 3".to_string()]);
    let opened = run("open", &args(&["--dir", &mind_dir])).unwrap();
    assert!(opened.contains(&"atoms 0".to_string()), "{opened:?}");

    assert!(run("nope", &args(&["--dir", &mind_dir])).is_err());
    assert!(run("write-behind", &args(&["--dir", &mind_dir])).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// ONE_MIND.md §3.7.25 Part 4: atoms minted with no place are in no well.
/// Minting them again with a place keeps their ids and replaces their
/// records, `find` then reads them by well, by cell and under a cell, `show`
/// prints the well coordinate, and the same holds after a reopen. A later
/// mint that would put the older address back is refused and changes nothing.
#[test]
fn an_unplaced_atom_is_placed_by_minting_it_again_and_found_by_its_well() {
    use om_mind::command::{parse, run, Args};
    use om_mind::tile::Well;
    let dir = scratch("place");
    let f1 = dir.join("one.txt");
    let f2 = dir.join("two.txt");
    std::fs::write(&f1, b"first").unwrap();
    std::fs::write(&f2, b"second").unwrap();
    let mind_dir = dir.join("mind").display().to_string();
    let args = |v: &[&str]| parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
    let mint = |addresses: Vec<Address>| Args {
        addresses,
        ..args(&[
            "--dir",
            &mind_dir,
            "--run",
            &"0a".repeat(32),
            "--receipt",
            &"0b".repeat(32),
            "--class",
            "x",
            &f1.display().to_string(),
            &f2.display().to_string(),
        ])
    };
    let find = |v: &[&str]| run("find", &args(&[&["--dir", &mind_dir], v].concat())).unwrap();

    let first = run("mint", &mint(vec![])).unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(find(&["--well", "0"]), vec!["well 0 atoms 0".to_string()]);

    // Well 0. The first atom is in the cell 6, 2 of octave -1 (cells of
    // width 1/2); the second is two octaves down, in a cell under it.
    let place = |p: [f64; 3]| Address {
        well: Some(Well::encode(0, p).unwrap()),
        version: 1,
        ..Address::UNPLACED
    };
    let (a1, a2) = (place([3.25, 1.0, 0.5]), place([3.3, 1.1, 0.125]));
    let text = |a: &Address| {
        let w = a.well.unwrap();
        let ((c, o, [x, y]), [r, s, t]) = (w.key(), w.residual());
        format!("well {c} octave {o} cell {x} {y} fraction {r} {s} {t}")
    };
    assert!(text(&a1).starts_with("well 0 octave -1 cell 6 2 fraction 2147483648 0 0"));
    assert!(text(&a2).starts_with("well 0 octave -3 cell 26 8 fraction "));
    let e = run("mint", &mint(vec![a1])).unwrap_err();
    assert!(e.contains("addresses=1, files=2"), "{e}");
    let again = run("mint", &mint(vec![a1, a2])).unwrap();
    assert_eq!(first, again, "a place is not part of an atom's id");
    let (one, two) = (
        first[0].strip_prefix("atom ").unwrap(),
        first[1].strip_prefix("atom ").unwrap(),
    );
    let (line1, line2) = (
        format!("atom {one} {}", text(&a1)),
        format!("atom {two} {}", text(&a2)),
    );

    let opened = run("open", &args(&["--dir", &mind_dir])).unwrap();
    assert!(opened.contains(&"atoms 2".to_string()), "{opened:?}");
    let shown = run("show", &args(&["--dir", &mind_dir, "--atom", two])).unwrap();
    assert!(shown.contains(&text(&a2)), "{shown:?}");
    assert!(shown.iter().any(|l| l.ends_with(" version 1")), "{shown:?}");

    // The whole well, the finest octave first; a cell with what is under
    // it; a finer cell; a cell beside it; another well.
    assert_eq!(
        find(&["--well", "0"]),
        vec!["well 0 atoms 2".to_string(), line2.clone(), line1.clone()]
    );
    assert_eq!(
        find(&["--well", "0", "--cell", "-1:6:2"]),
        vec!["cell 0 -1 6 2 atoms 2".to_string(), line2.clone(), line1]
    );
    assert_eq!(
        find(&["--well", "0", "--cell", "-3:26:8"]),
        vec!["cell 0 -3 26 8 atoms 1".to_string(), line2]
    );
    assert_eq!(
        find(&["--well", "0", "--cell", "-1:7:2"]),
        vec!["cell 0 -1 7 2 atoms 0".to_string()]
    );
    assert_eq!(find(&["--well", "1"]), vec!["well 1 atoms 0".to_string()]);
    let e = run("find", &args(&["--dir", &mind_dir])).unwrap_err();
    assert!(
        e.contains("one of --paper, --text, --run and --well"),
        "{e}"
    );

    let e = run("mint", &mint(vec![])).unwrap_err();
    assert!(e.contains("holds a higher address version"), "{e}");
    assert!(e.contains("held=1, asked=0"), "{e}");
    assert_eq!(find(&["--well", "0"])[0], "well 0 atoms 2");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Packets CIRC-2 and CIRC-4: `export` writes every text atom the mind
/// serves, each file the atom's bytes and named by its id, with a manifest
/// in id order; a withdrawn run's atoms are absent from the next export,
/// and an export never writes over an older one.
#[test]
fn circ_export_writes_the_served_text_atoms_and_drops_a_withdrawn_run() {
    use om_mind::command::{parse, run};
    let root = scratch("circ-export");
    let dir = root.join("mind");
    let cfg = MindConfig {
        dir: dir.clone(),
        home: None,
    };
    let (a, b) = {
        let (mut m, _) = Mind::open(&cfg).unwrap();
        let a = m.mint(d(1), d(11), &batch("run-a", 2), false).unwrap();
        let b = m.mint(d(2), d(12), &batch("run-b", 1), false).unwrap();
        (a, b)
    };
    let export = |name: &str| {
        let out = root.join(name);
        let args: Vec<String> = [
            "--dir",
            dir.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        (out, run("export", &parse(&args).unwrap()))
    };
    let (out, said) = export("first");
    let said = said.unwrap();
    assert_eq!(said[0], "exported 3");
    // What past runs said is this account's own: both folders are 0700.
    for own in [&dir, &out] {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(own).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700, "{}", own.display());
    }
    let manifest = std::fs::read_to_string(out.join("atoms.txt")).unwrap();
    assert_eq!(
        said[1],
        format!("manifest {}", om_mind::sha256(manifest.as_bytes()))
    );
    let mut ids: Vec<Digest32> = a.iter().chain(b.iter()).copied().collect();
    ids.sort_by_key(|x| x.0);
    let listed: Vec<&str> = manifest.lines().map(|l| &l[5..69]).collect();
    assert_eq!(
        listed,
        ids.iter().map(|i| i.to_string()).collect::<Vec<_>>()
    );
    let text = std::fs::read_to_string(out.join(format!("{}.txt", b[0]))).unwrap();
    assert_eq!(text, "run-b-0");
    assert!(manifest.contains(&format!("atom {} run {} receipt {}", b[0], d(2), d(12))));
    // A second export to the same directory is refused.
    assert!(export("first")
        .1
        .unwrap_err()
        .contains("new or empty directory"));

    // A mind folder that stood open to other accounts is closed when opened.
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, PermissionsExt::from_mode(0o755)).unwrap();
        drop(Mind::open(&cfg).unwrap());
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    // Run A withdrawn: its atoms are gone from the next export.
    {
        let (mut m, _) = Mind::open(&cfg).unwrap();
        m.withdraw(Withdrawal {
            run: d(1),
            receipt: d(11),
        })
        .unwrap();
    }
    let (out, said) = export("after-withdraw");
    assert_eq!(said.unwrap()[0], "exported 1");
    let manifest = std::fs::read_to_string(out.join("atoms.txt")).unwrap();
    assert_eq!(manifest.lines().count(), 1);
    assert!(manifest.starts_with(&format!("atom {} ", b[0])));
    for id in &a {
        assert!(!out.join(format!("{id}.txt")).exists());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// B24: an atom minted again at a new address has the same id (the address is
/// not part of it), and the store replaces the row. The served view must hold
/// the same copy the store does, before and after a reopen.
#[test]
fn a_re_minted_atom_is_served_at_its_new_address_without_a_reopen() {
    let dir = scratch("b24");
    let cfg = MindConfig {
        dir: dir.clone(),
        home: None,
    };
    let at = |phase: u32| MintAtom {
        class: AtomClass::Text,
        payload: b"moved".to_vec(),
        address: Address {
            phase: [phase, 0],
            ..Address::UNPLACED
        },
    };
    let (id, digest) = {
        let (mut m, _) = Mind::open(&cfg).unwrap();
        let first = m.mint(d(1), d(2), &[at(1)], false).unwrap();
        let again = m.mint(d(1), d(2), &[at(2)], false).unwrap();
        assert_eq!(first, again, "the address is not part of the id");
        let a = m.view().atom(&again[0]).unwrap();
        assert_eq!(a.address.phase, [2, 0], "the view serves the old copy");
        (again[0], m.view().digest())
    };
    let (m, rep) = Mind::open(&cfg).unwrap();
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(rep.atoms, 1);
    assert_eq!(m.view().atom(&id).unwrap().address.phase, [2, 0]);
    assert_eq!(m.view().digest(), digest);
    let _ = std::fs::remove_dir_all(&dir);
}
