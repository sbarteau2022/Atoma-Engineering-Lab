// Provenance: written in this repository for HyperCore, 2027-01-02.
use super::*;

#[test]
fn corrupt_foreign_expired_and_contended_history_is_isolated() {
    let dir =
        std::env::temp_dir().join(format!("hc-{}", Digest32(om_private::random_32().unwrap())));
    om_private::keep(&dir).unwrap();
    let key = Digest32([7; 32]);
    let path = dir.join(format!("{key}.hc"));
    let t = now();
    let band = Band::of(Phase::Decode, 1, 100).unwrap().id().0;
    let row = Row {
        width: 1,
        band,
        samples: 128,
        observations: 160,
        mean_ns_per_token: 72,
        p99_gap_ns: Some(97),
        saved_unix_s: t,
    };
    let rows = Rows::from([((1, band), row)]);
    save(&path, key, &rows).unwrap();
    let mut data = fs::read(&path).unwrap();
    assert_eq!(decode(&data, key, t), Some(rows));
    assert!(decode(&data, key, t + TTL).unwrap().is_empty());
    assert!(decode(&data, key, t - 1).unwrap().is_empty());
    assert!(decode(&data, Digest32::ZERO, t).is_none());
    for len in 0..data.len() {
        assert!(decode(&data[..len], key, t).is_none())
    }
    let (writer, prior) = Writer::open(&dir, key, Watch::default()).unwrap();
    assert_eq!(prior.0.len(), 1);
    assert!(Writer::open(&dir, key, Watch::default()).is_err());
    writer.finish();
    data[50] ^= 1;
    fs::write(&path, &data).unwrap();
    assert!(Writer::open(&dir, key, Watch::default()).is_err());
    assert_eq!(fs::read(&path).unwrap(), data);
    fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(dir.join("missing"), &path).unwrap();
    assert!(Writer::open(&dir, key, Watch::default()).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn short_restarts_cannot_erase_or_extend_a_mature_window() {
    let band = Band::of(Phase::Decode, 1, 100).unwrap().id().0;
    let full = Row {
        width: 1,
        band,
        samples: 128,
        observations: 160,
        mean_ns_per_token: 72,
        p99_gap_ns: Some(97),
        saved_unix_s: 1000,
    };
    let mut rows = Rows::from([((1, band), full)]);
    let short = Row {
        samples: 1,
        observations: 1,
        p99_gap_ns: None,
        saved_unix_s: 1001,
        ..full
    };
    assert!(!retain_window(&mut rows, short));
    assert_eq!(rows[&(1, band)], full);
    let later = Row {
        saved_unix_s: 1000 + TTL,
        ..short
    };
    assert!(retain_window(&mut rows, later));
    assert!(!retain_window(&mut rows, later));
    assert_eq!(rows[&(1, band)], later);
}

#[test]
fn valid_checksum_does_not_override_structure_checks() {
    let band = Band::of(Phase::Decode, 1, 100).unwrap().id().0;
    let row = Row {
        width: 1,
        band,
        samples: 1,
        observations: 1,
        mean_ns_per_token: 72,
        p99_gap_ns: None,
        saved_unix_s: 1000,
    };
    for invalid in [
        vec![row, row],
        vec![Row { width: 9, ..row }],
        vec![Row {
            p99_gap_ns: Some(2),
            ..row
        }],
        vec![Row { samples: 15, ..row }],
        // Night review 2027-01-02: each structure check on its own.
        vec![Row { width: 0, ..row }],
        vec![Row {
            samples: 0,
            observations: 0,
            ..row
        }],
        vec![Row {
            band: Band::of(Phase::PrefillChunk, 1, 100).unwrap().id().0,
            ..row
        }],
        vec![Row {
            samples: 128,
            observations: 128,
            p99_gap_ns: Some(0),
            ..row
        }],
    ] {
        let data = serde_json::to_vec(&invalid).unwrap();
        let mut bytes = Sha256::new()
            .chain_update(Digest32::ZERO.0)
            .chain_update(&data)
            .finalize()
            .to_vec();
        bytes.extend(data);
        assert!(decode(&bytes, Digest32::ZERO, 1000).is_none());
    }
}

/// Night review 2027-01-02: a row that was fresh when read is not served once
/// it has aged past the window, and a fresh one is.
#[test]
fn a_prior_row_past_its_window_is_not_served() {
    let band = Band::of(Phase::Decode, 1, 100).unwrap();
    let row = |saved_unix_s| Row {
        width: 1,
        band: band.id().0,
        samples: 1,
        observations: 1,
        mean_ns_per_token: 72,
        p99_gap_ns: None,
        saved_unix_s,
    };
    let snap = Snapshot {
        width: 1,
        band,
        observations: 1,
        samples: 1,
        mean_token_ns: 72,
        p99_gap_ns: 0,
        executor_ns: None,
        wait_ns: 0,
        record_ns: 0,
        handoff_ns: 0,
        checkpoint_ns: 0,
        advice: om_drive::hypercore::Advice::Collect,
        bound_operations: 0,
        slowdown: false,
        probe_qmv_twins: false,
    };
    let fresh = now();
    let prior = Prior(Arc::new(Rows::from([((1, band.id().0), row(fresh))])));
    assert_eq!(prior.matching(snap), Some(row(fresh)));
    let old = Prior(Arc::new(Rows::from([((1, band.id().0), row(fresh - TTL))])));
    assert_eq!(old.matching(snap), None);
}
