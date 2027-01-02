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
