//! The order of a transcript's requests.
//!
//! Provenance: written in this repository (packet SEAL, 2026-12-24).

use om_task::run::requests;

#[test]
fn requests_are_in_the_order_of_their_numbers_past_999() {
    let dir = std::env::temp_dir().join(format!("om-task-requests-{}", std::process::id()));
    let at = dir.join("transcript");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&at).unwrap();
    let name = |n: usize| at.join(format!("{n:03}-request.json"));
    for n in 1..=1002 {
        std::fs::write(name(n), "").unwrap();
    }
    std::fs::write(at.join("001-response.body"), "").unwrap();
    let want: Vec<_> = (1..=1002).map(name).collect();
    assert_eq!(requests(&dir).unwrap(), want);
    std::fs::remove_file(name(7)).unwrap();
    let e = requests(&dir).unwrap_err().to_string();
    assert!(e.contains("missing") && e.contains("number=7"), "{e}");
    std::fs::write(at.join("7-request.json"), "").unwrap();
    let e = requests(&dir).unwrap_err().to_string();
    assert!(e.contains("has no number"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
