//! Cases the crate audit found (ONE_MIND 3.3.2).
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

mod common;
use common::*;
use om_regulator::ir::regulator::{Mode, ThrottleRule};
use om_regulator::replay;

#[test]
fn a_log_that_gave_frames_away_is_not_replayed() {
    let mut run = random_run(policy(Mode::Shadow, ThrottleRule::StrainedBand), 7, 60);
    assert!(replay(&run.log).is_ok());
    assert!(!run.log.take_frames().is_empty());
    let text = replay(&run.log).unwrap_err().to_string();
    assert!(text.contains("is not whole"), "{text}");
}
