//! The clock and the cancel flag of a real run, as an [`om_harness::RunControl`].
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! The loop reads no clock of its own; this is the clock it is handed. Time
//! is milliseconds since the control was made, by `std::time::Instant`
//! (monotonic). The cancel flag is cooperative and file-based, because the
//! workspace forbids `unsafe` and has no signal-handling dependency: the run
//! is cancelled when the file named at construction exists. `touch` it from
//! another terminal and the loop stops at its next reading.

use om_harness::{Reading, RunControl};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub struct WallClock {
    started: Instant,
    cancel_file: Option<PathBuf>,
}

impl WallClock {
    /// The clock starts here. The run is cancelled while `cancel_file`
    /// exists; with `None` it is never cancelled.
    pub fn new(cancel_file: Option<PathBuf>) -> WallClock {
        WallClock {
            started: Instant::now(),
            cancel_file,
        }
    }
}

impl RunControl for WallClock {
    fn read(&mut self) -> Reading {
        Reading {
            elapsed_millis: self.started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
            cancelled: self.cancel_file.as_ref().is_some_and(|p| p.exists()),
        }
    }

    fn pause(&mut self, millis: u64) {
        std::thread::sleep(Duration::from_millis(millis));
    }
}
