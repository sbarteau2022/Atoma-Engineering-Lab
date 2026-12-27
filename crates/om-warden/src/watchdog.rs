//! Out-of-band `std::thread` watchdog (zero Tokio requirement) that re-hashes
//! immutable startup targets, aggregates ticks into periodic `WatchdogSummary`
//! frames (no heartbeat firehose), and trips `CageState::Locked` on any drift.
//!
//! Provenance: written in this repository (2026-12-27).

use crate::cage::Warden;
use crate::log::WatchdogSummary;
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// One file/binary pinned at startup and verified on every watchdog tick.
#[derive(Clone, Debug)]
pub struct WatchdogTarget {
    pub label: String,
    pub path: PathBuf,
    pub expected_digest: Digest32,
}

impl WatchdogTarget {
    pub fn pin(label: impl Into<String>, path: PathBuf) -> Result<Self, String> {
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("watchdog pin failed for {}: {e}", path.display()))?;
        Ok(WatchdogTarget {
            label: label.into(),
            path,
            expected_digest: Digest32(Sha256::digest(&bytes).into()),
        })
    }
}

#[derive(Clone, Debug)]
pub struct WatchdogConfig {
    pub tick_interval: Duration,
    /// Number of ticks aggregated into a single `WatchdogSummary` audit frame.
    pub summary_every_ticks: u64,
    pub targets: Vec<WatchdogTarget>,
}

pub struct WatchdogHandle {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl WatchdogHandle {
    pub fn start(warden: Warden, config: WatchdogConfig) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let join = thread::spawn(move || {
            let mut window_start_seq = warden.current_seq();
            let mut ticks_total = 0u64;
            let mut ticks_clean = 0u64;
            let mut drift_count = 0u64;
            let mut max_tick_ms = 0u64;
            let flush_every = config.summary_every_ticks.max(1);

            while !stop_bg.load(Ordering::Acquire) {
                let t0 = Instant::now();
                let mut drift_reason: Option<String> = None;

                for target in &config.targets {
                    match std::fs::read(&target.path) {
                        Ok(bytes) => {
                            let actual = Digest32(Sha256::digest(&bytes).into());
                            if actual != target.expected_digest {
                                drift_reason = Some(format!(
                                    "watchdog drift on '{}' ({}): expected {}, actual {}",
                                    target.label,
                                    target.path.display(),
                                    target.expected_digest,
                                    actual
                                ));
                                break;
                            }
                        }
                        Err(e) => {
                            drift_reason = Some(format!(
                                "watchdog target '{}' unreadable ({}): {e}",
                                target.label,
                                target.path.display()
                            ));
                            break;
                        }
                    }
                }

                let elapsed_ms = t0.elapsed().as_millis() as u64;
                if elapsed_ms > max_tick_ms {
                    max_tick_ms = elapsed_ms;
                }
                ticks_total += 1;

                if let Some(reason) = drift_reason {
                    drift_count += 1;
                    let _ = warden.trigger_lockdown(reason);
                    let window_end_seq = warden.current_seq();
                    let _ = warden.append_watchdog_summary(WatchdogSummary {
                        window_start_seq,
                        window_end_seq,
                        ticks_total,
                        ticks_clean,
                        drift_count,
                        max_tick_ms,
                    });
                    break;
                } else {
                    ticks_clean += 1;
                }

                if ticks_total >= flush_every {
                    let window_end_seq = warden.current_seq();
                    let _ = warden.append_watchdog_summary(WatchdogSummary {
                        window_start_seq,
                        window_end_seq,
                        ticks_total,
                        ticks_clean,
                        drift_count,
                        max_tick_ms,
                    });
                    window_start_seq = window_end_seq;
                    ticks_total = 0;
                    ticks_clean = 0;
                    drift_count = 0;
                    max_tick_ms = 0;
                }

                thread::sleep(config.tick_interval);
            }

            if ticks_total > 0 {
                let window_end_seq = warden.current_seq();
                let _ = warden.append_watchdog_summary(WatchdogSummary {
                    window_start_seq,
                    window_end_seq,
                    ticks_total,
                    ticks_clean,
                    drift_count,
                    max_tick_ms,
                });
            }
        });

        WatchdogHandle {
            stop,
            join: Some(join),
        }
    }

    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for WatchdogHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
