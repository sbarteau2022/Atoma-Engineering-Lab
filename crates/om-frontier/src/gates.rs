//! Gates: run through the harness's fail-closed process executor (C89 a),
//! read a metric, compare with the baseline (C90 a, C91).
//!
//! Provenance: written in this repository for packet PH-3 against rules C88
//! to C91 of `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`. Ruled here for
//! packet PH-3:
//! - a gate is a program and its arguments, never `bash -c` text; it runs in
//!   the directory named, with only the environment the caller gives, and
//!   what it leaves running is ended with it (a supervised executor);
//! - only `Exited(0)` can pass; a program that cannot be started is
//!   `NotRun`, a metric gate whose output has no `<metric>=<number>` line is
//!   `NoMetric`, both a fail (fail closed);
//! - a gate runs `repeats` times every time it is read: it passes when every
//!   run passes and the mean value is at least `min`; its value is the mean;
//!   its noise is max − min of the values (0 for one run);
//! - a holdout gate is left out of what a model is shown (the report of a
//!   plan, an order and its contract, the lessons of a redesign) and out of
//!   the completion test, and it decides merges like any other gate (C90 a: a
//!   holdout failure vetoes a merge). Its name, program and values are left
//!   out. That one decided can still be told: a lesson whose order was rolled
//!   back though no shown gate regressed leaves no other cause;
//! - regression after a merge: a gate that passed in the reference and fails
//!   now, or a metric that fell by more than the baseline's noise (strictly),
//!   a missing value counting as minus infinity (C91).

use crate::codec::{refuse, sha};
use crate::types::{Gate, GateEnd, GateReading};
use om_harness::ir::harness::{Budget, Command, Ended};
use om_harness::{Executor, ProcessConfig, ProcessExecutor};
use om_ir::OmError;
use std::path::{Component, Path, PathBuf};

/// Most stdout bytes kept from one gate run; a gate that passes it ends
/// `OutputLimit`, a fail.
pub const GATE_OUTPUT_LIMIT: u64 = 1 << 20;

/// Runs gates. The production runner is [`ProcessGates`]; a test may give
/// another, and the log records what any runner returned.
pub trait GateRunner {
    fn run(&mut self, gate: &Gate, dir: &Path) -> Result<GateReading, OmError>;
}

/// Runs each gate as a process with a fixed environment.
pub struct ProcessGates {
    /// The whole environment of every gate process; nothing is inherited.
    pub env: Vec<(Vec<u8>, Vec<u8>)>,
}

/// The value of the last stdout line `<metric>=<number>`, if any.
pub fn metric_value(output: &[u8], metric: &[u8]) -> Option<f64> {
    let mut found = None;
    for line in output.split(|b| *b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.len() > metric.len() && line.starts_with(metric) && line[metric.len()] == b'=' {
            let v = std::str::from_utf8(&line[metric.len() + 1..])
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok());
            if let Some(x) = v.filter(|x| x.is_finite()) {
                found = Some(x);
            }
        }
    }
    found
}

fn one_run(env: &[(Vec<u8>, Vec<u8>)], gate: &Gate, dir: &Path) -> (GateEnd, Vec<u8>) {
    let abs = match dir.canonicalize() {
        Ok(p) => p,
        Err(_) => return (GateEnd::NotRun, Vec::new()),
    };
    let exec = match ProcessExecutor::new(ProcessConfig {
        working_dir: abs,
        env: env.to_vec(),
        max_output_bytes: GATE_OUTPUT_LIMIT,
    })
    .and_then(ProcessExecutor::supervised)
    {
        Ok(e) => e,
        Err(_) => return (GateEnd::NotRun, Vec::new()),
    };
    let cmd = Command {
        program: gate.program.clone(),
        args: gate.args.clone(),
    };
    let budget = Budget {
        wall_millis: gate.timeout_millis,
    };
    match exec.execute(&cmd, &budget) {
        Err(_) => (GateEnd::NotRun, Vec::new()),
        Ok(x) => {
            let end = match x.ended {
                Ended::Exited(c) => GateEnd::Exited(c),
                Ended::Signaled => GateEnd::Signaled,
                Ended::TimedOut => GateEnd::TimedOut,
                Ended::OutputLimit => GateEnd::OutputLimit,
                Ended::ToolReturned | Ended::ToolFailed => GateEnd::NotRun,
            };
            (end, x.output)
        }
    }
}

impl GateRunner for ProcessGates {
    fn run(&mut self, gate: &Gate, dir: &Path) -> Result<GateReading, OmError> {
        let runs = gate.repeats.max(1);
        let mut values = Vec::new();
        let mut all_ok = true;
        let mut last_end = GateEnd::NotRun;
        let mut last_out = Vec::new();
        for _ in 0..runs {
            let (mut end, out) = one_run(&self.env, gate, dir);
            if let (GateEnd::Exited(0), Some(m)) = (end, &gate.metric) {
                match metric_value(&out, m) {
                    Some(v) => values.push(v),
                    None => end = GateEnd::NoMetric,
                }
            }
            if end != GateEnd::Exited(0) {
                all_ok = false;
            }
            last_end = end;
            last_out = out;
        }
        Ok(reading_from(gate, all_ok, &values, last_end, &last_out))
    }
}

/// A reading from the runs of one gate (public so a test runner can build
/// readings by the same rule).
pub fn reading_from(
    gate: &Gate,
    all_ok: bool,
    values: &[f64],
    end: GateEnd,
    output: &[u8],
) -> GateReading {
    let (value, noise) = if gate.metric.is_some() && !values.is_empty() && all_ok {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        (Some(mean), hi - lo)
    } else {
        (None, 0.0)
    };
    let passed = all_ok
        && match (&gate.metric, gate.min) {
            (None, _) => true,
            (Some(_), None) => value.is_some(),
            (Some(_), Some(m)) => value.is_some_and(|v| v >= m),
        };
    GateReading {
        name: gate.name.clone(),
        holdout: gate.holdout,
        passed,
        value,
        noise,
        output: sha(output),
        ended: end,
    }
}

/// Whether every visible gate passed (the completion test, C92).
pub fn visible_pass(readings: &[GateReading]) -> bool {
    readings.iter().filter(|r| !r.holdout).all(|r| r.passed)
}

/// The readings a model may be shown: the holdouts are left out (C90 a).
pub fn visible(readings: &[GateReading]) -> Vec<GateReading> {
    readings.iter().filter(|r| !r.holdout).cloned().collect()
}

/// The first regression of `now` against `reference`, holdouts included,
/// with metric noise from `baseline` (C91). `None` when nothing regressed.
/// The text names the gate and its values, so it is for the log and the
/// owner; a model gets the text of the [`visible`] readings alone.
///
/// Limit: the reference is the last reading that was kept, so a metric may
/// fall by up to the noise at every merge, and over many merges by far more
/// than the noise.
pub fn regressed(
    reference: &[GateReading],
    now: &[GateReading],
    baseline: &[GateReading],
) -> Option<String> {
    for r in reference {
        let name = String::from_utf8_lossy(&r.name).to_string();
        let Some(n) = now.iter().find(|x| x.name == r.name) else {
            return Some(format!("gate {name} has no reading"));
        };
        if r.passed && !n.passed {
            return Some(format!("gate {name} went from pass to fail"));
        }
        if let Some(old) = r.value {
            let noise = baseline
                .iter()
                .find(|b| b.name == r.name)
                .map(|b| b.noise)
                .unwrap_or(0.0);
            let new = n.value.unwrap_or(f64::NEG_INFINITY);
            if old - new > noise {
                return Some(format!(
                    "gate {name} metric fell from {old} to {new}, noise {noise}"
                ));
            }
        }
    }
    None
}

/// A gate name or an order id: 1 to 64 bytes of `[A-Za-z0-9_-]`.
pub(crate) fn plain_name(name: &[u8]) -> bool {
    (1..=64).contains(&name.len())
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

/// Checks of a gate list (C88): names valid and unique, a time limit on every
/// gate, a `min` only beside a metric, no program or argument naming a path in
/// `scope`, and at least one visible gate when `need_visible`. A word is read
/// as a path from `target`, in any spelling; a path written inside a longer
/// word, such as a line of shell, is not seen.
pub fn check_gates(
    gates: &[Gate],
    scope: &[Vec<u8>],
    target: &Path,
    need_visible: bool,
) -> Result<(), String> {
    let root = std::path::absolute(target).map_err(|e| format!("the target's path: {e}"))?;
    // The target and a word may each be written through a link.
    let real = |p: &Path| std::fs::canonicalize(p).ok();
    let roots = [Some(normal(&root)), real(&root)];
    let mut seen: Vec<&[u8]> = Vec::new();
    for g in gates {
        if !plain_name(&g.name) {
            return Err(format!(
                "gate name `{}` is not 1..=64 bytes of [A-Za-z0-9_-]",
                String::from_utf8_lossy(&g.name)
            ));
        }
        if seen.contains(&g.name.as_slice()) {
            return Err(format!(
                "gate name `{}` appears twice",
                String::from_utf8_lossy(&g.name)
            ));
        }
        seen.push(&g.name);
        if g.timeout_millis == 0 {
            return Err(format!(
                "gate `{}` has no time limit",
                String::from_utf8_lossy(&g.name)
            ));
        }
        if g.min.is_some() && g.metric.is_none() {
            return Err(format!(
                "gate `{}` has a min and no metric",
                String::from_utf8_lossy(&g.name)
            ));
        }
        for word in std::iter::once(&g.program).chain(g.args.iter()) {
            let w = String::from_utf8_lossy(word);
            let named = normal(&root.join(&*w));
            let spellings = [real(&named), Some(named)];
            let changeable = spellings.iter().flatten().any(|named| {
                roots.iter().flatten().any(|root| {
                    named.strip_prefix(root).is_ok_and(|inside| {
                        crate::tree::path_allowed(&inside.to_string_lossy(), scope)
                    })
                })
            });
            if changeable {
                return Err(format!(
                    "gate `{}` runs `{w}`, which the builders may change",
                    String::from_utf8_lossy(&g.name)
                ));
            }
        }
    }
    if need_visible && !gates.iter().any(|g| !g.holdout) {
        return Err("no gate is visible: at least one gate must not be a holdout".into());
    }
    Ok(())
}

/// `path` with its `.` and `..` parts worked out from the text alone.
fn normal(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// Refuse a reading list whose names are not the gates' names in order.
pub fn check_readings(gates: &[Gate], readings: &[GateReading]) -> Result<(), OmError> {
    if gates.len() != readings.len() || gates.iter().zip(readings).any(|(g, r)| g.name != r.name) {
        return Err(refuse(
            "a gate runner returned readings that are not the gates",
            "names",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(name: &str) -> Gate {
        Gate {
            name: name.into(),
            program: b"true".to_vec(),
            args: Vec::new(),
            metric: None,
            min: None,
            repeats: 1,
            holdout: false,
            timeout_millis: 1,
        }
    }

    #[test]
    fn a_metric_is_the_last_finite_number_of_its_own_line() {
        for (out, want) in [
            ("m=1", Some(1.0)),
            ("m=1\nm= 2 \r\n", Some(2.0)),
            ("m=1\nm=inf\nm=x", Some(1.0)),
            ("m", None),
            ("mm=1", None),
            ("x=1", None),
            ("m:1", None),
        ] {
            assert_eq!(metric_value(out.as_bytes(), b"m"), want, "{out:?}");
        }
    }

    #[test]
    fn a_reading_is_the_mean_and_the_spread_of_runs_that_all_passed() {
        let read = |metric: bool, min: Option<f64>, ok: bool, values: &[f64]| {
            let mut g = gate("g");
            g.metric = metric.then(|| b"m".to_vec());
            g.min = min;
            let r = reading_from(&g, ok, values, GateEnd::Exited(0), b"");
            (r.passed, r.value, r.noise)
        };
        assert_eq!(read(true, None, true, &[1.0, 4.0]), (true, Some(2.5), 3.0));
        assert_eq!(read(true, None, false, &[1.0]), (false, None, 0.0));
        assert_eq!(read(true, None, true, &[]), (false, None, 0.0));
        assert_eq!(read(false, None, true, &[1.0]), (true, None, 0.0));
        assert_eq!(read(false, None, false, &[]), (false, None, 0.0));
        assert_eq!(read(true, Some(2.0), true, &[2.0]), (true, Some(2.0), 0.0));
        assert_eq!(read(true, Some(2.0), true, &[1.0]), (false, Some(1.0), 0.0));
    }

    #[test]
    fn a_fall_within_the_baselines_noise_is_no_regression() {
        let read = |name: &str, value: f64, noise: f64| {
            let mut r = reading_from(&gate(name), true, &[], GateEnd::Exited(0), b"");
            r.value = Some(value);
            r.noise = noise;
            r
        };
        let reference = [read("b", 5.0, 9.0)];
        let baseline = [read("a", 0.0, 9.0), read("b", 0.0, 1.0)];
        let fell = |to: f64| regressed(&reference, &[read("b", to, 9.0)], &baseline).is_some();
        assert!(!fell(4.0));
        assert!(fell(3.5));
        assert!(regressed(&reference, &[], &baseline)
            .unwrap()
            .contains("no reading"));
    }

    #[test]
    fn a_gate_list_is_checked_gate_by_gate() {
        let t = Path::new("/nonexistent");
        let check = |gates: &[Gate], need: bool| {
            check_gates(gates, &[b"src".to_vec()], t, need)
                .err()
                .unwrap_or_default()
        };
        let one = |g: Gate| check(&[g], false);
        assert_eq!(one(gate("A-b_1")), "");
        assert_eq!(one(gate(&"a".repeat(64))), "");
        for bad in ["", "a b", "a.b", &"a".repeat(65)] {
            assert!(one(gate(bad)).contains("is not 1..=64"), "{bad:?}");
        }
        assert!(check(&[gate("a"), gate("a")], false).contains("twice"));
        let mut g = gate("a");
        g.min = Some(1.0);
        assert!(one(g.clone()).contains("min and no metric"));
        g.metric = Some(b"m".to_vec());
        assert_eq!(one(g), "");
        let mut held = gate("a");
        held.holdout = true;
        assert!(check(&[held.clone()], true).contains("visible"));
        assert_eq!(check(&[held], false), "");
        assert_eq!(check(&[gate("a")], true), "");
    }

    #[test]
    fn readings_are_the_gates_by_name_and_number() {
        let read = |n: &str| reading_from(&gate(n), true, &[], GateEnd::Exited(0), b"");
        let gates = [gate("a"), gate("b")];
        assert!(check_readings(&gates, &[read("a"), read("b")]).is_ok());
        assert!(check_readings(&gates, &[read("a")]).is_err());
        assert!(check_readings(&gates, &[read("b"), read("a")]).is_err());
        assert!(check_readings(&gates[..1], &[read("a"), read("b")]).is_err());
    }
}
