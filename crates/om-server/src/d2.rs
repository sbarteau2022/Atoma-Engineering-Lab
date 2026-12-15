//! `om-server d2 verify` (ONE_MIND.md §8.4.2, packet P6-06).
//!
//! Provenance: written in this repository (packet P6-06, ONE_MIND.md §8.4.2).
//! No source file is carried.
//!
//! Reads the committed vector file `scripts/verify/d2_vectors.txt` and runs
//! the four modules on it. One line of output per gate. A missing file, a
//! file whose digest is not [`VECTORS_SHA256`], any gate over its bound and
//! a fixed-point replay whose digest is not [`REPLAY_SHA256`] are failures.
//! This command trains nothing and measures no quality.
//!
//! Two kinds of claim, kept apart:
//! - the gates compare the f64 reference paths with the vectors to a stated
//!   bound. Those paths call the platform's `cos`, `sin`, `asin`, `exp` and
//!   `ln`, whose last bit differs between machines, so they are bounded and
//!   never claimed bit-exact;
//! - the replay drives only the Q32.31 paths, which use integer arithmetic
//!   and exact IEEE operations, and hashes their raw results. That digest is
//!   one value on every machine.

use om_ir::memory::{Fingerprint, PredictorVersion, Record};
use om_ir::regulator::Q32_31;
use om_ir::substrate::Substrate;
use om_torus::clock::Clock;
use om_torus::hold::Hold;
use om_torus::kernel::{kernel_value, phi, Kernel};
use om_torus::ledger::{Ledger, LedgerQ};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Absolute error each gate must stay under. The check script's K1 bound is
/// `1e-12` relative to `2^n`; these lines are the kernel itself, so `1e-9`
/// absolute is the stated bound for every gate here.
pub const BOUND: f64 = 1e-9;

/// SHA-256 of `scripts/verify/d2_vectors.txt`. The check script writes that
/// file without the platform's math library (60-digit decimal arithmetic,
/// rounded once), so it has these bytes on every machine. [`verify`] refuses
/// any other file.
pub const VECTORS_SHA256: &str = "d1cc5d3df88fe4fd9be7cd76643128a084d3cbe7a1595f0400df857d03e540a3";

/// SHA-256 of the fixed-point replay of that file ([`replay_lines`]). A
/// machine that prints another value has drifted in a Q32.31 path.
pub const REPLAY_SHA256: &str = "dfa52bb82a7cf350dd071f3084153ba71d2c9e377412804d703089e498d0532c";

/// Named in the error when either digest is not the committed one. Not a
/// hole id: nothing is unbuilt, a pinned value has moved.
pub const PARITY_TAG: &str = "D2-PARITY";

/// One gate. `worst` is the largest absolute error on its lines.
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub name: &'static str,
    pub worst: f64,
    pub lines: usize,
    pub passed: bool,
}

/// The four gates and the fixed-point replay. `Err` is a missing file, a
/// file that is not the committed one, or a line the script did not write.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub gates: Vec<Gate>,
    /// SHA-256 of [`replay_lines`] on the text.
    pub replay: String,
    /// Lines the replay hashed.
    pub replay_lines: usize,
    /// The digest the replay must equal. [`verify`] sets [`REPLAY_SHA256`];
    /// [`verify_text`] on text that is not the committed file sets none.
    pub replay_pin: Option<&'static str>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.gates.iter().all(|g| g.passed) && self.replay_holds()
    }

    /// No pin, or the replay equals it.
    pub fn replay_holds(&self) -> bool {
        self.replay_pin.is_none_or(|pin| pin == self.replay)
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        for g in &self.gates {
            let mark = if g.passed { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "[{mark}] {}: worst {:.3e} over {} line(s) (bound {BOUND:.0e})\n",
                g.name, g.worst, g.lines
            ));
        }
        match self.replay_pin {
            Some(pin) if pin == self.replay => out.push_str(&format!(
                "[PASS] REPLAY: fixed-point digest {} over {} line(s) equals the committed one\n",
                self.replay, self.replay_lines
            )),
            Some(pin) => out.push_str(&format!(
                "[FAIL] REPLAY: fixed-point digest {} over {} line(s), committed {pin} ({PARITY_TAG}: a Q32.31 path gives other bits on this machine or in this build)\n",
                self.replay, self.replay_lines
            )),
            None => out.push_str(&format!(
                "[NONE] REPLAY: fixed-point digest {} over {} line(s), no committed digest for this text\n",
                self.replay, self.replay_lines
            )),
        }
        out
    }
}

type KernelFn = fn(u32, f64) -> f64;
type ClockOffsetFn = fn(f64, f64, f64, f64, u32) -> Result<f64, String>;
type ClockWidthFn = fn(f64, f64, f64, f64) -> Result<f64, String>;
type LedgerFn = fn(f64, f64, f64, f64, f64, f64, u32) -> Result<f64, String>;
type HoldFn = fn(f64, f64, f64, u32) -> Result<Option<f64>, String>;

/// What the production command calls. Tests plant a fault by replacing one.
#[derive(Clone, Copy)]
pub struct Ops {
    pub kernel: KernelFn,
    pub clock_offset: ClockOffsetFn,
    pub clock_width: ClockWidthFn,
    pub ledger: LedgerFn,
    pub hold: HoldFn,
}

impl Default for Ops {
    fn default() -> Self {
        Self {
            kernel: kernel_value,
            clock_offset,
            clock_width,
            ledger: ledger_final,
            hold: hold_amplitude,
        }
    }
}

/// Run the file. A missing file is an error and no gate is reported. So is
/// a file whose digest is not [`VECTORS_SHA256`]: a gate figure against
/// other vectors would not be comparable with any other machine's.
pub fn verify(path: &Path, ops: Ops) -> Result<Report, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let digest = sha256_hex(&bytes);
    if digest != VECTORS_SHA256 {
        return Err(format!(
            "{PARITY_TAG}: {} has digest {digest}, the committed vector file has {VECTORS_SHA256}. \
             Restore scripts/verify/d2_vectors.txt, or if the vectors were changed on purpose run \
             scripts/verify/toroidal_math_check.py --vectors and pin both digests in crates/om-server/src/d2.rs",
            path.display()
        ));
    }
    let text = String::from_utf8(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut report = verify_text(&text, ops)?;
    report.replay_pin = Some(REPLAY_SHA256);
    Ok(report)
}

pub fn verify_text(text: &str, ops: Ops) -> Result<Report, String> {
    let mut k1 = Acc::new("K1");
    let mut clk = Acc::new("CLK");
    let mut led = Acc::new("LED");
    let mut hld = Acc::new("HLD");
    let mut any = false;
    let mut kernel_run: Option<(
        Kernel,
        om_torus::kernel::Running,
        om_torus::kernel::RunningQ,
    )> = None;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        any = true;
        let mut w = line.split_whitespace();
        let kind = w.next().ok_or_else(|| format!("line {}: empty", n + 1))?;
        match kind {
            "K1" => {
                let degree = hex_u32(need(&mut w, n, "n")?)?;
                let delta = hex_f64(need(&mut w, n, "delta")?)?;
                let want = hex_f64(need(&mut w, n, "kernel")?)?;
                let direct = (ops.kernel)(degree, delta);
                let feature = dot(&phi(degree, 0.0), &phi(degree, delta));
                // Two notes, not `a.max(b)`: `f64::max` returns the other
                // operand when one is NaN, which would hide a NaN result.
                k1.note((direct - want).abs());
                k1.note((feature - want).abs());
                k1.line();
            }
            "CLK" => {
                let step = hex_f64(need(&mut w, n, "step")?)?;
                let coupling = hex_f64(need(&mut w, n, "K")?)?;
                let detune = hex_f64(need(&mut w, n, "D")?)?;
                let sigma = hex_f64(need(&mut w, n, "sigma")?)?;
                let steps = hex_u32(need(&mut w, n, "steps")?)?;
                let offset = hex_f64(need(&mut w, n, "offset")?)?;
                let width = hex_f64(need(&mut w, n, "width")?)?;
                let got = (ops.clock_offset)(step, coupling, detune, sigma, steps)?;
                let hover = (ops.clock_width)(step, coupling, detune, sigma)?;
                clk.note((got - offset).abs());
                clk.note((hover - width).abs());
                clk.line();
            }
            "LED" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let drive = hex_f64(need(&mut w, n, "c")?)?;
                let threshold = hex_f64(need(&mut w, n, "threshold")?)?;
                let octave = hex_f64(need(&mut w, n, "U")?)?;
                let gain = hex_f64(need(&mut w, n, "g")?)?;
                let amplitude = hex_f64(need(&mut w, n, "amplitude")?)?;
                let turns = hex_u32(need(&mut w, n, "turns")?)?;
                let want = hex_f64(need(&mut w, n, "final")?)?;
                let got = (ops.ledger)(rho, drive, threshold, octave, gain, amplitude, turns)?;
                led.note((got - want).abs());
                led.line();
            }
            "HLD" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let dt = hex_u32(need(&mut w, n, "dt")?)?;
                let present = hex_u32(need(&mut w, n, "present")?)?;
                let want = hex_f64(need(&mut w, n, "amplitude")?)?;
                let got = (ops.hold)(rho, theta, a0, dt)?;
                match (present, got) {
                    (1, Some(a)) => hld.note((a - want).abs()),
                    (0, None) => hld.note(0.0),
                    (1, None) | (0, Some(_)) => hld.note(f64::INFINITY),
                    _ => return Err(format!("line {}: present is 0 or 1", n + 1)),
                }
                hld.line();
            }
            "KRUN" => {
                let degree = hex_u32(need(&mut w, n, "n")?)?;
                let eps = hex_f64(need(&mut w, n, "eps")?)?;
                let leak = hex_f64(need(&mut w, n, "leak")?)?;
                let phase = hex_f64(need(&mut w, n, "phase")?)?;
                let weight = hex_f64(need(&mut w, n, "weight")?)?;
                let value = hex_f64(need(&mut w, n, "value")?)?;
                let query = hex_f64(need(&mut w, n, "query")?)?;
                let want = hex_f64(need(&mut w, n, "readout")?)?;
                let q_bound = hex_f64(need(&mut w, n, "q bound")?)?;
                let fresh = match &kernel_run {
                    Some((k, _, _)) => k.degree() != degree || k.floor() != eps || k.leak() != leak,
                    None => true,
                };
                if fresh {
                    let k = Kernel::new(degree, eps, leak).map_err(|e| format!("kernel: {e:?}"))?;
                    kernel_run = Some((k, k.start(), k.start_q()));
                }
                let (k, state, state_q) = kernel_run.as_mut().expect("run");
                state
                    .push(*k, weight, phase, value)
                    .map_err(|e| format!("kernel: {e:?}"))?;
                state_q
                    .push(*k, weight, phase, value)
                    .map_err(|e| format!("kernel: {e:?}"))?;
                let got = state
                    .readout(*k, query)
                    .map_err(|e| format!("kernel: {e:?}"))?;
                let got_q = state_q
                    .readout(*k, query)
                    .map_err(|e| format!("kernel: {e:?}"))?;
                k1.note((got - want).abs());
                if (got_q - want).abs() > q_bound {
                    k1.note(f64::INFINITY);
                }
                k1.line();
            }
            "CSL" => {
                let step = hex_f64(need(&mut w, n, "step")?)?;
                let coupling = hex_f64(need(&mut w, n, "K")?)?;
                let detune = hex_f64(need(&mut w, n, "D")?)?;
                let sigma = hex_f64(need(&mut w, n, "sigma")?)?;
                let steps = hex_u32(need(&mut w, n, "steps")?)?;
                let kick_from = hex_u32(need(&mut w, n, "kick from")?)?;
                let kick_to = hex_u32(need(&mut w, n, "kick to")?)?;
                let kick = hex_f64(need(&mut w, n, "kick")?)?;
                let want_slips = hex_u32(need(&mut w, n, "slips")?)?;
                let want_at = hex_u32(need(&mut w, n, "position")?)?;
                let want_slow = hex_f64(need(&mut w, n, "slow step")?)?;
                let (slips, at, slow0) = clock_lock_slip(
                    step,
                    coupling,
                    detune,
                    sigma,
                    steps,
                    (kick_from, kick_to, kick),
                )?;
                let slip_ok =
                    slips == u64::from(want_slips) && (want_slips == 0 || at == u64::from(want_at));
                let slow_ok = (slow0 - want_slow).abs() <= BOUND;
                if slip_ok && slow_ok {
                    clk.note((slow0 - want_slow).abs());
                } else {
                    clk.note(f64::INFINITY);
                }
                clk.line();
            }
            "LXN" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let drive = hex_f64(need(&mut w, n, "c")?)?;
                let threshold = hex_f64(need(&mut w, n, "threshold")?)?;
                let octave = hex_f64(need(&mut w, n, "U")?)?;
                let gain = hex_f64(need(&mut w, n, "g")?)?;
                let amplitude = hex_f64(need(&mut w, n, "amplitude")?)?;
                let turns = hex_u32(need(&mut w, n, "turns")?)?;
                let want = hex_f64(need(&mut w, n, "final")?)?;
                let want_cross = hex_u32(need(&mut w, n, "crossings")?)?;
                let (got, crossings) =
                    ledger_cross(rho, drive, threshold, octave, gain, amplitude, turns)?;
                led.note((got - want).abs());
                if crossings != u64::from(want_cross) {
                    led.note(f64::INFINITY);
                }
                led.line();
            }
            "HRC" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let recall_at = hex_u32(need(&mut w, n, "recall")?)?;
                let surprise = hex_f64(need(&mut w, n, "s")?)?;
                let query_at = hex_u32(need(&mut w, n, "query")?)?;
                let want = hex_f64(need(&mut w, n, "amplitude")?)?;
                let got = hold_recall(rho, theta, a0, recall_at, surprise, query_at)?;
                hld.note((got - want).abs());
                hld.line();
            }
            "HMM" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                hld.note(if hold_mismatch(rho, theta, a0)? {
                    0.0
                } else {
                    f64::INFINITY
                });
                hld.line();
            }
            "HRM" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let fresh = hex_f64(need(&mut w, n, "remeasured")?)?;
                let got = hold_remeasure(rho, theta, a0, fresh)?;
                hld.note((got - fresh).abs());
                hld.line();
            }
            other => return Err(format!("line {}: unknown gate {other}", n + 1)),
        }
    }
    if !any {
        return Err(format!("{} has no vector lines", "vectors"));
    }
    let lines = replay_lines(text)?;
    Ok(Report {
        gates: vec![k1.finish(), clk.finish(), led.finish(), hld.finish()],
        replay: sha256_hex(lines.join("\n").as_bytes()),
        replay_lines: lines.len(),
        replay_pin: None,
    })
}

/// The fixed-point replay. One line per vector line that has a Q32.31 path,
/// holding the raw results of that path and nothing from an f64 reference
/// path: the running kernel's readout, the clock's offset, windings and slip
/// counts, the ledger's raw amplitude, its f64 view and its crossings, the
/// hold's amplitude, the eager and lazy leak oracles and a sweep. The clock
/// line also records a state started at zero and one started at the step,
/// which are the other two Q32.31 constructors. A refusal is written by
/// name. A `K1` line gives a degree and an angle; its replay is the Q32.31
/// readout at that angle over two keys half a turn apart
/// ([`kernel_replay`]). The text of these lines is the same on every machine.
pub fn replay_lines(text: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut run: Option<(Kernel, om_torus::kernel::RunningQ)> = None;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut w = line.split_whitespace();
        let kind = w.next().ok_or_else(|| format!("line {}: empty", n + 1))?;
        let body = match kind {
            "K1" => {
                let degree = hex_u32(need(&mut w, n, "n")?)?;
                let delta = hex_f64(need(&mut w, n, "delta")?)?;
                kernel_replay(degree, delta)
            }
            "KRUN" => {
                let degree = hex_u32(need(&mut w, n, "n")?)?;
                let eps = hex_f64(need(&mut w, n, "eps")?)?;
                let leak = hex_f64(need(&mut w, n, "leak")?)?;
                let phase = hex_f64(need(&mut w, n, "phase")?)?;
                let weight = hex_f64(need(&mut w, n, "weight")?)?;
                let value = hex_f64(need(&mut w, n, "value")?)?;
                let query = hex_f64(need(&mut w, n, "query")?)?;
                let fresh = match &run {
                    Some((k, _)) => k.degree() != degree || k.floor() != eps || k.leak() != leak,
                    None => true,
                };
                if fresh {
                    let k = Kernel::new(degree, eps, leak).map_err(|e| format!("kernel: {e:?}"))?;
                    run = Some((k, k.start_q()));
                }
                let (k, state) = run.as_mut().expect("run");
                match state
                    .push(*k, weight, phase, value)
                    .and_then(|()| state.readout(*k, query))
                {
                    Ok(readout) => bits(readout),
                    Err(refusal) => format!("refused {refusal:?}"),
                }
            }
            "CLK" => {
                let step = hex_f64(need(&mut w, n, "step")?)?;
                let coupling = hex_f64(need(&mut w, n, "K")?)?;
                let detune = hex_f64(need(&mut w, n, "D")?)?;
                let sigma = hex_f64(need(&mut w, n, "sigma")?)?;
                let steps = hex_u32(need(&mut w, n, "steps")?)?;
                clock_replay(step, coupling, detune, sigma, steps, (0, 0, 0.0))
            }
            "CSL" => {
                let step = hex_f64(need(&mut w, n, "step")?)?;
                let coupling = hex_f64(need(&mut w, n, "K")?)?;
                let detune = hex_f64(need(&mut w, n, "D")?)?;
                let sigma = hex_f64(need(&mut w, n, "sigma")?)?;
                let steps = hex_u32(need(&mut w, n, "steps")?)?;
                let kick_from = hex_u32(need(&mut w, n, "kick from")?)?;
                let kick_to = hex_u32(need(&mut w, n, "kick to")?)?;
                let kick = hex_f64(need(&mut w, n, "kick")?)?;
                clock_replay(
                    step,
                    coupling,
                    detune,
                    sigma,
                    steps,
                    (kick_from, kick_to, kick),
                )
            }
            "LED" | "LXN" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let drive = hex_f64(need(&mut w, n, "c")?)?;
                let threshold = hex_f64(need(&mut w, n, "threshold")?)?;
                let octave = hex_f64(need(&mut w, n, "U")?)?;
                let gain = hex_f64(need(&mut w, n, "g")?)?;
                let amplitude = hex_f64(need(&mut w, n, "amplitude")?)?;
                let turns = hex_u32(need(&mut w, n, "turns")?)?;
                ledger_replay(rho, drive, threshold, octave, gain, amplitude, turns)
            }
            "HLD" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let dt = hex_u32(need(&mut w, n, "dt")?)?;
                let tail = hold_q_tail(rho, theta, a0, u64::from(dt));
                match hold_amplitude(rho, theta, a0, dt) {
                    Ok(Some(a)) => format!("{} {tail}", bits(a)),
                    Ok(None) => format!("forgotten {tail}"),
                    Err(refusal) => format!("refused {refusal}"),
                }
            }
            "HRC" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let recall_at = hex_u32(need(&mut w, n, "recall")?)?;
                let surprise = hex_f64(need(&mut w, n, "s")?)?;
                let query_at = hex_u32(need(&mut w, n, "query")?)?;
                let tail = hold_q_tail(rho, theta, a0, u64::from(query_at));
                match hold_recall(rho, theta, a0, recall_at, surprise, query_at) {
                    Ok(a) => format!("{} {tail}", bits(a)),
                    Err(refusal) => format!("refused {refusal}"),
                }
            }
            "HMM" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let tail = hold_q_tail(rho, theta, a0, 4);
                match hold_mismatch(rho, theta, a0) {
                    Ok(refused) => format!("mismatch_refused {refused} {tail}"),
                    Err(refusal) => format!("refused {refusal}"),
                }
            }
            "HRM" => {
                let rho = hex_f64(need(&mut w, n, "rho")?)?;
                let theta = hex_f64(need(&mut w, n, "theta")?)?;
                let a0 = hex_f64(need(&mut w, n, "a0")?)?;
                let fresh = hex_f64(need(&mut w, n, "remeasured")?)?;
                let tail = hold_q_tail(rho, theta, a0, 4);
                match hold_remeasure(rho, theta, a0, fresh) {
                    Ok(a) => format!("{} {tail}", bits(a)),
                    Err(refusal) => format!("refused {refusal}"),
                }
            }
            other => return Err(format!("line {}: unknown gate {other}", n + 1)),
        };
        out.push(format!("{kind} {body}"));
    }
    if out.is_empty() {
        return Err("vectors have no line with a fixed-point path".into());
    }
    Ok(out)
}

/// Floor of the replay's two-key kernel: `2^-20`, exact in Q32.31.
const REPLAY_FLOOR: f64 = 1.0 / 1_048_576.0;

/// Q32.31 readout at `delta` over a key of value 1 at phase 0 and a key of
/// value 0 at phase `π`: `k(δ) / (k(δ) + k(δ − π))` with the floor in both.
/// It runs the fixed-point sine, cosine, product and quotient at every
/// degree and angle in the file.
fn kernel_replay(degree: u32, delta: f64) -> String {
    let run = || -> Result<f64, om_torus::kernel::Refuse> {
        let kernel = Kernel::new(degree, REPLAY_FLOOR, 0.0)?;
        let mut state = kernel.start_q();
        state.push(kernel, 1.0, 0.0, 1.0)?;
        state.push(kernel, 1.0, std::f64::consts::PI, 0.0)?;
        state.readout(kernel, delta)
    };
    match run() {
        Ok(readout) => bits(readout),
        Err(refusal) => format!("refused {refusal:?}"),
    }
}

fn bits(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

/// The Q32.31 clock from its locked offset: offset bits, both windings, the
/// two slip counts, the first lock slip's position and the first slow step.
fn clock_replay(
    step: f64,
    coupling: f64,
    detune: f64,
    sigma: f64,
    steps: u32,
    kick: (u32, u32, f64),
) -> String {
    let (kick_from, kick_to, kick) = kick;
    let run = || -> Result<String, om_torus::clock::Refuse> {
        let clock = Clock::new(step, coupling, detune, sigma)?;
        let mut state = clock.start_locked_q()?;
        let mut first = 0u64;
        let mut slow0 = 0.0;
        for i in 0..steps {
            let kick_now = if (kick_from..kick_to).contains(&i) {
                kick
            } else {
                0.0
            };
            let event = state.advance(clock, kick_now)?;
            if i == 0 {
                slow0 = event.slow_step();
            }
            if event.lock_slipped() && state.lock_slips() == 1 {
                first = event.position();
            }
        }
        // The other two exported Q32.31 constructors. `start_q` is the zero
        // state; `start_at_q` quantizes the step, whose bits came from the
        // vector file. Neither result is a platform libm value.
        let zero = clock.start_q();
        let placed = clock.start_at_q(step)?;
        Ok(format!(
            "{} {} {} {} {} {} {} {} {}",
            bits(state.offset()?),
            state.wind_fast(),
            state.wind_slow(),
            state.slips(),
            state.lock_slips(),
            first,
            bits(slow0),
            bits(zero.offset()?),
            bits(placed.offset()?)
        ))
    };
    run().unwrap_or_else(|refusal| format!("refused {refusal:?}"))
}

/// The Q32.31 balance: raw amplitude and crossings.
fn ledger_replay(
    rho: f64,
    drive: f64,
    threshold: f64,
    octave: f64,
    gain: f64,
    amplitude: f64,
    turns: u32,
) -> String {
    let run = || -> Result<String, om_torus::ledger::Refuse> {
        let mut ledger = LedgerQ::new(rho, drive, threshold, octave, amplitude)?;
        for _ in 0..turns {
            ledger.step(gain)?;
        }
        Ok(format!(
            "{:016x} {} {}",
            ledger.raw().0,
            ledger.crossings(),
            bits(ledger.amplitude())
        ))
    };
    run().unwrap_or_else(|refusal| format!("refused {refusal:?}"))
}

/// Eager oracle, lazy oracle, and how many records [`Hold::sweep`] drops.
/// The amplitude is a pinned vector double, quantized with the same rounding
/// as `om_fixed::from_f64`. Any refusal from [`Hold::new`], [`Record::new`],
/// or [`Hold::insert`] is returned by name instead of becoming `"0"`.
fn hold_q_tail(rho: f64, theta: f64, amplitude: f64, steps: u64) -> String {
    let mut hold = match Hold::new(rho, theta) {
        Ok(hold) => hold,
        Err(refusal) => return format!("refused {refusal}"),
    };
    let record = match Record::new(Fingerprint([9u8; 32]), amplitude, PredictorVersion(1), 0) {
        Ok(record) => record,
        Err(refusal) => return format!("refused {refusal}"),
    };
    if let Err(refusal) = hold.insert(record) {
        return format!("refused {refusal}");
    }
    let q = q32_of(amplitude);
    let eager = hold.leak_eager(q, steps);
    let lazy = hold.leak_lazy(q, steps);
    let swept = hold.sweep(steps);
    format!("{:016x} {:016x} {swept}", eager.0, lazy.0)
}

/// `om_fixed::from_f64` for a finite value inside the Q32.31 range: round
/// half away from zero. The replay does not take a dependency on `om-fixed`;
/// the arguments here are pinned doubles, not platform libm results.
fn q32_of(v: f64) -> Q32_31 {
    let scaled = (v * 2_147_483_648.0).round();
    if scaled >= i64::MAX as f64 {
        Q32_31(i64::MAX)
    } else if scaled <= i64::MIN as f64 {
        Q32_31(i64::MIN)
    } else {
        Q32_31(scaled as i64)
    }
}

/// Receipt text: the commit the process could see, the machine, and each gate.
pub fn receipt(report: &Report, machine: &Substrate, commit: &str, vectors_sha256: &str) -> String {
    let mut out = String::new();
    out.push_str("om-server d2 verify\n");
    out.push_str(&format!("commit: {commit}\n"));
    out.push_str(&format!("vectors: {vectors_sha256}\n"));
    out.push_str(&format!("replay: {}\n", report.replay));
    out.push_str(&format!(
        "machine: os={} arch={} cpu={}\n",
        machine.os.name(),
        machine.arch.name(),
        machine.cpu_name.as_deref().unwrap_or("not-reported")
    ));
    out.push_str(&report.render());
    out.push_str(if report.passed() {
        "ALL GATES PASS\n"
    } else {
        "GATES FAILED\n"
    });
    out
}

pub fn machine_dir(machine: &Substrate) -> String {
    format!("{}-{}", machine.os.name(), machine.arch.name())
}

/// `git rev-parse HEAD` in `dir`, or `unavailable` when git cannot answer.
pub fn git_commit(dir: &Path) -> String {
    Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unavailable".into())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let dig = Sha256::digest(bytes);
    dig.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn write_receipt(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn default_receipt(machine: &Substrate) -> PathBuf {
    PathBuf::from("evidence/d2-attention")
        .join(machine_dir(machine))
        .join("d2-verify.txt")
}

fn clock_lock_slip(
    step: f64,
    coupling: f64,
    detune: f64,
    sigma: f64,
    steps: u32,
    kick: (u32, u32, f64),
) -> Result<(u64, u64, f64), String> {
    let (kick_from, kick_to, kick) = kick;
    let clock = Clock::new(step, coupling, detune, sigma).map_err(|e| format!("clock: {e:?}"))?;
    let mut state = clock.start_locked().map_err(|e| format!("clock: {e:?}"))?;
    let mut first = 0u64;
    let mut slow0 = 0.0;
    for i in 0..steps {
        let kick_now = if (kick_from..kick_to).contains(&i) {
            kick
        } else {
            0.0
        };
        let event = state
            .advance(clock, kick_now)
            .map_err(|e| format!("clock: {e:?}"))?;
        if i == 0 {
            slow0 = event.slow_step();
        }
        if event.lock_slipped() && state.lock_slips() == 1 {
            first = event.position();
        }
    }
    Ok((state.lock_slips(), first, slow0))
}

fn ledger_cross(
    rho: f64,
    drive: f64,
    threshold: f64,
    octave: f64,
    gain: f64,
    amplitude: f64,
    turns: u32,
) -> Result<(f64, u64), String> {
    let mut ledger = Ledger::new(rho, drive, threshold, octave, amplitude)
        .map_err(|e| format!("ledger: {e:?}"))?;
    for _ in 0..turns {
        ledger.step(gain).map_err(|e| format!("ledger: {e:?}"))?;
    }
    Ok((ledger.amplitude(), ledger.crossings()))
}

fn hold_recall(
    rho: f64,
    theta: f64,
    a0: f64,
    recall_at: u32,
    surprise: f64,
    query_at: u32,
) -> Result<f64, String> {
    let mut hold = Hold::new(rho, theta).map_err(|e| format!("hold: {e}"))?;
    let id = Fingerprint([2u8; 32]);
    let version = PredictorVersion(1);
    let record = Record::new(id, a0, version, 0).map_err(|e| format!("hold: {e}"))?;
    hold.insert(record).map_err(|e| format!("hold: {e}"))?;
    hold.recall(id, version, u64::from(recall_at), surprise)
        .map_err(|e| format!("hold: {e}"))?
        .ok_or("hold: recall dropped the record")?;
    hold.query(id, version, u64::from(query_at))
        .map_err(|e| format!("hold: {e}"))?
        .ok_or("hold: query dropped the record".into())
}

fn hold_mismatch(rho: f64, theta: f64, a0: f64) -> Result<bool, String> {
    let mut hold = Hold::new(rho, theta).map_err(|e| format!("hold: {e}"))?;
    let id = Fingerprint([3u8; 32]);
    hold.insert(Record::new(id, a0, PredictorVersion(1), 0).map_err(|e| format!("hold: {e}"))?)
        .map_err(|e| format!("hold: {e}"))?;
    Ok(hold
        .query(id, PredictorVersion(2), 0)
        .map(|v| v.is_none())
        .unwrap_or(true))
}

fn hold_remeasure(rho: f64, theta: f64, a0: f64, fresh: f64) -> Result<f64, String> {
    let mut hold = Hold::new(rho, theta).map_err(|e| format!("hold: {e}"))?;
    let id = Fingerprint([4u8; 32]);
    hold.insert(Record::new(id, a0, PredictorVersion(1), 0).map_err(|e| format!("hold: {e}"))?)
        .map_err(|e| format!("hold: {e}"))?;
    hold.remeasure(
        Record::new(id, fresh, PredictorVersion(2), 0).map_err(|e| format!("hold: {e}"))?,
    )
    .map_err(|e| format!("hold: {e}"))?;
    hold.query(id, PredictorVersion(2), 0)
        .map_err(|e| format!("hold: {e}"))?
        .ok_or("hold: remeasure was not readable".into())
}

fn clock_offset(
    step: f64,
    coupling: f64,
    detune: f64,
    sigma: f64,
    steps: u32,
) -> Result<f64, String> {
    let clock = Clock::new(step, coupling, detune, sigma).map_err(|e| format!("clock: {e:?}"))?;
    let mut state = clock.start_locked().map_err(|e| format!("clock: {e:?}"))?;
    for _ in 0..steps {
        let event = state
            .advance(clock, 0.0)
            .map_err(|e| format!("clock: {e:?}"))?;
        if event.slipped() {
            return Err(format!(
                "clock: slip at position {} (fast step {})",
                event.position(),
                event.fast_step()
            ));
        }
    }
    Ok(state.offset())
}

fn clock_width(step: f64, coupling: f64, detune: f64, sigma: f64) -> Result<f64, String> {
    let clock = Clock::new(step, coupling, detune, sigma).map_err(|e| format!("clock: {e:?}"))?;
    clock.hover_width().map_err(|e| format!("clock: {e:?}"))
}

fn ledger_final(
    rho: f64,
    drive: f64,
    threshold: f64,
    octave: f64,
    gain: f64,
    amplitude: f64,
    turns: u32,
) -> Result<f64, String> {
    let mut ledger = Ledger::new(rho, drive, threshold, octave, amplitude)
        .map_err(|e| format!("ledger: {e:?}"))?;
    for _ in 0..turns {
        ledger.step(gain).map_err(|e| format!("ledger: {e:?}"))?;
    }
    Ok(ledger.amplitude())
}

fn hold_amplitude(rho: f64, theta: f64, a0: f64, dt: u32) -> Result<Option<f64>, String> {
    let mut hold = Hold::new(rho, theta).map_err(|e| format!("hold: {e:?}"))?;
    let record = Record::new(Fingerprint([1u8; 32]), a0, PredictorVersion(1), 0)
        .map_err(|e| format!("hold: {e}"))?;
    hold.insert(record).map_err(|e| format!("hold: {e}"))?;
    hold.query(Fingerprint([1u8; 32]), PredictorVersion(1), u64::from(dt))
        .map_err(|e| format!("hold: {e}"))
}

struct Acc {
    name: &'static str,
    worst: f64,
    lines: usize,
}

impl Acc {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            worst: 0.0,
            lines: 0,
        }
    }

    /// A NaN error is kept, not skipped: every comparison with NaN is false,
    /// so `err > worst` alone would leave a kernel that returns NaN at zero
    /// error. Once NaN, `worst` stays NaN and `finish` fails the gate.
    fn note(&mut self, err: f64) {
        if err.is_nan() || err > self.worst {
            self.worst = err;
        }
    }

    fn line(&mut self) {
        self.lines += 1;
    }

    fn finish(self) -> Gate {
        Gate {
            name: self.name,
            worst: self.worst,
            lines: self.lines,
            passed: self.lines > 0 && self.worst <= BOUND,
        }
    }
}

fn need<'a>(
    w: &mut impl Iterator<Item = &'a str>,
    n: usize,
    what: &str,
) -> Result<&'a str, String> {
    w.next()
        .ok_or_else(|| format!("line {}: missing {what}", n + 1))
}

fn hex_f64(s: &str) -> Result<f64, String> {
    let bits = u64::from_str_radix(s, 16).map_err(|_| format!("not hex f64: {s}"))?;
    if s.len() != 16 {
        return Err(format!("f64 hex wants 16 digits: {s}"));
    }
    Ok(f64::from_bits(bits))
}

fn hex_u32(s: &str) -> Result<u32, String> {
    u32::from_str_radix(s, 16).map_err(|_| format!("not hex u32: {s}"))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> String {
        // One line of each gate, written the way the script writes them.
        // K1 at Δ = 0 is 2^n. n = 1 → 2.
        let mut s = String::new();
        s.push_str(&format!("K1 {:08x} {} {}\n", 1, hx(0.0), hx(2.0)));
        let coupling: f64 = 0.16;
        let sigma: f64 = 0.05;
        let r = 1.0 - (coupling * coupling).sqrt();
        let width = sigma / (1.0 - r * r).sqrt();
        s.push_str(&format!(
            "CLK {} {} {} {} {:08x} {} {}\n",
            hx(0.2),
            hx(coupling),
            hx(0.0),
            hx(sigma),
            8u32,
            hx(0.0),
            hx(width)
        ));
        s.push_str(&format!(
            "LED {} {} {} {} {} {} {:08x} {}\n",
            hx(0.1),
            hx(0.02),
            hx(10.0),
            hx(1.0),
            hx(1.0),
            hx(1.0),
            4u32,
            hx(ledger_final(0.1, 0.02, 10.0, 1.0, 1.0, 1.0, 4).unwrap())
        ));
        let a = 1.0 * 0.95f64.powi(4);
        s.push_str(&format!(
            "HLD {} {} {} {:08x} 01 {}\n",
            hx(0.05),
            hx(0.01),
            hx(1.0),
            4u32,
            hx(a)
        ));
        s
    }

    fn hx(x: f64) -> String {
        format!("{:016x}", x.to_bits())
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let err = verify(
            Path::new("/tmp/om-server-d2-no-such-vectors.txt"),
            Ops::default(),
        )
        .unwrap_err();
        assert!(
            err.contains("No such file") || err.contains("not found") || err.contains("os error"),
            "{err}"
        );
    }

    #[test]
    fn the_four_gates_pass_on_the_script_shape() {
        let report = verify_text(&sample(), Ops::default()).unwrap();
        assert!(report.passed(), "{}", report.render());
        assert_eq!(report.gates.len(), 4);
    }

    fn committed() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/verify/d2_vectors.txt")
    }

    #[test]
    fn the_committed_vectors_pass_with_both_digests() {
        let report = verify(&committed(), Ops::default()).unwrap();
        assert_eq!(report.replay_pin, Some(REPLAY_SHA256));
        assert_eq!(report.replay, REPLAY_SHA256, "{}", report.render());
        assert!(report.passed(), "{}", report.render());
        assert!(report.render().contains("[PASS] REPLAY"));
    }

    #[test]
    fn a_vector_file_with_one_changed_byte_is_refused_by_name() {
        let mut bytes = fs::read(committed()).unwrap();
        let at = bytes.iter().rposition(|b| b.is_ascii_hexdigit()).unwrap();
        bytes[at] = if bytes[at] == b'0' { b'1' } else { b'0' };
        let dir = std::env::temp_dir().join(format!("om-d2-drift-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("d2_vectors.txt");
        fs::write(&path, &bytes).unwrap();
        let err = verify(&path, Ops::default()).unwrap_err();
        fs::remove_dir_all(&dir).unwrap();
        assert!(err.contains(PARITY_TAG), "{err}");
        assert!(err.contains(VECTORS_SHA256), "{err}");
    }

    #[test]
    fn a_replay_that_differs_from_its_pin_fails_the_report() {
        let text = fs::read_to_string(committed()).unwrap();
        let mut report = verify_text(&text, Ops::default()).unwrap();
        assert!(report.passed(), "no pin: the gates decide");
        report.replay_pin = Some(REPLAY_SHA256);
        assert!(report.passed());
        report.replay.replace_range(0..1, "z");
        assert!(!report.passed());
        assert!(report.render().contains("[FAIL] REPLAY"));
        assert!(report.render().contains(PARITY_TAG));
    }

    /// One changed input bit in each kind of line moves the replay digest,
    /// so the digest covers every fixed-point path the file drives.
    #[test]
    fn the_replay_digest_moves_with_every_kind_of_line() {
        let text = fs::read_to_string(committed()).unwrap();
        let base = replay_lines(&text).unwrap();
        for kind in [
            "K1", "KRUN", "CLK", "CSL", "LED", "LXN", "HLD", "HRC", "HRM",
        ] {
            let mut done = false;
            let changed: Vec<String> = text
                .lines()
                .map(|line| {
                    let mut words: Vec<String> =
                        line.split_whitespace().map(str::to_string).collect();
                    if !done && words.first().map(String::as_str) == Some(kind) {
                        done = true;
                        // The first 16-digit field is an f64 input: flip a
                        // bit of its mantissa well above the Q32.31 step.
                        // `HRM` reads at step 0, where only the remeasured
                        // amplitude (its last field) reaches the result.
                        let at = if kind == "HRM" {
                            words.len() - 1
                        } else {
                            words.iter().position(|w| w.len() == 16).unwrap()
                        };
                        let bits = u64::from_str_radix(&words[at], 16).unwrap() ^ (1 << 40);
                        words[at] = format!("{bits:016x}");
                    }
                    words.join(" ")
                })
                .collect();
            assert!(done, "no {kind} line in the committed file");
            let moved = replay_lines(&changed.join("\n")).unwrap();
            assert!(moved != base, "{kind}: the replay did not move");
        }
    }

    #[test]
    fn the_replay_is_the_same_text_twice() {
        let text = fs::read_to_string(committed()).unwrap();
        assert_eq!(replay_lines(&text).unwrap(), replay_lines(&text).unwrap());
        assert_eq!(
            sha256_hex(replay_lines(&text).unwrap().join("\n").as_bytes()),
            REPLAY_SHA256
        );
    }

    #[test]
    fn mutant_kernel_returning_nan_is_caught() {
        let ops = Ops {
            kernel: |_, _| f64::NAN,
            ..Ops::default()
        };
        let report = verify_text(&sample(), ops).unwrap();
        let k1 = report.gates.iter().find(|g| g.name == "K1").unwrap();
        assert!(k1.worst.is_nan(), "worst {}", k1.worst);
        assert!(!k1.passed, "a kernel that returns NaN passed");
        assert!(!report.passed());

        let mut acc = Acc::new("X");
        acc.line();
        acc.note(1e-12);
        acc.note(f64::NAN);
        acc.note(1e-13);
        assert!(!acc.finish().passed);
    }

    #[test]
    fn mutant_kernel_sign_flip_is_caught() {
        let ops = Ops {
            kernel: |n, d| -kernel_value(n, d),
            ..Ops::default()
        };
        let report = verify_text(&sample(), ops).unwrap();
        let k1 = report.gates.iter().find(|g| g.name == "K1").unwrap();
        assert!(!k1.passed, "kernel sign flip worst {}", k1.worst);
        assert!(report.gates.iter().any(|g| g.name == "CLK" && g.passed));
    }

    #[test]
    fn mutant_clock_doubled_width_is_caught() {
        let ops = Ops {
            clock_width: |step, k, d, s| clock_width(step, k, d, s).map(|w| w * 2.0),
            ..Ops::default()
        };
        let report = verify_text(&sample(), ops).unwrap();
        let g = report.gates.iter().find(|g| g.name == "CLK").unwrap();
        assert!(!g.passed, "clock doubled width worst {}", g.worst);
    }

    #[test]
    fn mutant_ledger_added_drive_is_caught() {
        let ops = Ops {
            ledger: |rho, c, t, u, g, a, n| ledger_final(rho, c, t, u, g, a, n).map(|x| x + 1.0),
            ..Ops::default()
        };
        let report = verify_text(&sample(), ops).unwrap();
        let g = report.gates.iter().find(|g| g.name == "LED").unwrap();
        assert!(!g.passed, "ledger added drive worst {}", g.worst);
    }

    #[test]
    fn mutant_hold_skipped_leak_is_caught() {
        let ops = Ops {
            hold: |_rho, _theta, a0, _dt| Ok(Some(a0)),
            ..Ops::default()
        };
        let report = verify_text(&sample(), ops).unwrap();
        let g = report.gates.iter().find(|g| g.name == "HLD").unwrap();
        assert!(!g.passed, "hold skipped leak worst {}", g.worst);
    }

    /// The replay drives every exported Q32.31 entry the four modules have
    /// besides the ones already on the K1 and KRUN lines (`start_q`, `push`,
    /// `readout`). A dropped call fails this, which is the regression for
    /// the entries part 3's replay never reached.
    #[test]
    fn the_replay_reaches_the_other_exported_q32_entries() {
        let clock = Clock::new(0.2, 0.16, 0.0, 0.05).unwrap();
        let body = clock_replay(0.2, 0.16, 0.0, 0.05, 32, (0, 0, 0.0));
        let zero = bits(clock.start_q().offset().unwrap());
        let placed = bits(clock.start_at_q(0.2).unwrap().offset().unwrap());
        assert!(
            body.ends_with(&format!("{zero} {placed}")),
            "start_q / start_at_q missing from the clock replay: {body}"
        );
        let mut ledger = LedgerQ::new(0.1, 0.02, 10.0, 1.0, 1.0).unwrap();
        for _ in 0..40 {
            ledger.step(1.0).unwrap();
        }
        let led = ledger_replay(0.1, 0.02, 10.0, 1.0, 1.0, 1.0, 40);
        assert!(
            led.ends_with(&bits(ledger.amplitude())),
            "LedgerQ::amplitude missing from the ledger replay: {led}"
        );
        let mut hold = Hold::new(0.05, 0.01).unwrap();
        hold.insert(Record::new(Fingerprint([9u8; 32]), 0.02, PredictorVersion(1), 0).unwrap())
            .unwrap();
        let dropped = hold.sweep(40);
        assert!(dropped > 0, "the fixture no longer exercises sweep");
        let q = q32_of(0.02);
        let oracle = Hold::new(0.05, 0.01).unwrap();
        let tail = format!(
            "{:016x} {:016x} {dropped}",
            oracle.leak_eager(q, 40).0,
            oracle.leak_lazy(q, 40).0
        );
        let text = fs::read_to_string(committed()).unwrap();
        let lines = replay_lines(&text).unwrap();
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with("HLD ") && line.ends_with(&tail)),
            "leak oracles or sweep missing from the hold replay"
        );
        assert!(lines.iter().any(|line| line == &format!("CLK {body}")));
        assert!(lines
            .iter()
            .any(|line| { line.starts_with("LED ") && line.ends_with(&bits(ledger.amplitude())) }));
    }

    #[test]
    fn hold_q_tail_reports_a_refusal_as_a_refusal() {
        let bad_hold = hold_q_tail(1.0, 0.01, 1.0, 10);
        assert!(bad_hold.starts_with("refused "), "{bad_hold}");
        assert!(bad_hold.contains("leak"), "{bad_hold}");

        let bad_record = hold_q_tail(0.05, 0.01, -1.0, 10);
        assert!(bad_record.starts_with("refused "), "{bad_record}");
        assert!(bad_record.contains("amplitude"), "{bad_record}");

        let overflow = hold_q_tail(0.05, 0.01, 5_000_000_000.0, 10);
        assert!(overflow.starts_with("refused "), "{overflow}");
        assert!(overflow.contains("overflow"), "{overflow}");
    }
}
