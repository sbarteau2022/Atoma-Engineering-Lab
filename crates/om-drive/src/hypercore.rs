//! HyperCore's resident, observation-only execution graph. One graph per
//! attached driver. A decode shape leads to a pass band, then to the actual
//! operation -> variant bindings used by the recorder. Costs belong to the
//! whole step. Nothing here can select, compile or dispatch a kernel.
//! Provenance: written in this repository for AtomaIntelligence, 2026-12-31.

use crate::record::{PassRule, StepKernels};
use om_core::ir::KernelChoice;
use om_engine_ir::{ids::Phase, kernel::Band};
use om_intel::pressure::{alternative, Cost, Slowdown};
use om_ir::digest::Digest32;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};

const WIDTHS: usize = 8;
const OCTAVES: usize = 33;
const WINDOW: usize = 128;
const REFRESH: u64 = 16;
const STALE: u64 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    Collect,
    InspectWait,
    InspectRecord,
    InspectWriter,
    InspectCheckpoint,
    CompareWidth(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub width: u32,
    pub band: Band,
    pub observations: u64,
    pub samples: usize,
    pub mean_token_ns: u64,
    pub p99_gap_ns: u64,
    /// Last update interval, in ns per step. Handoff is inside record.
    /// Residual executor clock under overlap. Never added to wait.
    pub executor_ns: Option<u64>,
    pub wait_ns: u64,
    pub record_ns: u64,
    pub handoff_ns: u64,
    pub checkpoint_ns: u64,
    pub advice: Advice,
    pub bound_operations: usize,
    pub slowdown: bool,
    /// Eligibility for an offline A/B probe, never evidence of execution.
    pub probe_qmv_twins: bool,
}

#[derive(Default)]
struct Shared {
    latest: Mutex<Option<Snapshot>>,
    valid: AtomicBool,
    history: OnceLock<Box<[Mutex<Option<Snapshot>>]>>,
}
#[derive(Clone, Default)]
pub struct Watch(Arc<Shared>);
impl Watch {
    pub fn read(&self) -> Option<Snapshot> {
        let slot = self.0.latest.lock().unwrap_or_else(|p| p.into_inner());
        (*slot).filter(|_| self.0.valid.load(Ordering::Acquire))
    }
    /// Enable a bounded mirror for a background reader. No allocations in observe.
    pub fn track_routes(&self) {
        self.0
            .history
            .get_or_init(|| (0..WIDTHS * OCTAVES).map(|_| Mutex::new(None)).collect());
    }
    /// Includes inactive routes. Historical comparisons only, never live advice.
    pub fn history(&self) -> Vec<Snapshot> {
        self.0
            .history
            .get()
            .into_iter()
            .flat_map(|slots| slots.iter())
            .filter_map(|slot| *slot.lock().unwrap_or_else(|p| p.into_inner()))
            .collect()
    }
    fn invalidate(&self) {
        self.0.valid.store(false, Ordering::Release);
    }
    fn publish(&self, index: usize, value: Snapshot) {
        if let Some(slots) = self.0.history.get() {
            if let Ok(mut slot) = slots[index].try_lock() {
                *slot = Some(value);
            }
        }
        if let Ok(mut slot) = self.0.latest.try_lock() {
            *slot = Some(value);
            self.0.valid.store(true, Ordering::Release);
        } else {
            self.invalidate();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub width: u32,
    pub context: u32,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Sample {
    pub gap: u64,
    pub executor: Option<u64>,
    pub wait: u64,
    pub record: u64,
    pub handoff: u64,
    pub checkpoint: u64,
}

#[derive(Default)]
struct Node {
    visits: u64,
    last: u64,
    gaps: Vec<u64>,
    total: u128,
    summary: Option<Snapshot>,
    pressure: [u64; 4],
    readings: u64,
    exec_total: u128,
    exec_readings: u64,
    last_candidate: Option<u32>,
    detector: Slowdown,
}

impl Node {
    fn new() -> Self {
        Self {
            gaps: Vec::with_capacity(WINDOW),
            ..Self::default()
        }
    }
    fn push(&mut self, at: u64, s: Sample) {
        if at.saturating_sub(self.last) > STALE {
            self.gaps.clear();
            self.total = 0;
            self.visits = 0;
            self.summary = None;
            self.pressure = [0; 4];
            self.readings = 0;
            self.exec_total = 0;
            self.exec_readings = 0;
            self.last_candidate = None;
            self.detector = Slowdown::default();
        }
        self.last = at;
        self.readings += 1;
        if let Some(ns) = s.executor {
            self.exec_total += u128::from(ns);
            self.exec_readings += 1;
        }
        if self.gaps.len() < WINDOW {
            self.gaps.push(s.gap);
        } else {
            let old = std::mem::replace(&mut self.gaps[self.visits as usize % WINDOW], s.gap);
            self.total -= u128::from(old);
        }
        self.total += u128::from(s.gap);
        self.visits = self.visits.saturating_add(1);
        for (total, n) in self
            .pressure
            .iter_mut()
            .zip([s.wait, s.record, s.checkpoint, s.handoff])
        {
            *total = total.saturating_add(n);
        }
    }
    fn measure(&mut self, width: u32, band: Band, bound_operations: usize) -> Snapshot {
        let n = self.gaps.len();
        let mean_token_ns = (self.total / (n as u128 * u128::from(width))) as u64;
        let (mut p99_gap_ns, mut slowdown) = (0, false);
        if n == WINDOW {
            let mut ring = [0; WINDOW];
            let (head, tail) = self.gaps.split_at(self.visits as usize % WINDOW);
            ring[..tail.len()].copy_from_slice(tail);
            ring[tail.len()..].copy_from_slice(head);
            let (before, recent) = ring.split_at_mut(WINDOW - REFRESH as usize);
            let median = |v: &mut [u64]| *v.select_nth_unstable(v.len() / 2).1;
            slowdown = self.detector.update(median(before), median(recent));
            // Both selections only permute the samples. Reuse them for the exact tail.
            p99_gap_ns = *ring.select_nth_unstable((WINDOW - 1) * 99 / 100).1;
        }
        let mut advice = Advice::Collect;
        if n == WINDOW {
            let [wait, record, journal, handoff] = self.pressure;
            advice = if journal > wait.max(record) {
                Advice::InspectCheckpoint
            } else if record > wait && handoff > record / 2 {
                Advice::InspectWriter
            } else if record > wait {
                Advice::InspectRecord
            } else {
                Advice::InspectWait
            };
        }
        let divisor = self.readings;
        let executor_ns =
            (self.exec_readings == divisor).then(|| (self.exec_total / u128::from(divisor)) as u64);
        self.readings = 0;
        self.exec_total = 0;
        self.exec_readings = 0;
        let [wait_ns, record_ns, checkpoint_ns, handoff_ns] = self.pressure.map(|v| v / divisor);
        self.pressure = [0; 4];
        Snapshot {
            executor_ns,
            wait_ns,
            record_ns,
            checkpoint_ns,
            handoff_ns,
            width,
            band,
            observations: self.visits,
            samples: n,
            mean_token_ns,
            p99_gap_ns,
            advice,
            bound_operations,
            slowdown,
            probe_qmv_twins: false,
        }
    }
}

pub struct HyperCore {
    identity: Digest32,
    kernels: Option<StepKernels>,
    // Immutable shape -> band edges. Operation -> variant edges are the
    // attached KernelBinding. No graph construction on the step path.
    sites: Box<[Option<Band>]>,
    nodes: Box<[Node]>,
    tick: u64,
    previous: Option<usize>,
    settling: bool,
    transitions: u64,
    watch: Watch,
    pub(crate) metal_bits: Option<u32>,
}

impl HyperCore {
    pub(crate) fn new(identity: Digest32, kernels: Option<StepKernels>) -> Self {
        let sites = (0..WIDTHS * OCTAVES)
            .map(|i| {
                let width = (i % WIDTHS + 1) as u32;
                let octave = i / WIDTHS;
                // One representative of each context octave, including (2^31,u32::MAX].
                let context = 1u32.checked_shl(octave as u32).unwrap_or(u32::MAX);
                let rows = match kernels.as_ref().map(|k| k.rule) {
                    Some(PassRule::Rows { max }) if width > max => return None,
                    Some(PassRule::Rows { .. }) => width,
                    _ => 1,
                };
                let band = Band::of(Phase::Decode, rows, context).ok()?;
                if let Some(k) = &kernels {
                    k.binding.get(band.id())?;
                }
                Some(band)
            })
            .collect();
        Self {
            identity,
            sites,
            kernels,
            nodes: (0..WIDTHS * OCTAVES).map(|_| Node::new()).collect(),
            tick: 0,
            previous: None,
            settling: false,
            transitions: 0,
            watch: Watch::default(),
            metal_bits: None,
        }
    }
    pub fn identity(&self) -> Digest32 {
        self.identity
    }
    pub fn watch(&self) -> Watch {
        self.watch.clone()
    }
    pub fn transitions(&self) -> u64 {
        self.transitions
    }
    pub fn bindings(&self, band: Band) -> Option<&[KernelChoice]> {
        self.kernels.as_ref()?.binding.get(band.id())
    }
    pub fn routes(&self) -> impl Iterator<Item = Snapshot> + '_ {
        self.nodes
            .iter()
            .filter(|n| self.tick.saturating_sub(n.last) <= STALE)
            .filter_map(|n| n.summary)
    }
    fn site(&self, shape: Shape) -> Option<(usize, Band)> {
        let Shape { width, context } = shape;
        if width == 0 || width as usize > WIDTHS || context == 0 {
            return None;
        }
        let octave = (u32::BITS - (context - 1).leading_zeros()) as usize;
        let index = octave * WIDTHS + width as usize - 1;
        Some((index, self.sites[index]?))
    }

    /// Keep the last interior reading for the completed route. Never let
    /// a new request inherit its settling state, even at the same width.
    pub(crate) fn depart(&mut self, shape: Option<Shape>) {
        self.tick = self.tick.saturating_add(1);
        let old = self.previous.take();
        if old.is_none() || old != shape.and_then(|s| self.site(s)).map(|p| p.0) {
            self.watch.invalidate();
        }
    }

    pub(crate) fn observe(&mut self, shape: Option<Shape>, sample: Sample) {
        self.tick = self.tick.saturating_add(1);
        let Some((index, band)) = shape.and_then(|s| self.site(s)) else {
            self.previous = None;
            self.watch.invalidate();
            return;
        };
        // Exclude the two boundary samples seen in the M1 step ledger.
        // A missing prior timestamp also starts a fresh segment after idle.
        if self.previous.replace(index) != Some(index) || sample.gap == 0 {
            self.settling = true;
            self.transitions = self.transitions.saturating_add(1);
            self.nodes[index].last_candidate = None;
            self.nodes[index].detector = Slowdown::default();
            self.watch.invalidate();
            return;
        }
        if std::mem::take(&mut self.settling) {
            return;
        }
        let width = (index % WIDTHS + 1) as u32;
        let node = &mut self.nodes[index];
        node.push(self.tick, sample);
        if node.visits != 1 && !node.visits.is_multiple_of(REFRESH) {
            return;
        }
        let count = self.bindings(band).map_or(0, |ops| ops.len());
        let mut now = self.nodes[index].measure(width, band, count);
        if now.samples == WINDOW {
            // A tentative width needs two consecutive readings, at least
            // 5% lower wall cost/token, and no increase in the tail.
            let start = index / WIDTHS * WIDTHS;
            let cost = |s: Snapshot| Cost {
                width: s.width,
                ns_per_token: s.mean_token_ns,
                p99_gap_ns: s.p99_gap_ns,
            };
            let candidate = alternative(
                cost(now),
                self.nodes[start..start + WIDTHS]
                    .iter()
                    .filter(|n| self.tick.saturating_sub(n.last) <= STALE)
                    .filter_map(|n| n.summary)
                    .filter(|s| s.samples == WINDOW && !s.slowdown)
                    .map(cost),
            );
            let node = &mut self.nodes[index];
            if let Some(w) = candidate.filter(|_| candidate == node.last_candidate) {
                now.advice = Advice::CompareWidth(w);
            }
            node.last_candidate = candidate;
        }
        now.probe_qmv_twins = now.slowdown
            && now.advice == Advice::InspectWait
            && matches!(
                (self.metal_bits, width),
                (Some(4), 2 | 3 | 4 | 8) | (Some(8), 8)
            )
            && self.bindings(band).is_some_and(|ops| {
                ops.iter()
                    .any(|op| op.variant == om_engine_ir::kernel::KernelVariant::RtQmvRows.id())
            });
        self.nodes[index].summary = Some(now);
        self.watch.publish(index, now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(core: &mut HyperCore, width: u32, context: u32, gap: u64, count: usize) {
        for _ in 0..count {
            core.observe(
                Some(Shape { width, context }),
                Sample {
                    gap,
                    wait: gap,
                    ..Sample::default()
                },
            );
        }
    }
    #[test]
    fn whole_path_history_is_bounded_local_and_expires() {
        let mut c = HyperCore::new(Digest32([1; 32]), None);
        feed(&mut c, 4, 700, 400, 130);
        feed(&mut c, 8, 900, 960, 130);
        assert_eq!(c.watch.read().unwrap().advice, Advice::InspectWait);
        feed(&mut c, 8, 900, 960, 16);
        assert_eq!(c.watch.read().unwrap().advice, Advice::CompareWidth(4));
        feed(&mut c, 8, 1025, 960, 146);
        assert_eq!(c.watch.read().unwrap().advice, Advice::InspectWait);
        feed(&mut c, 9, 900, 4, 1);
        assert!(c.watch.read().is_none());
        for _ in 0..=STALE {
            c.observe(None, Sample::default());
        }
        assert_eq!(c.routes().count(), 0);
        // An expired node starts again from its first sample.
        feed(&mut c, 8, 900, 960, 3);
        let s = c.watch.read().unwrap();
        assert_eq!((s.samples, s.observations), (1, 1));
        feed(&mut c, 8, 900, 960, 143);
        assert_eq!(c.watch.read().unwrap().advice, Advice::InspectWait);
        assert_eq!(c.watch.read().unwrap().samples, WINDOW);
    }

    #[test]
    fn the_two_samples_at_a_boundary_are_left_out_and_a_short_window_has_no_p99() {
        let mut c = HyperCore::new(Digest32([1; 32]), None);
        for gap in [999, 5000, 100] {
            c.observe(
                Some(Shape {
                    width: 2,
                    context: 900,
                }),
                Sample {
                    gap,
                    ..Sample::default()
                },
            );
        }
        let s = c.watch.read().unwrap();
        assert_eq!((s.samples, s.mean_token_ns, s.p99_gap_ns), (1, 50, 0));
    }

    #[test]
    fn writer_pressure_and_wait_are_separate_and_a_short_spike_is_not_a_switch() {
        let mut c = HyperCore::new(Digest32([1; 32]), None);
        for _ in 0..130 {
            c.observe(
                Some(Shape {
                    width: 8,
                    context: 900,
                }),
                Sample {
                    gap: 100,
                    wait: 10,
                    record: 80,
                    handoff: 60,
                    checkpoint: 8,
                    executor: Some(7),
                },
            );
        }
        let snapshot = c.watch.read().unwrap();
        assert_eq!(snapshot.advice, Advice::InspectWriter);
        assert_eq!(snapshot.handoff_ns, 60);
        assert_eq!(snapshot.executor_ns, Some(7));
        feed(&mut c, 8, 900, 10000, 1);
        feed(&mut c, 8, 900, 100, 15);
        assert!(!c.watch.read().unwrap().slowdown);
        feed(&mut c, 8, 900, 140, 32);
        let s = c.watch.read().unwrap();
        assert!(s.slowdown && !s.probe_qmv_twins);
        feed(&mut c, 8, 900, 100, 16);
        assert!(!c.watch.read().unwrap().slowdown);
    }

    #[test]
    fn suggest_a_twin_experiment_only_for_a_bound_supported_shape() {
        use om_core::ir::{NotReportedReason, Reported};
        use om_engine_ir::kernel::{KernelVariant, Operation};
        let band = Band::of(Phase::Decode, 4, 900).unwrap();
        let kernels = StepKernels {
            binding: om_core::KernelBinding::new(vec![(
                band.id(),
                vec![KernelChoice {
                    operation: Operation::Linear.id(),
                    variant: KernelVariant::RtQmvRows.id(),
                    bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
                }],
            )])
            .unwrap(),
            rule: PassRule::Rows { max: 8 },
        };
        for bits in [None, Some(4), Some(8)] {
            let mut c = HyperCore::new(Digest32([0; 32]), Some(kernels.clone()));
            c.metal_bits = bits;
            feed(&mut c, 4, 900, 100, 130);
            // Steady timing nominates nothing.
            assert!(!c.watch.read().unwrap().probe_qmv_twins);
            feed(&mut c, 4, 900, 130, 32);
            assert_eq!(c.watch.read().unwrap().probe_qmv_twins, bits == Some(4));
            feed(&mut c, 4, 1025, 130, 2);
            assert!(c.watch.read().is_none());
        }
        // A slowdown that the recorder explains is not a kernel question.
        let mut c = HyperCore::new(Digest32([0; 32]), Some(kernels));
        c.metal_bits = Some(4);
        for (gap, count) in [(100, 130), (130, 32)] {
            for _ in 0..count {
                c.observe(
                    Some(Shape {
                        width: 4,
                        context: 900,
                    }),
                    Sample {
                        gap,
                        wait: 1,
                        record: gap,
                        ..Sample::default()
                    },
                );
            }
        }
        let s = c.watch.read().unwrap();
        assert!(s.slowdown && s.advice == Advice::InspectRecord && !s.probe_qmv_twins);
    }
}

#[cfg(test)]
#[path = "../tests/unit/hypercore_cost.rs"]
mod cost_tests;
