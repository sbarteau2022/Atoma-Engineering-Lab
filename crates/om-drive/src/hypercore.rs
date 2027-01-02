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
use std::sync::{Arc, Mutex};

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

#[derive(Clone, Default)]
pub struct Watch(Arc<Mutex<Option<Snapshot>>>);
impl Watch {
    pub fn read(&self) -> Option<Snapshot> {
        *self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
    fn publish(&self, value: Option<Snapshot>) {
        // A slow reader may miss a snapshot. Never stall the engine for it.
        if let Ok(mut slot) = self.0.try_lock() {
            *slot = value;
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
            self.gaps[self.visits as usize % WINDOW] = s.gap;
        }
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
        let mut ordered = [0; WINDOW];
        ordered[..n].copy_from_slice(&self.gaps);
        ordered[..n].sort_unstable();
        let mean_token_ns = (self.gaps.iter().map(|v| u128::from(*v)).sum::<u128>()
            / n as u128
            / u128::from(width)) as u64;
        // Same empirical quantile as om-report. Never label a short window p99.
        let p99_gap_ns = if n == WINDOW {
            ordered[(WINDOW - 1) * 99 / 100]
        } else {
            0
        };
        let mut slowdown = false;
        if n == WINDOW {
            // Ring order begins at the next slot to overwrite.
            let mut ring = [0; WINDOW];
            for (i, x) in ring.iter_mut().enumerate() {
                *x = self.gaps[(self.visits as usize + i) % WINDOW];
            }
            let (before, recent) = ring.split_at_mut(WINDOW - REFRESH as usize);
            before.sort_unstable();
            recent.sort_unstable();
            slowdown = self
                .detector
                .update(before[before.len() / 2], recent[recent.len() / 2]);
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

    pub(crate) fn observe(&mut self, shape: Option<Shape>, sample: Sample) {
        self.tick = self.tick.saturating_add(1);
        let Some((index, band)) = shape.and_then(|s| self.site(s)) else {
            self.previous = None;
            self.watch.publish(None);
            return;
        };
        // Exclude the two boundary samples seen in the M1 step ledger.
        // A missing prior timestamp also starts a fresh segment after idle.
        if self.previous.replace(index) != Some(index) || sample.gap == 0 {
            self.settling = true;
            self.transitions = self.transitions.saturating_add(1);
            self.nodes[index].last_candidate = None;
            self.nodes[index].detector = Slowdown::default();
            self.watch.publish(None);
            return;
        }
        if std::mem::take(&mut self.settling) {
            return;
        }
        let width = (index % WIDTHS + 1) as u32;
        let count = self.bindings(band).map_or(0, |ops| ops.len());
        let node = &mut self.nodes[index];
        node.push(self.tick, sample);
        if node.visits != 1 && !node.visits.is_multiple_of(REFRESH) {
            return;
        }
        let mut now = node.measure(width, band, count);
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
        self.watch.publish(Some(now));
    }
}

#[cfg(test)]
#[path = "../tests/unit/hypercore.rs"]
mod tests;
