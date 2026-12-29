//! The step receipt body: its deterministic part, the rules it obeys, its
//! canonical encoding, and its measured part.
//!
//! Provenance: ours, split out of `ir.rs` on 2026-12-27.
//! `ir.rs` was written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8; no code
//! was carried over from the CoreLM source.

use super::read::{refuse, Reader};
use super::shared::{
    pages_bytes, put_list, put_refusal, put_reported, read_pages, read_refusal, read_reported,
    reported_bytes, reported_u32, reported_u64,
};
use super::{
    NotReportedReason, PageRef, Reported, SamplingRule, StepRefusal, CORE_VERSION, MAX_LIST,
    MAX_ROWS, STEP_KERNELS_VERSION, STEP_MAGIC, STEP_TIME_MAGIC,
};
use om_engine_ir::ids::{BandId, OperationId, Phase, VariantId};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fmt;

/// What a row of a step produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowOutput {
    /// The row's output is not used (a prompt row whose successor is known).
    Unused,
    Token(u32),
}

/// One kernel launch of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub operation: OperationId,
    pub variant: VariantId,
    pub layer: u16,
    pub rows: u16,
    /// Weight and scale bytes this launch read (K-R8).
    pub bytes_read: u64,
    pub bytes_written: u64,
}

/// The variant chosen for one operation of a step (K-R3), and the bytes it
/// read (K-R8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelChoice {
    pub operation: OperationId,
    pub variant: VariantId,
    /// Weight, K/V and state bytes the kernel read over the step, summed over
    /// its launches, when the executor counts them; the reason when it does
    /// not.
    pub bytes_read: Reported<u64>,
}

pub(super) const fn phase_tag(p: Phase) -> u8 {
    match p {
        Phase::PrefillChunk => 1,
        Phase::Decode => 2,
        Phase::Verify => 3,
    }
}

named_fields! {
    /// A field of the deterministic part of a step, in encoding order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum StepField {
        Identity => "identity",
        RequestId => "request_id",
        StepIndex => "step_index",
        Phase => "phase",
        PositionStart => "position_start",
        InputTokens => "input_tokens",
        Outputs => "outputs",
        Sampling => "sampling",
        PlanId => "plan_id",
        EngineReceipt => "engine_receipt",
        Band => "band",
        Kernels => "kernels",
        Launches => "launches",
        WeightBytesRead => "weight_bytes_read",
        PagesRead => "pages_read",
        PagesAppended => "pages_appended",
        StateAfter => "state_after",
        Logits => "logits",
        StoreCalls => "store_calls",
        Compiles => "compiles",
        GraphBuilds => "graph_builds",
        Refusal => "refusal",
        Prev => "prev",
    }
}

impl fmt::Display for StepField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What a step's receipt proves of the recurrent state after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateProof {
    /// The digest of the whole state.
    Whole(Digest32),
    /// The digest of what the step added to the state before it. The state
    /// itself is digested at the end of the request
    /// ([`crate::ir::RequestDeterministic::state_at_end`]). Only in a log of
    /// version 3.
    Added(Digest32),
}

/// The deterministic part of one step receipt: what is hashed, chained and
/// reproduced by replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepDeterministic {
    /// The combined identity digest of the core that ran the step.
    pub identity: Digest32,
    /// The request this step belongs to, assigned by the engine side.
    pub request_id: u64,
    /// Count of earlier steps of this request.
    pub step_index: u32,
    pub phase: Phase,
    /// The token position of row 0.
    pub position_start: u32,
    /// The token ids as given, one per row.
    pub input_tokens: Vec<u32>,
    /// What each row produced; as many as input rows.
    pub outputs: Vec<RowOutput>,
    pub sampling: SamplingRule,
    /// The engine's identity for the plan this step ran in (`plan_id` of the
    /// ABI step plan).
    pub plan_id: u64,
    /// The engine's own receipt for that plan (`receipt_sha256` of the ABI
    /// step result), which binds its weights fingerprint, the plan bytes and
    /// the outputs.
    pub engine_receipt: Digest32,
    pub band: Reported<BandId>,
    /// The variant chosen for each operation the step ran, by ascending
    /// operation id, chosen for `band` (K-R3). Not reported, for want of a
    /// kernel registry, when the run binds no kernels; such a step is
    /// encoded as version 1.
    pub kernels: Reported<Vec<KernelChoice>>,
    pub launches: Reported<Vec<Launch>>,
    /// The sum of `bytes_read` over the launches.
    pub weight_bytes_read: Reported<u64>,
    /// Pages attention read, as they were before the step.
    pub pages_read: Vec<PageRef>,
    /// Pages the step wrote, as they were after it.
    pub pages_appended: Vec<PageRef>,
    /// What proves the recurrent state after the step; `None` for a model
    /// with no recurrent state.
    pub state_after: Reported<Option<StateProof>>,
    /// The digest over the final logits of every row.
    pub logits: Reported<Digest32>,
    pub store_calls: Reported<u32>,
    pub compiles: Reported<u32>,
    pub graph_builds: Reported<u32>,
    pub refusal: Option<StepRefusal>,
    /// The digest of the previous step of this request, or the request's
    /// opening digest for step 0.
    pub prev: Digest32,
}

impl StepDeterministic {
    /// Every deterministic field with its canonical bytes, in encoding order.
    /// The struct is destructured without `..`: a field added to it does not
    /// compile until it is listed here.
    pub fn fields(&self) -> Vec<(StepField, Vec<u8>)> {
        let StepDeterministic {
            identity,
            request_id,
            step_index,
            phase,
            position_start,
            input_tokens,
            outputs,
            sampling,
            plan_id,
            engine_receipt,
            band,
            kernels,
            launches,
            weight_bytes_read,
            pages_read,
            pages_appended,
            state_after,
            logits,
            store_calls,
            compiles,
            graph_builds,
            refusal,
            prev,
        } = self;
        vec![
            (StepField::Identity, identity.0.to_vec()),
            (StepField::RequestId, request_id.to_le_bytes().to_vec()),
            (StepField::StepIndex, step_index.to_le_bytes().to_vec()),
            (StepField::Phase, vec![phase_tag(*phase)]),
            (
                StepField::PositionStart,
                position_start.to_le_bytes().to_vec(),
            ),
            (
                StepField::InputTokens,
                Self::input_tokens_bytes(input_tokens),
            ),
            (StepField::Outputs, Self::outputs_bytes(outputs)),
            (StepField::Sampling, sampling.encode()),
            (StepField::PlanId, plan_id.to_le_bytes().to_vec()),
            (StepField::EngineReceipt, engine_receipt.0.to_vec()),
            (
                StepField::Band,
                reported_bytes(band, |o, b| o.extend_from_slice(&b.0.to_le_bytes())),
            ),
            (
                StepField::Kernels,
                Self::kernels_bytes(kernels, self.is_version_1()),
            ),
            (StepField::Launches, Self::launches_bytes(launches)),
            (StepField::WeightBytesRead, reported_u64(weight_bytes_read)),
            (StepField::PagesRead, pages_bytes(pages_read)),
            (StepField::PagesAppended, pages_bytes(pages_appended)),
            (StepField::StateAfter, Self::state_after_bytes(state_after)),
            (
                StepField::Logits,
                reported_bytes(logits, |o, d| o.extend_from_slice(&d.0)),
            ),
            (StepField::StoreCalls, reported_u32(store_calls)),
            (StepField::Compiles, reported_u32(compiles)),
            (StepField::GraphBuilds, reported_u32(graph_builds)),
            (StepField::Refusal, Self::refusal_bytes(refusal)),
            (StepField::Prev, prev.0.to_vec()),
        ]
    }

    fn input_tokens_bytes(input_tokens: &[u32]) -> Vec<u8> {
        let mut input = Vec::new();
        input.extend_from_slice(&(input_tokens.len() as u16).to_le_bytes());
        for t in input_tokens {
            input.extend_from_slice(&t.to_le_bytes());
        }
        input
    }

    fn outputs_bytes(outputs: &[RowOutput]) -> Vec<u8> {
        let mut out_bytes = Vec::new();
        for o in outputs {
            match o {
                RowOutput::Unused => out_bytes.push(0x01),
                RowOutput::Token(t) => {
                    out_bytes.push(0x02);
                    out_bytes.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        out_bytes
    }

    fn kernels_bytes(kernels: &Reported<Vec<KernelChoice>>, is_version_1: bool) -> Vec<u8> {
        // Empty for a version 1 step: the field is not in its encoding.
        if is_version_1 {
            return Vec::new();
        }
        reported_bytes(kernels, |o, list| {
            put_list(o, list, |o, k| {
                o.extend_from_slice(&k.operation.0.to_le_bytes());
                o.extend_from_slice(&k.variant.0.to_le_bytes());
                put_reported(o, &k.bytes_read, |o, v| {
                    o.extend_from_slice(&v.to_le_bytes())
                });
            })
        })
    }

    fn launches_bytes(launches: &Reported<Vec<Launch>>) -> Vec<u8> {
        reported_bytes(launches, |o, list| {
            put_list(o, list, |o, l| {
                o.extend_from_slice(&l.operation.0.to_le_bytes());
                o.extend_from_slice(&l.variant.0.to_le_bytes());
                o.extend_from_slice(&l.layer.to_le_bytes());
                o.extend_from_slice(&l.rows.to_le_bytes());
                o.extend_from_slice(&l.bytes_read.to_le_bytes());
                o.extend_from_slice(&l.bytes_written.to_le_bytes());
            })
        })
    }

    fn state_after_bytes(state_after: &Reported<Option<StateProof>>) -> Vec<u8> {
        reported_bytes(state_after, |o, s| match s {
            None => o.push(0x01),
            Some(StateProof::Whole(d)) => {
                o.push(0x02);
                o.extend_from_slice(&d.0);
            }
            Some(StateProof::Added(d)) => {
                o.push(0x03);
                o.extend_from_slice(&d.0);
            }
        })
    }

    fn refusal_bytes(refusal: &Option<StepRefusal>) -> Vec<u8> {
        let mut refusal_bytes = Vec::new();
        match refusal {
            None => refusal_bytes.push(0x01),
            Some(r) => put_refusal(&mut refusal_bytes, r),
        }
        refusal_bytes
    }

    /// Whether the step is written as version 1: its kernels are not
    /// reported for want of a kernel registry.
    pub fn is_version_1(&self) -> bool {
        self.kernels == Reported::NotReported(NotReportedReason::NoKernelRegistry)
    }

    /// The encoding version this step is written as.
    pub fn version(&self) -> u16 {
        if self.is_version_1() {
            CORE_VERSION
        } else {
            STEP_KERNELS_VERSION
        }
    }

    /// The fields in which two steps differ, in encoding order.
    pub fn differing_fields(&self, other: &StepDeterministic) -> Vec<StepField> {
        self.fields()
            .into_iter()
            .zip(other.fields())
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
            .collect()
    }

    /// The rules every step obeys; the log applies them and the decoder
    /// applies them.
    pub fn check(&self) -> Result<(), StepFault> {
        let rows = self.input_tokens.len();
        if rows == 0 || rows > MAX_ROWS {
            return Err(StepFault::Rows { rows });
        }
        if self.outputs.len() != rows {
            return Err(StepFault::OutputsNotRows {
                rows,
                outputs: self.outputs.len(),
            });
        }
        if self.refusal.is_some()
            && self
                .outputs
                .iter()
                .any(|o| matches!(o, RowOutput::Token(_)))
        {
            return Err(StepFault::RefusedStepProduced);
        }
        self.sampling.check().map_err(|_| StepFault::Sampling)?;
        for (field, len) in [
            (StepField::PagesRead, self.pages_read.len()),
            (StepField::PagesAppended, self.pages_appended.len()),
        ] {
            if len > MAX_LIST {
                return Err(StepFault::ListTooLong { field, len });
            }
        }
        if let Reported::Value(list) = &self.kernels {
            if !self.band.is_reported() {
                return Err(StepFault::KernelsWithoutBand);
            }
            if list.is_empty() {
                return Err(StepFault::KernelsEmpty);
            }
            if list.len() > MAX_LIST {
                return Err(StepFault::ListTooLong {
                    field: StepField::Kernels,
                    len: list.len(),
                });
            }
            if let Some(i) = (1..list.len()).find(|&i| list[i - 1].operation >= list[i].operation) {
                return Err(StepFault::KernelsNotAscending {
                    index: i,
                    previous: list[i - 1].operation,
                    operation: list[i].operation,
                });
            }
        }
        match (&self.launches, &self.weight_bytes_read) {
            (Reported::Value(list), Reported::Value(total)) => {
                if list.len() > MAX_LIST {
                    return Err(StepFault::ListTooLong {
                        field: StepField::Launches,
                        len: list.len(),
                    });
                }
                let sum = list
                    .iter()
                    .try_fold(0u64, |acc, l| acc.checked_add(l.bytes_read));
                if sum != Some(*total) {
                    return Err(StepFault::TotalNotSum { total: *total, sum });
                }
            }
            (Reported::NotReported(_), Reported::NotReported(_)) => {}
            _ => return Err(StepFault::TotalAndLaunchesDisagree),
        }
        Ok(())
    }

    /// The canonical encoding (the `step` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STEP_MAGIC);
        out.extend_from_slice(&self.version().to_le_bytes());
        for (_, bytes) in self.fields() {
            out.extend_from_slice(&bytes);
        }
        out
    }

    /// Reads a step back and applies [`StepDeterministic::check`].
    pub fn decode(bytes: &[u8], base: usize) -> Result<StepDeterministic, OmError> {
        let mut r = Reader::new(bytes, base);
        let version = r.header_of(STEP_MAGIC, "step", &[CORE_VERSION, STEP_KERNELS_VERSION])?;
        let identity = r.digest("identity digest")?;
        let request_id = r.u64("request id")?;
        let step_index = r.u32("step index")?;
        let at = r.at();
        let phase = match r.u8("phase")? {
            1 => Phase::PrefillChunk,
            2 => Phase::Decode,
            3 => Phase::Verify,
            tag => return Err(r.unknown_tag("phase", at, tag)),
        };
        let position_start = r.u32("position start")?;
        let at = r.at();
        let rows = r.u16("rows")? as usize;
        if rows == 0 {
            return Err(r.refuse_at(at, "a step needs at least one row", "rows=0"));
        }
        let mut input_tokens = Vec::with_capacity(rows.min(r.remaining() / 4));
        for _ in 0..rows {
            input_tokens.push(r.u32("input token")?);
        }
        let mut outputs = Vec::with_capacity(rows.min(r.remaining()));
        for _ in 0..rows {
            let at = r.at();
            outputs.push(match r.u8("row output")? {
                0x01 => RowOutput::Unused,
                0x02 => RowOutput::Token(r.u32("output token")?),
                tag => return Err(r.unknown_tag("row output", at, tag)),
            });
        }
        let sampling = SamplingRule::read(&mut r)?;
        let plan_id = r.u64("plan id")?;
        let engine_receipt = r.digest("engine receipt")?;
        let band = read_reported(&mut r, "band", |r| Ok(BandId(r.u16("band id")?)))?;
        let kernels = if version == CORE_VERSION {
            Reported::NotReported(NotReportedReason::NoKernelRegistry)
        } else {
            let at = r.at();
            let kernels = read_reported(&mut r, "kernels", |r| {
                r.list("kernel count", 6, |r| {
                    Ok(KernelChoice {
                        operation: OperationId(r.u16("operation id")?),
                        variant: VariantId(r.u16("variant id")?),
                        bytes_read: read_reported(r, "kernel bytes read", |r| {
                            r.u64("kernel bytes read")
                        })?,
                    })
                })
            })?;
            if kernels == Reported::NotReported(NotReportedReason::NoKernelRegistry) {
                return Err(r.refuse_at(
                    at,
                    "a version 2 step states no kernel registry, which version 1 encodes",
                    format!("version={version}"),
                ));
            }
            kernels
        };
        let launches = read_reported(&mut r, "launches", |r| {
            r.list("launch count", 24, |r| {
                Ok(Launch {
                    operation: OperationId(r.u16("operation id")?),
                    variant: VariantId(r.u16("variant id")?),
                    layer: r.u16("launch layer")?,
                    rows: r.u16("launch rows")?,
                    bytes_read: r.u64("bytes read")?,
                    bytes_written: r.u64("bytes written")?,
                })
            })
        })?;
        let weight_bytes_read =
            read_reported(&mut r, "weight bytes read", |r| r.u64("weight bytes read"))?;
        let pages_read = read_pages(&mut r, "pages read count")?;
        let pages_appended = read_pages(&mut r, "pages appended count")?;
        let state_after = read_reported(&mut r, "state digest", |r| {
            let at = r.at();
            match r.u8("state presence")? {
                0x01 => Ok(None),
                0x02 => Ok(Some(StateProof::Whole(r.digest("state digest")?))),
                0x03 => Ok(Some(StateProof::Added(r.digest("state digest")?))),
                tag => Err(r.unknown_tag("state presence", at, tag)),
            }
        })?;
        let logits = read_reported(&mut r, "logits digest", |r| r.digest("logits digest"))?;
        let store_calls = read_reported(&mut r, "store calls", |r| r.u32("store calls"))?;
        let compiles = read_reported(&mut r, "compiles", |r| r.u32("compiles"))?;
        let graph_builds = read_reported(&mut r, "graph builds", |r| r.u32("graph builds"))?;
        let at = r.at();
        let refusal = match r.u8("refusal")? {
            0x01 => None,
            0x02 => Some(read_refusal(&mut r)?),
            tag => return Err(r.unknown_tag("refusal", at, tag)),
        };
        let prev = r.digest("previous digest")?;
        r.finish("step")?;
        let body = StepDeterministic {
            identity,
            request_id,
            step_index,
            phase,
            position_start,
            input_tokens,
            outputs,
            sampling,
            plan_id,
            engine_receipt,
            band,
            kernels,
            launches,
            weight_bytes_read,
            pages_read,
            pages_appended,
            state_after,
            logits,
            store_calls,
            compiles,
            graph_builds,
            refusal,
            prev,
        };
        body.check().map_err(|f| {
            refuse(
                "core.decode",
                f.what(),
                format!("offset={base}, {}", f.detail()),
            )
        })?;
        Ok(body)
    }
}

/// A rule a step broke.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepFault {
    Rows {
        rows: usize,
    },
    OutputsNotRows {
        rows: usize,
        outputs: usize,
    },
    RefusedStepProduced,
    Sampling,
    ListTooLong {
        field: StepField,
        len: usize,
    },
    TotalNotSum {
        total: u64,
        sum: Option<u64>,
    },
    TotalAndLaunchesDisagree,
    /// Kernels are reported and the band they were chosen for is not.
    KernelsWithoutBand,
    /// Kernels are reported as an empty list.
    KernelsEmpty,
    /// The kernels are not one per operation by ascending operation id.
    KernelsNotAscending {
        index: usize,
        previous: OperationId,
        operation: OperationId,
    },
}

impl StepFault {
    pub fn what(&self) -> &'static str {
        match self {
            StepFault::Rows { .. } => "a step needs between 1 and 65535 rows",
            StepFault::OutputsNotRows { .. } => "a step needs one output entry per row",
            StepFault::RefusedStepProduced => "a refused step produced a token",
            StepFault::Sampling => "the sampling rule is not valid",
            StepFault::ListTooLong { .. } => "a list is longer than the limit",
            StepFault::TotalNotSum { .. } => {
                "the weight bytes read are not the sum over the launches"
            }
            StepFault::TotalAndLaunchesDisagree => {
                "the launches and their total must both be reported or both not"
            }
            StepFault::KernelsWithoutBand => {
                "kernels are reported without the band they were chosen for"
            }
            StepFault::KernelsEmpty => "kernels are reported as an empty list",
            StepFault::KernelsNotAscending { .. } => {
                "the kernels are not one per operation by ascending operation id"
            }
        }
    }

    pub fn detail(&self) -> String {
        match self {
            StepFault::Rows { rows } => format!("rows={rows}, max={MAX_ROWS}"),
            StepFault::OutputsNotRows { rows, outputs } => {
                format!("rows={rows}, outputs={outputs}")
            }
            StepFault::RefusedStepProduced => "refusal=set".to_string(),
            StepFault::Sampling => "sampling=invalid".to_string(),
            StepFault::ListTooLong { field, len } => {
                format!("field={field}, len={len}, max={MAX_LIST}")
            }
            StepFault::TotalNotSum { total, sum } => match sum {
                Some(s) => format!("total={total}, sum={s}"),
                None => format!("total={total}, sum=overflow"),
            },
            StepFault::TotalAndLaunchesDisagree => "launches/total=mixed".to_string(),
            StepFault::KernelsWithoutBand => "kernels=reported, band=not_reported".to_string(),
            StepFault::KernelsEmpty => "kernels=0".to_string(),
            StepFault::KernelsNotAscending {
                index,
                previous,
                operation,
            } => format!(
                "index={index}, previous_operation={}, operation={}",
                previous.0, operation.0
            ),
        }
    }
}

/// The time of one kernel launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchTime {
    pub gpu_ns: u64,
    pub encode_ns: u64,
}

/// The measured part of a step: durations, recorded beside the step and never
/// in its digest preimage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepMeasured {
    /// Submit to done on the engine's clock.
    pub wall_ns: u64,
    /// The executor's own wall time for the step.
    pub encode_ns: u64,
    pub gpu_ns: Reported<u64>,
    pub launch_times: Reported<Vec<LaunchTime>>,
}

impl StepMeasured {
    pub fn encode(&self) -> Vec<u8> {
        let StepMeasured {
            wall_ns,
            encode_ns,
            gpu_ns,
            launch_times,
        } = self;
        let mut out = Vec::new();
        out.extend_from_slice(STEP_TIME_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        out.extend_from_slice(&wall_ns.to_le_bytes());
        out.extend_from_slice(&encode_ns.to_le_bytes());
        out.extend(reported_u64(gpu_ns));
        out.extend(reported_bytes(launch_times, |o, list| {
            put_list(o, list, |o, t| {
                o.extend_from_slice(&t.gpu_ns.to_le_bytes());
                o.extend_from_slice(&t.encode_ns.to_le_bytes());
            })
        }));
        out
    }

    pub fn decode(bytes: &[u8], base: usize) -> Result<StepMeasured, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(STEP_TIME_MAGIC, "step time")?;
        let wall_ns = r.u64("wall ns")?;
        let encode_ns = r.u64("encode ns")?;
        let gpu_ns = read_reported(&mut r, "gpu ns", |r| r.u64("gpu ns"))?;
        let launch_times = read_reported(&mut r, "launch times", |r| {
            r.list("launch time count", 16, |r| {
                Ok(LaunchTime {
                    gpu_ns: r.u64("launch gpu ns")?,
                    encode_ns: r.u64("launch encode ns")?,
                })
            })
        })?;
        r.finish("step time")?;
        Ok(StepMeasured {
            wall_ns,
            encode_ns,
            gpu_ns,
            launch_times,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ir::read::tests::message;
    use crate::ir::{RequestMeasured, REQUEST_TIME_MAGIC};
    use om_ir::HoleId;

    pub(in crate::ir) fn step() -> StepDeterministic {
        StepDeterministic {
            identity: Digest32([1; 32]),
            request_id: 7,
            step_index: 3,
            phase: Phase::Decode,
            position_start: 20,
            input_tokens: vec![42],
            outputs: vec![RowOutput::Token(43)],
            sampling: SamplingRule::GREEDY,
            plan_id: 99,
            engine_receipt: Digest32([2; 32]),
            band: Reported::Value(BandId(5)),
            kernels: Reported::NotReported(NotReportedReason::NoKernelRegistry),
            launches: Reported::Value(vec![
                Launch {
                    operation: OperationId(1),
                    variant: VariantId(2),
                    layer: 3,
                    rows: 1,
                    bytes_read: 1000,
                    bytes_written: 10,
                },
                Launch {
                    operation: OperationId(4),
                    variant: VariantId(5),
                    layer: 6,
                    rows: 1,
                    bytes_read: 24,
                    bytes_written: 12,
                },
            ]),
            weight_bytes_read: Reported::Value(1024),
            pages_read: vec![PageRef {
                id: 11,
                digest: Digest32([3; 32]),
            }],
            pages_appended: vec![PageRef {
                id: 12,
                digest: Digest32([4; 32]),
            }],
            state_after: Reported::Value(Some(StateProof::Whole(Digest32([5; 32])))),
            logits: Reported::Value(Digest32([6; 32])),
            store_calls: Reported::Value(0),
            compiles: Reported::Value(0),
            graph_builds: Reported::Value(0),
            refusal: None,
            prev: Digest32([8; 32]),
        }
    }

    #[test]
    fn a_step_body_has_the_documented_bytes() {
        let bytes = step().encode();
        assert_eq!(&bytes[..12], STEP_MAGIC);
        assert_eq!(&bytes[12..14], &CORE_VERSION.to_le_bytes());
        assert_eq!(&bytes[14..46], &[1u8; 32], "identity");
        assert_eq!(&bytes[46..54], &7u64.to_le_bytes(), "request id");
        assert_eq!(&bytes[54..58], &3u32.to_le_bytes(), "step index");
        assert_eq!(bytes[58], 2, "phase decode");
        assert_eq!(&bytes[59..63], &20u32.to_le_bytes(), "position start");
        assert_eq!(&bytes[63..65], &1u16.to_le_bytes(), "rows");
        assert_eq!(&bytes[65..69], &42u32.to_le_bytes(), "input token");
        assert_eq!(&bytes[69..74], &[0x02, 43, 0, 0, 0], "output: token 43");
        assert_eq!(&bytes[74..76], &[0x01, 0x01], "greedy, lowest token id");
        assert_eq!(&bytes[76..84], &99u64.to_le_bytes(), "plan id");
        assert_eq!(&bytes[84..116], &[2u8; 32], "engine receipt");
        assert_eq!(&bytes[116..119], &[0x01, 5, 0], "band reported");
        assert_eq!(bytes[bytes.len() - 32..], [8u8; 32], "prev is last");
        let back = StepDeterministic::decode(&bytes, 0).unwrap();
        assert_eq!(back, step());
        assert_eq!(back.encode(), bytes);
    }

    fn chosen() -> Vec<KernelChoice> {
        vec![
            KernelChoice {
                operation: OperationId(3),
                variant: VariantId(5),
                bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            },
            KernelChoice {
                operation: OperationId(5),
                variant: VariantId(9),
                bytes_read: Reported::Value(4096),
            },
        ]
    }

    #[test]
    fn a_step_with_no_kernel_registry_is_version_1_and_carries_no_kernels_field() {
        let s = step();
        assert!(s.is_version_1());
        let bytes = s.encode();
        assert_eq!(&bytes[12..14], &1u16.to_le_bytes());
        // The launches follow the band directly, as before the field existed.
        assert_eq!(bytes[119], 0x01, "launches reported");
        let kernels = s
            .fields()
            .into_iter()
            .find(|(f, _)| *f == StepField::Kernels)
            .unwrap();
        assert!(kernels.1.is_empty());
    }

    #[test]
    fn a_step_naming_its_kernels_is_version_2_and_round_trips() {
        let mut s = step();
        s.kernels = Reported::Value(chosen());
        let bytes = s.encode();
        assert_eq!(&bytes[12..14], &STEP_KERNELS_VERSION.to_le_bytes());
        assert_eq!(&bytes[116..119], &[0x01, 5, 0], "band reported");
        assert_eq!(&bytes[119..124], &[0x01, 2, 0, 0, 0], "two kernels");
        assert_eq!(&bytes[124..128], &[3, 0, 5, 0], "linear, variant 5");
        assert_eq!(
            &bytes[128..130],
            &[0x02, NotReportedReason::NoPerKernelCounters.tag()],
            "bytes not counted"
        );
        assert_eq!(&bytes[130..134], &[5, 0, 9, 0], "attention, variant 9");
        assert_eq!(bytes[134], 0x01);
        assert_eq!(&bytes[135..143], &4096u64.to_le_bytes());
        let back = StepDeterministic::decode(&bytes, 0).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.encode(), bytes);
        assert_eq!(s.differing_fields(&step()), vec![StepField::Kernels]);
        // Another reason for not reporting is version 2 too.
        let mut other = step();
        other.kernels = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        let bytes = other.encode();
        assert_eq!(&bytes[12..14], &STEP_KERNELS_VERSION.to_le_bytes());
        assert_eq!(StepDeterministic::decode(&bytes, 0).unwrap(), other);
    }

    #[test]
    fn a_version_2_step_stating_no_kernel_registry_is_refused_as_not_canonical() {
        let mut s = step();
        s.kernels = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        let mut bytes = s.encode();
        assert_eq!(bytes[120], NotReportedReason::NoPerKernelCounters.tag());
        bytes[120] = NotReportedReason::NoKernelRegistry.tag();
        let err = StepDeterministic::decode(&bytes, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("a version 2 step states no kernel registry"),
            "{err}"
        );
        assert!(err.contains("version=2"), "{err}");
        // An unknown version is refused naming both it reads.
        let mut bytes = step().encode();
        bytes[12] = 3;
        let err = StepDeterministic::decode(&bytes, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("version=3, supported=1|2"), "{err}");
    }

    #[test]
    fn kernels_need_their_band_one_per_operation_ascending_and_at_least_one() {
        let mut s = step();
        s.kernels = Reported::Value(chosen());
        s.band = Reported::NotReported(NotReportedReason::NoKernelRegistry);
        assert_eq!(s.check(), Err(StepFault::KernelsWithoutBand));
        let err = StepDeterministic::decode(&s.encode(), 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("kernels are reported without the band"),
            "{err}"
        );

        let mut s = step();
        s.kernels = Reported::Value(Vec::new());
        assert_eq!(s.check(), Err(StepFault::KernelsEmpty));

        let mut s = step();
        let mut list = chosen();
        list.reverse();
        s.kernels = Reported::Value(list);
        assert_eq!(
            s.check(),
            Err(StepFault::KernelsNotAscending {
                index: 1,
                previous: OperationId(5),
                operation: OperationId(3),
            })
        );
        let err = StepDeterministic::decode(&s.encode(), 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("previous_operation=5, operation=3"), "{err}");

        let mut s = step();
        let mut list = chosen();
        list[1].operation = OperationId(3);
        s.kernels = Reported::Value(list);
        assert!(matches!(
            s.check(),
            Err(StepFault::KernelsNotAscending { index: 1, .. })
        ));
    }

    #[test]
    fn a_not_reported_field_is_two_bytes_and_never_zero() {
        let mut s = step();
        s.band = Reported::NotReported(NotReportedReason::NoKernelRegistry);
        s.launches = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        s.weight_bytes_read = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        let bytes = s.encode();
        assert_eq!(
            &bytes[116..118],
            &[0x02, NotReportedReason::NoKernelRegistry.tag()]
        );
        let back = StepDeterministic::decode(&bytes, 0).unwrap();
        assert_eq!(
            back.band,
            Reported::NotReported(NotReportedReason::NoKernelRegistry)
        );
        // A reported zero and a not-reported value are different bytes.
        let mut zero = step();
        zero.band = Reported::Value(BandId(0));
        assert_ne!(zero.encode(), bytes);
        assert_ne!(s.fields()[10].1, zero.fields()[10].1);
    }

    #[test]
    fn a_step_body_cut_anywhere_is_refused_with_an_offset() {
        let bytes = step().encode();
        for len in 0..bytes.len() {
            let m = message(StepDeterministic::decode(&bytes[..len], 1000));
            assert!(
                m.starts_with("core.decode:") && m.contains("offset="),
                "{len}: {m}"
            );
        }
        let mut more = bytes.clone();
        more.push(0);
        assert!(message(StepDeterministic::decode(&more, 0))
            .contains(&format!("offset={}", bytes.len())));
    }

    /// What a step added and a whole state never read as one another.
    #[test]
    fn the_two_proofs_of_a_state_differ_by_their_tag_alone() {
        let whole = step();
        let mut added = step();
        added.state_after = Reported::Value(Some(StateProof::Added(Digest32([5; 32]))));
        assert_eq!(whole.differing_fields(&added), [StepField::StateAfter]);
        let (a, b) = (whole.encode(), added.encode());
        let at: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
        assert_eq!((at.len(), a[at[0]], b[at[0]]), (1, 0x02, 0x03));
        assert_eq!(StepDeterministic::decode(&b, 0).unwrap(), added);
        let mut other = b.clone();
        other[at[0]] = 0x04;
        let m = message(StepDeterministic::decode(&other, 0));
        assert!(m.contains(&format!("offset={}", at[0])), "{m}");
    }

    #[test]
    fn a_step_body_with_a_bad_tag_or_count_is_refused_where_it_is() {
        let bytes = step().encode();
        let mut b = bytes.clone();
        b[58] = 0;
        let m = message(StepDeterministic::decode(&b, 0));
        assert!(
            m.contains("offset=58") && m.contains("phase") && m.contains("tag=0x00"),
            "{m}"
        );
        b[58] = 4;
        assert!(message(StepDeterministic::decode(&b, 0)).contains("offset=58"));
        // rows = 0
        let mut z = bytes.clone();
        z[63..65].copy_from_slice(&0u16.to_le_bytes());
        assert!(message(StepDeterministic::decode(&z, 0)).contains("offset=63"));
        // the output tag byte
        let mut o = bytes.clone();
        o[69] = 0x00;
        let m = message(StepDeterministic::decode(&o, 0));
        assert!(m.contains("offset=69"), "{m}");
        // a page count that cannot fit in what follows is refused before any
        // allocation, naming the offset of the count
        let mut s = step();
        s.pages_read[0].id = 0xAAAA_BBBB_CCCC_DDDD;
        let bytes = s.encode();
        let at = bytes
            .windows(8)
            .position(|w| w == 0xAAAA_BBBB_CCCC_DDDDu64.to_le_bytes())
            .unwrap()
            - 4;
        let mut huge = bytes.clone();
        huge[at..at + 4].copy_from_slice(&60_000u32.to_le_bytes());
        let m = message(StepDeterministic::decode(&huge, 0));
        assert!(
            m.contains(&format!("offset={at}")) && m.contains("larger than the input"),
            "{m}"
        );
        huge[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let m = message(StepDeterministic::decode(&huge, 0));
        assert!(
            m.contains(&format!("offset={at}")) && m.contains("above the limit"),
            "{m}"
        );
    }

    #[test]
    fn a_step_that_breaks_a_rule_is_refused_by_check_and_by_decode() {
        let mut s = step();
        s.outputs.push(RowOutput::Unused);
        assert!(matches!(
            s.check(),
            Err(StepFault::OutputsNotRows {
                rows: 1,
                outputs: 2
            })
        ));
        let mut s = step();
        s.weight_bytes_read = Reported::Value(5);
        assert!(matches!(
            s.check(),
            Err(StepFault::TotalNotSum {
                total: 5,
                sum: Some(1024)
            })
        ));
        let mut s = step();
        s.weight_bytes_read = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        assert!(matches!(
            s.check(),
            Err(StepFault::TotalAndLaunchesDisagree)
        ));
        let mut s = step();
        s.refusal = Some(StepRefusal {
            hole: HoleId::Kernel01,
            operation: Some(OperationId(3)),
        });
        assert!(matches!(s.check(), Err(StepFault::RefusedStepProduced)));
        s.outputs = vec![RowOutput::Unused];
        s.check().unwrap();
        let back = StepDeterministic::decode(&s.encode(), 0).unwrap();
        assert_eq!(back, s);
        // decode applies the same rules
        let mut bad = step();
        bad.weight_bytes_read = Reported::Value(5);
        let m = message(StepDeterministic::decode(&bad.encode(), 40));
        assert!(m.contains("offset=40") && m.contains("not the sum"), "{m}");
    }

    #[test]
    fn every_list_of_a_step_holds_as_many_as_its_limit_and_not_one_more() {
        type Fill = fn(&mut StepDeterministic, usize);
        let lists: [(&str, usize, Fill); 5] = [
            ("rows", MAX_ROWS, |s, n| {
                s.input_tokens = vec![1; n];
                s.outputs = vec![RowOutput::Unused; n];
            }),
            ("pages_read", MAX_LIST, |s, n| {
                s.pages_read = vec![s.pages_read[0]; n]
            }),
            ("pages_appended", MAX_LIST, |s, n| {
                s.pages_appended = vec![s.pages_appended[0]; n]
            }),
            ("kernels", MAX_LIST, |s, n| {
                let choice = |i| KernelChoice {
                    operation: OperationId(i as u16),
                    ..chosen()[1].clone()
                };
                s.kernels = Reported::Value((0..n).map(choice).collect());
            }),
            ("launches", MAX_LIST, |s, n| {
                let Reported::Value(l) = &s.launches else {
                    panic!()
                };
                s.launches = Reported::Value(vec![l[1]; n]);
                s.weight_bytes_read = Reported::Value(24 * n as u64);
            }),
        ];
        for (name, max, fill) in lists {
            let mut s = step();
            fill(&mut s, max);
            s.check().unwrap_or_else(|f| panic!("{name}: {f:?}"));
            fill(&mut s, max + 1);
            let len = max + 1;
            match s.check() {
                Err(StepFault::Rows { rows }) if name == "rows" => assert_eq!(rows, len),
                Err(StepFault::ListTooLong { field, len: n }) => {
                    assert_eq!((field.name(), n), (name, len))
                }
                other => panic!("{name}: {other:?}"),
            }
        }
        let mut none = step();
        none.input_tokens.clear();
        none.outputs.clear();
        assert_eq!(none.check(), Err(StepFault::Rows { rows: 0 }));
    }

    #[test]
    fn a_measured_part_has_its_own_encoding_and_round_trips() {
        let m = StepMeasured {
            wall_ns: 10,
            encode_ns: 9,
            gpu_ns: Reported::NotReported(NotReportedReason::NoGpuTimer),
            launch_times: Reported::Value(vec![LaunchTime {
                gpu_ns: 3,
                encode_ns: 4,
            }]),
        };
        let bytes = m.encode();
        assert_eq!(&bytes[..17], STEP_TIME_MAGIC);
        // The two kinds of bytes are never read as one another.
        assert!(StepDeterministic::decode(&bytes, 0).is_err());
        assert!(StepMeasured::decode(&step().encode(), 0).is_err());
        assert_eq!(StepMeasured::decode(&bytes, 0).unwrap(), m);
        for len in 0..bytes.len() {
            assert!(StepMeasured::decode(&bytes[..len], 0).is_err(), "{len}");
        }
        let r = RequestMeasured { total_wall_ns: 123 };
        let rb = r.encode();
        assert_eq!(&rb[..20], REQUEST_TIME_MAGIC);
        assert_eq!(RequestMeasured::decode(&rb, 0).unwrap(), r);
        for len in 0..rb.len() {
            assert!(RequestMeasured::decode(&rb[..len], 0).is_err(), "{len}");
        }
    }
}
