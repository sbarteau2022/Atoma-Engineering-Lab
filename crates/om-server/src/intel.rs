//! AtomaIntelligence at the process edge (ONE_MIND.md §3.4.4).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! packets P2-15 and P2-16, ONE_MIND.md §3.4.4). No source file is carried.
//!
//! `om-server intel` prints what was identified on this machine and what was
//! resolved from it, and names the hole behind everything that could not be
//! resolved. `GET /v1/engine` carries the same machine record and kernel
//! sets as JSON (this crate is outside the model boundary).

use crate::backend::PrefixChoice;
use crate::mlx::{self, MlxConfig, MlxFacts, Proven};
use om_engine_ir::fact::Fact;
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::{Band, ContextSpan, Device, KernelVariant, Operation, RowSpan};
use om_engine_ir::model::ModelFacts;
use om_engine_ir::model::{
    FamilyStatus, FfnKind, LayerKind, LogitSoftcap, Mixer, Origin, Position,
};
use om_engine_ir::substrate::{Accelerator, AcceleratorArch, Backend, Substrate};
use om_intel::capacity::{compare, Comparison, Request};
use om_intel::kernels::{
    bands_within, coverage, needs, Covered, Machine, Need, Registry, VARIANTS,
};
use om_intel::registry::Ineligible;
use om_intel::speculation::{speculation_options, Candidate, Pass, Refusal, SpeculationOptions};
use om_intel::{
    cert_key, choice_values, network_rows, resolve, select_kernels, thread_plan, Evidence,
    KernelClass, KernelSetId, Operator, Purpose, RuleId, Style, SubstrateClass, Value,
    PREFILL_CHUNK, REGISTRY,
};
use om_ir::digest::hex;
use om_ir::{HoleId, OmError};
use om_regulator::ir::regulator::MAX_DRAFTS;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::PathBuf;

/// What the accelerator probe answered at start. "Not asked" and "asked, no
/// device" are different answers and stay different all the way to the
/// operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcceleratorAnswer {
    /// The platform was asked and described this device.
    Device(Accelerator),
    /// The platform was asked and reported no device.
    NoDevice,
    /// The platform was not asked (hole `H-ACCEL-01` where no probe is
    /// built) or the probe was refused. The error says which.
    Unread(OmError),
}

impl From<Result<Option<Accelerator>, OmError>> for AcceleratorAnswer {
    fn from(found: Result<Option<Accelerator>, OmError>) -> Self {
        match found {
            Ok(Some(a)) => AcceleratorAnswer::Device(a),
            Ok(None) => AcceleratorAnswer::NoDevice,
            Err(e) => AcceleratorAnswer::Unread(e),
        }
    }
}

impl std::fmt::Display for AcceleratorAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AcceleratorAnswer::Device(a) => write!(f, "{a}"),
            AcceleratorAnswer::NoDevice => f.write_str("the platform reported no device"),
            AcceleratorAnswer::Unread(e) => write!(f, "not read: {e}"),
        }
    }
}

/// The text `om-server intel` prints for `substrate` and `accelerator`.
pub fn report(substrate: &Substrate, accelerator: &AcceleratorAnswer) -> String {
    let mut out = String::new();
    let class = SubstrateClass::of(substrate);
    // Writing to a String cannot fail.
    let _ = writeln!(out, "AtomaIntelligence (ONE_MIND.md section 3.4.4)\n");
    let _ = writeln!(out, "machine, as the probe read it");
    let _ = writeln!(out, "  {substrate}");
    let _ = writeln!(
        out,
        "  substrate_class=\"{class}\" [{} {}]\n",
        RuleId::S1,
        Evidence::Probed.name()
    );

    let _ = writeln!(out, "accelerator");
    let _ = writeln!(out, "  {accelerator}");
    if let AcceleratorAnswer::Device(a) = accelerator {
        let _ = writeln!(
            out,
            "  the kernel network reads unified_memory={} from this record (K-R1 device \
             capability)",
            a.unified_memory
        );
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "kernel sets in this build");
    for set in REGISTRY {
        let parity = set
            .certified
            .iter()
            .map(|(c, row)| format!("{c} {row}"))
            .collect::<Vec<_>>()
            .join(", ");
        let here = match set.usable_on(substrate) {
            Ok(row) => format!("yes (ledger row {row})"),
            Err(why) => format!("no, {why}"),
        };
        let _ = writeln!(
            out,
            "  {}  class={} backend={} storage={} parity=[{parity}] usable_here={here}",
            set.id.name(),
            set.class.name(),
            set.backend.name(),
            set.storage,
        );
    }
    let networked = matches!(accelerator, AcceleratorAnswer::Device(a) if VARIANTS.iter().any(
        |e| e.device == Device::Accelerator(a.kind) && substrate.backends.has(e.backend)
    ));
    let _ = if networked {
        writeln!(
            out,
            "  mlx-network  class=throughput backend=mlx: no fixed set; the kernel network binds \
             it per operation of a model (`--model DIR --purpose serve`), under the \
             certification key below"
        )
    } else {
        writeln!(
            out,
            "  the kernel network holds no throughput kernel for this machine, so a serving \
             activation answers: {}",
            OmError::hole(HoleId::Kernel01)
        )
    };

    let t = thread_plan(substrate);
    let _ = writeln!(out, "\nthreads");
    let _ = writeln!(
        out,
        "  edge_threads={} [{} {}] (what `--edge-threads auto` applies)",
        t.edge_threads,
        RuleId::T1,
        Evidence::Designed.name()
    );
    let _ = writeln!(
        out,
        "  engine_threads={} planner_threads={} (cores left free for them; no engine is linked: {})",
        t.engine_threads,
        t.planner_threads,
        HoleId::Engine01
    );

    let _ = writeln!(out, "\nnot resolved yet, and the hole behind each");
    let working_set = match accelerator {
        AcceleratorAnswer::Device(a) => a.working_set_bytes,
        AcceleratorAnswer::NoDevice | AcceleratorAnswer::Unread(_) => None,
    };
    let budget = match working_set {
        Some(_) => None,
        None => Some((
            "device memory budget (the operator states it)",
            HoleId::Accel01,
        )),
    };
    for (what, hole) in budget.into_iter().chain([
        ("model facts from a checkpoint", HoleId::Discover01),
        ("measured working reserve", HoleId::Calib01),
    ]) {
        let _ = writeln!(out, "  {what}: {}", OmError::hole(hole));
    }
    let _ = writeln!(
        out,
        "  The memory rules (AI-M1 to AI-M4, AI-P1 to AI-P5, AI-Q1 to AI-Q3, AI-V1) need those\n  \
         inputs and a device budget (AI-M0). They are exercised on real architectures in\n  \
         crates/om-intel/tests."
    );

    let _ = writeln!(out, "\nrules");
    for r in RuleId::ALL {
        let _ = writeln!(out, "  {}  {}", r.code(), r.statement());
    }
    out
}

/// The architecture section of `om-server intel` (packet SV-1, rule AI-S2):
/// what `rt_accel_arch_describe` stated, the certification key of each
/// backend compiled into this build, and each registered set's receipt under
/// its key or the refusal that names the key.
pub fn arch_report(
    substrate: &Substrate,
    arch: &Result<Option<AcceleratorArch>, OmError>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "accelerator architecture [{}]", RuleId::S2);
    match arch {
        Ok(Some(a)) => {
            let _ = writeln!(out, "  {a} [{}]", Evidence::Probed.name());
        }
        Ok(None) => {
            let _ = writeln!(out, "  the platform reported no device");
        }
        Err(e) => {
            let _ = writeln!(out, "  not read: {e}");
        }
    }
    let _ = writeln!(out, "certification keys");
    for b in Backend::ALL {
        if !substrate.backends.has(*b) {
            continue;
        }
        match cert_key(*b, substrate, arch) {
            Ok(key) => {
                for set in REGISTRY.iter().filter(|s| s.backend == *b) {
                    let receipt = match set.arch_receipt(&key) {
                        Ok(row) => format!("receipt {row}"),
                        Err(e) => format!("refused: {e}"),
                    };
                    let _ = writeln!(out, "  {key}  {}  {receipt}", set.id.name());
                }
                if *b == Backend::Mlx {
                    let receipt = match network_rows(&key) {
                        Ok(rows) => format!(
                            "receipts {}; proven: {}",
                            rows.join(", "),
                            mlx::on_this_engine(&rows)
                        ),
                        Err(e) => format!("refused: {e}"),
                    };
                    let _ = writeln!(out, "  {key}  mlx-network  {receipt}");
                }
            }
            Err(e) => {
                let _ = writeln!(out, "  {}: no key: {e}", b.name());
            }
        }
    }
    out
}

/// What the operator stated to `om-server intel --model`. `None` is "not
/// stated": a verify plan then says what is missing, and a serve plan takes
/// what `serve` takes without the flag, naming it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRequest {
    /// The checkpoint directory.
    pub dir: PathBuf,
    pub purpose: Option<Purpose>,
    /// `--context`: the most positions one request may take.
    pub context_tokens: Option<u32>,
    pub device_budget_bytes: Option<u64>,
    pub working_reserve_bytes: Option<u64>,
    /// `--max-running`: sequences run at once, at most.
    pub max_running: Option<u32>,
    pub gpu_throughput: bool,
    /// Checkpoint stride in pages. Packet SV-2, ONE_MIND.md §8.4.9.
    /// Verifying a recurrent model requires it. Serving reads it as `serve
    /// --prefix dag --checkpoint-stride`, in the server's pages.
    pub checkpoint_stride: Option<u32>,
    /// Report a SHA-256 of the weight tensors (reads every byte; never on by default).
    pub hash_weights: bool,
}

/// One model-level fact as a report line: its value, or what is missing and
/// which file key or file would state it.
fn fact_line<T>(
    out: &mut String,
    name: &str,
    fact: Fact<T>,
    supplied_by: &str,
    show: impl Fn(&T) -> String,
) {
    // Writing to a String cannot fail.
    let _ = match fact {
        Fact::Known(v) => writeln!(out, "  {name}={}", show(&v)),
        Fact::NotApplicable => writeln!(out, "  {name}=not applicable"),
        Fact::Unknown => writeln!(
            out,
            "  {name}=UNKNOWN (an identity refuses it; {supplied_by})"
        ),
    };
}

/// The model-level numbers (hole `H-DISCOVER-01`): the epsilon, the cap, the
/// tying, the rotary scaling, the experts and the weight format, each stated
/// or named as missing. Where a number came from a family rule, the
/// "taken from the reference" list below names the rule's effect.
fn write_numerics(out: &mut String, d: &om_engine_ir::model::ModelDescription) {
    let n = &d.numerics;
    let _ = writeln!(out, "  model-level numbers");
    fact_line(
        out,
        "norm_eps",
        n.norm_eps,
        "config.json rms_norm_eps or the family's own key",
        |e| e.to_string(),
    );
    fact_line(
        out,
        "logit_softcap",
        n.logit_softcap,
        "config.json final_logit_softcapping",
        |c| match c {
            LogitSoftcap::Absent => "none".to_string(),
            LogitSoftcap::Tanh(x) => format!("tanh cap {x}"),
        },
    );
    fact_line(
        out,
        "tied_embeddings",
        n.tied_embeddings,
        "config.json tie_word_embeddings, or a weight file without lm_head.weight",
        |t| t.to_string(),
    );
    fact_line(
        out,
        "rope_scaling",
        n.rope_scaling,
        "config.json rope_parameters",
        |_| "none".to_string(),
    );
    fact_line(
        out,
        "experts",
        d.experts,
        "config.json num_experts_per_tok or the family's own key",
        |e| format!("{} per layer, {} per token", e.count, e.top_k),
    );
    fact_line(
        out,
        "weight_format",
        n.weights,
        "needs a weight file: its header states the scale and bias element types",
        |w| format!("{w:?}"),
    );
}

/// The text `om-server intel --model <dir>` prints: the model as discovery
/// read it from the checkpoint, then the activation resolved for it on
/// `substrate` from what the operator stated.
///
/// An error means the checkpoint could not be read at all. A checkpoint
/// that is read and cannot be planned for is a report, not an error: the
/// report carries the refusal.
pub fn model_report(
    substrate: &Substrate,
    accelerator: &AcceleratorAnswer,
    request: &ModelRequest,
) -> Result<String, OmError> {
    let arch = om_engine_sys::describe_accelerator_arch();
    model_report_on(substrate, accelerator, &arch, request)
}

/// [`model_report`] for the architecture answer given.
fn model_report_on(
    substrate: &Substrate,
    accelerator: &AcceleratorAnswer,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    request: &ModelRequest,
) -> Result<String, OmError> {
    let checkpoint = om_discover::discover(&request.dir)?;
    let description = &checkpoint.description;
    let facts = description.facts();
    let mut out = String::new();
    // Writing to a String cannot fail.
    let _ = writeln!(out, "model, as discovery read it from the checkpoint");
    let _ = writeln!(out, "  dir={}", checkpoint.dir.display());
    let family = &checkpoint.family;
    let _ = writeln!(
        out,
        "  model_type=\"{}\" family={}",
        family.model_type,
        match family.status {
            FamilyStatus::Listed => "listed",
            FamilyStatus::Unlisted =>
                "unlisted (no reference-code facts are known for it; none were added)",
        }
    );
    if let Some(read_from) = family.read_from {
        let _ = writeln!(out, "  family facts read from: {read_from}");
    }
    let _ = writeln!(
        out,
        "  layers={} hidden_size={} vocab_size={} element_type={}",
        facts.layers.len(),
        description.hidden_size,
        facts.vocab_size,
        facts.dtype.map_or("not stated", |d| d.name())
    );
    let mut kinds: BTreeMap<(LayerKind, FfnKind), (u64, u64)> = BTreeMap::new();
    for l in &facts.layers {
        let entry = kinds.entry((l.kind, l.ffn)).or_default();
        entry.0 += 1;
        entry.1 += l.state_elems;
    }
    for ((kind, ffn), (count, state_elems)) in &kinds {
        let _ = writeln!(
            out,
            "  {count} x {} with {} feed-forward{}",
            kind.name(),
            ffn.name(),
            if kind.is_recurrent() {
                format!(" (recurrent state: {state_elems} elements per sequence in all)")
            } else {
                String::new()
            }
        );
    }
    let page_owners = facts
        .layers
        .iter()
        .filter(|l| l.kind.is_attention() && l.kv_source.is_none())
        .count();
    let _ = writeln!(out, "  attention layers that own K/V pages: {page_owners}");
    write_numerics(&mut out, description);

    let _ = writeln!(
        out,
        "\nnot stated by the checkpoint, taken from the reference"
    );
    let mut taken: Vec<String> = description
        .conventions
        .iter()
        .map(|c| c.name().to_string())
        .collect();
    let rope: Vec<om_engine_ir::model::RopeOrigin> = description
        .layers
        .iter()
        .filter_map(|l| match l.mixer {
            Mixer::Attention(a) => match a.position {
                Position::Rope { origin, .. } => Some(origin),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let count = |pick: fn(&om_engine_ir::model::RopeOrigin) -> Origin| {
        rope.iter()
            .filter(|o| pick(o) == Origin::ReferenceDefault)
            .count()
    };
    let (scheme, fraction) = (count(|o| o.scheme), count(|o| o.fraction));
    if scheme > 0 {
        taken.push(format!("rotary scheme on {scheme} attention layers"));
    }
    if fraction > 0 {
        taken.push(format!(
            "partial_rotary_factor=1 on {fraction} attention layers"
        ));
    }
    if taken.is_empty() {
        let _ = writeln!(out, "  nothing");
    }
    for line in &taken {
        let _ = writeln!(out, "  {line}");
    }

    let _ = writeln!(out, "\nweight files");
    if checkpoint.shards.is_empty() {
        let _ = writeln!(out, "  none in this directory");
    }
    for shard in &checkpoint.shards {
        let _ = writeln!(
            out,
            "  {}  file_bytes={} tensors={} tensor_bytes={}",
            shard.name,
            shard.seen.bytes,
            shard.header.tensors.len(),
            shard.header.data_bytes
        );
    }
    let _ = writeln!(
        out,
        "  tensor_bytes={} (all files)",
        checkpoint.tensor_bytes()
    );
    for (dtype, total) in checkpoint.tensor_dtypes() {
        let _ = writeln!(
            out,
            "  {dtype}: tensors={} bytes={}",
            total.tensors, total.bytes
        );
    }
    let _ = writeln!(
        out,
        "  manifest_fingerprint={} (config bytes, file names and sizes; not a hash of the weights)",
        hex(&checkpoint.manifest_fingerprint)
    );
    let digest = request
        .hash_weights
        .then(|| checkpoint.weights_digest())
        .transpose()?;
    if let Some(digest) = &digest {
        let _ = writeln!(
            out,
            "  weights_digest={} ({}: every tensor's name, element type, shape, length and data; read because --hash-weights)",
            hex(digest),
            om_discover::WEIGHTS_DIGEST_SCHEME
        );
    }

    let _ = writeln!(out, "\ntokenizer, as discovery read it from the checkpoint");
    let vocabulary = om_discover::vocabulary(&request.dir);
    let read = vocabulary.as_ref().map_err(Clone::clone);
    match read.and_then(|v| Ok((v, om_intel::tokenizer_plan(v)?))) {
        Ok((v, plan)) => {
            let _ = writeln!(out, "  class ({}): {}", RuleId::X1, plan.class);
            let _ = writeln!(
                out,
                "  pieces={} merges={} added_tokens={}",
                v.piece_count(),
                v.merges().len(),
                v.added().len()
            );
            let _ = writeln!(
                out,
                "  vocabulary_digest={} ({})",
                hex(v.digest()),
                om_discover::VOCAB_DIGEST_SCHEME
            );
            let _ = writeln!(
                out,
                "  transducer_program={} ({}, compiler version {}; {})",
                hex(plan.program.digest()),
                om_transduce::PROGRAM_DIGEST_SCHEME,
                om_transduce::COMPILER_VERSION,
                RuleId::X2
            );
        }
        Err(e) => {
            let _ = writeln!(out, "  not resolved: {e}");
        }
    }

    let _ = writeln!(out, "\nweights descriptor, for the engine's loader");
    let weights = checkpoint.weights();
    match &weights {
        Err(_) if checkpoint.shards.is_empty() => {
            let _ = writeln!(out, "  none: there is no weight file to describe");
        }
        Ok(w) => {
            let _ = writeln!(
                out,
                "  prefix=\"{}\" quant_bits={} quant_group_size={} quant_rules={} shards={}",
                w.prefix,
                w.quant_bits,
                w.quant_group_size,
                w.quant_rules.len(),
                w.shards.len()
            );
            match w.check_against(description) {
                Ok(()) => {
                    let _ = writeln!(out, "  the header's rules hold for this model");
                }
                Err(e) => {
                    let _ = writeln!(out, "  not loadable: {e}");
                }
            }
        }
        Err(e) => {
            let _ = writeln!(out, "  not readable: {e}");
        }
    }

    let _ = writeln!(out, "\nactivation on this machine");
    let (Some(purpose), Some(context_tokens)) = (request.purpose, request.context_tokens) else {
        let _ = writeln!(
            out,
            "  not resolved: state --purpose verify|serve and --context TOKENS. Nothing is assumed \
             for either."
        );
        return Ok(out);
    };
    // Serving holds the tensors the executor reads, which are all but the
    // towers it is told to leave unread; verifying against the oracle loads
    // none. A directory with no weight file states no size to hold.
    let read = match purpose {
        Purpose::Verify => None,
        Purpose::Serve if checkpoint.shards.is_empty() => None,
        Purpose::Serve => Some(
            weights
                .and_then(|w| checkpoint.towers(&w.prefix))
                .map(|towers| checkpoint.read_bytes(&towers.prefixes)),
        ),
    };
    // The serving plan is the server's own (below); this statement is what
    // the oracle's plan reads and what both report as stated.
    let operator = Operator {
        purpose,
        context_tokens,
        device_budget_bytes: request.device_budget_bytes,
        working_reserve_bytes: request.working_reserve_bytes,
        weights_bytes: read.as_ref().and_then(|r| r.as_ref().ok().copied()),
        max_running: request.max_running,
        prefix_reuse: true,
        checkpoint_stride: request.checkpoint_stride,
        // The oracle keeps no state outside the pool.
        states_outside_pool: 0,
    };
    let _ = writeln!(
        out,
        "  operator: purpose={} context_tokens={} device_budget_bytes={} working_reserve_bytes={} \
         weights_bytes={} max_running={}",
        match purpose {
            Purpose::Verify => "verify",
            Purpose::Serve => "serve",
        },
        context_tokens,
        stated(operator.device_budget_bytes),
        stated(operator.working_reserve_bytes),
        match (&read, purpose) {
            (Some(Ok(b)), _) => format!("{b} (tensor bytes the executor reads)"),
            (Some(Err(e)), _) => format!("not known ({e})"),
            (None, Purpose::Verify) => "none (verifying loads no weights)".to_string(),
            (None, Purpose::Serve) => "not known (no weight file in the directory)".to_string(),
        },
        stated(operator.max_running.map(u64::from)),
    );
    let device = match accelerator {
        AcceleratorAnswer::Device(a) => Some(a),
        AcceleratorAnswer::NoDevice | AcceleratorAnswer::Unread(_) => None,
    };
    let machine = Machine {
        substrate,
        accelerator: device,
    };
    match purpose {
        Purpose::Verify => write_activation(&mut out, &machine, &facts, &operator),
        Purpose::Serve => {
            let cfg = serve_config(request, context_tokens);
            let attach = || {
                if checkpoint.shards.is_empty() {
                    return Err(OmError::hole(HoleId::Discover01));
                }
                // The weight files are hashed once in a report: here only
                // where --hash-weights has not had them read above.
                let digest = match digest {
                    Some(d) => d,
                    None => checkpoint.weights_digest()?,
                };
                let read = mlx::checkpoint_facts(&checkpoint, &digest, &vocabulary?)?;
                Ok((read.proof, read.facts, read.weights_bytes))
            };
            write_served(&mut out, &machine, arch, &facts, attach, &cfg);
        }
    }
    write_kernel_network(&mut out, &machine, &facts, purpose, context_tokens);
    Ok(out)
}

/// What `serve --engine mlx` is configured with under the flags `request`
/// states; every other setting is the server's default.
fn serve_config(request: &ModelRequest, context_tokens: u32) -> MlxConfig {
    let defaults = MlxConfig::default();
    MlxConfig {
        context_tokens,
        max_running: request.max_running,
        gpu_throughput: request.gpu_throughput,
        device_budget_bytes: request.device_budget_bytes,
        working_reserve_bytes: request
            .working_reserve_bytes
            .unwrap_or(defaults.working_reserve_bytes),
        // `serve` takes a stride only with the typed DAG.
        prefix: match request.checkpoint_stride {
            Some(_) => PrefixChoice::Dag,
            None => PrefixChoice::Off,
        },
        checkpoint_stride: request.checkpoint_stride,
        ..defaults
    }
}

/// The activation section of the model report for verifying: every value with
/// its rule, or the refusal and what would answer it.
fn write_activation(
    out: &mut String,
    machine: &Machine<'_>,
    facts: &ModelFacts,
    operator: &Operator,
) {
    let result = resolve(machine.substrate, facts, operator);
    let width = result.as_ref().ok().map(|a| a.memory.max_running);
    let missing = matches!(&result, Err(OmError::Hole { .. }));
    match result {
        Ok(activation) => {
            write_choices(out, &activation.values(), &activation.kernels.bindings);
            let _ = writeln!(
                out,
                "  parity_receipts={}",
                activation.kernels.receipts.join(", ")
            );
            for note in &activation.notes {
                let _ = writeln!(out, "  note: {note}");
            }
        }
        Err(e) => write_refusal(
            out,
            &e,
            operator.device_budget_bytes,
            operator.working_reserve_bytes,
        ),
    }
    if !missing {
        let request = Request {
            context: operator.context_tokens,
            width: operator.max_running,
        };
        write_comparisons(
            out,
            compare(request, width, Some(1), |trial| {
                let op = Operator {
                    context_tokens: trial.context,
                    max_running: trial.width,
                    ..*operator
                };
                resolve(machine.substrate, facts, &op)
                    .ok()
                    .map(|a| a.memory.max_running)
            }),
        );
    }
}

fn write_comparisons(out: &mut String, rows: Vec<Comparison>) {
    if rows.is_empty() {
        return;
    }
    let flags = |r: Request| {
        let width = r
            .width
            .map(|n| format!(" --max-running {n}"))
            .unwrap_or_default();
        format!("--context {}{width}", r.context)
    };
    let _ = writeln!(out, "  Capacity probes (planner only, other settings unchanged). No model limit or throughput inferred.");
    for row in rows {
        let _ = write!(
            out,
            "    fits: {} (running {})",
            flags(row.accepted),
            row.running
        );
        if let Some(next) = row.refused {
            let _ = write!(out, " | refused: {}", flags(next));
        }
        out.push('\n');
    }
}

/// The activation section for serving: what `serve --engine mlx` would attach
/// and plan with `cfg` on this machine, from the server's own functions, or
/// its refusal. `checkpoint` reads the proven row, the facts and the weight
/// bytes; it is asked only once a kernel is found.
pub(crate) fn write_served(
    out: &mut String,
    machine: &Machine<'_>,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    facts: &ModelFacts,
    checkpoint: impl FnOnce() -> Result<(&'static Proven, MlxFacts, u64), OmError>,
    cfg: &MlxConfig,
) {
    let mut comparisons = Vec::new();
    let served = facts
        .validate()
        .and_then(|()| select_kernels(machine, arch, facts, Purpose::Serve))
        .and_then(|kernels| {
            let (proof, mlx_facts, weights_bytes) = checkpoint()?;
            // A kernel was selected, so the record holds a device.
            let device = machine.accelerator.ok_or(OmError::hole(HoleId::Accel01))?;
            let recurrence = cfg
                .recurrence
                .unwrap_or_else(|| mlx::served_recurrence(proof, device.kind, cfg.math));
            let (_, mlx_facts) = mlx::on_device(proof, mlx_facts, device.kind, recurrence)?;
            let bound = mlx::served_kernels(
                machine,
                arch,
                facts,
                mlx::served_rows(mlx_facts.page_tokens.value),
            )?
            .with_recurrence(recurrence);
            let plan = |config: &MlxConfig| {
                mlx::plan_sourced(facts, &mlx_facts, weights_bytes, Some(device), config)
            };
            let result = plan(cfg);
            if !matches!(&result, Err(OmError::Hole { .. })) {
                let request = Request {
                    context: cfg.context_tokens,
                    width: cfg.max_running,
                };
                let width = result.as_ref().ok().map(|p| p.sched.max_running);
                comparisons = compare(
                    request,
                    width,
                    (!cfg.gpu_throughput).then_some(mlx::MIN_RUNNING),
                    |trial| {
                        let candidate = MlxConfig {
                            context_tokens: trial.context,
                            max_running: trial.width,
                            ..cfg.clone()
                        };
                        plan(&candidate).ok().map(|p| p.sched.max_running)
                    },
                );
            }
            let planned = result?;
            Ok((
                kernels,
                mlx::attach_lines(&mlx_facts, &planned, &bound),
                bound,
            ))
        });
    match served {
        Ok((kernels, lines, bound)) => {
            write_choices(
                out,
                &choice_values(
                    SubstrateClass::of(machine.substrate),
                    Style::of(facts),
                    &kernels,
                    &thread_plan(machine.substrate),
                ),
                &kernels.bindings,
            );
            write_variants(out, &bound);
            for f in lines {
                let _ = writeln!(out, "  {}={} [{}]", f.name, f.value, f.source);
            }
        }
        Err(e) => write_refusal(
            out,
            &e,
            cfg.device_budget_bytes,
            Some(cfg.working_reserve_bytes),
        ),
    }
    write_comparisons(out, comparisons);
}

/// The values of an activation and the set of each layer kind.
fn write_choices(out: &mut String, values: &[Value], bindings: &[(LayerKind, KernelSetId)]) {
    for value in values {
        let _ = writeln!(out, "  {value}");
    }
    for (kind, set) in bindings {
        let _ = writeln!(out, "  {} -> {}", kind.name(), set.name());
    }
}

/// The variants of each operation across the bands the server binds.
fn write_variants(out: &mut String, served: &mlx::ServedKernels) {
    let mut bound: BTreeMap<Operation, BTreeSet<&str>> = BTreeMap::new();
    for (operation, variant) in served.bands.iter().flat_map(|(_, chosen)| chosen) {
        bound.entry(*operation).or_default().insert(variant.name());
    }
    for (operation, variants) in bound {
        let _ = writeln!(
            out,
            "  {operation} -> {}",
            variants.into_iter().collect::<Vec<_>>().join(", ")
        );
    }
}

fn write_refusal(out: &mut String, e: &OmError, budget: Option<u64>, reserve: Option<u64>) {
    let _ = writeln!(out, "  not resolved: {e}");
    if let OmError::Hole { id, .. } = e {
        let _ = writeln!(out, "  {}", what_would_fill(*id, budget, reserve));
    }
}

/// The kernel network section of the model report (ONE_MIND.md §3.4.5,
/// K-R7): per operation the model's forward pass needs, the variant this
/// build holds on this machine or the hole, in the two bands the stated
/// context gives (one decode row; one full prefill chunk), and which draft
/// lengths could be put before the regulator. The section says which bands
/// it prints and that the others are not printed.
///
/// `machine` carries the accelerator record the probe answered with: the
/// served MLX variants need the device and its unified memory, and are set
/// aside by name where the record is absent.
fn write_kernel_network(
    out: &mut String,
    machine: &Machine<'_>,
    facts: &ModelFacts,
    purpose: Purpose,
    context_tokens: u32,
) {
    let _ = writeln!(
        out,
        "\nkernel network: what each operation of this model's forward pass is computed by here"
    );
    let _ = writeln!(
        out,
        "  (a kernel set above accepts layer kinds; these rows are the arithmetic. The oracle's \
         recurrences and logits are a generated toy for scheduling and paging tests and are no \
         row)"
    );
    let registry = match Registry::shipped() {
        Ok(registry) => registry,
        Err(e) => {
            let _ = writeln!(out, "  cannot be listed: {e}");
            return;
        }
    };
    let needs = match needs(facts) {
        Ok(needs) => needs,
        Err(e) => {
            let _ = writeln!(out, "  cannot be listed: {e}");
            if let Some(hole) = e.hole() {
                let _ = writeln!(out, "  {}", hole_line(hole));
            }
            return;
        }
    };
    let _ = writeln!(
        out,
        "  bands shown: 2 of the bands this context has, the decode pass of one row and the \
         prefill pass of one chunk. The other row counts and every verify band are not printed; \
         the speculation line covers the verify bands of one sequence alone"
    );
    let bands = [
        (Phase::Decode, 1),
        (
            Phase::PrefillChunk,
            PREFILL_CHUNK.min(context_tokens.max(1)),
        ),
    ];
    for (phase, rows) in bands {
        let band = match Band::of(phase, rows, context_tokens) {
            Ok(band) => band,
            Err(e) => {
                let _ = writeln!(out, "  no band: {e}");
                continue;
            }
        };
        let _ = writeln!(out, "  band [{band}]");
        let rows = coverage(&registry, machine, &needs, purpose, band);
        for row in &rows {
            let _ = writeln!(out, "    {}", covered_line(row));
        }
        let missing = rows.iter().filter(|r| r.answer.is_err()).count();
        let _ = writeln!(
            out,
            "    {} of {} operations have a variant",
            rows.len() - missing,
            rows.len()
        );
    }
    let _ = writeln!(
        out,
        "  speculation: draft lengths 1 to {MAX_DRAFTS} for one sequence alone at this context"
    );
    let candidates: Vec<Candidate> = (1..=MAX_DRAFTS)
        .map(|draft_len| Candidate {
            draft_len,
            lanes: 0,
        })
        .collect();
    let pass = Pass {
        purpose,
        // The last step that still fits the stated context.
        context_tokens: context_tokens.saturating_sub(1),
        other_rows: 0,
        other_context_tokens: 0,
    };
    let answer = speculation_options(&registry, machine, &needs, &pass, &candidates);
    out.push_str(&speculation_lines(&answer, candidates.len()));
    write_operation_coverage(out, &registry, machine, &needs, purpose, context_tokens);
}

/// Every band of `phase` a pass at a context of up to `context_tokens` can
/// fall in: a prefill chunk of up to [`PREFILL_CHUNK`] rows, a decode or
/// verify pass of any rows once a token is held (a context of two or more
/// after the step).
fn bands_of(phase: Phase, context_tokens: u32) -> Vec<Band> {
    let (rows, min_context) = match phase {
        Phase::PrefillChunk => (
            RowSpan {
                min: 1,
                max: PREFILL_CHUNK,
            },
            1,
        ),
        Phase::Decode | Phase::Verify => (RowSpan::ANY, 2),
    };
    if context_tokens < min_context {
        return Vec::new();
    }
    bands_within(
        phase,
        rows,
        ContextSpan {
            min: min_context,
            max: context_tokens,
        },
    )
}

/// The coverage section of the model report (K-R7): for each operation the
/// model needs, with the weight format it reads, and for each phase, how
/// many of the phase's bands at the stated context have a variant, which
/// variants (with the dequantization form of each and the cost the
/// registry holds for this substrate class, or `H-CALIB-01`), and the
/// first band without one, with its hole.
fn write_operation_coverage(
    out: &mut String,
    registry: &Registry<'_>,
    machine: &Machine<'_>,
    needs: &[Need],
    purpose: Purpose,
    context_tokens: u32,
) {
    let class = SubstrateClass::of(machine.substrate);
    let _ = writeln!(
        out,
        "  coverage per operation over every band of a context up to {context_tokens} tokens \
         [K-R7]"
    );
    let per_phase: Vec<(Phase, Vec<Band>, Vec<Vec<Covered<'_>>>)> = Phase::ALL
        .iter()
        .map(|&phase| {
            let bands = bands_of(phase, context_tokens);
            let rows = bands
                .iter()
                .map(|&band| coverage(registry, machine, needs, purpose, band))
                .collect();
            (phase, bands, rows)
        })
        .collect();
    for (i, need) in needs.iter().enumerate() {
        let weights = match &need.weights {
            Fact::Known(w) => format!(" weights={w:?}"),
            Fact::NotApplicable => String::new(),
            Fact::Unknown => " weights=not stated".to_string(),
        };
        let _ = writeln!(out, "    {}{weights}", need.operation);
        for (phase, bands, rows) in &per_phase {
            let mut used: Vec<(KernelVariant, String)> = Vec::new();
            let mut first_missing = None;
            let mut covered = 0usize;
            for (band, row) in bands.iter().zip(rows) {
                match &row[i].answer {
                    Ok(entry) => {
                        covered += 1;
                        if !used.iter().any(|(v, _)| *v == entry.variant) {
                            let form = entry.form.map_or(String::new(), |f| format!("{f}, "));
                            let cost = match entry.cost_or_hole(class, *band) {
                                Ok(c) => format!(
                                    "{} ns/row, {} B/row, ledger {}",
                                    c.ns_per_row, c.bytes_per_row, c.ledger
                                ),
                                Err(hole) => format!("cost {}", hole.code()),
                            };
                            used.push((entry.variant, format!("{} [{form}{cost}]", entry.variant)));
                        }
                    }
                    Err(none) if first_missing.is_none() => {
                        first_missing = Some(format!("[{band}] ({})", none.hole().code()));
                    }
                    Err(_) => {}
                }
            }
            let names: Vec<&str> = used.iter().map(|(_, s)| s.as_str()).collect();
            let _ = write!(
                out,
                "      {}: {covered} of {} bands",
                phase.name(),
                bands.len()
            );
            if !names.is_empty() {
                let _ = write!(out, "; {}", names.join(", "));
            }
            if let Some(m) = first_missing {
                let _ = write!(out, "; first without a variant: {m}");
            }
            let _ = writeln!(out);
        }
    }
}

/// The lines under the report's speculation heading: the draft lengths that
/// may be offered (the default, always first, is not a draft and is not
/// listed), the first withheld one with its reason, or why there is nothing
/// to offer. A refusal that is a hole is printed as that hole, with what
/// would close it.
fn speculation_lines(answer: &Result<SpeculationOptions, Refusal>, asked: usize) -> String {
    let mut out = String::new();
    match answer {
        Ok(options) => {
            let offered: Vec<String> = options
                .offered
                .iter()
                .skip(1)
                .map(|o| o.candidate.draft_len.to_string())
                .collect();
            let _ = writeln!(
                out,
                "    may be offered to the regulator: {}",
                if offered.is_empty() {
                    "none; the step with no draft is the only option, so nothing is decided"
                        .to_string()
                } else {
                    offered.join(", ")
                }
            );
            if let Some(first) = options.withheld.first() {
                let _ = writeln!(
                    out,
                    "    withheld: {} of {asked}; draft length {}: {}",
                    options.withheld.len(),
                    first.candidate.draft_len,
                    first.why
                );
            }
        }
        Err(e) => {
            let _ = writeln!(
                out,
                "    nothing to offer: the step with no draft cannot run. {e}"
            );
            if let Some(hole) = e.hole() {
                let _ = writeln!(out, "    {}", hole_line(hole));
            }
        }
    }
    out
}

/// The typed hole of a kernel-network refusal, made an `OmError` here at the
/// edge, with what would close it.
fn hole_line(hole: HoleId) -> String {
    format!("{}. {}", OmError::hole(hole), what_would_fill_network(hole))
}

/// For a hole the kernel network answered with: what is missing for the one
/// operation in the one band the refusal names. The ids are the resolver's;
/// what is missing behind one is not, so the texts are separate from
/// [`what_would_fill`].
fn what_would_fill_network(hole: HoleId) -> &'static str {
    match hole {
        HoleId::Kernel01 => {
            "missing: a registered variant that computes the operation named in the band named \
             on this machine. A variant enters the registry with its kernel in native/ and a \
             parity receipt for the substrate class."
        }
        HoleId::Calib01 => {
            "missing: a measured cost for each variant named, on this substrate class and in the \
             band's phase. A cost enters the registry with the ledger row it was read from."
        }
        HoleId::Discover01 => {
            "missing: a fact the model's description does not state (the format the operation's \
             weights are stored in, or a layer's position scheme). Discovery reads it from the \
             checkpoint; nothing is assumed in its place."
        }
        _ => "this hole is the one to close; ONE_MIND.md has its row.",
    }
}

fn covered_line(row: &Covered<'_>) -> String {
    let need = &row.need;
    let whom = match (need.layers.len(), need.model_level) {
        (0, _) => "model".to_string(),
        (n, true) => format!("{n} layers and the model"),
        (n, false) => format!("{n} layers"),
    };
    match &row.answer {
        Ok(entry) => match entry.form {
            Some(form) => format!("{} ({whom}) -> {} [{form}]", need.operation, entry.variant),
            None => format!("{} ({whom}) -> {}", need.operation, entry.variant),
        },
        Err(none) => {
            let mut line = format!("{} ({whom}) -> none ({}", need.operation, none.hole());
            if !none.unranked.is_empty() {
                let names: Vec<&str> = none.unranked.iter().map(|v| v.name()).collect();
                let _ = write!(
                    line,
                    "; several variants fit and cannot be ranked, no measured cost here for: {}",
                    names.join(", ")
                );
            }
            if !none.tied.is_empty() {
                let names: Vec<&str> = none.tied.iter().map(|v| v.name()).collect();
                let _ = write!(
                    line,
                    "; several variants fit and tied on measured cost: {}",
                    names.join(", ")
                );
            }
            for (variant, why) in &none.set_aside {
                let _ = write!(line, "; {variant}: {why}");
            }
            line.push(')');
            line
        }
    }
}

/// For a hole the resolver answered with: what was missing here and what,
/// if anything, the operator can state in its place.
fn what_would_fill(hole: HoleId, budget: Option<u64>, reserve: Option<u64>) -> &'static str {
    match hole {
        HoleId::Accel01 if budget.is_none() => {
            "missing: the bytes the device may hold. No accelerator probe supplied them here; \
             state --device-budget BYTES."
        }
        HoleId::Calib01 if reserve.is_none() => {
            "missing: the bytes kept free for the forward pass. No calibration run supplies them \
             yet; state --working-reserve BYTES."
        }
        HoleId::Discover01 => {
            "missing: the size of the weights. The directory has no weight file, so nothing can \
             be stated for it."
        }
        HoleId::Kernel01 => {
            "missing: a device for the kernel network. Its throughput kernels run on an \
             accelerator this record does not hold; the reference oracle, which never serves, \
             is what --purpose verify plans against."
        }
        _ => "this hole is the one to close; ONE_MIND.md has its row.",
    }
}

fn stated(value: Option<u64>) -> String {
    value.map_or("not stated".to_string(), |v| v.to_string())
}

/// The machine record for `GET /v1/engine`.
pub fn machine_json(s: &Substrate) -> serde_json::Value {
    serde_json::json!({
        "os": s.os.name(),
        "arch": s.arch.name(),
        "logical_cores": s.logical_cores,
        "perf_cores": s.perf_cores,
        "memory_bytes": s.memory_bytes,
        "page_bytes": s.page_bytes,
        "backends": Backend::ALL
            .iter()
            .filter(|b| s.backends.has(**b))
            .map(|b| b.name())
            .collect::<Vec<_>>(),
        "cpu": s.cpu_name,
    })
}

/// The accelerator record for `GET /v1/engine`. `probed` says whether the
/// platform was asked; `present` exists only when it was.
pub fn accelerator_json(a: &AcceleratorAnswer) -> serde_json::Value {
    match a {
        AcceleratorAnswer::Device(d) => serde_json::json!({
            "probed": true,
            "present": true,
            "kind": d.kind.name(),
            "unified_memory": d.unified_memory,
            "working_set_bytes": d.working_set_bytes,
            "max_buffer_bytes": d.max_buffer_bytes,
            "name": d.name,
        }),
        AcceleratorAnswer::NoDevice => serde_json::json!({ "probed": true, "present": false }),
        AcceleratorAnswer::Unread(e) => {
            serde_json::json!({ "probed": false, "reason": e.to_string() })
        }
    }
}

/// The kernel sets and whether each is usable on `s`: the registered ones,
/// then the served set, which has no fixed storage type and is certified by
/// the arch id `arch` states (AI-S2).
pub fn kernel_sets_json(
    s: &Substrate,
    arch: &Result<Option<AcceleratorArch>, OmError>,
) -> serde_json::Value {
    let served = KernelSetId::MlxNetwork;
    let rows = if s.backends.has(Backend::Mlx) {
        cert_key(Backend::Mlx, s, arch).and_then(|key| {
            let rows = network_rows(&key)?;
            Ok(format!(
                "ledger rows {} under key {key}; proven: {}",
                rows.join(", "),
                mlx::on_this_engine(&rows)
            ))
        })
    } else {
        Err(OmError::Refused(
            Ineligible::BackendNotCompiled(Backend::Mlx).to_string(),
        ))
    };
    let (usable, detail) = match rows {
        Ok(detail) => (true, detail),
        Err(why) => (false, why.to_string()),
    };
    let served = serde_json::json!({
        "name": served.name(),
        "class": KernelClass::Throughput.name(),
        "backend": Backend::Mlx.name(),
        "storage": null,
        "usable": usable,
        "detail": detail,
    });
    REGISTRY
        .iter()
        .map(|set| {
            let (usable, detail) = match set.usable_on(s) {
                Ok(row) => (true, format!("ledger row {row}")),
                Err(why) => (false, why.to_string()),
            };
            serde_json::json!({
                "name": set.id.name(),
                "class": set.class.name(),
                "backend": set.backend.name(),
                "storage": set.storage.to_string(),
                "usable": usable,
                "detail": detail,
            })
        })
        .chain([served])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_names_this_machine_its_kernel_sets_and_every_open_hole() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let accelerator = AcceleratorAnswer::from(om_engine_sys::describe_accelerator());
        let text = report(&machine, &accelerator);
        println!("{text}");
        assert!(text.contains(&machine.to_string()));
        assert!(text.contains(&accelerator.to_string()));
        // A platform with no accelerator probe says so by naming the hole. A
        // platform with one never answers with that hole: macOS (Metal), and
        // a build holding the MLX executor elsewhere, which states the device
        // it was compiled for (PORT-1).
        let unprobed = accelerator == AcceleratorAnswer::Unread(OmError::hole(HoleId::Accel01));
        assert_eq!(
            unprobed,
            !cfg!(any(target_os = "macos", feature = "mlx")),
            "{accelerator}"
        );
        assert!(text.contains("reference-oracle  class=oracle backend=reference storage=f32"));
        for hole in [
            HoleId::Kernel01,
            HoleId::Accel01,
            HoleId::Discover01,
            HoleId::Calib01,
            HoleId::Engine01,
        ] {
            assert!(text.contains(hole.code()), "{hole} is missing");
        }
        for r in RuleId::ALL {
            assert!(text.contains(r.code()), "{r} is missing");
        }
        assert_eq!(
            report(&machine, &accelerator),
            text,
            "the report is a function of the record"
        );
    }

    #[test]
    fn the_arch_report_keys_the_oracle_by_cpu_isa_and_names_an_unread_device() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let arch = om_engine_sys::describe_accelerator_arch();
        let text = arch_report(&machine, &arch);
        println!("{text}");
        let key = format!(
            "reference@cpu:{}-{}",
            machine.os.name(),
            machine.arch.name()
        );
        assert!(text.contains(&key), "{text}");
        assert!(text.contains("reference-oracle  receipt R-00"), "{text}");
        #[cfg(not(any(target_os = "macos", feature = "mlx")))]
        assert!(text.contains(&format!("not read: {}", OmError::hole(HoleId::Accel01))));
        assert_eq!(
            arch_report(&machine, &arch),
            text,
            "a function of the record"
        );
    }

    #[test]
    fn the_three_accelerator_answers_stay_distinct_in_text_and_json() {
        // The device record is the one the owner's M1 measured (ONE_MIND.md
        // ledger row R-006).
        let m1 = AcceleratorAnswer::from(Ok(Some(Accelerator {
            kind: om_engine_ir::substrate::AcceleratorKind::Metal,
            unified_memory: true,
            working_set_bytes: Some(5_726_633_984),
            max_buffer_bytes: Some(4_294_967_296),
            name: Some("Apple M1".into()),
        })));
        assert_eq!(
            m1.to_string(),
            "kind=metal unified_memory=yes working_set_bytes=5726633984 \
             max_buffer_bytes=4294967296 name=\"Apple M1\""
        );
        assert_eq!(
            accelerator_json(&m1),
            serde_json::json!({
                "probed": true,
                "present": true,
                "kind": "metal",
                "unified_memory": true,
                "working_set_bytes": 5_726_633_984u64,
                "max_buffer_bytes": 4_294_967_296u64,
                "name": "Apple M1",
            })
        );
        let none = AcceleratorAnswer::from(Ok(None));
        assert_eq!(none.to_string(), "the platform reported no device");
        assert_eq!(
            accelerator_json(&none),
            serde_json::json!({ "probed": true, "present": false })
        );
        let hole = OmError::hole(HoleId::Accel01);
        let unread = AcceleratorAnswer::from(Err(hole.clone()));
        assert_eq!(unread.to_string(), format!("not read: {hole}"));
        assert_eq!(
            accelerator_json(&unread),
            serde_json::json!({ "probed": false, "reason": hole.to_string() })
        );
    }

    /// The real Qwen3.6 configuration (`crates/om-discover/testdata`, hash
    /// in its MANIFEST.sha256) in a directory of its own. No weight file is
    /// written: none is in the repository, and the report has to say so.
    struct ConfigOnly(std::path::PathBuf);

    impl ConfigOnly {
        fn new(name: &str) -> ConfigOnly {
            let dir =
                std::env::temp_dir().join(format!("om-server-intel-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("config.json"),
                include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json"),
            )
            .unwrap();
            ConfigOnly(dir)
        }

        fn request(&self) -> ModelRequest {
            ModelRequest {
                dir: self.0.clone(),
                purpose: None,
                context_tokens: None,
                device_budget_bytes: None,
                working_reserve_bytes: None,
                max_running: None,
                gpu_throughput: false,
                checkpoint_stride: None,
                hash_weights: false,
            }
        }
    }

    impl Drop for ConfigOnly {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The M1's records (R-003, R-006) with the MLX backend compiled in: the
    /// report names the network set and the receipts its arch id has.
    #[test]
    fn the_report_names_the_network_set_and_its_receipts_under_the_arch_key() {
        let (machine, metal) = m1_mlx();
        let metal = AcceleratorAnswer::Device(metal);
        let text = report(&machine, &metal);
        assert!(
            text.contains("  mlx-network  class=throughput backend=mlx: no fixed set"),
            "{text}"
        );
        assert!(!text.contains("a serving activation answers"), "{text}");
        for (id, line) in [
            ("applegpu_g13g", "mlx-network  receipts R-030, R-036"),
            (
                "applegpu_g15s",
                "mlx-network  refused: kernel set mlx-network: no parity receipt",
            ),
        ] {
            let text = arch_report(&machine, &metal_arch(id));
            assert!(text.contains(line), "{text}");
        }
    }

    /// GET /v1/engine lists the served set beside the oracle, usable only
    /// where a row was read on the device's arch id.
    #[test]
    fn the_kernel_sets_list_states_the_served_set() {
        let (machine, metal) = m1_mlx();
        let list = |machine: &Substrate, id: &str| {
            let id = om_engine_ir::substrate::ArchId::new(id).unwrap();
            let arch = AcceleratorArch::from_masks(metal.kind, Some(id), 0, 0, 0, 0, None);
            kernel_sets_json(machine, &arch.map(Some))
        };
        let sets = list(&machine, "applegpu_g13g");
        assert_eq!(sets[0]["name"], "reference-oracle");
        assert_eq!(
            sets[1],
            serde_json::json!({
                "name": "mlx-network",
                "class": "throughput",
                "backend": "mlx",
                "storage": null,
                "usable": true,
                "detail": "ledger rows R-030, R-036 under key mlx@applegpu_g13g; proven: \
                           none for this engine (read on older native sources: R-030|R-036)",
            })
        );
        let other = list(&machine, "applegpu_g15s");
        assert_eq!(other[1]["usable"], false);
        let why = other[1]["detail"].as_str().unwrap();
        assert!(
            why.contains("no parity receipt for mlx@applegpu_g15s"),
            "{why}"
        );
        let without = Substrate {
            backends: om_engine_ir::substrate::Backends::of(&[Backend::Reference]),
            ..machine
        };
        let none = list(&without, "applegpu_g13g");
        assert_eq!(none[1]["usable"], false);
    }

    /// The serving plan of `intel` is configured as `serve` would be.
    #[test]
    fn intel_configures_the_serving_plan_as_serve_would() {
        let request = ModelRequest {
            dir: PathBuf::from("/m"),
            purpose: Some(Purpose::Serve),
            context_tokens: Some(2048),
            device_budget_bytes: None,
            working_reserve_bytes: None,
            max_running: None,
            gpu_throughput: false,
            checkpoint_stride: None,
            hash_weights: false,
        };
        let served = MlxConfig {
            context_tokens: 2048,
            ..MlxConfig::default()
        };
        assert_eq!(serve_config(&request, 2048), served);
        let stated = ModelRequest {
            device_budget_bytes: Some(4 << 30),
            working_reserve_bytes: Some(2 << 30),
            max_running: Some(3),
            checkpoint_stride: Some(4),
            gpu_throughput: true,
            ..request
        };
        assert_eq!(
            serve_config(&stated, 2048),
            MlxConfig {
                device_budget_bytes: Some(4 << 30),
                working_reserve_bytes: 2 << 30,
                max_running: Some(3),
                prefix: PrefixChoice::Dag,
                checkpoint_stride: Some(4),
                gpu_throughput: true,
                ..served
            }
        );
    }

    /// AI-M0: a device that reports a working set leaves no budget to state.
    #[test]
    fn the_machine_report_names_no_budget_hole_where_a_working_set_is_read() {
        let (machine, metal) = m1_mlx();
        let line = "device memory budget (the operator states it)";
        let with = report(&machine, &AcceleratorAnswer::Device(metal));
        assert!(!with.contains(line), "{with}");
        let without = report(&machine, &AcceleratorAnswer::NoDevice);
        assert!(without.contains(line), "{without}");
    }

    fn metal_arch(id: &str) -> Result<Option<AcceleratorArch>, OmError> {
        Ok(Some(
            AcceleratorArch::from_masks(
                om_engine_ir::substrate::AcceleratorKind::Metal,
                Some(om_engine_ir::substrate::ArchId::new(id).unwrap()),
                0,
                0,
                0,
                0,
                None,
            )
            .unwrap(),
        ))
    }

    /// DIS-1 on the 8-bit checkpoint itself: the M1's report gives the row's
    /// plan for its own configuration and refuses an edited one.
    #[test]
    fn a_serving_report_plans_for_the_rows_configuration_only() {
        let Some(from) = std::env::var_os("OM_MLX_MODEL_8BIT").map(PathBuf::from) else {
            println!("not run: OM_MLX_MODEL_8BIT is unset");
            return;
        };
        let (machine, metal) = m1_mlx();
        let dir = ConfigOnly::new("proven");
        for name in [
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ] {
            std::os::unix::fs::symlink(from.join(name), dir.0.join(name)).unwrap();
        }
        let own = std::fs::read_to_string(from.join("config.json")).unwrap();
        let edited = own.replace("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": 2e-06");
        let serve = ModelRequest {
            purpose: Some(Purpose::Serve),
            context_tokens: Some(2048),
            ..dir.request()
        };
        for (config, said) in [
            (own, "  page_tokens=64 [PR-MLX-3 row R-030"),
            (
                edited,
                "but not its configuration, or a weight file's name or size",
            ),
        ] {
            std::fs::write(dir.0.join("config.json"), config).unwrap();
            let device = AcceleratorAnswer::Device(metal.clone());
            let arch = metal_arch("applegpu_g13g");
            let text = model_report_on(&machine, &device, &arch, &serve).unwrap();
            assert!(text.contains(said), "{text}");
        }
    }

    #[test]
    fn a_model_report_states_what_was_read_and_assumes_nothing_that_was_not_stated() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let dir = ConfigOnly::new("read");
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &dir.request()).unwrap();
        println!("{text}");
        for line in [
            "  model_type=\"qwen3_5_moe_text\" family=listed",
            "  layers=40 hidden_size=2048 vocab_size=248320 element_type=bf16",
            "  10 x full_attention with moe feed-forward",
            "  30 x gated_delta with moe feed-forward (recurrent state: 16465920 elements per \
             sequence in all)",
            "  attention layers that own K/V pages: 10",
            "  none in this directory",
            "not stated by the checkpoint, taken from the reference",
            "  norm-eps(reference-default)",
            "  logit-softcap(reference-default)",
            "  tied-embeddings(reference-default)",
            "  model-level numbers",
            "  norm_eps=0.000001 (bits 0x358637bd)",
            "  logit_softcap=none",
            "  tied_embeddings=false",
            "  rope_scaling=none",
            "  experts=256 per layer, 8 per token",
            "  weight_format=UNKNOWN (an identity refuses it; needs a weight file: its header \
             states the scale and bias element types)",
            "  none: there is no weight file to describe",
            "  not resolved: state --purpose verify|serve and --context TOKENS. Nothing is \
             assumed for either.",
        ] {
            assert!(text.lines().any(|l| l == line), "missing line: {line}");
        }
        assert!(text.contains("not a hash of the weights"));
    }

    /// What a hole asks of the operator is asked only while it is unstated,
    /// and a decode pass needs a context of two.
    #[test]
    fn a_stated_budget_is_not_asked_for_again() {
        for (hole, budget, reserve, asks) in [
            (HoleId::Accel01, None, Some(1), "state --device-budget"),
            (HoleId::Calib01, Some(1), None, "state --working-reserve"),
        ] {
            assert!(what_would_fill(hole, budget, reserve).contains(asks));
            let given = what_would_fill(hole, Some(1), Some(1));
            assert!(!given.contains(asks), "{given}");
        }
        assert_eq!(
            (stated(Some(5)), stated(None)),
            ("5".into(), "not stated".into())
        );
        assert!(bands_of(Phase::Decode, 1).is_empty());
        assert!(!bands_of(Phase::Decode, 2).is_empty());
    }

    #[test]
    fn the_weights_digest_is_reported_only_when_asked_and_refused_without_weights() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let dir = ConfigOnly::new("digest");
        let asked = ModelRequest {
            hash_weights: true,
            ..dir.request()
        };
        // No weight file: the digest is refused, not reported as a value.
        let refused = model_report(&machine, &AcceleratorAnswer::NoDevice, &asked)
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("discover.weights_digest: the checkpoint has no weight file"),
            "{refused}"
        );

        // One tensor, four bytes. The file is this test's own, written to
        // carry bytes for the digest; it is no model's weights.
        let header = r#"{"t":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&[1, 2, 3, 4]);
        std::fs::write(dir.0.join("model.safetensors"), file).unwrap();

        let silent = model_report(&machine, &AcceleratorAnswer::NoDevice, &dir.request()).unwrap();
        assert!(!silent.contains("weights_digest="), "{silent}");
        // A weight file that cannot be described is not said to be missing.
        assert!(
            !silent.contains("there is no weight file to describe"),
            "{silent}"
        );
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &asked).unwrap();
        let line = text
            .lines()
            .find(|l| l.trim_start().starts_with("weights_digest="))
            .unwrap_or_else(|| panic!("no digest line in:\n{text}"));
        let value = line.trim_start().trim_start_matches("weights_digest=");
        assert_eq!(value.split(' ').next().unwrap().len(), 64, "{line}");
        assert!(line.contains("om-weights-digest-v1"), "{line}");
    }

    /// AIN-9: the weights a serving plan holds leave out the tower the
    /// configuration declares; with none declared nothing says a tensor
    /// outside the text model may be left unread, and no figure is given.
    #[test]
    fn a_serving_report_counts_the_weights_the_executor_reads() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let dir = ConfigOnly::new("read-bytes");
        // Tensors of the file format's layout; they are no model's weights.
        let header = r#"{"language_model.model.embed_tokens.weight":{"dtype":"U32","shape":[2,8],"data_offsets":[0,64]},"language_model.model.embed_tokens.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[64,68]},"language_model.model.embed_tokens.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[68,72]},"language_model.model.layers.0.linear_attn.conv1d.weight":{"dtype":"BF16","shape":[2,4,1],"data_offsets":[72,88]},"language_model.model.layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[88,96]},"vision_tower.patch_embed.weight":{"dtype":"BF16","shape":[16],"data_offsets":[96,128]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.resize(file.len() + 128, 0);
        std::fs::write(dir.0.join("model.safetensors"), file).unwrap();
        let path = dir.0.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["quantization"] = serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
        let serve = ModelRequest {
            purpose: Some(Purpose::Serve),
            context_tokens: Some(8192),
            ..dir.request()
        };
        let report = |config: &serde_json::Value| {
            std::fs::write(&path, config.to_string()).unwrap();
            model_report(&machine, &AcceleratorAnswer::NoDevice, &serve).unwrap()
        };
        let undeclared = report(&config);
        assert!(
            undeclared.contains(" weights_bytes=not known (discover.towers: "),
            "{undeclared}"
        );
        config["vision_config"] = serde_json::json!({});
        let text = report(&config);
        assert!(text.contains("  tensor_bytes=128 (all files)\n"), "{text}");
        assert!(
            text.contains(" weights_bytes=96 (tensor bytes the executor reads)"),
            "{text}"
        );
        // What the attach and the served plan of `intel` are both given.
        let checkpoint = om_discover::discover(&dir.0).unwrap();
        let read = mlx::read_unproven(&checkpoint);
        assert_eq!(read.weights_bytes, 96);
        // The widths `--math fixed` is sized from come with them.
        assert!(read.weights.gated_delta.is_some());
        assert_eq!(read.facts.gated_delta, read.weights.gated_delta);
    }

    #[test]
    fn a_model_report_resolves_a_verify_plan_and_names_each_missing_input() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let dir = ConfigOnly::new("plan");
        let verify = ModelRequest {
            purpose: Some(Purpose::Verify),
            context_tokens: Some(8192),
            ..dir.request()
        };
        // No device budget: the hole that would have supplied it, and the flag.
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &verify).unwrap();
        assert!(text.contains(&format!("not resolved: {}", OmError::hole(HoleId::Accel01))));
        assert!(text.contains("state --device-budget BYTES."), "{text}");
        assert!(!text.contains("Capacity probes"));
        // A budget and no reserve: the next missing input.
        let budgeted = ModelRequest {
            device_budget_bytes: Some(5 << 30),
            ..verify.clone()
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &budgeted).unwrap();
        assert!(text.contains(&format!("not resolved: {}", OmError::hole(HoleId::Calib01))));
        assert!(text.contains("state --working-reserve BYTES."), "{text}");
        // Everything stated: the plan, each value with its rule.
        let stated = ModelRequest {
            working_reserve_bytes: Some(512 << 20),
            // This test states the stride. 256 pages: the plan can resolve.
            checkpoint_stride: Some(256),
            ..budgeted.clone()
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &stated).unwrap();
        println!("{text}");
        // The plan is resolved. The one thing that is not is the tokenizer:
        // this test's checkpoint folder holds no tokenizer.json.
        assert_eq!(text.matches("not resolved").count(), 1, "{text}");
        assert!(
            text.contains("  not resolved: discover.tokenizer.json: cannot be read (path="),
            "{text}"
        );
        assert!(
            text.contains("full_attention -> reference-oracle"),
            "{text}"
        );
        assert!(text.contains("gated_delta -> reference-oracle"), "{text}");
        for r in [RuleId::K1, RuleId::M1, RuleId::T1] {
            assert!(text.contains(r.code()), "{r} is missing\n{text}");
        }
        assert!(text.contains("Capacity probes"), "{text}");
        let crowded = ModelRequest {
            max_running: Some(4096),
            ..stated.clone()
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &crowded).unwrap();
        assert!(text.contains("not resolved: intel.memory: max_running does not fit"));
        assert!(
            text.contains("fits: --context 8192 --max-running ")
                && text.contains("| refused: --context 8192"),
            "{text}"
        );
        // Serving: no throughput kernel set exists, and the report says so.
        let serve = ModelRequest {
            purpose: Some(Purpose::Serve),
            ..stated
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &serve).unwrap();
        assert!(text.contains("weights_bytes=not known (no weight file in the directory)"));
        assert!(text.contains(&format!(
            "not resolved: {}",
            OmError::hole(HoleId::Kernel01)
        )));
        assert!(
            text.contains("the reference oracle, which never serves"),
            "{text}"
        );
    }

    #[test]
    fn a_model_report_lists_the_kernel_network_per_operation_and_names_each_hole() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let dir = ConfigOnly::new("network");
        // Without a purpose and a context there is no band, and no section.
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &dir.request()).unwrap();
        assert!(!text.contains("kernel network"), "{text}");
        let stated = ModelRequest {
            purpose: Some(Purpose::Verify),
            context_tokens: Some(8192),
            device_budget_bytes: Some(5 << 30),
            working_reserve_bytes: Some(512 << 20),
            ..dir.request()
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &stated).unwrap();
        assert!(
            text.contains(
                "  bands shown: 2 of the bands this context has, the decode pass of one row and \
                 the prefill pass of one chunk. The other row counts and every verify band are \
                 not printed; the speculation line covers the verify bands of one sequence alone\n"
            ),
            "{text}"
        );
        // Verifying: the served MLX entries are throughput kernels, set
        // aside by name for the oracle's purpose.
        let not_oracle =
            |v: &str| format!("{v}: it is of class throughput, and the purpose needs class oracle");
        let weights = [
            &not_oracle("mlx-qmv"),
            &not_oracle("mlx-qmm"),
            &not_oracle("rt-qmv-rows"),
            &not_oracle("mlx-qmatmul-dispatch"),
        ]
        .map(|s| s.as_str())
        .join("; ");
        // The head runs on one row of a pass: never the matrix kernels.
        let head = [&not_oracle("mlx-qmv"), &not_oracle("rt-qmv-rows")]
            .map(|s| s.as_str())
            .join("; ");
        let decode = format!(
            "  band [decode rows=1 context=4097..=8192 id=0x604d]
    embed (model) -> none (H-KERNEL-01; {})
    norm (40 layers and the model) -> none (H-KERNEL-01; {})
    linear (40 layers) -> none (H-KERNEL-01; {weights})
    position (10 layers) -> reference-position
    attention_paged (10 layers) -> reference-attention
    gated_delta_update (30 layers) -> none (H-KERNEL-01; {})
    moe_route (40 layers) -> none (H-KERNEL-01)
    moe_experts (40 layers) -> none (H-KERNEL-01)
    head (model) -> none (H-KERNEL-01; {head})
    activation (40 layers) -> none (H-KERNEL-01; {})
    sample (model) -> none (H-KERNEL-01; {})
    2 of 11 operations have a variant
",
            not_oracle("mlx-embed"),
            not_oracle("mlx-rms-norm"),
            not_oracle("mlx-gated-delta"),
            not_oracle("mlx-swiglu"),
            not_oracle("mlx-argmax"),
        );
        assert!(text.contains(&decode), "{text}");
        assert!(
            text.contains("  band [prefill rows=257..=512 context=4097..=8192 id=0x590d]\n"),
            "{text}"
        );
        // The refusal's typed hole reaches the report as the hole, with what
        // would close it, beside the typed detail.
        assert!(
            text.contains(&format!(
                "    nothing to offer: the step with no draft cannot run. intel.kernel: no \
                 oracle variant for embed in band [decode rows=1 context=4097..=8192 id=0x604d] \
                 (hole=H-KERNEL-01, mlx-embed: it is of class throughput, and the purpose needs \
                 class oracle)\n    {}. missing: a \
                 registered variant that computes the operation named in the band named on this \
                 machine. A variant enters the registry with its kernel in native/ and a parity \
                 receipt for the substrate class.\n",
                OmError::hole(HoleId::Kernel01)
            )),
            "{text}"
        );
        // A context shorter than a prefill chunk: the prefill band shown is
        // the one the whole context fills, not a chunk the context cannot
        // hold.
        let short = ModelRequest {
            context_tokens: Some(100),
            ..stated.clone()
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &short).unwrap();
        assert!(
            text.contains("  band [prefill rows=65..=128 context=65..=128 id=0x5887]\n"),
            "{text}"
        );
        assert!(!text.contains("prefill rows=257..=512"), "{text}");
        // Serving: the references are oracles, and each row says so.
        let serve = ModelRequest {
            purpose: Some(Purpose::Serve),
            ..stated
        };
        let text = model_report(&machine, &AcceleratorAnswer::NoDevice, &serve).unwrap();
        // The machine is the live probe's, so why the MLX kernels are set
        // aside depends on the build: one without the MLX executor does not
        // hold the backend; one with it (the `mlx` feature, where the probe
        // names the backend) holds it and lacks the device, since this
        // report was given no accelerator record. The M1 found the second
        // arm untested (2026-12-18, Q0 at 79d9128).
        let why = if machine.backends.has(Backend::Mlx) {
            "it runs on device metal and the hardware record holds none"
        } else {
            "backend mlx is not compiled into this build"
        };
        assert!(
            text.contains(&format!(
                "    attention_paged (10 layers) -> none (H-KERNEL-01; reference-attention: it \
                 is of class oracle, and the purpose needs class throughput; mlx-sdpa: {why}; \
                 rt-paged-sdpa: {why})\n"
            )),
            "{text}"
        );
        assert!(
            text.contains("    0 of 11 operations have a variant\n"),
            "{text}"
        );
    }

    /// The M1 of ledger row R-006 with the MLX backend compiled in, and its
    /// accelerator record.
    fn m1_mlx() -> (Substrate, Accelerator) {
        use om_engine_ir::substrate::{AcceleratorKind, Arch, Backends, Os};
        (
            Substrate {
                os: Os::Macos,
                arch: Arch::Arm64,
                logical_cores: 8,
                perf_cores: Some(4),
                memory_bytes: 8_589_934_592,
                page_bytes: 16_384,
                backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
                cpu_name: Some("Apple M1".into()),
            },
            Accelerator {
                kind: AcceleratorKind::Metal,
                unified_memory: true,
                working_set_bytes: Some(5_726_633_984),
                max_buffer_bytes: Some(4_294_967_296),
                name: Some("Apple M1".into()),
            },
        )
    }

    #[test]
    fn the_device_record_reaches_the_kernel_network_and_coverage_names_each_variant() {
        let (m1, metal) = m1_mlx();
        let dir = ConfigOnly::new("device");
        let serve = ModelRequest {
            purpose: Some(Purpose::Serve),
            context_tokens: Some(8192),
            device_budget_bytes: Some(5 << 30),
            working_reserve_bytes: Some(512 << 20),
            ..dir.request()
        };
        let text = model_report(&m1, &AcceleratorAnswer::Device(metal), &serve).unwrap();
        println!("{text}");
        assert!(
            text.contains("    attention_paged (10 layers) -> rt-paged-sdpa\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "    attention_paged\n      prefill: 504 of 504 bands; mlx-sdpa [cost \
                 H-CALIB-01], rt-paged-sdpa [cost H-CALIB-01]\n      decode: 767 of 767 bands; \
                 rt-paged-sdpa [cost H-CALIB-01]\n      verify: 180 of 767 bands; rt-paged-sdpa [cost H-CALIB-01]; first without a \
                 variant: [verify rows=1 context=2..=2 id=0x7041] (H-KERNEL-01)\n"
            ),
            "{text}"
        );
        // The weight format of a directory with no weight file is not
        // stated, and the weight kernels are set aside for it by name.
        assert!(text.contains("    linear weights=not stated\n"), "{text}");
        assert!(
            text.contains("linear (40 layers) -> none (H-DISCOVER-01"),
            "{text}"
        );
        // Without the record the same kernels are set aside, each by name.
        let text = model_report(&m1, &AcceleratorAnswer::NoDevice, &serve).unwrap();
        assert!(
            text.contains(
                "    attention_paged (10 layers) -> none (H-KERNEL-01; reference-attention: it \
                 is of class oracle, and the purpose needs class throughput; mlx-sdpa: it runs on \
                 device metal and the hardware record holds none"
            ),
            "{text}"
        );
    }

    // The two tests below hand the report's formatters answers built by hand
    // from the public types, as the rule builds them, not answers asked of the
    // shipped registry; they describe no kernel and no measurement.

    #[test]
    fn a_row_refused_for_calibration_names_the_variants_that_could_not_be_ranked() {
        use om_engine_ir::kernel::{KernelVariant, Operation};
        use om_intel::kernels::{Need, NoVariant};
        let band = Band::of(Phase::Decode, 8, 100).unwrap();
        let none = NoVariant {
            operation: Operation::AttentionPaged,
            band,
            purpose: Purpose::Verify,
            set_aside: Vec::new(),
            unranked: vec![
                KernelVariant::ReferenceAttention,
                KernelVariant::ReferencePosition,
            ],
            tied: Vec::new(),
            class: SubstrateClass {
                os: om_engine_ir::substrate::Os::Linux,
                arch: om_engine_ir::substrate::Arch::X86_64,
            },
        };
        assert_eq!(none.hole(), HoleId::Calib01);
        let row = Covered {
            need: Need {
                operation: Operation::AttentionPaged,
                layers: vec![3, 7],
                kinds: om_engine_ir::kernel::KindSet::of(&[LayerKind::FullAttention]),
                model_level: false,
                weights: Fact::NotApplicable,
            },
            answer: Err(none),
        };
        assert_eq!(
            covered_line(&row),
            "attention_paged (2 layers) -> none (H-CALIB-01; several variants fit and cannot be \
             ranked, no measured cost here for: reference-attention, reference-position)"
        );
        let tied_row = Covered {
            need: row.need.clone(),
            answer: Err(NoVariant {
                operation: Operation::AttentionPaged,
                band,
                purpose: Purpose::Verify,
                set_aside: Vec::new(),
                unranked: Vec::new(),
                tied: vec![
                    KernelVariant::ReferenceAttention,
                    KernelVariant::ReferencePosition,
                ],
                class: SubstrateClass {
                    os: om_engine_ir::substrate::Os::Linux,
                    arch: om_engine_ir::substrate::Arch::X86_64,
                },
            }),
        };
        assert_eq!(
            covered_line(&tied_row),
            "attention_paged (2 layers) -> none (H-CALIB-01; several variants fit and tied on \
             measured cost: reference-attention, reference-position)"
        );
        assert_eq!(
            hole_line(HoleId::Calib01),
            format!(
                "{}. missing: a measured cost for each variant named, on this substrate class \
                 and in the band's phase. A cost enters the registry with the ledger row it was \
                 read from.",
                OmError::hole(HoleId::Calib01)
            )
        );
    }

    #[test]
    fn the_speculation_lines_list_the_offered_drafts_without_the_default_step() {
        use om_intel::speculation::{Offered, Why, Withheld};
        let draft = |draft_len| Candidate {
            draft_len,
            lanes: 0,
        };
        let offered = |draft_len: u8| Offered {
            candidate: draft(draft_len),
            band: if draft_len == 0 {
                Band::of(Phase::Decode, 1, 100).unwrap()
            } else {
                Band::of(Phase::Verify, 1 + u32::from(draft_len), 100).unwrap()
            },
        };
        // The default is first in the answer and is not a draft length.
        let some = SpeculationOptions {
            offered: vec![offered(0), offered(2), offered(5)],
            withheld: vec![
                Withheld {
                    candidate: Candidate {
                        draft_len: 3,
                        lanes: 1,
                    },
                    why: Why::LanesUndefined,
                },
                Withheld {
                    candidate: Candidate {
                        draft_len: 4,
                        lanes: 2,
                    },
                    why: Why::LanesUndefined,
                },
            ],
        };
        assert_eq!(
            speculation_lines(&Ok(some), 4),
            format!(
                "    may be offered to the regulator: 2, 5\n    withheld: 2 of 4; draft length 3: \
                 {}\n",
                Why::LanesUndefined
            )
        );
        let only_default = SpeculationOptions {
            offered: vec![offered(0)],
            withheld: Vec::new(),
        };
        assert_eq!(
            speculation_lines(&Ok(only_default), 16),
            "    may be offered to the regulator: none; the step with no draft is the only \
             option, so nothing is decided\n"
        );
        // A refusal that is no hole prints no hole line.
        let refused = Refusal::DefaultGiven { index: 0 };
        assert_eq!(refused.hole(), None);
        assert_eq!(
            speculation_lines(&Err(refused.clone()), 1),
            format!("    nothing to offer: the step with no draft cannot run. {refused}\n")
        );
    }

    #[test]
    fn a_directory_that_is_not_a_checkpoint_is_an_error_naming_the_file() {
        let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
        let dir = ConfigOnly::new("absent");
        std::fs::remove_file(dir.0.join("config.json")).unwrap();
        let err = model_report(&machine, &AcceleratorAnswer::NoDevice, &dir.request()).unwrap_err();
        let text = err.to_string();
        assert!(text.starts_with("discover.config.json: cannot be read (path="));
        assert!(text.contains("config.json"), "{text}");
    }
}
