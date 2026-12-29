//! Fills a [`crate::set`] from the engine's feed-forward tap.
//!
//! The source text is turned into ids once, and `windows` windows of
//! `prompt_tokens` ids are spread evenly over it ([`window`]). One run takes
//! the `count` windows from `first` on, so that a set can be made in parts by
//! several processes. Each window is one sequence: the engine reads it and
//! writes greedily for `steps` rows or to the stop token, whichever is first.
//! The rows a token is read from are the candidates: the window's last id
//! (step 0), then each token the model wrote and read back.
//!
//! Provenance: written in this repository (2026-12-29, packet T-6); no source
//! counterpart. Callers: main.rs, tests/stage_a.rs.

use std::path::PathBuf;

/// What `om-ffread capture` is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureArgs {
    pub model: PathBuf,
    pub source: PathBuf,
    pub out: PathBuf,
    pub windows: usize,
    pub first: usize,
    pub count: usize,
    pub prompt_tokens: usize,
    pub steps: usize,
    pub positions: usize,
    pub seed: u64,
}

/// Window `at` of `windows`: `prompt_tokens` ids from `floor(at * ids / windows)`
/// on. Refused when the windows would overlap or one is asked for that is not
/// there.
pub fn window(
    ids: &[u32],
    prompt_tokens: usize,
    windows: usize,
    at: usize,
) -> Result<&[u32], String> {
    if prompt_tokens == 0 || at >= windows || ids.len() / windows < prompt_tokens {
        return Err(format!(
            "capture: no such window (ids={}, windows={windows}, prompt_tokens={prompt_tokens}, window={at})",
            ids.len()
        ));
    }
    let start = at * ids.len() / windows;
    Ok(&ids[start..start + prompt_tokens])
}

#[cfg(not(feature = "mlx"))]
pub fn run(args: &CaptureArgs) -> Result<String, String> {
    Err(format!(
        "capture: this build has no MLX executor; build with --features mlx (model={})",
        args.model.display()
    ))
}

#[cfg(feature = "mlx")]
pub use live::run;

#[cfg(feature = "mlx")]
mod live {
    use super::{window, CaptureArgs};
    use crate::set::{file_sha256, Sample, Writer};
    use om_core::ir::{
        AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
    };
    use om_core::mlx::{mlx_engine, MlxCheckpoint};
    use om_core::{Attach, GeometryExtras, Identity, ModelSource};
    use om_discover::{discover, template, vocabulary};
    use om_engine_ir::model::Dtype;
    use om_engine_sys::engine::{
        AttnRead, Engine, Math, MlxSettings, MoePath, PoolConfig, Sample as Pick, SeqPlan,
        StepPlan, TestArm, PAGED_DECODE_BUILT,
    };
    use om_ir::digest::hex;
    use om_ir::OmError;
    use std::collections::BTreeMap;

    /// The page of the checkpoint's PR-MLX-3 row (R-012, `om_server::mlx`):
    /// a prompt is read in pieces of one page, as the server reads it.
    const PAGE: usize = 64;

    fn say(e: OmError) -> String {
        e.to_string()
    }

    pub fn run(args: &CaptureArgs) -> Result<String, String> {
        if args.out.exists() {
            return Err(format!(
                "capture: --out exists already and is not written over (out={})",
                args.out.display()
            ));
        }
        let dir = &args.model;
        let vocab = vocabulary(dir).map_err(say)?;
        let chat = template(dir).map_err(say)?;
        let program = om_transduce::compile(&vocab).map_err(say)?;
        let stop = vocab
            .eos()
            .ok_or("capture: the checkpoint states no end-of-sequence token")?;
        let source =
            std::fs::read(&args.source).map_err(|e| format!("{}: {e}", args.source.display()))?;
        let ids = program.ingress(&source).map_err(say)?.ids;
        let windows = (args.first..args.first + args.count)
            .map(|w| Ok((w, window(&ids, args.prompt_tokens, args.windows, w)?)))
            .collect::<Result<Vec<_>, String>>()?;

        let ck = discover(dir).map_err(say)?;
        let weights = ck.weights().map_err(say)?;
        let weights_digest = ck.weights_digest().map_err(say)?;
        let identity = Identity::attach(Attach {
            weights_digest,
            vocabulary: &vocab,
            template: &chat,
            model: ModelSource::Description(&ck.description),
            extras: GeometryExtras::UNKNOWN,
            elements: ElementTypes::for_model(
                &ck.description.facts(),
                KernelTypes {
                    store: Dtype::Bf16,
                    activation: Dtype::Bf16,
                    accumulation: Dtype::F32,
                },
            ),
            profile: NumericProfile {
                kernel_family: KernelFamily::MlxGeneric,
                math_class: MathClass::MlxLazyGraph,
            },
            adapter: AdapterDigest::NONE,
        })
        .map_err(say)?;
        let read = if PAGED_DECODE_BUILT {
            AttnRead::PagedDecode
        } else {
            AttnRead::GatherSdpa
        };
        let pages = (args.prompt_tokens + args.steps).div_ceil(PAGE);
        let mut engine = mlx_engine(
            &identity,
            MlxCheckpoint {
                dir: &ck.dir,
                files: &ck.files,
                description: &ck.description,
                weights: &weights,
                stated_conventions: &weights.conventions,
                weights_digest,
                kernel_answer: None,
            },
            &MlxSettings {
                attn_read: read,
                moe_path: MoePath::DecodeFast,
                profile: false,
                test_arm: TestArm::Off,
                recurrence: Default::default(),
                math: Math::Library,
                ignored_prefixes: vec!["vision_tower.".to_string()],
            },
            PoolConfig {
                page_tokens: PAGE as u32,
                page_count: u32::try_from(pages).map_err(|e| format!("capture: pages: {e}"))?,
                snapshot_count: 2,
                max_in_flight: 1,
            },
        )
        .map_err(say)?;

        let layers = ck.description.layers.len();
        let writer = Writer::create(&args.out, layers, ck.description.hidden_size as usize)?;
        let mut sample = Sample::new(args.seed, args.positions)?;
        let mut tokens = BTreeMap::new();
        for (w, window) in windows {
            follow(
                &mut engine,
                w as u64,
                window,
                args.steps,
                stop,
                |step, token, taps| {
                    let Some(slot) = sample.offer(w as u64, step) else {
                        return Ok(());
                    };
                    tokens.insert((w as u64, step), token);
                    let rows = taps.iter().map(|t| (&t.input[..], &t.output[..]));
                    writer.put(slot, rows)
                },
            )
            .map_err(|e| format!("window {w}: {e}"))?;
            eprintln!("window {w}: {} rows so far", sample.seen);
        }
        let head = format!(
            "om-ffread-set 1\nweights {}\ntokenizer {}\nengine mlx {} device {} read {}\nsource {}\nsource_ids {}\n\
             windows {}\nfirst {}\ncount {}\nprompt_tokens {}\nsteps {}\nseed {}\nstop {stop}\n",
            hex(&weights_digest),
            hex(program.digest()),
            option_env!("OM_MLX_VERSION").unwrap_or("unstated"),
            option_env!("OM_MLX_DEVICE").unwrap_or("default"),
            read.name(),
            hex(&file_sha256(&args.source)?),
            ids.len(),
            args.windows,
            args.first,
            args.count,
            args.prompt_tokens,
            args.steps,
            args.seed,
        );
        writer.finish(&args.out, &head, sample, &tokens)
    }

    /// One window, then greedy steps; `row` is handed every candidate.
    fn follow(
        engine: &mut Engine,
        seq_id: u64,
        ids: &[u32],
        steps: usize,
        stop: u32,
        mut row: impl FnMut(u64, u32, &[om_engine_sys::engine::FfTap]) -> Result<(), String>,
    ) -> Result<(), String> {
        let need = (ids.len() + steps).div_ceil(PAGE);
        let pages = engine.alloc_pages(need as u32).map_err(say)?;
        let snaps = engine.alloc_snapshots(2).map_err(say)?;
        let mut fed = ids.to_vec();
        let (mut at, mut turn, mut step) = (0usize, 0usize, 0usize);
        while step < steps {
            let end = fed.len().min(at + PAGE);
            let last = end == fed.len();
            let plan = StepPlan {
                plan_id: (seq_id << 32) | turn as u64,
                seqs: vec![SeqPlan {
                    seq_id,
                    context_len: at as u32,
                    tokens: fed[at..end].to_vec(),
                    pages: pages[..end.div_ceil(PAGE)].to_vec(),
                    snapshot_in: (turn > 0).then(|| snaps[(turn + 1) % 2]),
                    snapshot_out: Some(snaps[turn % 2]),
                    sample: Pick::Greedy,
                    emit_logits: last,
                }],
            };
            at = end;
            turn += 1;
            if !last {
                engine.run(&plan).map_err(say)?;
                continue;
            }
            let (report, _, taps) = engine.run_ff_tapped(&plan).map_err(|e| format!("{e:?}"))?;
            let token = match report.seqs.first().map(|s| s.tokens.as_slice()) {
                Some([t]) if report.status == 0 => *t,
                _ => {
                    return Err(format!(
                        "the engine failed the step (step={step}, status={}, message={:?})",
                        report.status, report.failure
                    ))
                }
            };
            row(step as u64, token, &taps)?;
            step += 1;
            if token == stop {
                break;
            }
            fed.push(token);
        }
        engine.free_pages(&pages).map_err(say)?;
        engine.free_snapshots(&snaps).map_err(say)
    }
}
