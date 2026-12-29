//! `om-server tap`: hidden-state atoms (class H) from a frozen local
//! checkpoint, packet DIST-5 of ONE_MIND.md §8.4.31.
//!
//! Provenance: written in this repository (2026-12-22, DIST-5). The entropy
//! sieve and its limit are gate G-ENT of the distillation protocol
//! (`evidence/intake/distillation/PREREG-DRAFT.txt`, section 4). No source
//! file is carried.
//!
//! Each prompt file is one user turn. The checkpoint's own chat template
//! renders it, the engine runs it in pieces of one page, and the model then
//! writes greedily until its stop token or `--steps`. Every row the model
//! reads a token from is one candidate: the hidden state after the final
//! norm, the token chosen from it and the entropy of the distribution it
//! gives. A candidate whose entropy is over the limit is counted and not
//! written, and so is one whose payload an earlier row already wrote. The
//! next-token distribution itself is not in the atom: it is the
//! hidden row times the checkpoint's own output matrix, and the atom holds
//! the digest of the logits so that a recomputation can be checked. Reading
//! an H atom as a distribution therefore needs that matrix.
//!
//! Nothing here places an atom or puts one in the mind: the payload files go
//! through `om-loop mind mint --class h`, which stores them unplaced.
//!
//! The payload and the receipt are functions of the checkpoint, the prompts
//! and `--steps` on one build and machine. MLX's CPU and Metal backends round
//! differently, so the receipt names the backend and the read. A backend whose
//! recurrent kernel is not the one the checkpoint's PR-MLX-3 row pinned is
//! refused (H-KERNEL-PIN-01) unless `--unjudged-backend` is given; the receipt
//! then says `judged no`, and its atoms are test material, not for minting.

use om_fixed::cordic::from_f64;
use om_ir::digest::hex;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// 2.75 bits in Q32.31, the limit of G-ENT.
pub const ENTROPY_LIMIT: i64 = 11 << 29;

/// The first bytes of a payload.
pub const MAGIC: &[u8; 12] = b"om-hidden 1\n";

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// `H(p) = -sum p log2 p` over the entries of `softmax(logits)` above 1e-12,
/// summed in f64 in index order and rounded once to Q32.31 bits.
pub fn entropy_bits(logits: &[f32]) -> Result<i64, String> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !top.is_finite() || logits.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "tap: the logits are empty or not finite (count={})",
            logits.len()
        ));
    }
    let weight = |v: &f32| (f64::from(*v) - f64::from(top)).exp();
    let total: f64 = logits.iter().map(weight).sum();
    let mut h = 0.0f64;
    for p in logits.iter().map(|v| weight(v) / total) {
        if p > 1e-12 {
            h -= p * p.log2();
        }
    }
    Ok(from_f64(h).0)
}

/// One row the model read a token from.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenAtom {
    pub token: u32,
    /// Q32.31 bits.
    pub entropy: i64,
    /// SHA-256 of the logits as little-endian float32.
    pub logits: [u8; 32],
    pub hidden: Vec<f32>,
}

impl HiddenAtom {
    /// Magic, token, entropy, logits digest, width, then the row; integers
    /// and floats little-endian. Teacher, prompt and position are in the
    /// receipt only.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(60 + 4 * self.hidden.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.token.to_le_bytes());
        out.extend_from_slice(&self.entropy.to_le_bytes());
        out.extend_from_slice(&self.logits);
        out.extend_from_slice(&(self.hidden.len() as u32).to_le_bytes());
        for v in &self.hidden {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<HiddenAtom, String> {
        let bad = |why: &str| {
            format!(
                "tap: not a hidden-state atom: {why} (bytes={})",
                bytes.len()
            )
        };
        if bytes.len() < 60 {
            return Err(bad("shorter than its header"));
        }
        if &bytes[..12] != MAGIC {
            return Err(bad("another magic"));
        }
        let word = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let width = word(56) as usize;
        if width.checked_mul(4).and_then(|n| n.checked_add(60)) != Some(bytes.len()) {
            return Err(bad("the row is not the width it states"));
        }
        let mut entropy = [0u8; 8];
        entropy.copy_from_slice(&bytes[16..24]);
        let mut logits = [0u8; 32];
        logits.copy_from_slice(&bytes[24..56]);
        Ok(HiddenAtom {
            token: word(12),
            entropy: i64::from_le_bytes(entropy),
            logits,
            hidden: (0..width)
                .map(|i| f32::from_bits(word(60 + 4 * i)))
                .collect(),
        })
    }
}

/// A candidate from a step's logits and hidden row. The token must be the
/// lowest index among the largest logits, which is what greedy means here.
pub fn candidate(logits: &[f32], hidden: Vec<f32>, token: u32) -> Result<HiddenAtom, String> {
    let entropy = entropy_bits(logits)?;
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    if best != token as usize {
        return Err(format!(
            "tap: the engine's token is not the largest logit (token={token}, largest={best})"
        ));
    }
    let mut digest = Sha256::new();
    for v in logits {
        digest.update(v.to_le_bytes());
    }
    Ok(HiddenAtom {
        token,
        entropy,
        logits: digest.finalize().into(),
        hidden,
    })
}

/// What `om-server tap` is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapArgs {
    pub model: PathBuf,
    pub out: PathBuf,
    /// Most tokens written per prompt.
    pub steps: u32,
    /// Run on a backend whose kernels no PR-MLX-3 row judged. The receipt
    /// then says `judged no`.
    pub unjudged: bool,
    pub prompts: Vec<PathBuf>,
}

/// The candidates of one prompt.
struct Trace {
    prompt_sha256: [u8; 32],
    ids: Vec<u32>,
    rows: Vec<HiddenAtom>,
    stopped: bool,
}

/// Writes the kept candidates and the receipt of a tap whose teacher is
/// described by `head`, and returns the receipt's text.
fn write_out(out: &Path, head: &str, traces: &[Trace]) -> Result<String, String> {
    if out.exists() {
        return Err(format!(
            "tap: --out exists already and is not written over (out={})",
            out.display()
        ));
    }
    // Packet HARDEN-1: the candidates are text from recorded runs. The
    // directory is made closed, this account's own; a link at the name
    // (which `exists` reads through, so one that points nowhere passes it)
    // is refused.
    crate::private::keep_empty(out)?;
    let mut text = String::from(head);
    let mut seen = std::collections::BTreeSet::new();
    let (mut scanned, mut kept, mut over, mut twice) = (0u32, 0u32, 0u32, 0u32);
    for (p, t) in traces.iter().enumerate() {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "prompt {p} text {} ids {} count {} rows {} stopped {}",
            hex(&t.prompt_sha256),
            hex(&sha256(&crate::ids::encode(&t.ids))),
            t.ids.len(),
            t.rows.len(),
            t.stopped
        );
        for (k, a) in t.rows.iter().enumerate() {
            scanned += 1;
            let payload = a.encode();
            let digest = sha256(&payload);
            let verdict = if a.entropy > ENTROPY_LIMIT {
                over += 1;
                "over-entropy"
            } else if !seen.insert(digest) {
                twice += 1;
                "duplicate"
            } else {
                kept += 1;
                let file = out.join(format!("{p:03}-{k:04}.h"));
                std::fs::write(&file, &payload).map_err(|e| format!("{}: {e}", file.display()))?;
                "kept"
            };
            let _ = writeln!(
                text,
                "row {p} {k} position {} token {} entropy_q31 {} payload {} {verdict}",
                t.ids.len() - 1 + k,
                a.token,
                a.entropy,
                hex(&digest)
            );
        }
    }
    let _ = writeln!(
        text,
        "scanned {scanned} kept {kept} over_entropy {over} duplicate {twice}"
    );
    let file = out.join("receipt.txt");
    std::fs::write(&file, &text).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(text)
}

/// Runs the tap and returns what the command prints: the counts and the two
/// digests `om-loop mind mint` asks for.
#[cfg(feature = "mlx")]
pub fn run(args: &TapArgs) -> Result<String, String> {
    let (head, traces) = live::trace(args)?;
    let text = write_out(&args.out, &head, &traces)?;
    let counts = text.lines().last().unwrap_or_default();
    Ok(format!(
        "{counts}\nrun {}\nreceipt {}\n",
        hex(&sha256(head.as_bytes())),
        hex(&sha256(text.as_bytes()))
    ))
}

#[cfg(not(feature = "mlx"))]
pub fn run(args: &TapArgs) -> Result<String, String> {
    let _ = (write_out, &args.out);
    crate::mlx::check_build(None).map_err(|e| e.to_string())?;
    Err("tap: this build has no MLX executor".to_string())
}

#[cfg(feature = "mlx")]
mod live {
    use super::*;
    use crate::mlx::{check_build, checkpoint_facts, settings, Read, LINKED_MLX_VERSION};
    use om_core::ir::{
        AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
    };
    use om_core::mlx::{mlx_engine, MlxCheckpoint};
    use om_core::{Attach, GeometryExtras, Identity, ModelSource};
    use om_discover::{discover, template, vocabulary};
    use om_engine_ir::model::Dtype;
    use om_engine_sys::engine::{
        AttnRead, Engine, MlxSettings, PoolConfig, Sample, SeqPlan, StepPlan, PAGED_DECODE_BUILT,
    };
    use om_ir::text::{ChatMessage, ChatRequest, Role};
    use om_ir::OmError;

    pub(super) fn trace(args: &TapArgs) -> Result<(String, Vec<Trace>), String> {
        let say = |e: OmError| e.to_string();
        check_build(LINKED_MLX_VERSION).map_err(say)?;
        let dir = &args.model;
        // The prompts are read and rendered first: a bad one costs no weights.
        let vocab = vocabulary(dir).map_err(say)?;
        let chat = template(dir).map_err(say)?;
        let program = om_transduce::compile(&vocab).map_err(say)?;
        let stop = vocab
            .eos()
            .ok_or("tap: the checkpoint states no end-of-sequence token")?;
        let mut prompts = Vec::with_capacity(args.prompts.len());
        for file in &args.prompts {
            let named = |e: String| format!("{}: {e}", file.display());
            let bytes =
                crate::record_file::read_regular(file, crate::record_file::MAX_RECORD_BYTES)
                    .map_err(|e| named(e.to_string()))?;
            let digest = sha256(&bytes);
            let text = String::from_utf8(bytes).map_err(|e| named(e.to_string()))?;
            let request = ChatRequest::new(vec![ChatMessage::text(Role::User, text)], true);
            let ids = program
                .render_chat(&chat, &request, b"")
                .map_err(|e| named(e.to_string()))?
                .ids;
            prompts.push((digest, ids));
        }

        let checkpoint = discover(dir).map_err(say)?;
        let weights_digest = checkpoint.weights_digest().map_err(say)?;
        // The teacher is a checkpoint with a passing PR-MLX-3 row, read with
        // that row's page size: the same admission as serving. The kernels
        // are not bound through the registry (this serves nobody); the read
        // is the build's and the receipt names it.
        let Read {
            proof,
            weights,
            facts,
            ..
        } = checkpoint_facts(&checkpoint, &weights_digest, &vocab).map_err(say)?;
        let mut elements = ElementTypes::for_model(
            &checkpoint.description.facts(),
            KernelTypes {
                store: facts.kv_dtype.value,
                activation: facts.kv_dtype.value,
                accumulation: Dtype::F32,
            },
        );
        if elements.state != om_engine_ir::fact::Fact::NotApplicable {
            elements.state = om_engine_ir::fact::Fact::Known(facts.state_dtype.value);
        }
        let identity = Identity::attach(Attach {
            weights_digest,
            vocabulary: &vocab,
            template: &chat,
            model: ModelSource::Description(&checkpoint.description),
            extras: GeometryExtras::UNKNOWN,
            elements,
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
        let page = facts.page_tokens.value;
        let longest = prompts.iter().map(|(_, ids)| ids.len()).max().unwrap_or(0) as u64;
        let pages = (longest + u64::from(args.steps)).div_ceil(u64::from(page));
        let pages = u32::try_from(pages).map_err(|e| format!("tap: the page count: {e}"))?;
        let mut engine = mlx_engine(
            &identity,
            MlxCheckpoint {
                dir: &checkpoint.dir,
                files: &checkpoint.files,
                description: &checkpoint.description,
                weights: &weights,
                stated_conventions: &weights.conventions,
                weights_digest,
                kernel_answer: if args.unjudged {
                    None
                } else {
                    Some(proof.pinned_answer().map_err(say)?)
                },
            },
            &MlxSettings {
                attn_read: read,
                ..settings(&facts)
            },
            PoolConfig {
                page_tokens: page,
                page_count: pages,
                snapshot_count: 2,
                max_in_flight: 1,
            },
        )
        .map_err(say)?;

        let backend = if PAGED_DECODE_BUILT {
            "metal"
        } else {
            "not-metal"
        };
        let mut head = format!(
            "om-tap 1\nweights {}\nproven_by {}\ntokenizer {}\nengine mlx {} backend {backend} \
             device {} read {} judged {}\npage_tokens {page}\nwidth {}\nlimit_q31 {ENTROPY_LIMIT}\nsteps {}\n",
            hex(&weights_digest),
            proof.row,
            hex(program.digest()),
            LINKED_MLX_VERSION.unwrap_or("none"),
            option_env!("OM_MLX_DEVICE").unwrap_or("default"),
            read.name(),
            if args.unjudged { "no" } else { "yes" },
            checkpoint.description.hidden_size,
            args.steps
        );
        for (digest, _) in &prompts {
            let _ = writeln!(head, "input {}", hex(digest));
        }
        let mut traces = Vec::with_capacity(prompts.len());
        for (p, (prompt_sha256, ids)) in prompts.into_iter().enumerate() {
            let (rows, stopped) = follow(&mut engine, p as u64, &ids, page, args.steps, stop)
                .map_err(|e| format!("prompt {p}: {e}"))?;
            eprintln!("prompt {p}: {} ids, {} rows", ids.len(), rows.len());
            traces.push(Trace {
                prompt_sha256,
                ids,
                rows,
                stopped,
            });
        }
        Ok((head, traces))
    }

    /// One prompt in pieces of one page, then greedy steps; every row a token
    /// is read from, and whether the stop token ended it.
    fn follow(
        engine: &mut Engine,
        seq_id: u64,
        ids: &[u32],
        page: u32,
        steps: u32,
        stop: u32,
    ) -> Result<(Vec<HiddenAtom>, bool), String> {
        let say = |e: OmError| e.to_string();
        let total = ids.len() as u64 + u64::from(steps);
        let need = u32::try_from(total.div_ceil(u64::from(page))).map_err(|e| e.to_string())?;
        let pages = engine.alloc_pages(need).map_err(say)?;
        let snaps = engine.alloc_snapshots(2).map_err(say)?;
        let mut rows = Vec::new();
        let mut stopped = false;
        let (mut at, mut turn) = (0usize, 0usize);
        let mut fed: Vec<u32> = ids.to_vec();
        while rows.len() < steps as usize && !stopped {
            let end = fed.len().min(at + page as usize);
            let last = end == fed.len();
            let plan = StepPlan {
                plan_id: (seq_id << 32) | turn as u64,
                seqs: vec![SeqPlan {
                    seq_id,
                    context_len: u32::try_from(at).map_err(|e| e.to_string())?,
                    tokens: fed[at..end].to_vec(),
                    pages: pages[..end.div_ceil(page as usize)].to_vec(),
                    snapshot_in: (turn > 0).then(|| snaps[(turn + 1) % 2]),
                    snapshot_out: Some(snaps[turn % 2]),
                    sample: Sample::Greedy,
                    emit_logits: last,
                }],
            };
            if last {
                let (report, hidden) = engine.run_tapped(&plan).map_err(|e| format!("{e:?}"))?;
                let token = match report.seqs.first().map(|s| s.tokens.as_slice()) {
                    Some([t]) if report.status == 0 => *t,
                    _ => {
                        return Err(format!(
                            "tap: the engine failed the step (position={at}, status={}, \
                             message={:?})",
                            report.status, report.failure
                        ))
                    }
                };
                rows.push(candidate(&report.logits, hidden, token)?);
                stopped = token == stop;
                fed.push(token);
            } else {
                engine.run(&plan).map_err(say)?;
            }
            at = end;
            turn += 1;
        }
        engine.free_pages(&pages).map_err(say)?;
        engine.free_snapshots(&snaps).map_err(say)?;
        Ok((rows, stopped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packet HARDEN-1: a tap's output directory is closed to every other
    /// account when it is made.
    #[cfg(unix)]
    #[test]
    fn private_the_tap_output_is_closed_to_other_accounts() {
        use std::os::unix::fs::PermissionsExt;
        let out = std::env::temp_dir().join(format!("om-tap-private-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        write_out(&out, "", &[]).unwrap();
        let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o700);
        std::fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn entropy_of_known_distributions() {
        assert_eq!(entropy_bits(&[0.5; 4]).unwrap(), 2 << 31);
        assert_eq!(entropy_bits(&[3.0]).unwrap(), 0);
        // One entry far above the others: they fall under 1e-12.
        assert_eq!(entropy_bits(&[100.0, 0.0, 0.0]).unwrap(), 0);
        assert!(entropy_bits(&[]).is_err());
        assert!(entropy_bits(&[0.0, f32::NAN]).is_err());
        // log2(7) = 2.807 is over the limit, log2(6) = 2.585 is not.
        assert!(entropy_bits(&[0.0; 7]).unwrap() > ENTROPY_LIMIT);
        assert!(entropy_bits(&[0.0; 6]).unwrap() <= ENTROPY_LIMIT);
    }

    #[test]
    fn a_payload_reads_back_bit_for_bit() {
        let a = candidate(&[0.0, 2.0, 2.0], vec![1.5, -0.0, 3.25e-30], 1).unwrap();
        let bytes = a.encode();
        assert_eq!(bytes.len(), 60 + 12);
        let b = HiddenAtom::decode(&bytes).unwrap();
        assert_eq!(b.encode(), bytes);
        assert_eq!(b, a);
        assert!(HiddenAtom::decode(&bytes[..bytes.len() - 1]).is_err());
        assert!(HiddenAtom::decode(&bytes[..10]).is_err());
        let mut other = bytes;
        other[0] ^= 1;
        assert!(HiddenAtom::decode(&other).is_err());
        // A row of no width is its header alone.
        let empty = candidate(&[1.0], Vec::new(), 0).unwrap();
        assert_eq!(HiddenAtom::decode(&empty.encode()).unwrap(), empty);
        // Two equal chances are one bit, however large the logits.
        assert_eq!(entropy_bits(&[800.0; 2]).unwrap(), 1 << 31);
    }

    #[test]
    fn a_token_that_is_not_the_largest_logit_is_refused() {
        assert!(candidate(&[0.0, 2.0, 2.0], vec![1.0], 2).is_err());
    }

    #[test]
    fn rows_over_the_limit_and_repeats_are_counted_and_not_written() {
        let sharp = candidate(&[9.0, 0.0], vec![1.0], 0).unwrap();
        let flat = candidate(&[0.0; 8], vec![2.0], 0).unwrap();
        let out = std::env::temp_dir().join(format!("om-tap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let traces = [Trace {
            prompt_sha256: [0; 32],
            ids: vec![1, 2, 3],
            rows: vec![sharp.clone(), flat, sharp.clone()],
            stopped: false,
        }];
        let text = write_out(&out, "om-tap 1\n", &traces).unwrap();
        assert!(
            text.ends_with("scanned 3 kept 1 over_entropy 1 duplicate 1\n"),
            "{text}"
        );
        assert!(text.contains("row 0 0 position 2 token 0"), "{text}");
        let ids: [u8; 32] = Sha256::digest(crate::ids::encode(&traces[0].ids)).into();
        assert!(text.contains(&format!(" ids {} ", hex(&ids))), "{text}");
        assert_eq!(
            std::fs::read(out.join("000-0000.h")).unwrap(),
            sharp.encode()
        );
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 2);
        assert!(write_out(&out, "om-tap 1\n", &traces).is_err());
        // HARDEN-1: the output is made closed to other accounts, and a link
        // at the name that points nowhere (which `exists` does not see) is
        // refused instead of being written through.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o7777;
            assert_eq!(mode, 0o700);
            let far = out.with_extension("far");
            let link = out.with_extension("link");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&far, &link).unwrap();
            let refused = write_out(&link, "om-tap 1\n", &traces).unwrap_err();
            assert!(refused.contains("the name is a link"), "{refused}");
            assert!(!far.exists());
            std::fs::remove_file(&link).unwrap();
        }
        std::fs::remove_dir_all(&out).unwrap();
    }
}
