//! The checked MLX constructor on the real Qwen3.5-0.8B checkpoints (`mlx`
//! feature).
//!
//! Each test reads a model folder named by a variable: `OM_MLX_MODEL_8BIT`
//! and `OM_MLX_MODEL_4BIT` (the mlx-community 8-bit and 4-bit conversions,
//! each holding `config.json`, the weight shards, `tokenizer.json`,
//! `tokenizer_config.json` and `chat_template.jinja`). With a variable unset
//! its tests print `not run` and the reason, and check nothing. With it set
//! to a folder that is not such a checkpoint they fail, with discovery's own
//! refusal.
//!
//! What these prove: the constructor accepts the checkpoint an identity was
//! attached from and refuses another, each refusal naming what differs; the
//! engine it returns runs a step and returns one row of logits whose largest
//! entry is the token it chose; and the same step on a new sequence gives the
//! same bits. They do not prove the logits are right: that is PR-MLX-1
//! (ONE_MIND.md §6), run by `sandbox/mlx-executor/parity`.
//!
//! Provenance: written in this repository (first added in commit 7d1fa82,
//! 2026-12-13, "MLX executor: refusal tests, the gated MLX suites in the test
//! script, and the identity-checked constructor with its real-model tests").

use om_core::mlx::mlx_engine;
use om_engine_sys::engine::{
    AttnRead, Engine, PoolConfig, Sample, SeqPlan, StepPlan, PAGED_DECODE_BUILT,
};
use om_engine_sys::weights::FileSeen;
use std::path::PathBuf;
use support::{attached, real, served_read, settings, Real};

const POOL: PoolConfig = PoolConfig {
    page_tokens: 16,
    page_count: 4,
    snapshot_count: 4,
    max_in_flight: 1,
};

fn refusal(r: Result<Engine, om_ir::OmError>) -> String {
    match r {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

/// One step of `tokens` on a new sequence: the logits and the chosen token.
fn step(engine: &mut Engine, seq_id: u64, tokens: &[u32]) -> (Vec<f32>, u32) {
    let pages = engine.alloc_pages(1).unwrap_or_else(|e| panic!("{e}"));
    let snaps = engine.alloc_snapshots(1).unwrap_or_else(|e| panic!("{e}"));
    let plan = StepPlan {
        plan_id: seq_id,
        seqs: vec![SeqPlan {
            seq_id,
            context_len: 0,
            tokens: tokens.to_vec(),
            pages: pages.clone(),
            snapshot_in: None,
            snapshot_out: Some(snaps[0]),
            sample: Sample::Greedy,
            emit_logits: true,
        }],
    };
    let out = engine.run(&plan).unwrap_or_else(|e| panic!("{e}"));
    engine.free_pages(&pages).unwrap_or_else(|e| panic!("{e}"));
    engine
        .free_snapshots(&snaps)
        .unwrap_or_else(|e| panic!("{e}"));
    (out.logits, out.seqs[0].tokens[0])
}

/// The tap of packet DIST-5: the hidden row is `hidden_size` finite values,
/// the same bits on a new sequence, and asking for it changes no logit.
#[test]
fn a_tapped_step_gives_the_plain_steps_logits_and_a_repeatable_hidden_row() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut engine = mlx_engine(
        &real.identity,
        real.checkpoint(),
        &settings(served_read()),
        POOL,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let tokens = [248_045, 846, 198];
    let (plain, chose) = step(&mut engine, 1, &tokens);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut rows = Vec::new();
    for seq_id in [2, 3] {
        let pages = engine.alloc_pages(1).unwrap_or_else(|e| panic!("{e}"));
        let snaps = engine.alloc_snapshots(1).unwrap_or_else(|e| panic!("{e}"));
        let plan = StepPlan {
            plan_id: seq_id,
            seqs: vec![SeqPlan {
                seq_id,
                context_len: 0,
                tokens: tokens.to_vec(),
                pages: pages.clone(),
                snapshot_in: None,
                snapshot_out: Some(snaps[0]),
                sample: Sample::Greedy,
                emit_logits: true,
            }],
        };
        let (report, hidden) = engine.run_tapped(&plan).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(report.status, 0, "{}", report.failure);
        assert_eq!(report.seqs[0].tokens, [chose]);
        assert_eq!(bits(&report.logits), bits(&plain));
        assert_eq!(hidden.len(), real.ck.description.hidden_size as usize);
        assert!(hidden.iter().all(|v| v.is_finite()) && hidden.iter().any(|v| *v != 0.0));
        engine.free_pages(&pages).unwrap_or_else(|e| panic!("{e}"));
        engine
            .free_snapshots(&snaps)
            .unwrap_or_else(|e| panic!("{e}"));
        rows.push(bits(&hidden));
    }
    assert_eq!(rows[0], rows[1]);
}

fn runs_a_step(variable: &str) {
    let Some(real) = real(variable) else { return };
    let vocab = real.ck.description.vocab_size as usize;
    if !PAGED_DECODE_BUILT {
        // Off Metal the paged read is refused by name at construction, never
        // replaced by the gather read in silence.
        let text = refusal(mlx_engine(
            &real.identity,
            real.checkpoint(),
            &settings(AttnRead::PagedDecode),
            POOL,
        ));
        assert!(
            text.contains("attn_read PAGED_DECODE has no kernel for this layer")
                && (text.contains("gpu_architecture=mlx-cpu")
                    || text.contains("gpu_architecture=mlx-cuda")),
            "{text}"
        );
    }
    let reads: &[AttnRead] = if PAGED_DECODE_BUILT {
        &[AttnRead::GatherSdpa, AttnRead::PagedDecode]
    } else {
        &[AttnRead::GatherSdpa]
    };
    for &attn_read in reads {
        let mut engine = mlx_engine(
            &real.identity,
            real.checkpoint(),
            &settings(attn_read),
            POOL,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        // The ids of "<|im_start|>user\n" in these checkpoints' vocabulary.
        let (logits, chose) = step(&mut engine, 1, &[248_045, 846, 198]);
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        assert_eq!(chose as usize, best, "{}", attn_read.name());
        let (again, chose_again) = step(&mut engine, 2, &[248_045, 846, 198]);
        assert_eq!(chose_again, chose);
        assert!(
            logits
                .iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the same step on a new sequence gave other bits ({})",
            attn_read.name()
        );
    }
}

#[test]
fn the_8bit_checkpoint_runs_a_step_under_both_attention_reads() {
    runs_a_step("OM_MLX_MODEL_8BIT");
}

#[test]
fn the_4bit_checkpoint_runs_a_step_under_both_attention_reads() {
    runs_a_step("OM_MLX_MODEL_4BIT");
}

/// Seeded sampling has no parity run behind it: the step is refused by name
/// and the engine still runs a greedy step afterwards.
#[test]
fn a_seeded_step_is_refused_by_name() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut engine = mlx_engine(
        &real.identity,
        real.checkpoint(),
        &settings(AttnRead::GatherSdpa),
        POOL,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let pages = engine.alloc_pages(1).unwrap_or_else(|e| panic!("{e}"));
    let snaps = engine.alloc_snapshots(1).unwrap_or_else(|e| panic!("{e}"));
    let plan = StepPlan {
        plan_id: 1,
        seqs: vec![SeqPlan {
            seq_id: 1,
            context_len: 0,
            tokens: vec![248_045, 846, 198],
            pages: pages.clone(),
            snapshot_in: None,
            snapshot_out: Some(snaps[0]),
            sample: Sample::Seeded {
                seed: 1,
                temperature: 0.7,
                top_p: 0.9,
                top_k: 40,
            },
            emit_logits: true,
        }],
    };
    let said = match engine.run(&plan) {
        Ok(_) => panic!("a seeded step was accepted"),
        Err(e) => e.to_string(),
    };
    assert!(said.contains("only greedy selection is accepted"), "{said}");
    assert!(said.contains("no parity run"), "{said}");
    assert!(said.contains("seq_id=1"), "{said}");
    engine.free_pages(&pages).unwrap_or_else(|e| panic!("{e}"));
    engine
        .free_snapshots(&snaps)
        .unwrap_or_else(|e| panic!("{e}"));
    let (logits, _) = step(&mut engine, 2, &[248_045, 846, 198]);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn another_weights_digest_is_refused_with_both_values() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut other = real.checkpoint();
    other.weights_digest[0] ^= 1;
    let text = refusal(mlx_engine(
        &real.identity,
        other,
        &settings(AttnRead::GatherSdpa),
        POOL,
    ));
    assert!(
        text.starts_with(
            "core.mlx: the checkpoint's weights are not the ones the identity was attached from"
        ) && text.contains("attached=")
            && text.contains("found="),
        "{text}"
    );
}

#[test]
fn the_other_checkpoint_is_refused_for_this_identity() {
    let (Some(eight), Some(four)) = (real("OM_MLX_MODEL_8BIT"), real("OM_MLX_MODEL_4BIT")) else {
        return;
    };
    let text = refusal(mlx_engine(
        &eight.identity,
        four.checkpoint(),
        &settings(AttnRead::GatherSdpa),
        POOL,
    ));
    assert!(
        text.starts_with("core.mlx: the checkpoint's weights are not"),
        "{text}"
    );
}

#[test]
fn another_geometry_is_refused_naming_what_differs() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut shorter = real.ck.description.clone();
    shorter.layers.pop();
    let mut checkpoint = real.checkpoint();
    checkpoint.description = &shorter;
    let text = refusal(mlx_engine(
        &real.identity,
        checkpoint,
        &settings(AttnRead::GatherSdpa),
        POOL,
    ));
    assert!(
        text.contains("layer count") && text.contains("attached=24") && text.contains("found=23"),
        "{text}"
    );
}

#[test]
fn a_tower_no_prefix_declares_is_refused_by_tensor_name() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut undeclared = settings(AttnRead::GatherSdpa);
    undeclared.ignored_prefixes.clear();
    let text = refusal(mlx_engine(
        &real.identity,
        real.checkpoint(),
        &undeclared,
        POOL,
    ));
    assert!(
        text.contains("outside the text prefix") && text.contains("tensor=vision_tower."),
        "{text}"
    );
}

#[test]
fn a_tensor_under_the_text_prefix_that_the_forward_does_not_read_is_refused() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    // One more shard: a safetensors file holding a single 4-byte tensor under
    // the text prefix, of a name no layer has.
    let header = r#"{"language_model.model.not_a_part_of_the_forward":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&[0u8; 4]);
    let path =
        std::env::temp_dir().join(format!("om-mlx-unread-{}.safetensors", std::process::id()));
    std::fs::write(&path, file).unwrap();
    let mut weights = real.weights.clone();
    weights.shards.push(path.clone());
    let mut files = real.ck.files.clone();
    files.push(FileSeen::of(&path, &std::fs::metadata(&path).unwrap()));
    let mut checkpoint = real.checkpoint();
    checkpoint.weights = &weights;
    checkpoint.files = &files;
    let text = refusal(mlx_engine(
        &real.identity,
        checkpoint,
        &settings(AttnRead::GatherSdpa),
        POOL,
    ));
    std::fs::remove_file(&path).unwrap();
    assert!(
        text.contains("does not read") && text.contains("not_a_part_of_the_forward"),
        "{text}"
    );
}

/// DIS-3. A file written again between the reading and the engine's own
/// reading is refused by name, once the engine has opened the files. The
/// folder is a copy whose weights are links, so the real one is not touched.
#[test]
fn a_file_changed_after_the_reading_is_refused_once_the_engine_opened_it() {
    let variable = "OM_MLX_MODEL_8BIT";
    let Some(from) = std::env::var_os(variable) else {
        println!("not run ({variable} unset)");
        return;
    };
    let dir = std::env::temp_dir().join(format!("om-core-changed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path().canonicalize().unwrap();
        let to = dir.join(entry.file_name());
        if entry.file_name() == "config.json" {
            std::fs::copy(&path, to).unwrap();
        } else {
            std::os::unix::fs::symlink(&path, to).unwrap();
        }
    }
    let real = attached(variable, &dir);
    let open = || {
        mlx_engine(
            &real.identity,
            real.checkpoint(),
            &settings(AttnRead::GatherSdpa),
            POOL,
        )
    };
    drop(open().unwrap());
    // The same bytes in another file: nothing but the file's place tells.
    let config = dir.join("config.json");
    std::fs::copy(&config, dir.join("new")).unwrap();
    std::fs::rename(dir.join("new"), &config).unwrap();
    let e = refusal(open());
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        e.starts_with("engine.files: a file of the checkpoint changed after it was read (read=")
            && e.contains("config.json"),
        "{e}"
    );
}

/// DIS-11. The engine compares the files it is told of, so a weight file that
/// is loaded and not told of is refused before it is loaded.
#[test]
fn a_weight_file_without_its_state_at_the_reading_is_refused() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut checkpoint = real.checkpoint();
    checkpoint.files = &[];
    let read = settings(AttnRead::GatherSdpa);
    let text = refusal(mlx_engine(&real.identity, checkpoint, &read, POOL));
    assert!(
        text.starts_with("core.mlx: a weight file is to be loaded and `files` does not say"),
        "{text}"
    );
}

#[test]
fn an_empty_ignored_prefix_is_refused_before_the_engine() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let mut empty = settings(AttnRead::GatherSdpa);
    empty.ignored_prefixes.push(String::new());
    let text = refusal(mlx_engine(&real.identity, real.checkpoint(), &empty, POOL));
    assert!(
        text.starts_with("engine.mlx: an ignored tensor prefix is empty"),
        "{text}"
    );
}

/// Prefills `prompt` as `first`, a page a step, then decodes `new` tokens as
/// `second`. With `copy`, the pages are copied to other slots and the first
/// ones freed in between, as a second device would receive them. Returns every
/// decode step's token and logits.
fn prefill_then_decode(
    engine: &mut Engine,
    (first, second): (u64, u64),
    copy: bool,
    prompt: &[u32],
    new: usize,
) -> Vec<(u32, Vec<u32>)> {
    let pt = engine.caps().page_tokens as usize;
    let count = (prompt.len() + new).div_ceil(pt) as u32;
    let mut pages = engine.alloc_pages(count).unwrap();
    let snaps = engine.alloc_snapshots(2).unwrap();
    let (mut at, mut steps) = (0usize, 0usize);
    let mut last = 0u32;
    let mut out = Vec::new();
    while out.len() < new {
        let prefill = at < prompt.len();
        let tokens = if prefill {
            prompt[at..prompt.len().min(at + pt)].to_vec()
        } else {
            vec![last]
        };
        if at == prompt.len() && copy {
            let moved = engine.alloc_pages(count).unwrap();
            for (from, to) in pages.iter().zip(&moved).take(at.div_ceil(pt)) {
                let bytes = engine.read_page(*from).unwrap();
                engine.write_page(*to, &bytes).unwrap();
            }
            engine.free_pages(&pages).unwrap();
            pages = moved;
        }
        let end = at + tokens.len();
        let got = engine
            .run(&StepPlan {
                plan_id: first * 1000 + steps as u64,
                seqs: vec![SeqPlan {
                    seq_id: if prefill { first } else { second },
                    context_len: at as u32,
                    tokens,
                    pages: pages[..end.div_ceil(pt)].to_vec(),
                    snapshot_in: (steps > 0).then(|| snaps[(steps + 1) % 2]),
                    snapshot_out: Some(snaps[steps % 2]),
                    sample: Sample::Greedy,
                    emit_logits: !prefill,
                }],
            })
            .unwrap_or_else(|e| panic!("{e}"));
        last = got.seqs[0].tokens[0];
        if !prefill {
            out.push((last, got.logits.iter().map(|v| v.to_bits()).collect()));
        }
        at = end;
        steps += 1;
    }
    engine.free_pages(&pages).unwrap();
    engine.free_snapshots(&snaps).unwrap();
    out
}

/// Packet S-2: K/V and recurrent state cross from prefill to decode only
/// through the page pool and the snapshot store. A decode under a sequence id
/// the engine has never seen, on copies of the pages, gives the same bits.
fn phases_meet_only_in_the_pool(variable: &str) {
    let Some(real) = real(variable) else { return };
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/m1/mlx3/held-out/held-c.u32");
    let prompt: Vec<u32> = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .take(150)
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let pool = PoolConfig {
        page_tokens: 64,
        page_count: 8,
        ..POOL
    };
    let mut engine = mlx_engine(
        &real.identity,
        real.checkpoint(),
        &settings(served_read()),
        pool,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let one = prefill_then_decode(&mut engine, (1, 1), false, &prompt, 16);
    let handed = prefill_then_decode(&mut engine, (2, 99), true, &prompt, 16);
    assert!(
        one == handed,
        "another sequence id or page slot, other bits"
    );
    // The comparison can fail: one other prompt token does.
    let mut other = prompt;
    other[100] ^= 1;
    let changed = prefill_then_decode(&mut engine, (3, 3), false, &other, 16);
    assert!(one != changed);
}

#[test]
fn the_8bit_checkpoint_hands_a_prefilled_sequence_over_through_the_pool() {
    phases_meet_only_in_the_pool("OM_MLX_MODEL_8BIT");
}

#[test]
fn the_4bit_checkpoint_hands_a_prefilled_sequence_over_through_the_pool() {
    phases_meet_only_in_the_pool("OM_MLX_MODEL_4BIT");
}

/// `H-KERNEL-PIN-01`: the known answer is the same whatever steps ran before
/// and whichever attention read is asked for; pinned, it is accepted, and one
/// bit off it is refused with both values.
#[test]
fn an_engine_whose_known_answer_is_not_the_pinned_one_is_refused() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let open = |pin: Option<[u8; 32]>, read: AttnRead| {
        let mut checkpoint = real.checkpoint();
        checkpoint.kernel_answer = pin;
        mlx_engine(&real.identity, checkpoint, &settings(read), POOL)
    };
    let mut engine = open(None, served_read()).unwrap_or_else(|e| panic!("{e}"));
    let answer = engine.kernel_answer().unwrap_or_else(|e| panic!("{e}"));
    step(&mut engine, 1, &[248_045]);
    drop(engine);
    let again = open(Some(answer), AttnRead::GatherSdpa).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(again.kernel_answer().ok(), Some(answer));
    drop(again);
    let mut other = answer;
    other[31] ^= 1;
    let text = refusal(open(Some(other), served_read()));
    assert!(
        text.starts_with("core.mlx: H-KERNEL-PIN-01:")
            && text.contains("pinned=")
            && text.contains("found="),
        "{text}"
    );
}

#[path = "mlx_real_model/draft.rs"]
mod draft;
#[path = "mlx_real_model/ff_tap.rs"]
mod ff_tap;
#[path = "mlx_real_model/rebuild.rs"]
mod rebuild;
#[path = "mlx_real_model/residency.rs"]
mod residency;
#[path = "mlx_real_model/support.rs"]
mod support;
