//! The feed-forward tap of packet TC-1 on the real Qwen3.5-0.8B 8-bit
//! checkpoint (ONE_MIND.md §3.7.15; `emit_logits` 3).
//!
//! Provenance: written in this repository (2026-12-29, packet TC-1, for
//! PR-DECOUPLE-1 stage (a) and PR-FFREAD-1). No source counterpart.
//!
//! What these prove: the tap returns one input and one output row a layer,
//! finite, the same bits on a new sequence, and asking for it changes no
//! logit and no hidden row; and the tapped output is the block of that layer
//! applied to the tapped input. The last is checked by recomputing the gated
//! block in `f64` from the checkpoint's own stored matrices
//! (`om_discover::affine`, exact rows) with `om_torus::ff_read::read_gated`
//! (`Select::All`), and holding it against the engine's row, beside a control
//! that applies the next layer's block to the same input. The bound is the
//! engine's own arithmetic (bf16 activations, a bf16 output), not a fidelity
//! of any read: this is the tap that T-6 stage (a) measures with, not a
//! measurement of T-6.

use super::support::{real, served_read, settings};
use om_core::mlx::mlx_engine;
use om_engine_sys::engine::{PoolConfig, Sample, SeqPlan, StepPlan};
use om_torus::ff_read::{read_gated, Gated, Select};

/// Gate rows, up rows and value rows (columns of the output matrix) of one block.
type Block = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

const POOL: PoolConfig = PoolConfig {
    page_tokens: 16,
    page_count: 4,
    snapshot_count: 4,
    max_in_flight: 1,
};

/// The bound on `||block(h) - tapped|| / ||tapped||` for the layer itself.
/// The engine rounds the gate and up activations and the output to bf16
/// (relative step 2^-8 each); three such roundings in sequence stay under
/// 2^-5 with room. Set before the first run.
const SAME_LAYER_BOUND: f64 = 1.0 / 32.0;
/// The control (the next layer's block on this layer's input) must miss by
/// at least this much, or the check above cannot tell layers apart.
const OTHER_LAYER_FLOOR: f64 = 0.5;

fn plan(engine: &mut om_engine_sys::engine::Engine, seq_id: u64, tokens: &[u32]) -> StepPlan {
    let pages = engine.alloc_pages(1).unwrap_or_else(|e| panic!("{e}"));
    let snaps = engine.alloc_snapshots(1).unwrap_or_else(|e| panic!("{e}"));
    StepPlan {
        plan_id: seq_id,
        seqs: vec![SeqPlan {
            seq_id,
            context_len: 0,
            tokens: tokens.to_vec(),
            pages,
            snapshot_in: None,
            snapshot_out: Some(snaps[0]),
            sample: Sample::Greedy,
            emit_logits: true,
        }],
    }
}

fn release(engine: &mut om_engine_sys::engine::Engine, plan: &StepPlan) {
    let s = &plan.seqs[0];
    engine
        .free_pages(&s.pages)
        .unwrap_or_else(|e| panic!("{e}"));
    if let Some(snap) = s.snapshot_out {
        engine
            .free_snapshots(&[snap])
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

fn rel(a: &[f64], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - f64::from(*y)).powi(2))
        .sum();
    let den: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (num / den).sqrt()
}

#[test]
fn the_feed_forward_tap_is_each_layers_block_on_its_own_input() {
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
    let tokens = [248_045, 846, 198, 3_251, 374];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let p = plan(&mut engine, 1, &tokens);
    let (plain, plain_hidden) = engine.run_tapped(&p).unwrap_or_else(|e| panic!("{e:?}"));
    release(&mut engine, &p);
    assert_eq!(plain.status, 0, "{}", plain.failure);

    let mut runs = Vec::new();
    for seq_id in [2, 3] {
        let p = plan(&mut engine, seq_id, &tokens);
        let (report, hidden, taps) = engine.run_ff_tapped(&p).unwrap_or_else(|e| panic!("{e:?}"));
        release(&mut engine, &p);
        assert_eq!(report.status, 0, "{}", report.failure);
        assert_eq!(report.seqs[0].tokens, plain.seqs[0].tokens);
        assert_eq!(bits(&report.logits), bits(&plain.logits));
        assert_eq!(bits(&hidden), bits(&plain_hidden));
        runs.push(taps);
    }
    let (taps, again) = (&runs[0], &runs[1]);
    let d = real.ck.description.hidden_size as usize;
    let layers = real.ck.description.layers.len();
    assert_eq!(taps.len(), layers);
    for (a, b) in taps.iter().zip(again) {
        assert_eq!(a.input.len(), d);
        assert_eq!(a.output.len(), d);
        assert!(a.input.iter().chain(&a.output).all(|v| v.is_finite()));
        assert_eq!(bits(&a.input), bits(&b.input));
        assert_eq!(bits(&a.output), bits(&b.output));
    }

    // The block's width as its stored gate matrix states it (its row count).
    let n = real
        .ck
        .shards
        .iter()
        .flat_map(|s| &s.header.tensors)
        .find(|t| t.name == "language_model.model.layers.0.mlp.gate_proj.weight")
        .map(|t| t.shape[0] as usize)
        .unwrap_or_else(|| panic!("the checkpoint has no gate matrix for layer 0"));
    let block = |li: usize| {
        let at = format!("language_model.model.layers.{li}.mlp.");
        let read = |m: &str, out, inf| {
            real.ck
                .affine_rows(&format!("{at}{m}"), out, inf)
                .unwrap_or_else(|e| panic!("{e}"))
        };
        let gate = read("gate_proj", n as u64, d as u64).rows;
        let up = read("up_proj", n as u64, d as u64).rows;
        let value = read("down_proj", d as u64, n as u64).transposed();
        (gate, up, value)
    };
    let mut lines = Vec::new();
    let mut next = block(0);
    for (li, tap) in taps.iter().enumerate() {
        let this = next;
        next = block((li + 1) % layers);
        let h: Vec<f64> = tap.input.iter().map(|v| f64::from(*v)).collect();
        let apply = |(g, u, v): &Block| {
            read_gated(
                &h,
                &Gated {
                    gate: g,
                    up: u,
                    value: v,
                },
                Select::All,
            )
            .unwrap_or_else(|e| panic!("layer {li}: {e:?}"))
            .0
        };
        let own = rel(&apply(&this), &tap.output);
        let other = rel(&apply(&next), &tap.output);
        lines.push(format!(
            "layer {li:2}  own {own:.6}  next-layer control {other:.4}"
        ));
        assert!(own <= SAME_LAYER_BOUND, "{}", lines.join("\n"));
        assert!(other >= OTHER_LAYER_FLOOR, "{}", lines.join("\n"));
    }
    let digest: String = real.digest.iter().map(|b| format!("{b:02x}")).collect();
    println!("weights digest {digest}\n{}", lines.join("\n"));
}
