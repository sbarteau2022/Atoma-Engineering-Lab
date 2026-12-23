//! Runs one input through the source and through the refactor and writes
//! each answer as rows of text in one shared form.
//!
//! An accepted description is written from the C form on both sides: the
//! source's `ModelDesc` holds `rt_layer_desc` values directly, and the
//! refactor's typed description is lowered through `RawModel`. Floats are
//! written with their bit pattern, so equal rows mean equal bits. A refusal
//! is one row; the two refusal texts are kept beside it and are not compared,
//! because the message shape changed by decision (audit finding D17).

use crate::discover;
use om_engine_sys::raw::{dtype_code, RawModel};
use om_engine_ir::model::Dtype;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

/// What one side answered.
pub struct Answer {
    pub rows: Vec<String>,
    /// The refusal or panic text, when there is one.
    pub text: Option<String>,
}

fn refused(text: String) -> Answer {
    Answer {
        rows: vec!["outcome=refused".into()],
        text: Some(text),
    }
}

fn panicked(payload: Box<dyn std::any::Any + Send>) -> Answer {
    let text = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "panic with no text".into());
    Answer {
        rows: vec!["outcome=panicked".into()],
        text: Some(text),
    }
}

macro_rules! layer_row {
    ($i:expr, $l:expr) => {
        format!(
            "layer[{}] kind={} mlp_kind={} window={} position_scheme={} q_heads={} kv_heads={} \
             head_dim={} rope_dims={} rope_split={} rope_freq_dims={} rope_layout={} kv_source={} \
             rope_theta={:?}/{:08x} attn_scale={:?}/{:08x} state_bytes={}",
            $i,
            $l.kind,
            $l.mlp_kind,
            $l.window,
            $l.position_scheme,
            $l.q_heads,
            $l.kv_heads,
            $l.head_dim,
            $l.rope_dims,
            $l.rope_split,
            $l.rope_freq_dims,
            $l.rope_layout,
            $l.kv_source,
            $l.rope_theta,
            $l.rope_theta.to_bits(),
            $l.attn_scale,
            $l.attn_scale.to_bits(),
            $l.state_bytes
        )
    };
}

pub fn source_config(json: &str) -> Answer {
    match catch_unwind(|| discover::from_config_json(json)) {
        Err(payload) => panicked(payload),
        Ok(Err(e)) => refused(e.0),
        Ok(Ok(m)) => {
            let mut rows = vec![
                "outcome=accepted".to_string(),
                format!("model.hidden_size={}", m.hidden_size),
                format!("model.vocab_size={}", m.vocab_size),
                format!("model.recurrent_state_bytes={}", m.recurrent_state_bytes),
                format!("model.dtype={}", m.dtype),
                format!(
                    "model.tppe={}",
                    if m.tppe.is_some() { "some" } else { "none" }
                ),
                format!("model.injections={}", m.injections.len()),
                format!("model.feature_levels={}", m.feature_levels),
                format!("model.layers={}", m.layers.len()),
            ];
            rows.extend(m.layers.iter().enumerate().map(|(i, l)| layer_row!(i, l)));
            Answer { rows, text: None }
        }
    }
}

pub fn refactor_config(json: &str) -> Answer {
    let described = match om_discover::from_config_json(json) {
        Ok(d) => d,
        Err(e) => return refused(e.to_string()),
    };
    // The C form needs an element type. Where the configuration states none
    // the row says so, and float32 (what the source assumed) is passed only
    // so that the rest of the descriptor can be compared.
    let raw = match RawModel::new(
        &described,
        described.dtype.unwrap_or(Dtype::F32),
        None,
        [0; 32],
    ) {
        Ok(r) => r,
        Err(e) => return refused(e.to_string()),
    };
    let d = raw.raw();
    let mut rows = vec![
        "outcome=accepted".to_string(),
        format!("model.hidden_size={}", d.hidden_size),
        format!("model.vocab_size={}", d.vocab_size),
        format!("model.recurrent_state_bytes={}", d.recurrent_state_bytes),
        match described.dtype {
            Some(t) => format!("model.dtype={}", dtype_code(t)),
            None => "model.dtype=not stated".to_string(),
        },
        format!(
            "model.tppe={}",
            if d.tppe.is_null() { "none" } else { "some" }
        ),
        format!("model.injections={}", d.injection_count),
        format!("model.feature_levels={}", d.feature_levels),
        format!("model.layers={}", d.layer_count),
    ];
    rows.extend(
        raw.layers()
            .iter()
            .enumerate()
            .map(|(i, l)| layer_row!(i, l)),
    );
    Answer { rows, text: None }
}

fn shards(count: usize) -> Vec<PathBuf> {
    (0..count)
        .map(|i| PathBuf::from(format!("/x/{i}.safetensors")))
        .collect()
}

fn weights_rows(
    scalars: [(&str, u64); 16],
    prefix: &str,
    norm_eps: f32,
    rules: Vec<(String, u32, u32)>,
    shard_count: usize,
) -> Vec<String> {
    let mut rows = vec![
        "outcome=accepted".to_string(),
        format!("weights.prefix={prefix:?}"),
    ];
    rows.extend(
        scalars
            .iter()
            .map(|(name, value)| format!("weights.{name}={value}")),
    );
    rows.push(format!(
        "weights.norm_eps={norm_eps:?}/{:08x}",
        norm_eps.to_bits()
    ));
    rows.push(format!("weights.shards={shard_count}"));
    rows.extend(
        rules
            .into_iter()
            .enumerate()
            .map(|(i, (module, group, bits))| {
                format!("weights.quant_rules[{i}]={module} group_size={group} bits={bits}")
            }),
    );
    rows
}

pub fn source_weights(json: &str, names: &[String], shard_count: usize) -> Answer {
    match catch_unwind(AssertUnwindSafe(|| {
        discover::weights_from_config(json, names, shards(shard_count))
    })) {
        Err(payload) => panicked(payload),
        Ok(Err(e)) => refused(e.0),
        Ok(Ok(w)) => Answer {
            rows: weights_rows(
                [
                    ("tensor_naming", w.tensor_naming.into()),
                    ("quant_group_size", w.quant_group_size.into()),
                    ("quant_bits", w.quant_bits.into()),
                    ("attn_output_gate", w.attn_output_gate.into()),
                    ("attn_qk_norm", w.attn_qk_norm.into()),
                    ("moe_experts", w.moe_experts.into()),
                    ("moe_top_k", w.moe_top_k.into()),
                    ("moe_intermediate", w.moe_intermediate.into()),
                    ("moe_shared_intermediate", w.moe_shared_intermediate.into()),
                    ("moe_norm_topk_prob", w.moe_norm_topk_prob.into()),
                    ("gd_key_heads", w.gd_key_heads.into()),
                    ("gd_value_heads", w.gd_value_heads.into()),
                    ("gd_key_dim", w.gd_key_dim.into()),
                    ("gd_value_dim", w.gd_value_dim.into()),
                    ("gd_conv_kernel", w.gd_conv_kernel.into()),
                    ("tie_embeddings", w.tie_embeddings.into()),
                ],
                &w.prefix,
                w.norm_eps,
                w.quant_rules
                    .iter()
                    .map(|r| (r.module.clone(), r.group_size, r.bits))
                    .collect(),
                w.shards.len(),
            ),
            text: None,
        },
    }
}

pub fn refactor_weights(json: &str, names: &[String], shard_count: usize) -> Answer {
    // Packet MC-1 (2026-12-18): the workspace reads the weight conventions
    // from the stored tensor shapes, which the source's cases do not carry.
    // The names cross with no shape, and one gated-delta conv1d tensor in the
    // layout mlx_lm writes ([channels, kernel, 1], kernel 4 as in QWEN36) is
    // added so the fields this trace compares are reached as before.
    let prefix = if names.iter().any(|n| n.starts_with("language_model.")) {
        "language_model."
    } else {
        ""
    };
    let mut tensors: Vec<om_discover::TensorShape> =
        names.iter().map(|n| (n.clone(), Vec::new())).collect();
    tensors.push((
        format!("{prefix}model.layers.0.linear_attn.conv1d.weight"),
        vec![8192, 4, 1],
    ));
    let w = match om_discover::weights_from_config(json, &tensors, shards(shard_count)) {
        Ok(w) => w,
        Err(e) => return refused(e.to_string()),
    };
    let raw = match w.to_raw() {
        Ok(r) => r,
        Err(e) => return refused(e.to_string()),
    };
    let d = raw.raw();
    Answer {
        rows: weights_rows(
            [
                ("tensor_naming", d.tensor_naming.into()),
                ("quant_group_size", d.quant_group_size.into()),
                ("quant_bits", d.quant_bits.into()),
                ("attn_output_gate", d.attn_output_gate.into()),
                ("attn_qk_norm", d.attn_qk_norm.into()),
                ("moe_experts", d.moe_experts.into()),
                ("moe_top_k", d.moe_top_k.into()),
                ("moe_intermediate", d.moe_intermediate.into()),
                ("moe_shared_intermediate", d.moe_shared_intermediate.into()),
                ("moe_norm_topk_prob", d.moe_norm_topk_prob.into()),
                ("gd_key_heads", d.gd_key_heads.into()),
                ("gd_value_heads", d.gd_value_heads.into()),
                ("gd_key_dim", d.gd_key_dim.into()),
                ("gd_value_dim", d.gd_value_dim.into()),
                ("gd_conv_kernel", d.gd_conv_kernel.into()),
                ("tie_embeddings", d.tie_embeddings.into()),
            ],
            &w.prefix,
            d.norm_eps,
            w.quant_rules
                .iter()
                .map(|r| (r.module.clone(), r.group_size, r.bits))
                .collect(),
            d.shard_count as usize,
        ),
        text: None,
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn source_directory(dir: &Path) -> Answer {
    match catch_unwind(|| discover::discover(dir)) {
        Err(payload) => panicked(payload),
        Ok(Err(e)) => refused(e.0),
        Ok(Ok(m)) => Answer {
            rows: vec![
                "outcome=accepted".to_string(),
                format!("directory.layers={}", m.layers.len()),
                format!("directory.fingerprint={}", hex(&m.weights_sha256)),
            ],
            text: None,
        },
    }
}

pub fn refactor_directory(dir: &Path) -> Answer {
    match om_discover::discover(dir) {
        Err(e) => refused(e.to_string()),
        Ok(c) => Answer {
            rows: vec![
                "outcome=accepted".to_string(),
                format!("directory.layers={}", c.description.layers.len()),
                format!("directory.fingerprint={}", hex(&c.manifest_fingerprint)),
            ],
            text: None,
        },
    }
}
