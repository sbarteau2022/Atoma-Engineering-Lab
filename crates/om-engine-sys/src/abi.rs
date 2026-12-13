//! Raw mirror of the model and weights descriptors of `native/rt/rt_abi.h`
//! (ABI v3).
//!
//! Provenance: rebuilt from `src/rt/abi.rs` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`; intake record
//! IR-A-ADAPT-01 (ONE_MIND.md §4.6). The source file mirrors the whole
//! header. This slice carries what model discovery builds: the layer, model,
//! TPPE, injection, quantization and weights descriptors and their constants.
//! The step, pool and result types join with the engine binding (packet
//! P2-06).
//!
//! The source pinned each struct's size at compile time and nothing else, so
//! two equally sized fields written in the wrong order would have passed.
//! Here the sizes are pinned the same way and [`verify_layout`] also compares
//! every field offset with the offsets the C++ compiler gives the header
//! itself (`native/abi_layout.cpp`).
//!
//! Only `#[repr(C)]` types and constants live here. [`crate::raw`] and
//! [`crate::weights`] build them from the typed forms.
#![allow(non_camel_case_types)]

use om_ir::OmError;
use std::ffi::c_char;
use std::mem::{offset_of, size_of};

pub const RT_ABI_VERSION: u32 = 3;

pub const RT_LAYER_FULL_ATTENTION: u32 = 1;
pub const RT_LAYER_GATED_DELTA: u32 = 2;
pub const RT_LAYER_SLIDING_ATTENTION: u32 = 3;
pub const RT_LAYER_MAMBA2: u32 = 4;
pub const RT_LAYER_MLP_ONLY: u32 = 5;

pub const RT_MLP_DENSE: u32 = 1;
pub const RT_MLP_MOE: u32 = 2;
pub const RT_MLP_NONE: u32 = 3;

pub const RT_POS_NONE: u32 = 0;
pub const RT_POS_ROPE: u32 = 1;
pub const RT_POS_TPPE: u32 = 2;

pub const RT_ROPE_HALF_SPLIT: u32 = 1;
pub const RT_ROPE_INTERLEAVED: u32 = 2;

pub const RT_TPPE_MULTISCALE_SPIRAL_V3: u32 = 1;
pub const RT_TPPE_TWO_ANGLE_V2: u32 = 2;
pub const RT_TPPE_LINEAR_LOG_V1: u32 = 1;
pub const RT_TPPE_LOG_V1: u32 = 2;

pub const RT_DTYPE_F32: u32 = 1;
pub const RT_DTYPE_BF16: u32 = 2;
pub const RT_DTYPE_F16: u32 = 3;

pub const RT_INJECT_INPUT: u32 = 0;
pub const RT_INJECT_AFTER_LAYER: u32 = 1;

/// Tensor naming: standard safetensors hybrid-MoE layout (`rt_abi.h`).
pub const RT_TENSORS_SAFETENSORS_V1: u32 = 1;

/// Per-layer geometry; the rules are written above the struct in `rt_abi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_layer_desc {
    pub kind: u32,
    pub mlp_kind: u32,
    pub window: u32,
    pub position_scheme: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rope_dims: u32,
    pub rope_split: u32,
    pub rope_freq_dims: u32,
    pub rope_layout: u32,
    pub kv_source: i32,
    pub rope_theta: f32,
    pub attn_scale: f32,
    pub state_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct rt_tppe_desc {
    pub arm: u32,
    pub radial_law: u32,
    pub omega_fast: f64,
    pub omega_slow: f64,
    pub coupling_fast: f64,
    pub coupling_slow: f64,
    pub drive_fast: f64,
    pub drive_slow: f64,
    pub radial_start: f64,
    pub radial_span: f64,
    pub radial_gain: f64,
    pub multiscale_base: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rt_injection {
    pub site: u32,
    pub layer: u32,
    pub level: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_model_desc {
    pub abi_version: u32,
    pub layer_count: u32,
    pub layers: *const rt_layer_desc,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub recurrent_state_bytes: u64,
    pub dtype: u32,
    pub reserved0: u32,
    pub weights_manifest: *const c_char,
    pub tppe: *const rt_tppe_desc,
    pub weights_sha256: [u8; 32],
    pub injections: *const rt_injection,
    pub injection_count: u32,
    pub feature_levels: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_quant_rule {
    pub module: *const c_char,
    pub group_size: u32,
    pub bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rt_weights_desc {
    pub abi_version: u32,
    pub tensor_naming: u32,
    pub shard_count: u32,
    pub quant_rule_count: u32,
    pub shards: *const *const c_char,
    pub quant_rules: *const rt_quant_rule,
    pub prefix: *const c_char,
    pub quant_group_size: u32,
    pub quant_bits: u32,
    pub norm_eps: f32,
    pub attn_output_gate: u32,
    pub attn_qk_norm: u32,
    pub moe_experts: u32,
    pub moe_top_k: u32,
    pub moe_intermediate: u32,
    pub moe_shared_intermediate: u32,
    pub moe_norm_topk_prob: u32,
    pub gd_key_heads: u32,
    pub gd_value_heads: u32,
    pub gd_key_dim: u32,
    pub gd_value_dim: u32,
    pub gd_conv_kernel: u32,
    pub tie_embeddings: u32,
}

// Size pins: equal to the RT_STATIC_ASSERT values in rt_abi.h.
const _: () = {
    assert!(size_of::<rt_layer_desc>() == 64);
    assert!(size_of::<rt_tppe_desc>() == 88);
    assert!(size_of::<rt_injection>() == 16);
    assert!(size_of::<rt_model_desc>() == 104);
    assert!(size_of::<rt_quant_rule>() == 16);
    assert!(size_of::<rt_weights_desc>() == 104);
};

macro_rules! layout {
    ($($ty:ident { $($field:ident),+ $(,)? })+) => {
        &[$(
            $((concat!(stringify!($ty), ".", stringify!($field)), offset_of!($ty, $field)),)+
            (concat!("sizeof(", stringify!($ty), ")"), size_of::<$ty>()),
        )+]
    };
}

/// Every field offset and struct size of this mirror, in the order
/// `native/abi_layout.cpp` reports the header's.
pub const LAYOUT: &[(&str, usize)] = layout! {
    rt_layer_desc {
        kind, mlp_kind, window, position_scheme, q_heads, kv_heads, head_dim, rope_dims,
        rope_split, rope_freq_dims, rope_layout, kv_source, rope_theta, attn_scale, state_bytes,
    }
    rt_tppe_desc {
        arm, radial_law, omega_fast, omega_slow, coupling_fast, coupling_slow, drive_fast,
        drive_slow, radial_start, radial_span, radial_gain, multiscale_base,
    }
    rt_injection { site, layer, level, reserved }
    rt_model_desc {
        abi_version, layer_count, layers, hidden_size, vocab_size, recurrent_state_bytes, dtype,
        reserved0, weights_manifest, tppe, weights_sha256, injections, injection_count,
        feature_levels,
    }
    rt_quant_rule { module, group_size, bits }
    rt_weights_desc {
        abi_version, tensor_naming, shard_count, quant_rule_count, shards, quant_rules, prefix,
        quant_group_size, quant_bits, norm_eps, attn_output_gate, attn_qk_norm, moe_experts,
        moe_top_k, moe_intermediate, moe_shared_intermediate, moe_norm_topk_prob, gd_key_heads,
        gd_value_heads, gd_key_dim, gd_value_dim, gd_conv_kernel, tie_embeddings,
    }
};

fn compare(header: &[u32]) -> Result<(), OmError> {
    if header.len() != LAYOUT.len() {
        return Err(OmError::Refused(format!(
            "abi.layout: the Rust mirror and rt_abi.h list a different number of fields \
             (rust={}, header={})",
            LAYOUT.len(),
            header.len()
        )));
    }
    for ((name, rust), header) in LAYOUT.iter().zip(header) {
        if *rust as u64 != u64::from(*header) {
            return Err(OmError::Refused(format!(
                "abi.layout: the Rust mirror and rt_abi.h disagree (field={name}, rust={rust}, \
                 header={header})"
            )));
        }
    }
    Ok(())
}

/// Compare this mirror with the header as the C++ compiler laid it out, and
/// with the header's ABI version. To be called before the first descriptor
/// crosses into C.
pub fn verify_layout() -> Result<(), OmError> {
    let (version, header) = crate::ffi::abi_layout();
    if version != RT_ABI_VERSION {
        return Err(OmError::Refused(format!(
            "abi.version: the Rust mirror and rt_abi.h are different ABI versions \
             (rust={RT_ABI_VERSION}, header={version})"
        )));
    }
    compare(&header)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mirror_has_the_layout_the_compiler_gave_the_header() {
        verify_layout().unwrap();
        let (_, header) = crate::ffi::abi_layout();
        assert_eq!(header.len(), 77, "71 fields and 6 struct sizes");
    }

    #[test]
    fn a_moved_field_is_named() {
        let (_, mut header) = crate::ffi::abi_layout();
        // rt_layer_desc.window and .position_scheme are both u32: swapping
        // them keeps every size and moves two offsets.
        header.swap(2, 3);
        assert_eq!(
            compare(&header).unwrap_err().to_string(),
            "abi.layout: the Rust mirror and rt_abi.h disagree (field=rt_layer_desc.window, \
             rust=8, header=12)"
        );
        header.pop();
        assert_eq!(
            compare(&header).unwrap_err().to_string(),
            "abi.layout: the Rust mirror and rt_abi.h list a different number of fields \
             (rust=77, header=76)"
        );
    }
}
