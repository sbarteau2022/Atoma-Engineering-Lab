//! Facts that live only in a model family's reference code, never in its
//! checkpoint configuration (audit finding D14).
//!
//! Provenance: the family branches of `from_config_json` and
//! `weights_from_config` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`, restated as tables; intake record IR-A-ADAPT-01
//! (ONE_MIND.md §4.6).
//!
//! Every entry is INHERITED from the source, which read mlx-lm 0.32.3 (as
//! installed with vllm-metal 0.33.0, 2026-11-18). None has been re-verified
//! in this repository. Where the source names the reference file it read,
//! `read_from` repeats it. Where the source states a value and names no file,
//! `read_from` says so.

/// What a family's reference code adds to the layer description.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DescriptionFamily {
    pub model_types: &'static [&'static str],
    /// A fixed attention scale, in place of `1 / sqrt(head_dim)`.
    pub attn_scale: Option<f32>,
    /// Attention layers carry no positional rotation at all.
    pub attention_nope: bool,
    /// The attention scale is multiplied by this configuration field (the
    /// query is scaled after a scaleless norm); the number is the reference
    /// code's default when the field is absent.
    pub q_scale_field: Option<(&'static str, f64)>,
    pub read_from: &'static str,
}

impl DescriptionFamily {
    pub const fn adds_nothing(&self) -> bool {
        self.attn_scale.is_none() && !self.attention_nope && self.q_scale_field.is_none()
    }
}

pub(crate) const DESCRIPTION_FAMILIES: &[DescriptionFamily] = &[
    DescriptionFamily {
        model_types: &["gemma4", "gemma4_text"],
        attn_scale: Some(1.0),
        attention_nope: false,
        q_scale_field: None,
        read_from: "mlx-lm 0.32.3 gemma4_text.py, Attention.__init__: `self.scale = 1.0` \
                    (q and k are RMS-normed)",
    },
    DescriptionFamily {
        model_types: &["nemotron_h"],
        attn_scale: None,
        attention_nope: true,
        q_scale_field: None,
        read_from: "mlx-lm 0.32.3 nemotron_h.py, NemotronHAttention: no rope module, \
                    scaled dot-product attention on raw q and k",
    },
    DescriptionFamily {
        model_types: &["muse_glimmer"],
        attn_scale: None,
        attention_nope: false,
        q_scale_field: Some(("qk_scale_factor", 3.87)),
        read_from: "mlx-lm 0.32.3 muse_glimmer.py: `q = rms_norm(q) * qk_scale_factor` \
                    (ModelArgs default 3.87), then attention with scale head_dim ** -0.5",
    },
    DescriptionFamily {
        model_types: WEIGHTS_FAMILY_TYPES,
        attn_scale: None,
        attention_nope: false,
        q_scale_field: None,
        read_from: "the source lists no description-side convention for these types and runs \
                    their real weights from the configuration alone (mlx-lm 0.32.3 qwen3_next \
                    and qwen3_5 tensor naming)",
    },
];

fn listed(model_type: &str) -> Option<&'static DescriptionFamily> {
    DESCRIPTION_FAMILIES
        .iter()
        .find(|f| f.model_types.contains(&model_type))
}

/// The entry that applies to a configuration, and whether either of its
/// model types is in the table at all. The text configuration's type is
/// tried first; the root's is used when the first adds nothing, as in the
/// source.
pub(crate) fn description_family(
    text_type: Option<&str>,
    root_type: Option<&str>,
) -> (Option<&'static DescriptionFamily>, bool) {
    let first = text_type.and_then(listed);
    let second = root_type.and_then(listed);
    let is_listed = first.is_some() || second.is_some();
    let applies = match first {
        Some(f) if !f.adds_nothing() => Some(f),
        _ => second.or(first),
    };
    (applies, is_listed)
}

/// Model types whose tensors follow the mlx-lm `qwen3_next` / `qwen3_5`
/// naming, the one naming the weights descriptor can state.
pub(crate) const WEIGHTS_FAMILY_TYPES: &[&str] = &[
    "qwen3_next",
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
];

/// What the reference code supplies for a weights descriptor when the
/// configuration is silent. The source states these values in
/// `weights_from_config` and cites a reference file for one of them.
pub(crate) struct WeightsDefaults {
    /// `rms_norm_eps`. The source names no reference file.
    pub norm_eps: f32,
    /// `attn_output_gate`. The source names no reference file.
    pub attn_output_gate: bool,
    /// RMS norm on q and k per head: always on for these families. Not a
    /// configuration field. The source names no reference file.
    pub attn_qk_norm: bool,
    /// `norm_topk_prob`. Source: "mlx-lm defaults differ by family:
    /// qwen3_5* True, qwen3_next False".
    pub norm_topk_prob: bool,
    /// `tie_word_embeddings`. The source names no reference file.
    pub tie_embeddings: bool,
}

pub(crate) fn weights_defaults(
    text_type: Option<&str>,
    root_type: Option<&str>,
) -> WeightsDefaults {
    let next = text_type == Some("qwen3_next") || root_type == Some("qwen3_next");
    WeightsDefaults {
        norm_eps: 1e-6,
        attn_output_gate: true,
        attn_qk_norm: true,
        norm_topk_prob: !next,
        tie_embeddings: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_cites_where_it_was_read_and_no_type_is_listed_twice() {
        let mut seen = Vec::new();
        for f in DESCRIPTION_FAMILIES {
            assert!(f.read_from.len() > 40, "{:?}", f.model_types);
            for t in f.model_types {
                assert!(!seen.contains(t), "{t} is listed twice");
                seen.push(t);
            }
        }
    }

    #[test]
    fn the_text_type_is_tried_first_and_the_root_type_when_it_adds_nothing() {
        let (f, is_listed) = description_family(Some("gemma4_text"), Some("gemma4"));
        assert_eq!(f.unwrap().attn_scale, Some(1.0));
        assert!(is_listed);
        // A listed text type that adds nothing gives way to a root type that adds something.
        let (f, _) = description_family(Some("qwen3_5_text"), Some("muse_glimmer"));
        assert!(f.unwrap().q_scale_field.is_some());
        let (f, is_listed) = description_family(Some("qwen3_5_moe_text"), Some("qwen3_5_moe"));
        assert!(f.unwrap().adds_nothing() && is_listed);
        let (f, is_listed) = description_family(Some("llama"), None);
        assert!(f.is_none() && !is_listed);
    }
}
