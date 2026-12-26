//! Facts that live only in a model family's reference code, never in its
//! checkpoint configuration (audit finding D14).
//!
//! Provenance: the family branches of `from_config_json` and
//! `weights_from_config` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`, restated as tables; intake record IR-A-ADAPT-01
//! (ONE_MIND.md §4.6).
//!
//! The description and weights-default tables are INHERITED from the source,
//! which read mlx-lm 0.32.3 (as installed with vllm-metal 0.33.0,
//! 2026-11-18); neither has been re-verified in this repository. Where the
//! source names the reference file it read, `read_from` repeats it. Where the
//! source states a value and names no file, `read_from` says so.
//!
//! The other tables were read here: the numeric families and the silent
//! defaults from transformers ([`NumericFamily`], [`SilentDefault`]), and the
//! weight conventions (packet MC-1, `CONVENTION_FAMILIES`) from the mlx-lm
//! 0.32.2 wheel, with file hashes and lines in each `read_from`.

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

/// The entry that applies to a configuration: the text configuration's type
/// is tried first, then the root's.
pub(crate) fn description_family(
    text_type: Option<&str>,
    root_type: Option<&str>,
) -> Option<&'static DescriptionFamily> {
    text_type.and_then(listed).or(root_type.and_then(listed))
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
        attn_output_gate: true,
        attn_qk_norm: true,
        norm_topk_prob: !next,
        tie_embeddings: false,
    }
}

// ---------------------------------------------------------------------------
// Weight conventions (packet MC-1): what the family's reference code does to
// the stored weights at load, and the constants it holds in code. The MLX
// executor used to hold these as literals (the shifted-norm suffix list, the
// conv1d layout test, the gated-delta eps 1e-6, SiLU).
// ---------------------------------------------------------------------------

/// The reference's `mlx-lm` release and the wheel it was read from.
pub(crate) const CONVENTIONS_READ_FROM: &str =
    "mlx-lm 0.32.2 (wheel mlx_lm-0.32.2-py3-none-any.whl, sha256 \
     5c0991248cfff5872503d74f466d2532dd8cb7fb3670cb9be7a06d7305dadc04, the release the PR-MLX \
     reference figures were taken with)";

/// When the reference's `sanitize` rewrites a checkpoint (moves the conv1d
/// axes and adds 1 to the zero-centred norms). A checkpoint that `mlx_lm`
/// itself wrote is already rewritten and is read as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SanitizeWhen {
    /// `qwen3_5.py` `TextModel.sanitize`: `has_unsanitized_conv1d = any(
    /// "conv1d.weight" in k and v.shape[-1] != 1 ...)`; the conv1d axes are
    /// moved per tensor on the same test and the norms take +1 when any
    /// conv1d is unsanitized.
    AnyConv1dUnsanitized,
    /// `qwen3_next.py` `Model.sanitize`: returns the weights unchanged unless
    /// a `model.layers.N.mlp.experts.0.up_proj.weight` is present (experts
    /// not yet stacked); then the conv1d axes move on the shape test and the
    /// norms take +1.
    UnstackedExperts,
}

/// A norm role the reference stores zero-centred (`RT_NORM_ROLE_*` order,
/// see `om_engine_sys::weights::NormOffsets`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NormRole {
    Input,
    PostAttention,
    Final,
    Q,
    K,
}

/// One family's weight conventions, each with the line it was read at.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConventionFamily {
    /// `(root model_type, text_config.model_type)` pairs. mlx-lm picks the
    /// module by the ROOT `model_type` (`utils.py` `_get_classes`, sha256
    /// 2803ff8d2298b0854797d78b16387c394801d16c57bfb30cf42ac4efbdee2873; no
    /// MODEL_REMAPPING entry for a `*_text` type), so only a root type selects
    /// a family; the text type may be absent, equal to the root, or the
    /// paired one.
    pub model_types: &'static [(&'static str, &'static str)],
    pub sanitize: SanitizeWhen,
    /// Roles that take +1 when the reference sanitizes (its `norm_keys`).
    /// The gated-delta output norm is not among them in any listed family.
    pub zero_centred: &'static [NormRole],
    /// The activation name of the feed-forward, the conv1d and the gated
    /// output, as the configuration's `hidden_act` would spell it.
    pub ffn_activation: &'static str,
    pub gd_conv_activation: &'static str,
    pub gd_gate_activation: &'static str,
    /// The `eps` the reference passes to `normalize_qk` (added to sum(x^2)).
    pub gd_l2_eps: f32,
    pub read_from: &'static str,
}

const QWEN_NORM_KEYS: &[NormRole] = &[
    NormRole::Input,
    NormRole::PostAttention,
    NormRole::Final,
    NormRole::Q,
    NormRole::K,
];

pub(crate) const CONVENTION_FAMILIES: &[ConventionFamily] = &[
    ConventionFamily {
        model_types: &[("qwen3_5", "qwen3_5_text"), ("qwen3_5_moe", "qwen3_5_moe_text")],
        sanitize: SanitizeWhen::AnyConv1dUnsanitized,
        zero_centred: QWEN_NORM_KEYS,
        ffn_activation: "silu",
        gd_conv_activation: "silu",
        gd_gate_activation: "silu",
        gd_l2_eps: 1e-6,
        read_from: "models/qwen3_5.py (sha256 \
                    851449fd9989d6bf4b3c4fed92ddc3be5f1e781eb2246f89c54d7eff2518d9c6): sanitize \
                    lines 350-372 (norm_keys input_layernorm, post_attention_layernorm, model.norm, \
                    q_norm, k_norm take +1 when has_unsanitized_conv1d; conv1d moveaxis(2, 1) when \
                    shape[-1] != 1), line 169 `nn.silu(self.conv1d(...))`, line 181 \
                    `normalize_qk(..., eps=1e-6)`, line 21 MLP = qwen3_next Qwen3NextMLP, line 22 \
                    RMSNormGated = qwen3_next Qwen3NextRMSNormGated (weight not in norm_keys); \
                    models/qwen3_5_moe.py (sha256 \
                    ef9e8e1f6a5c097b29587c8330e8eb9c9cbdc52fbb4597fbc2362606c1996619) line 52 hands \
                    its weights to the same sanitize; models/qwen3_next.py (sha256 \
                    67ca08a4d08cb7be124965e95399735e556f1eaeb21a16bc23cb88d1ac035e11) line 162 \
                    `swiglu(gate_proj(x), up_proj(x))`, line 69 `precise_swiglu(hidden, gate, x)`; \
                    models/activations.py lines 10-18 (both are silu(gate) * x)",
    },
    ConventionFamily {
        model_types: &[("qwen3_next", "qwen3_next")],
        sanitize: SanitizeWhen::UnstackedExperts,
        zero_centred: QWEN_NORM_KEYS,
        ffn_activation: "silu",
        gd_conv_activation: "silu",
        gd_gate_activation: "silu",
        gd_l2_eps: 1e-6,
        read_from: "models/qwen3_next.py (sha256 \
                    67ca08a4d08cb7be124965e95399735e556f1eaeb21a16bc23cb88d1ac035e11): sanitize \
                    lines 480-516 (returns unchanged without mlp.experts.0.up_proj; otherwise \
                    norm_keys take +1 and conv1d moveaxis(2, 1) when shape[-1] != 1), line 264 \
                    `nn.silu(self.conv1d(...))`, line 276 `normalize_qk(..., eps=1e-6)`, line 162 \
                    `swiglu(...)`, line 69 `precise_swiglu(...)`; models/activations.py lines 10-18",
    },
];

/// The conventions entry of a configuration, chosen as mlx-lm chooses its
/// module: by the root `model_type`. A missing root type, a root type with no
/// entry (a bare `*_text` type among them: mlx-lm has no module for it) and a
/// text type that is not the root's pair are refused with the reason.
pub(crate) fn convention_family(
    text_type: Option<&str>,
    root_type: Option<&str>,
) -> Result<&'static ConventionFamily, &'static str> {
    let Some(root) = root_type else {
        return Err("the root model_type is not stated; mlx-lm selects the module by it");
    };
    let Some((family, paired)) = CONVENTION_FAMILIES.iter().find_map(|f| {
        f.model_types
            .iter()
            .find(|(r, _)| *r == root)
            .map(|(_, text)| (f, *text))
    }) else {
        return Err("mlx-lm has no module for this root model_type");
    };
    match text_type {
        None => Ok(family),
        Some(t) if t == root || t == paired => Ok(family),
        Some(_) => Err("text_config.model_type is not the one paired with the root model_type"),
    }
}

// ---------------------------------------------------------------------------
// Numeric facts: the named rules for a key the configuration does not state.
// ---------------------------------------------------------------------------

/// What a family's reference code does with the logit soft cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SoftcapRule {
    /// The reference configuration class has no `final_logit_softcapping`
    /// attribute, so its modelling code applies no cap, whatever a file says.
    /// A file that states one is refused: the cap would be silently ignored
    /// by the reference and silently applied here.
    NotApplied,
    /// The class has the attribute. Absent in the file, `default` applies.
    Optional(SoftcapDefault),
}

/// The default of `final_logit_softcapping` in a reference class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SoftcapDefault {
    /// The attribute defaults to `None`: no cap.
    Absent,
    /// The attribute defaults to this cap.
    Cap(f64),
}

/// The upstream defaults of one model family, for the keys its checkpoint
/// configuration may leave out. Each value is the default of an attribute of
/// the family's `transformers` configuration class, which is what the format
/// defines for an absent key (`PreTrainedConfig` fills every attribute it
/// does not read from the file with the class default). The numbers were
/// read on 2026-12-13 from `huggingface/transformers` at commit
/// `70d0fc7446415764ff5161cdc45bfe3d8a7995a2` (the head of `main` that day, from `git ls-remote`),
/// file `https://raw.githubusercontent.com/huggingface/transformers/70d0fc7446415764ff5161cdc45bfe3d8a7995a2/`
/// `src/transformers/models/<name>/configuration_<name>.py`, and re-verified
/// against that pinned text. The files are dataclass-style `@strict` classes;
/// the line numbers in `read_from` are those of that text, and the sha-256 of
/// each file's bytes is given there so a reader can tell they hold the same
/// text. They have not been compared with the revision any particular
/// checkpoint was written under, which is
/// why each use is recorded as a [`Convention`] in the description.
///
/// [`Convention`]: om_engine_ir::model::Convention
#[derive(Clone, Copy, Debug)]
pub(crate) struct NumericFamily {
    pub model_types: &'static [&'static str],
    /// The configuration key the family reads its normalisation epsilon
    /// from.
    pub norm_eps_key: &'static str,
    pub norm_eps_default: f64,
    pub tie_default: bool,
    pub softcap: SoftcapRule,
    /// The key of the experts chosen per token.
    pub top_k_key: &'static str,
    /// Its default; `None` where the class has no default (the key is then
    /// required for a model that has experts).
    pub top_k_default: Option<u32>,
    /// The family's configuration class is a sparse-expert class: every
    /// model of the type has experts, so a configuration that states no
    /// expert count is incomplete. (Reading its absence as "dense" would turn
    /// every feed-forward layer into a dense one without a word.) The
    /// upstream class does give a default count (`num_experts: int = 256` for
    /// `Qwen3_5MoeTextConfig`, line 108 of the file cited below; 512 at line 113
    /// for `Qwen3NextConfig`); this build takes none, so the count is refused when
    /// the file does not state it.
    pub always_moe: bool,
    pub read_from: &'static str,
}

pub(crate) const NUMERIC_FAMILIES: &[NumericFamily] = &[
    NumericFamily {
        model_types: &["qwen2"],
        norm_eps_key: "rms_norm_eps",
        norm_eps_default: 1e-6,
        tie_default: false,
        softcap: SoftcapRule::NotApplied,
        top_k_key: "num_experts_per_tok",
        top_k_default: None,
        always_moe: false,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/qwen2/configuration_qwen2.py (sha256 ed455fd63d9f6eb17026537421347be6471fc6b84387aecb9e9a03162c004d11), Qwen2Config: \
                    `rms_norm_eps: float = 1e-6` (line 69), `tie_word_embeddings: bool = False` \
                    (line 71); no `final_logit_softcapping` attribute; no experts",
    },
    NumericFamily {
        model_types: &["qwen3_5", "qwen3_5_text"],
        norm_eps_key: "rms_norm_eps",
        norm_eps_default: 1e-6,
        tie_default: false,
        softcap: SoftcapRule::NotApplied,
        top_k_key: "num_experts_per_tok",
        top_k_default: None,
        always_moe: false,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/qwen3_5/configuration_qwen3_5.py (sha256 8124bf8c60552159339ea35d6f1e5ca46743473e83bd68a4311684c9e4f68178), Qwen3_5TextConfig: \
                    `rms_norm_eps: float = 1e-6` (line 90), `tie_word_embeddings: bool = False` \
                    (line 92; Qwen3_5Config the same, line 183); no `final_logit_softcapping` \
                    attribute; no experts",
    },
    NumericFamily {
        model_types: &["qwen3_5_moe", "qwen3_5_moe_text"],
        norm_eps_key: "rms_norm_eps",
        norm_eps_default: 1e-6,
        tie_default: false,
        softcap: SoftcapRule::NotApplied,
        top_k_key: "num_experts_per_tok",
        top_k_default: Some(8),
        always_moe: true,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/qwen3_5_moe/configuration_qwen3_5_moe.py (sha256 7fefc25d42b8b3f702c6fb2eafe9d7da550fd945f0e709bce18f060a2ac537c3), \
                    Qwen3_5MoeTextConfig: `rms_norm_eps: float = 1e-6` (line 93), \
                    `tie_word_embeddings: bool = False` (line 95; Qwen3_5MoeConfig the same, \
                    line 192), `num_experts_per_tok: int = 8` (line 107); no \
                    `final_logit_softcapping` attribute",
    },
    NumericFamily {
        model_types: &["qwen3_next"],
        norm_eps_key: "rms_norm_eps",
        norm_eps_default: 1e-6,
        tie_default: false,
        softcap: SoftcapRule::NotApplied,
        top_k_key: "num_experts_per_tok",
        top_k_default: Some(10),
        always_moe: true,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/qwen3_next/configuration_qwen3_next.py (sha256 ade88e12552545a416581f165ef82f9ae5e0c6dfaed917bff9f9c16aaa26ddac), \
                    Qwen3NextConfig: `rms_norm_eps: float = 1e-6` (line 97), \
                    `tie_word_embeddings: bool = False` (line 99), `num_experts_per_tok: int = \
                    10` (line 112); no `final_logit_softcapping` attribute",
    },
    NumericFamily {
        model_types: &["gemma4", "gemma4_text"],
        norm_eps_key: "rms_norm_eps",
        norm_eps_default: 1e-6,
        tie_default: true,
        softcap: SoftcapRule::Optional(SoftcapDefault::Absent),
        top_k_key: "top_k_experts",
        top_k_default: None,
        always_moe: false,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/gemma4/configuration_gemma4.py (sha256 24d9279592571e22b9d3377dede8d08dcfa78505d7ef18e26bbf344618f48c2a), Gemma4TextConfig: \
                    `rms_norm_eps: float = 1e-6` (line 157), `tie_word_embeddings: bool = True` \
                    (line 162; Gemma4Config the same, line 377), `final_logit_softcapping: \
                    float | None = None` (line 168), `top_k_experts: int | None = None` (line \
                    177, no default)",
    },
    NumericFamily {
        model_types: &["nemotron_h"],
        norm_eps_key: "layer_norm_epsilon",
        norm_eps_default: 1e-5,
        tie_default: false,
        softcap: SoftcapRule::NotApplied,
        top_k_key: "num_experts_per_tok",
        top_k_default: Some(2),
        always_moe: false,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/nemotron_h/configuration_nemotron_h.py (sha256 9ef5d8329720aedc02956e180d1c131fffe7e1390ef4606de508f6275324f532), NemotronHConfig: \
                    `layer_norm_epsilon: float = 1e-5` (line 149; the class has no \
                    `rms_norm_eps`), `tie_word_embeddings: bool = False` (line 101), \
                    `num_experts_per_tok: int = 2` (line 140); no `final_logit_softcapping` \
                    attribute",
    },
    NumericFamily {
        model_types: &["muse_glimmer", "muse_glimmer_text"],
        norm_eps_key: "rms_norm_eps",
        norm_eps_default: 1e-5,
        tie_default: false,
        softcap: SoftcapRule::Optional(SoftcapDefault::Cap(20.0)),
        top_k_key: "num_experts_per_tok",
        top_k_default: None,
        always_moe: false,
        read_from: "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/muse_glimmer/configuration_muse_glimmer.py (sha256 bbd28a7d861a73ecb738bb248d382e33d7006586bd077e3d1e5bf6d47980456c), \
                    MuseGlimmerTextConfig: `rms_norm_eps: float = 1e-5` (line 125), \
                    `tie_word_embeddings: bool = False` (line 130), `final_logit_softcapping: \
                    float = 20.0` (line 136); no experts. The class also has `output_multiplier` \
                    (line 140) and `post_norm_eps` (line 141), which change the numbers and \
                    which no identity field carries yet",
    },
];

fn numeric_listed(model_type: &str) -> Option<&'static NumericFamily> {
    NUMERIC_FAMILIES
        .iter()
        .find(|f| f.model_types.contains(&model_type))
}

/// The numeric entry that applies to a configuration. The text
/// configuration's type is tried first, then the root's (the order of
/// [`description_family`]).
pub(crate) fn numeric_family(
    text_type: Option<&str>,
    root_type: Option<&str>,
) -> Option<&'static NumericFamily> {
    text_type
        .and_then(numeric_listed)
        .or_else(|| root_type.and_then(numeric_listed))
}

/// A key a family's reference gives a default that this reader's own answer
/// for an absent key contradicts (hidden_size / num_attention_heads for
/// `head_dim`, the query heads for `num_key_value_heads`, full attention
/// everywhere for the pattern, the whole head for the rotated fraction, no
/// window, no experts). Such a configuration is refused. Null is absent, unless
/// the row says that the reference reads null as this reader does.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SilentDefault {
    pub model_types: &'static [&'static str],
    /// One of these must be stated.
    pub keys: &'static [&'static str],
    pub reference: &'static str,
    pub null_is_ours: bool,
    /// File and line, at the transformers commit
    /// [`NumericFamily`] cites, read 2026-12-25.
    pub read_from: &'static str,
}

const GEMMA4: &[&str] = &["gemma4", "gemma4_text"];
const MUSE: &[&str] = &["muse_glimmer", "muse_glimmer_text"];

#[rustfmt::skip] // one row a line pair, so the table reads as a table
const SILENT_DEFAULTS: &[SilentDefault] = &[
    SilentDefault { model_types: &["mistral"], keys: &["sliding_window"], reference: "4096", null_is_ours: true,
        read_from: "configuration_mistral.py line 79, sha256 fee84e78b9025aa792d31cdc01d20a6ad7d2d7a5de2cd22a26e8c51f67e7554f" },
    SilentDefault { model_types: &["mistral"], keys: &["num_key_value_heads"], reference: "8", null_is_ours: true,
        read_from: "configuration_mistral.py line 67, sha256 fee84e78b9025aa792d31cdc01d20a6ad7d2d7a5de2cd22a26e8c51f67e7554f" },
    SilentDefault { model_types: &["qwen2"], keys: &["num_key_value_heads"], reference: "32", null_is_ours: true,
        read_from: "configuration_qwen2.py line 65, sha256 ed455fd63d9f6eb17026537421347be6471fc6b84387aecb9e9a03162c004d11" },
    SilentDefault { model_types: &["qwen3"], keys: &["num_key_value_heads"], reference: "32", null_is_ours: true,
        read_from: "configuration_qwen3.py line 66, sha256 cef3a33e45532134d1c7919d9f9106d37b139d9622951e92ee48487dfe7cea97" },
    SilentDefault { model_types: &["qwen3"], keys: &["head_dim"], reference: "128", null_is_ours: false,
        read_from: "configuration_qwen3.py line 67, sha256 cef3a33e45532134d1c7919d9f9106d37b139d9622951e92ee48487dfe7cea97" },
    SilentDefault { model_types: &["qwen3_moe"], keys: &["num_key_value_heads"], reference: "4", null_is_ours: false,
        read_from: "configuration_qwen3_moe.py line 82, sha256 326413eb40c00616fdce0ed0c92f2ca4b16b6aeab506e125570165343914ab51" },
    SilentDefault { model_types: &["qwen3_moe"], keys: &["num_experts"], reference: "128", null_is_ours: false,
        read_from: "configuration_qwen3_moe.py line 97, sha256 326413eb40c00616fdce0ed0c92f2ca4b16b6aeab506e125570165343914ab51" },
    SilentDefault { model_types: &["qwen3_5", "qwen3_5_text"], keys: &["num_key_value_heads"], reference: "4", null_is_ours: false,
        read_from: "configuration_qwen3_5.py line 86, sha256 8124bf8c60552159339ea35d6f1e5ca46743473e83bd68a4311684c9e4f68178" },
    SilentDefault { model_types: &["qwen3_5_moe", "qwen3_5_moe_text"], keys: &["num_key_value_heads"], reference: "2", null_is_ours: false,
        read_from: "configuration_qwen3_5_moe.py line 89, sha256 7fefc25d42b8b3f702c6fb2eafe9d7da550fd945f0e709bce18f060a2ac537c3" },
    SilentDefault { model_types: &["qwen3_next"], keys: &["num_key_value_heads"], reference: "2", null_is_ours: false,
        read_from: "configuration_qwen3_next.py line 93, sha256 ade88e12552545a416581f165ef82f9ae5e0c6dfaed917bff9f9c16aaa26ddac" },
    SilentDefault { model_types: WEIGHTS_FAMILY_TYPES, keys: &["head_dim"], reference: "256", null_is_ours: false,
        read_from: "configuration_qwen3_5.py line 96, sha256 8124bf8c60552159339ea35d6f1e5ca46743473e83bd68a4311684c9e4f68178" },
    SilentDefault { model_types: WEIGHTS_FAMILY_TYPES, keys: &["layer_types", "full_attention_interval"], reference: "full attention every 4th layer", null_is_ours: false,
        read_from: "configuration_qwen3_5.py lines 111-116, sha256 8124bf8c60552159339ea35d6f1e5ca46743473e83bd68a4311684c9e4f68178" },
    SilentDefault { model_types: WEIGHTS_FAMILY_TYPES, keys: &["partial_rotary_factor"], reference: "0.25", null_is_ours: false,
        read_from: "configuration_qwen3_5.py line 110, sha256 8124bf8c60552159339ea35d6f1e5ca46743473e83bd68a4311684c9e4f68178" },
    SilentDefault { model_types: GEMMA4, keys: &["num_key_value_heads"], reference: "4", null_is_ours: false,
        read_from: "configuration_gemma4.py line 152, sha256 24d9279592571e22b9d3377dede8d08dcfa78505d7ef18e26bbf344618f48c2a" },
    SilentDefault { model_types: GEMMA4, keys: &["head_dim"], reference: "256", null_is_ours: false,
        read_from: "configuration_gemma4.py line 153, sha256 24d9279592571e22b9d3377dede8d08dcfa78505d7ef18e26bbf344618f48c2a" },
    SilentDefault { model_types: GEMMA4, keys: &["global_head_dim"], reference: "512", null_is_ours: false,
        read_from: "configuration_gemma4.py line 205, sha256 24d9279592571e22b9d3377dede8d08dcfa78505d7ef18e26bbf344618f48c2a" },
    SilentDefault { model_types: GEMMA4, keys: &["layer_types"], reference: "full attention every 6th layer, the others sliding", null_is_ours: false,
        read_from: "configuration_gemma4.py line 186, sha256 24d9279592571e22b9d3377dede8d08dcfa78505d7ef18e26bbf344618f48c2a" },
    SilentDefault { model_types: &["nemotron_h"], keys: &["num_key_value_heads"], reference: "8", null_is_ours: false,
        read_from: "configuration_nemotron_h.py line 108, sha256 9ef5d8329720aedc02956e180d1c131fffe7e1390ef4606de508f6275324f532" },
    SilentDefault { model_types: &["nemotron_h"], keys: &["head_dim"], reference: "128", null_is_ours: false,
        read_from: "configuration_nemotron_h.py line 109, sha256 9ef5d8329720aedc02956e180d1c131fffe7e1390ef4606de508f6275324f532" },
    SilentDefault { model_types: &["nemotron_h"], keys: &["hybrid_override_pattern", "layers_block_type"], reference: "linear_attention|moe|full_attention|mlp", null_is_ours: false,
        read_from: "configuration_nemotron_h.py line 177, sha256 9ef5d8329720aedc02956e180d1c131fffe7e1390ef4606de508f6275324f532" },
    SilentDefault { model_types: MUSE, keys: &["num_key_value_heads"], reference: "2", null_is_ours: false,
        read_from: "configuration_muse_glimmer.py line 120, sha256 bbd28a7d861a73ecb738bb248d382e33d7006586bd077e3d1e5bf6d47980456c" },
    SilentDefault { model_types: MUSE, keys: &["head_dim"], reference: "128", null_is_ours: false,
        read_from: "configuration_muse_glimmer.py line 121, sha256 bbd28a7d861a73ecb738bb248d382e33d7006586bd077e3d1e5bf6d47980456c" },
    SilentDefault { model_types: MUSE, keys: &["layer_types"], reference: "full attention every 4th layer from the last, the others sliding", null_is_ours: false,
        read_from: "configuration_muse_glimmer.py lines 147-151, sha256 bbd28a7d861a73ecb738bb248d382e33d7006586bd077e3d1e5bf6d47980456c" },
    SilentDefault { model_types: MUSE, keys: &["no_rope_layers", "layer_rope_theta"], reference: "no rotation every 4th layer from the last", null_is_ours: false,
        read_from: "configuration_muse_glimmer.py lines 156-160, sha256 bbd28a7d861a73ecb738bb248d382e33d7006586bd077e3d1e5bf6d47980456c" },
    SilentDefault { model_types: &["qwen3_next"], keys: &["norm_topk_prob"], reference: "true, and false in mlx-lm", null_is_ours: false,
        read_from: "configuration_qwen3_next.py line 114, sha256 ade88e12552545a416581f165ef82f9ae5e0c6dfaed917bff9f9c16aaa26ddac" },
];

/// The rows of `SILENT_DEFAULTS` for a configuration's model types.
pub(crate) fn silent_defaults_of<'a>(
    text_type: Option<&'a str>,
    root_type: Option<&'a str>,
) -> impl Iterator<Item = &'static SilentDefault> + 'a {
    SILENT_DEFAULTS.iter().filter(move |d| {
        [text_type, root_type]
            .iter()
            .flatten()
            .any(|t| d.model_types.contains(t))
    })
}

/// The one default that belongs to the quantization format and not to a
/// family: a `quantization` block with no `mode` is `affine`. Source: mlx-lm
/// `mlx_lm/utils.py`, `load_model` (`_quantize`): `mode=quantization.get(
/// "mode", "affine")`; mlx `nn.quantize(..., mode: str = "affine")`
/// (`python/mlx/nn/layers/quantized.py`). Read on 2026-12-13 at pinned commits: mlx-lm `ba37bdb78c9990b248a22a3b9994eb30722ace08`,
/// `mlx_lm/utils.py` line 485 (sha256 `36fe80257413c4e45f85656ecde035738ba4daf24783d5d9946ef52151905170`);
/// mlx `afac18fc1745e424ed4ed8c5576cbf6d1680a180`, `python/mlx/nn/layers/quantized.py`
/// `quantize(..., mode: str = "affine")` line 32 (sha256
/// `8ca4574a212f14cbec4c446826474583ef0bf1e2cb1630574fd730c77af03b33`).
pub(crate) const QUANTIZATION_DEFAULT_MODE: &str = "affine";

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
    fn every_numeric_entry_cites_where_it_was_read_and_no_type_is_listed_twice() {
        let mut seen = Vec::new();
        for f in NUMERIC_FAMILIES {
            // the pinned commit and the sha-256 of the file read there
            assert!(
                f.read_from.starts_with(
                    "transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2, models/"
                ),
                "{:?}",
                f.model_types
            );
            let hash = f
                .read_from
                .split("(sha256 ")
                .nth(1)
                .and_then(|r| r.get(..64));
            assert!(
                hash.is_some_and(|h| h
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
                "{:?}",
                f.model_types
            );
            assert!(f.read_from.contains("line"), "{:?}", f.model_types);
            for t in f.model_types {
                assert!(!seen.contains(t), "{t} is listed twice");
                seen.push(t);
            }
        }
    }

    #[test]
    fn every_weights_family_has_exactly_one_conventions_entry_with_its_lines() {
        // Packet MC-1: a family the weights descriptor reads and no
        // conventions entry would reach the executor with nothing to state.
        for t in WEIGHTS_FAMILY_TYPES {
            let n = CONVENTION_FAMILIES
                .iter()
                .flat_map(|f| f.model_types.iter())
                .filter(|(root, text)| root == t || text == t)
                .count();
            assert!(n >= 1, "{t}");
        }
        let mut roots = Vec::new();
        for f in CONVENTION_FAMILIES {
            for (root, text) in f.model_types {
                assert!(
                    !root.ends_with("_text"),
                    "{root}: mlx-lm has no *_text module"
                );
                assert!(!roots.contains(root), "{root} is listed twice");
                roots.push(*root);
                assert!(
                    WEIGHTS_FAMILY_TYPES.contains(root),
                    "{root} has no tensor naming"
                );
                assert!(
                    WEIGHTS_FAMILY_TYPES.contains(text),
                    "{text} has no tensor naming"
                );
            }
            assert!(f.read_from.contains("sha256") && f.read_from.contains("line"));
            assert!(f.gd_l2_eps.is_finite() && f.gd_l2_eps > 0.0);
        }
    }

    #[test]
    fn the_conventions_family_is_chosen_by_the_root_type_as_mlx_lm_chooses_its_module() {
        // R15 (mc1-R15.txt finding 2): a text type never selects a family.
        let ok = |t, r| convention_family(t, r).map(|f| f.sanitize);
        assert_eq!(
            ok(Some("qwen3_5_text"), Some("qwen3_5")),
            Ok(SanitizeWhen::AnyConv1dUnsanitized)
        );
        assert_eq!(
            ok(None, Some("qwen3_5_moe")),
            Ok(SanitizeWhen::AnyConv1dUnsanitized)
        );
        assert_eq!(
            ok(Some("qwen3_5_moe_text"), Some("qwen3_5_moe")),
            Ok(SanitizeWhen::AnyConv1dUnsanitized)
        );
        assert_eq!(
            ok(Some("qwen3_next"), Some("qwen3_next")),
            Ok(SanitizeWhen::UnstackedExperts)
        );
        // Refused: no root, a bare *_text root, a text type from another family,
        // a text type paired with the other root of the same entry.
        assert!(convention_family(Some("qwen3_5_text"), None).is_err());
        assert!(convention_family(None, Some("qwen3_5_text")).is_err());
        assert!(convention_family(None, Some("qwen3_5_moe_text")).is_err());
        assert!(convention_family(Some("qwen3_next"), Some("qwen3_5")).is_err());
        assert!(convention_family(Some("qwen3_5_text"), Some("qwen3_next")).is_err());
        assert!(convention_family(Some("qwen3_5_text"), Some("qwen3_5_moe")).is_err());
        // weights_defaults agrees with the family wherever one is accepted.
        for f in CONVENTION_FAMILIES {
            for (root, text) in f.model_types {
                let next = f.sanitize == SanitizeWhen::UnstackedExperts;
                assert_eq!(
                    weights_defaults(Some(text), Some(root)).norm_topk_prob,
                    !next,
                    "{root}"
                );
            }
        }
        // One of the two names is enough to know the family.
        assert!(!weights_defaults(None, Some("qwen3_next")).norm_topk_prob);
        assert!(!weights_defaults(Some("qwen3_next"), None).norm_topk_prob);
    }

    #[test]
    fn the_numeric_table_and_the_weights_descriptor_defaults_say_one_thing() {
        // `weights_defaults` is the weights descriptor's own copy of one of
        // these values; the two must not drift.
        for t in WEIGHTS_FAMILY_TYPES {
            let n = numeric_listed(t).unwrap_or_else(|| panic!("{t} has no numeric entry"));
            let w = weights_defaults(Some(t), None);
            assert_eq!(n.tie_default, w.tie_embeddings, "{t}");
        }
    }

    #[test]
    fn the_text_type_is_tried_first_and_then_the_root_type() {
        let types = |text, root| description_family(text, root).map(|f| f.model_types);
        assert_eq!(
            types(Some("nemotron_h"), Some("gemma4")),
            Some(&["nemotron_h"][..])
        );
        assert_eq!(
            types(Some("llama"), Some("gemma4")),
            Some(&["gemma4", "gemma4_text"][..])
        );
        assert_eq!(types(Some("llama"), None), None);
    }
}
