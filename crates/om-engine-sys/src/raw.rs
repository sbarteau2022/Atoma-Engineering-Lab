//! The C model descriptor, built from the typed description.
//!
//! Provenance: rebuilt from `ModelDesc::to_raw` and `RawModelDesc` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//!
//! What changed from the source (audit findings D5, D11, D15):
//!
//! - A checkpoint path that contains a NUL byte is refused. The source passed
//!   it as NULL, which the engine reads as "no checkpoint".
//! - A path is passed byte for byte. The source rewrote a path that is not
//!   UTF-8.
//! - The total recurrent state is computed from the layers here. The source
//!   stored it beside them with nothing keeping the two equal.
//! - The element type of K/V pages is the caller's statement. The source took
//!   it from the checkpoint configuration and filled in float32 when the
//!   configuration stated none.
//! - A description that breaks the header's rules is refused before any
//!   descriptor exists.

use crate::abi;
use om_engine_ir::model::{
    Dtype, FfnKind, InjectionSite, LayerDescription, Mixer, ModelDescription, Position, RopeLayout,
    RotaryPairs, Span, Tppe, TppeArm, TppeRadialLaw,
};
use om_ir::OmError;
use std::ffi::CString;
use std::path::Path;

/// Bytes of one recurrent-state element. The header counts state in float32
/// (`state_bytes` is "a multiple of 4"), whatever type the pool stores.
const STATE_ELEMENT_BYTES: u64 = 4;

pub const fn dtype_code(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F32 => abi::RT_DTYPE_F32,
        Dtype::Bf16 => abi::RT_DTYPE_BF16,
        Dtype::F16 => abi::RT_DTYPE_F16,
    }
}

const fn ffn_code(ffn: FfnKind) -> u32 {
    match ffn {
        FfnKind::Dense => abi::RT_MLP_DENSE,
        FfnKind::Moe => abi::RT_MLP_MOE,
        FfnKind::None => abi::RT_MLP_NONE,
    }
}

fn state_bytes(i: usize, state_elems: u64) -> Result<u64, OmError> {
    state_elems.checked_mul(STATE_ELEMENT_BYTES).ok_or_else(|| {
        OmError::Refused(format!(
            "raw.layers[{i}].state_bytes: the state size in bytes does not fit 64 bits \
                 (state_elems={state_elems}, bytes_per_element={STATE_ELEMENT_BYTES})"
        ))
    })
}

/// `(rope_dims, rope_split, rope_freq_dims, rope_layout)`.
const fn pair_fields(p: &RotaryPairs) -> (u32, u32, u32, u32) {
    match p.layout {
        RopeLayout::HalfSplit { partner_offset } => {
            (p.dims, partner_offset, p.freq_dims, abi::RT_ROPE_HALF_SPLIT)
        }
        RopeLayout::Interleaved => (p.dims, 0, p.freq_dims, abi::RT_ROPE_INTERLEAVED),
    }
}

/// One layer in the header's form. `i` is the layer's index, for messages.
/// The description is taken as valid ([`ModelDescription::validate`]).
pub fn layer_desc(i: usize, l: &LayerDescription) -> Result<abi::rt_layer_desc, OmError> {
    let mut out = abi::rt_layer_desc {
        kind: 0,
        mlp_kind: ffn_code(l.ffn),
        window: 0,
        position_scheme: abi::RT_POS_NONE,
        q_heads: 0,
        kv_heads: 0,
        head_dim: 0,
        rope_dims: 0,
        rope_split: 0,
        rope_freq_dims: 0,
        rope_layout: 0,
        kv_source: -1,
        rope_theta: 0.0,
        attn_scale: 0.0,
        state_bytes: 0,
    };
    match &l.mixer {
        Mixer::Attention(a) => {
            match a.span {
                Span::Global => out.kind = abi::RT_LAYER_FULL_ATTENTION,
                Span::Sliding { window } => {
                    out.kind = abi::RT_LAYER_SLIDING_ATTENTION;
                    out.window = window;
                }
            }
            out.q_heads = a.q_heads;
            out.kv_heads = a.kv_heads;
            out.head_dim = a.head_dim;
            out.attn_scale = a.scale;
            match &a.position {
                Position::None => {}
                Position::Rope { pairs, theta, .. } => {
                    out.position_scheme = abi::RT_POS_ROPE;
                    (
                        out.rope_dims,
                        out.rope_split,
                        out.rope_freq_dims,
                        out.rope_layout,
                    ) = pair_fields(pairs);
                    out.rope_theta = *theta;
                }
                Position::Tppe { pairs } => {
                    out.position_scheme = abi::RT_POS_TPPE;
                    (
                        out.rope_dims,
                        out.rope_split,
                        out.rope_freq_dims,
                        out.rope_layout,
                    ) = pair_fields(pairs);
                }
            }
            if let Some(source) = a.kv_source {
                out.kv_source = i32::try_from(source).map_err(|_| {
                    OmError::Refused(format!(
                        "raw.layers[{i}].kv_source: the layer index does not fit the header's \
                         signed field (kv_source={source}, largest={})",
                        i32::MAX
                    ))
                })?;
            }
        }
        Mixer::GatedDelta { state_elems } => {
            out.kind = abi::RT_LAYER_GATED_DELTA;
            out.state_bytes = state_bytes(i, *state_elems)?;
        }
        Mixer::Mamba2 { state_elems } => {
            out.kind = abi::RT_LAYER_MAMBA2;
            out.state_bytes = state_bytes(i, *state_elems)?;
        }
        Mixer::None => out.kind = abi::RT_LAYER_MLP_ONLY,
    }
    Ok(out)
}

pub const fn tppe_desc(t: &Tppe) -> abi::rt_tppe_desc {
    abi::rt_tppe_desc {
        arm: match t.arm {
            TppeArm::MultiscaleSpiralV3 => abi::RT_TPPE_MULTISCALE_SPIRAL_V3,
            TppeArm::TwoAngleV2 => abi::RT_TPPE_TWO_ANGLE_V2,
        },
        radial_law: match t.radial_law {
            TppeRadialLaw::LinearLogV1 => abi::RT_TPPE_LINEAR_LOG_V1,
            TppeRadialLaw::LogV1 => abi::RT_TPPE_LOG_V1,
        },
        omega_fast: t.omega_fast,
        omega_slow: t.omega_slow,
        coupling_fast: t.coupling_fast,
        coupling_slow: t.coupling_slow,
        drive_fast: t.drive_fast,
        drive_slow: t.drive_slow,
        radial_start: t.radial_start,
        radial_span: t.radial_span,
        radial_gain: t.radial_gain,
        multiscale_base: t.multiscale_base,
    }
}

/// The checkpoint directory as the bytes the engine opens.
fn path_bytes(path: &Path) -> Result<CString, OmError> {
    #[cfg(unix)]
    let bytes: Vec<u8> = {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    };
    #[cfg(not(unix))]
    let bytes: Vec<u8> = path
        .to_str()
        .ok_or_else(|| {
            OmError::Refused(format!(
                "raw.weights_manifest: the checkpoint path is not UTF-8 and this platform has \
                 no byte form for it (path={path:?})"
            ))
        })?
        .as_bytes()
        .to_vec();
    CString::new(bytes).map_err(|e| {
        OmError::Refused(format!(
            "raw.weights_manifest: the checkpoint path contains a NUL byte, which would end it \
             early in C (path={path:?}, nul_at_byte={})",
            e.nul_position()
        ))
    })
}

fn count(what: &str, n: usize) -> Result<u32, OmError> {
    u32::try_from(n).map_err(|_| {
        OmError::Refused(format!(
            "raw.{what}: the count does not fit the header's 32-bit field (count={n})"
        ))
    })
}

/// Owns everything an `rt_model_desc` points at: the layer array, the
/// injection table, the checkpoint path and the TPPE parameters. The pointers
/// target heap buffers, so moving this value leaves them valid. It must
/// outlive every engine created from it.
#[derive(Debug)]
pub struct RawModel {
    layers: Vec<abi::rt_layer_desc>,
    _injections: Vec<abi::rt_injection>,
    _manifest: Option<CString>,
    _tppe: Option<Box<abi::rt_tppe_desc>>,
    desc: abi::rt_model_desc,
}

impl RawModel {
    /// Build the C descriptor of `model`.
    ///
    /// `kv_dtype` is the element type asked for K/V pages (`rt_model_desc.dtype`):
    /// the caller states it, nothing here chooses it. `checkpoint` is the
    /// directory the engine loads weights from, `None` for the reference
    /// executor. `fingerprint` goes into `weights_sha256` and so into every
    /// step receipt; zero when there is no checkpoint.
    pub fn new(
        model: &ModelDescription,
        kv_dtype: Dtype,
        checkpoint: Option<&Path>,
        fingerprint: [u8; 32],
    ) -> Result<RawModel, OmError> {
        model.validate()?;
        let mut layers = Vec::with_capacity(model.layers.len());
        let mut state_total: u64 = 0;
        for (i, l) in model.layers.iter().enumerate() {
            let raw = layer_desc(i, l)?;
            state_total = state_total.checked_add(raw.state_bytes).ok_or_else(|| {
                OmError::Refused(format!(
                    "raw.recurrent_state_bytes: the sum of the layers' state does not fit 64 \
                     bits (reached_at_layer={i})"
                ))
            })?;
            layers.push(raw);
        }
        let injections: Vec<abi::rt_injection> = model
            .injections
            .iter()
            .map(|inj| {
                let (site, layer) = match inj.site {
                    InjectionSite::Input => (abi::RT_INJECT_INPUT, 0),
                    InjectionSite::AfterLayer(layer) => (abi::RT_INJECT_AFTER_LAYER, layer),
                };
                abi::rt_injection {
                    site,
                    layer,
                    level: inj.level,
                    reserved: 0,
                }
            })
            .collect();
        let manifest = checkpoint.map(path_bytes).transpose()?;
        let tppe = model.tppe.as_ref().map(|t| Box::new(tppe_desc(t)));
        let desc = abi::rt_model_desc {
            abi_version: abi::RT_ABI_VERSION,
            layer_count: count("layer_count", layers.len())?,
            layers: layers.as_ptr(),
            hidden_size: model.hidden_size,
            vocab_size: model.vocab_size,
            recurrent_state_bytes: state_total,
            dtype: dtype_code(kv_dtype),
            reserved0: 0,
            weights_manifest: manifest.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            tppe: tppe.as_deref().map_or(std::ptr::null(), std::ptr::from_ref),
            weights_sha256: fingerprint,
            injections: if injections.is_empty() {
                std::ptr::null()
            } else {
                injections.as_ptr()
            },
            injection_count: count("injection_count", injections.len())?,
            feature_levels: model.feature_levels,
        };
        Ok(RawModel {
            layers,
            _injections: injections,
            _manifest: manifest,
            _tppe: tppe,
            desc,
        })
    }

    /// The descriptor. Its pointers borrow `self`.
    pub fn raw(&self) -> &abi::rt_model_desc {
        &self.desc
    }

    /// The layer array `raw().layers` points at.
    pub fn layers(&self) -> &[abi::rt_layer_desc] {
        &self.layers
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_engine_ir::fact::Fact;
    use om_engine_ir::model::{
        Attention, FamilyStatus, Injection, ModelNumerics, Origin, RopeKind, RopeOrigin,
    };
    use std::path::PathBuf;

    fn attention(position: Position, kv_source: Option<u32>) -> LayerDescription {
        LayerDescription {
            mixer: Mixer::Attention(Attention {
                span: Span::Global,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 8,
                scale: 0.5,
                position,
                kv_source,
            }),
            ffn: FfnKind::Dense,
        }
    }

    fn rope() -> Position {
        Position::Rope {
            kind: RopeKind::Default,
            fraction: 1.0,
            pairs: RotaryPairs {
                dims: 4,
                freq_dims: 8,
                layout: RopeLayout::HalfSplit { partner_offset: 4 },
            },
            theta: 10_000.0,
            origin: RopeOrigin {
                scheme: Origin::Stated,
                theta: Origin::Stated,
                fraction: Origin::Stated,
            },
        }
    }

    fn model() -> ModelDescription {
        ModelDescription {
            layers: vec![
                attention(rope(), None),
                LayerDescription {
                    mixer: Mixer::GatedDelta { state_elems: 448 },
                    ffn: FfnKind::Moe,
                },
                attention(Position::None, Some(0)),
                LayerDescription {
                    mixer: Mixer::None,
                    ffn: FfnKind::Moe,
                },
            ],
            hidden_size: 32,
            vocab_size: 512,
            dtype: None,
            family: FamilyStatus::Unlisted,
            conventions: Vec::new(),
            tppe: None,
            injections: Vec::new(),
            feature_levels: 0,
            numerics: ModelNumerics::UNKNOWN,
            experts: Fact::Unknown,
        }
    }

    #[test]
    fn every_field_of_every_layer_kind_lands_where_the_header_puts_it() {
        let raw = RawModel::new(&model(), Dtype::Bf16, None, [0; 32]).unwrap();
        let l = raw.layers();
        assert_eq!(
            l[0],
            abi::rt_layer_desc {
                kind: abi::RT_LAYER_FULL_ATTENTION,
                mlp_kind: abi::RT_MLP_DENSE,
                window: 0,
                position_scheme: abi::RT_POS_ROPE,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 8,
                rope_dims: 4,
                rope_split: 4,
                rope_freq_dims: 8,
                rope_layout: abi::RT_ROPE_HALF_SPLIT,
                kv_source: -1,
                rope_theta: 10_000.0,
                attn_scale: 0.5,
                state_bytes: 0,
            }
        );
        assert_eq!(
            (l[1].kind, l[1].mlp_kind, l[1].state_bytes, l[1].kv_source),
            (abi::RT_LAYER_GATED_DELTA, abi::RT_MLP_MOE, 448 * 4, -1)
        );
        assert_eq!(
            (
                l[2].position_scheme,
                l[2].rope_dims,
                l[2].rope_layout,
                l[2].kv_source
            ),
            (abi::RT_POS_NONE, 0, 0, 0),
            "a position-free layer has every rope field zero"
        );
        assert_eq!(
            (l[3].kind, l[3].mlp_kind, l[3].q_heads, l[3].state_bytes),
            (abi::RT_LAYER_MLP_ONLY, abi::RT_MLP_MOE, 0, 0)
        );

        let d = raw.raw();
        assert_eq!(d.abi_version, 4);
        assert_eq!(d.layer_count, 4);
        assert_eq!(d.layers, l.as_ptr());
        assert_eq!((d.hidden_size, d.vocab_size), (32, 512));
        assert_eq!(d.recurrent_state_bytes, 448 * 4, "computed from the layers");
        assert_eq!(d.dtype, abi::RT_DTYPE_BF16, "the caller's statement");
        assert!(d.weights_manifest.is_null() && d.tppe.is_null() && d.injections.is_null());
        assert_eq!(
            (d.injection_count, d.feature_levels, d.reserved0),
            (0, 0, 0)
        );
    }

    #[test]
    fn the_checkpoint_path_crosses_byte_for_byte_or_is_refused() {
        let dir = PathBuf::from("/tmp/ckpt");
        let raw = RawModel::new(&model(), Dtype::F32, Some(&dir), [7; 32]).unwrap();
        let moved = raw; // heap buffers survive a move
        assert_eq!(
            moved._manifest.as_deref().map(|c| c.to_bytes()),
            Some(&b"/tmp/ckpt"[..])
        );
        assert_eq!(
            moved.raw().weights_manifest,
            moved._manifest.as_ref().unwrap().as_ptr()
        );
        assert_eq!(moved.raw().weights_sha256, [7; 32]);

        let e = RawModel::new(
            &model(),
            Dtype::F32,
            Some(Path::new("/tmp/ck\0pt")),
            [0; 32],
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "raw.weights_manifest: the checkpoint path contains a NUL byte, which would end it \
             early in C (path=\"/tmp/ck\\0pt\", nul_at_byte=7)"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_path_that_is_not_utf8_is_passed_unchanged() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let bytes = b"/tmp/ck\xffpt";
        let dir = Path::new(OsStr::from_bytes(bytes));
        let raw = RawModel::new(&model(), Dtype::F32, Some(dir), [0; 32]).unwrap();
        assert_eq!(
            raw._manifest.as_deref().map(|c| c.to_bytes()),
            Some(&bytes[..])
        );
    }

    #[test]
    fn a_description_that_breaks_the_header_s_rules_never_becomes_a_descriptor() {
        let mut bad = model();
        bad.layers[2] = attention(Position::None, Some(1)); // reads a recurrent layer
        let e = RawModel::new(&bad, Dtype::F32, None, [0; 32]).unwrap_err();
        assert!(
            e.to_string()
                .starts_with("model.layers[2]: kv_source must be"),
            "{e}"
        );

        let huge = LayerDescription {
            mixer: Mixer::Mamba2 {
                state_elems: u64::MAX / 2,
            },
            ffn: FfnKind::None,
        };
        // A layer on its own has not passed the model's bound.
        assert_eq!(
            layer_desc(1, &huge).unwrap_err().to_string(),
            "raw.layers[1].state_bytes: the state size in bytes does not fit 64 bits \
             (state_elems=9223372036854775807, bytes_per_element=4)"
        );
        let mut bad = model();
        bad.layers[1] = huge;
        let e = RawModel::new(&bad, Dtype::F32, None, [0; 32]).unwrap_err();
        assert!(
            e.to_string()
                .starts_with("model.layers: state elements per sequence"),
            "{e}"
        );
    }

    #[test]
    fn the_phase_encoder_and_injections_are_owned_and_pointed_at() {
        let tppe = Tppe {
            arm: TppeArm::TwoAngleV2,
            radial_law: TppeRadialLaw::LogV1,
            omega_fast: 0.1,
            omega_slow: 0.05,
            coupling_fast: 0.3,
            coupling_slow: 0.15,
            drive_fast: 0.0,
            drive_slow: 0.0,
            radial_start: 0.0,
            radial_span: 0.01,
            radial_gain: 0.05,
            multiscale_base: 1e4,
        };
        let mut m = model().with_tppe(tppe);
        m.feature_levels = 2;
        m.injections = vec![
            Injection {
                site: InjectionSite::Input,
                level: 0,
            },
            Injection {
                site: InjectionSite::AfterLayer(2),
                level: 1,
            },
        ];
        let raw = RawModel::new(&m, Dtype::F32, None, [0; 32]).unwrap();
        assert_eq!(raw.layers()[0].position_scheme, abi::RT_POS_TPPE);
        assert_eq!(
            raw.layers()[0].rope_theta,
            0.0,
            "the encoder has no rotary base"
        );
        assert_eq!(raw.layers()[0].rope_dims, 4, "over the same pairs");
        let owned = raw._tppe.as_deref().unwrap();
        assert_eq!(raw.raw().tppe, std::ptr::from_ref(owned));
        assert_eq!(
            (owned.arm, owned.radial_law, owned.multiscale_base),
            (abi::RT_TPPE_TWO_ANGLE_V2, abi::RT_TPPE_LOG_V1, 1e4)
        );
        assert_eq!(raw.raw().injection_count, 2);
        assert_eq!(raw.raw().injections, raw._injections.as_ptr());
        assert_eq!(
            raw._injections[1],
            abi::rt_injection {
                site: abi::RT_INJECT_AFTER_LAYER,
                layer: 2,
                level: 1,
                reserved: 0
            }
        );
    }
}
