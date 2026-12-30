//! Typed records of the persistent model core: the identity record and the
//! step and request receipt bodies (ONE_MIND.md §3.4.5, "The persistent core
//! with receipts: specification"; packet P2-37).
//!
//! Plain data and its canonical byte encoding. Nothing here hashes: `om-ir`
//! has no SHA-256, so it only defines the bytes that `om-core` hashes.
//! Identifiers are fixed-size digests and closed enums. No `String` is an
//! identity, and no JSON is read or written.
//!
//! Provenance: ours, written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8. The
//! CoreLM source persisted nothing, bound no identity to a page and minted no
//! step receipt; no code was carried over. The records were split into the
//! submodules of this one on 2026-12-27 (audit finding COR-7); every path is
//! re-exported here. `geometry` and `identity` hold the identity record,
//! `step` and `request` the receipt bodies, `shared` what both bodies hold,
//! `read` the record reader.
//!
//! # The identity record
//!
//! An [`IdentityRecord`] is what a page, a snapshot or a replay is valid for:
//! the weights digest, the tokenizer (vocabulary digest and template digest),
//! the layer [`Geometry`] and its digest, the [`ElementTypes`], the
//! [`NumericProfile`] and the [`AdapterDigest`]. [`IdentityRecord::diff`]
//! names the first component that differs, and for the geometry the field.
//!
//! ## Unknown is not a default
//!
//! Each geometry field is a `Fact`: `Known(value)`, `NotApplicable` or
//! `Unknown`. [`Geometry::from_facts`] states every field the typed
//! `ModelFacts` state (hidden size, norm epsilon, logit soft cap, tying,
//! rotary scaling, and per layer the query heads, attention scale, position
//! scheme and experts) and leaves `Unknown` exactly the ones the facts leave
//! `Unknown`: `om-discover` leaves a fact `Unknown` when no file states it
//! and no named family rule supplies it, or when only a weight file can
//! (the weights' scale and bias types; tying, when neither the
//! configuration nor the family says). An `Unknown` anywhere makes
//! [`IdentityRecord::new`] refuse, naming the field, the file and key that
//! supply it, and hole `H-DISCOVER-01`. No field has a default value.
//! `NotApplicable` is derived from a layer's kind where that is a fact (a
//! recurrent layer has no query heads), and for the fields of a model that
//! has no such part it is accepted only under the one kernel family that
//! has none: the CPU reference executor, whose numbers are a hash and not a
//! transformer (`native/rt/rt_reference_executor.cpp`, header). "No logit
//! cap" is not `NotApplicable`: it is the value `LogitSoftcap::Absent`, so
//! a real kernel family can be attached with it.
//!
//! # What is checked when
//!
//! A [`GeometryField`] path names every field. [`IdentityRecord`], like
//! `Plan` in the harness IR, has private fields: the only ways to get one are
//! [`IdentityRecord::new`] and [`IdentityRecord::decode`], and both apply the
//! same rules.
//!
//! A refusal has the shape `<site>: <what is wrong> (<key>=<value>, ...)`.
//! Decoding names the byte offset (`core.decode: ... (offset=57, ...)`).
//!
//! # The receipt bodies
//!
//! A step body and a request body are each split in two. The *deterministic*
//! part ([`StepDeterministic`], [`RequestDeterministic`]) is encoded, hashed
//! and chained; replay must reproduce it. The *measured* part
//! ([`StepMeasured`], [`RequestMeasured`]) holds durations; it has its own
//! encoding and is never in the digest preimage. A field the engine cannot
//! supply is [`Reported::NotReported`] with a [`NotReportedReason`]: it is
//! encoded and hashed as exactly that, never as zero.
//!
//! Each deterministic type lists its fields once, in `fields()`, by
//! destructuring the struct without `..`: adding a field breaks the build
//! there until the field has a name in the field enum and an encoding.
//!
//! # The canonical encodings
//!
//! Integers are fixed width and little-endian. A `bytes` field is a `u32`
//! length and then that many bytes. A list is a `u32` count (or a `u16` count
//! where the specification says `u16`) and then its elements. A `digest` is
//! 32 raw bytes. Every enum is one tag byte and tag 0 is never used. Offsets
//! are those the decoder reports, counted from the first byte of the input.
//!
//! ```text
//! fact<T>      = 0x01 T | 0x02            (known | not applicable; unknown has no encoding)
//! reported<T>  = 0x01 T | 0x02 reason:u8  (value | not reported)
//!
//! geometry     = "om-core-geometry" (16)  version:u16 (=1)
//!                layer_count:u32 (1 ..= 4096)  vocab_size:u32
//!                checkpoint_dtype:fact<dtype>  hidden_size:fact<u32>
//!                norm_eps:fact<u32 bits>  logit_softcap:fact<softcap>
//!                tied_embeddings:fact<u8 0|1>  rope_scaling:fact<scaling:u8>
//!                layer*
//! softcap      = 0x01 absent | 0x02 cap:u32 bits
//! layer        = kind:u8 ffn:u8 kv_heads:u32 head_dim:u32 window:u32
//!                kv_source:u8 (0 none | 1 then u32)  state_elems:u64
//!                q_heads:fact<u32>  attn_scale:fact<u32 bits>
//!                position:fact<position>  experts:fact<count:u32 top_k:u32>
//! position     = 0x01 none | 0x02 kind:u8 (1 default | 2 mrope | 3 proportional)
//!                pairs theta:u32 bits fraction:u32 bits
//! pairs        = dims:u32 freq_dims:u32 (0x01 half-split offset:u32 | 0x02 interleaved)
//! elements     = kv state activation accumulation:fact<dtype>  weights:fact<weights>
//! weights      = 0x01 dense dtype | 0x02 affine bits:u8 group:u32 scale:dtype bias:dtype
//!              | 0x03 affine-overridden bits:u8 group:u32 scale:dtype bias:dtype overrides:digest
//! profile      = kernel_family:u8  math_class:u8
//! adapter      = 0x01 none | 0x02 digest
//!
//! identity     = "om-core-identity" (16)  version:u16 (=1)
//!                weights:digest vocabulary:digest template:digest geometry_digest:digest
//!                geometry:bytes  elements  profile  adapter
//!
//! step         = "om-core-step" (12)  version:u16 (=1 | =2)
//!                identity:digest request_id:u64 step_index:u32 phase:u8
//!                position_start:u32  rows:u16 (1 ..= 65535) input_token:u32*
//!                output:(0x01 | 0x02 token:u32)*rows  sampling
//!                plan_id:u64 engine_receipt:digest  band:reported<u16>
//!                [version 2 only: kernels:reported<count:u32 (1 ..= 65536) kernel*>]
//!                launches:reported<count:u32 (<= 65536) launch*>
//!                weight_bytes_read:reported<u64>
//!                pages_read:page_refs  pages_appended:page_refs
//!                state_after:reported<(0x01 | 0x02 digest | 0x03 digest)>
//!                              (no state | the whole state | what the step added)
//!                logits:reported<digest>  store_calls compiles graph_builds:reported<u32>
//!                refusal:(0x01 | refusal)  prev:digest
//! refusal      = 0x02 hole_len:u8 hole_code operation:(0x01 | 0x02 u16)
//! launch       = operation:u16 variant:u16 layer:u16 rows:u16 bytes_read:u64 bytes_written:u64
//! kernel       = operation:u16 variant:u16 bytes_read:reported<u64>
//!
//! A step is written as version 1, without the kernels field, exactly when
//! its kernels are not reported for want of a kernel registry; otherwise as
//! version 2 with it. So a step of a build or run that binds no kernels has
//! the bytes, digest and chain it had before the field existed, and a
//! version 2 step that says "no kernel registry" is refused as not
//! canonical.
//! page_refs    = count:u32 (<= 65536) (id:u64 digest)*
//! sampling     = 0x01 tie:u8 | 0x02 seed:u64 temperature:u32 bits top_p:u32 bits top_k:u32 tie:u8
//!
//! step_time    = "om-core-step-time" (17)  version:u16 (=1)
//!                wall_ns:u64 encode_ns:u64 gpu_ns:reported<u64>
//!                launch_times:reported<count:u32 (gpu_ns:u64 encode_ns:u64)*>
//!
//! request      = "om-core-request" (15)  version:u16 (=1 | =2)
//!                identity:digest request_id:u64 request_digest:digest prompt_tokens:u32
//!                sampling token_budget:u32 time_budget_ms:u32
//!                pages_restored:page_refs pages_published:page_refs
//!                snapshots_restored:digests snapshots_published:digests
//!                step_count:u32 first_step:digest last_step:digest
//!                output_digest:digest output_tokens:u32 stop:u8
//!                weight_bytes kv_bytes:reported<u64>  store_calls compiles graph_builds:reported<u32>
//!                refusals:count:u32 (<= 65536) refusal*
//!                [version 2 only: ends:u8 (1 state | 2 page | 3 both)
//!                 state_at_end:digest if 1 or 3  page_at_end:digest if 2 or 3]
//!                previous_request:digest
//! digests      = count:u32 (<= 65536) digest*
//! request_time = "om-core-request-time" (20)  version:u16 (=1)  total_wall_ns:u64
//! ```
//!
//! A request is written as version 2 exactly when it states the state or the
//! last page at its end, which only a log of version 3 does, and otherwise as version 1 with
//! the bytes it had before the field existed.
//!
//! Every float of a record is the bit pattern of an `f32` made by rule F32-1
//! (`om_engine_ir::model::F32Bits`): the nearest `f64` to the text, then the nearest
//! `f32`, positive and finite, so two spellings of one number are one record.
//!
//! `decode(encode(x)) == x` and `encode(decode(b)) == b` for every accepted
//! `b`. The first bytes carry the kind and version, so a step and a request
//! can never share a digest.

/// A field enum whose variants are listed once: `ALL` holds them in the order
/// written, which is the encoding order, and `name` gives the name a
/// refusal prints.
macro_rules! named_fields {
    (
        $(#[$meta:meta])*
        pub enum $ty:ident { $($variant:ident => $name:literal,)+ }
    ) => {
        $(#[$meta])*
        pub enum $ty {
            $($variant,)+
        }

        impl $ty {
            pub const ALL: &'static [$ty] = &[$($ty::$variant),+];

            pub const fn name(self) -> &'static str {
                match self {
                    $($ty::$variant => $name,)+
                }
            }
        }
    };
}

mod geometry;
mod identity;
mod read;
mod request;
mod shared;
mod step;

pub use geometry::{
    Geometry, GeometryField, LayerField, LayerGeometry, PairLayout, PairsGeometry, PositionGeometry,
};
pub use identity::{
    AdapterDigest, Component, ElementField, ElementTypes, IdentityParts, IdentityRecord,
    KernelFamily, KernelTypes, MathClass, NumericProfile,
};
pub use om_engine_ir::model::{ExpertGeometry, RopeScaling, WeightFormat};
pub use request::{RequestDeterministic, RequestField, RequestMeasured, StopReason};
pub use shared::{NotReportedReason, PageRef, Reported, SamplingRule, StepRefusal, TieRule};
pub use step::{
    KernelChoice, Launch, LaunchTime, RowOutput, StateProof, StepDeterministic, StepFault,
    StepField, StepMeasured,
};

/// First bytes of a geometry encoding.
pub const GEOMETRY_MAGIC: &[u8; 16] = b"om-core-geometry";
/// First bytes of an identity record encoding.
pub const IDENTITY_MAGIC: &[u8; 16] = b"om-core-identity";
/// First bytes of a step body encoding.
pub const STEP_MAGIC: &[u8; 12] = b"om-core-step";
/// First bytes of a step's measured part.
pub const STEP_TIME_MAGIC: &[u8; 17] = b"om-core-step-time";
/// First bytes of a request body encoding.
pub const REQUEST_MAGIC: &[u8; 15] = b"om-core-request";
/// First bytes of a request's measured part.
pub const REQUEST_TIME_MAGIC: &[u8; 20] = b"om-core-request-time";
/// The encoding version of every record in this module, except a step that
/// carries its kernels ([`STEP_KERNELS_VERSION`]) and a request that states
/// the state or the page at its end ([`REQUEST_ENDS_VERSION`]).
pub const CORE_VERSION: u16 = 1;
/// The step encoding version that carries the kernels chosen for the step
/// (K-R3). Written only for a step whose kernels are anything but "no
/// kernel registry"; see the grammar above.
pub const STEP_KERNELS_VERSION: u16 = 2;
/// The request encoding version that carries the digest of the whole recurrent
/// state, or of the whole last page, at the request's end.
pub const REQUEST_ENDS_VERSION: u16 = 2;

/// Most layers a geometry may hold.
pub const MAX_LAYERS: usize = 4096;
/// Most rows (tokens) one step may carry.
pub const MAX_ROWS: usize = u16::MAX as usize;
/// Longest page-reference, snapshot, launch or refusal list in one record.
pub const MAX_LIST: usize = 1 << 16;
