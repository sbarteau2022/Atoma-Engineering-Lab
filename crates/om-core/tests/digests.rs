//! Every digest function of `om_core::digest` depends on every bit of every
//! input element, on the count of elements and on where one variable-length
//! input ends and the next begins, and agrees with an independent statement of
//! its documented layout.
//!
//! The known-answer values were computed by a separate program, not by this
//! crate. Its steps, per digest (`H` is `hashlib.sha256`, `tag(s)` is the
//! scheme string `s` as ASCII then one 0x00 byte, `u32`/`u64` are
//! little-endian, `lp(b)` is `u64(len(b)) + b`):
//!
//! ```text
//! outputs      H(tag("om-core-outputs-v1") + u32(n) + u32(t) for each token)
//! logits       H(tag("om-core-logits-v1") + u32(rows) + u32(vocab) + u32(bits) per float)
//! page content H(tag("om-core-page-content-v1") + lp(bytes))
//! state content H(tag("om-core-state-content-v1") + lp(bytes))
//!               v2: H(tag("om-core-state-content-v2") + u64(len) + H(leaf)...),
//!               a leaf every 4096 bytes, the last one of what is left
//! page         H(tag("om-core-page-v1") + identity + content)
//! state        H(tag("om-core-state-v1") + identity + content)
//! request open H(tag("om-core-request-open-v1") + identity + u64(id) + sampling
//!                + u32(token budget) + u32(time budget)
//!                + u32(n prompt) + u32 each + u32(n pages) + (u64(id) + digest) each
//!                + u32(n snapshots) + digest each)
//! log start    H(tag("om-core-log-start-v1", "-v2" in a log of version 2) + identity)
//! log link     H(tag("om-core-log-link-v1") + prev + kind + digest + u32(len) + measured)
//! geometry     H(tag("om-core-geometry-digest-v1") + geometry bytes)
//! identity     H(tag("om-core-identity-digest-v1") + lp(weights) + lp(vocabulary)
//!                + lp(template) + lp(geometry digest) + lp(geometry bytes)
//!                + lp(element bytes) + lp(profile bytes) + lp(adapter bytes))
//! ```
//!
//! The geometry bytes and element bytes of the last two are the canonical
//! encodings pinned in `FIXED_GEOMETRY` and `FIXED_ELEMENTS`; those pins are
//! asserted against what `om-ir` encodes, so a change of that encoding fails
//! here first and names itself.
//!
//! Provenance: written in this repository (first added in commit 7082215,
//! 2026-12-13, "P2-37 F1: tests that pin every digest function bit for bit").

mod common;

use common::*;
use om_core::digest::{
    geometry_digest, identity_digest, logits_digest, outputs_digest, page_content_digest,
    state_content_digest, StateScheme,
};
use om_core::ir::{
    AdapterDigest, Geometry, IdentityParts, IdentityRecord, PageRef, SamplingRule, TieRule,
    WeightFormat,
};
use om_core::{request_open_digest, RequestOpen};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Dtype, ExpertGeometry, F32Bits, LogitSoftcap};
use om_ir::digest::Digest32;
use std::collections::HashSet;

fn hex(d: Digest32) -> String {
    d.0.iter().map(|b| format!("{b:02x}")).collect()
}

fn flip(bytes: &[u8], bit: usize) -> Vec<u8> {
    let mut out = bytes.to_vec();
    out[bit / 8] ^= 1 << (bit % 8);
    out
}

/// None of `others` equals `base` and no two of them are equal.
fn all_distinct(what: &str, base: Digest32, others: &[Digest32]) {
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    seen.insert(base.0);
    for (i, d) in others.iter().enumerate() {
        assert!(
            seen.insert(d.0),
            "{what}: variant {i} has a digest another variant (or the base) already has"
        );
    }
}

fn digest_of(h: [u8; 32]) -> Digest32 {
    Digest32(h)
}

fn bytes32(fill: u8) -> [u8; 32] {
    [fill; 32]
}

// ------------------------------------------------------------------ outputs

const TOKENS: [u32; 4] = [0, 1, 0xdead_beef, 259];

#[test]
fn outputs_digest_depends_on_every_bit_of_every_token() {
    let base = outputs_digest(&TOKENS);
    let mut variants = Vec::new();
    for i in 0..TOKENS.len() {
        for b in 0..32 {
            let mut t = TOKENS;
            t[i] ^= 1 << b;
            variants.push(outputs_digest(&t));
        }
    }
    assert_eq!(variants.len(), 128);
    all_distinct("outputs, one flipped bit", base, &variants);
}

#[test]
fn outputs_digest_depends_on_count_order_and_a_trailing_zero() {
    let base = outputs_digest(&TOKENS);
    let mut variants = Vec::new();
    // every prefix, including the empty list
    for n in 0..TOKENS.len() {
        variants.push(outputs_digest(&TOKENS[..n]));
    }
    // one more token, of each kind of value
    for extra in [0u32, 1, u32::MAX] {
        let mut t = TOKENS.to_vec();
        t.push(extra);
        variants.push(outputs_digest(&t));
    }
    // the first token dropped
    variants.push(outputs_digest(&TOKENS[1..]));
    // every adjacent pair swapped
    for i in 0..TOKENS.len() - 1 {
        let mut t = TOKENS;
        t.swap(i, i + 1);
        variants.push(outputs_digest(&t));
    }
    all_distinct("outputs, count and order", base, &variants);
    // lists of zeros of every length are different lists
    let zeros: Vec<Digest32> = (0..8).map(|n| outputs_digest(&vec![0u32; n])).collect();
    all_distinct("outputs, zeros", zeros[0], &zeros[1..]);
}

#[test]
fn outputs_digest_matches_an_independent_statement_of_the_layout() {
    assert_eq!(
        hex(outputs_digest(&TOKENS)),
        "2b8bd4448cf1de1f3623d2365346e21d31d3cd4dfec3f85cf7c5869efaeafae6"
    );
}

// ------------------------------------------------------------------- logits

// 1.0, -2.5, +0.0, a NaN with a payload, -0.0, the largest finite f32.
const LOGIT_BITS: [u32; 6] = [
    0x3f80_0000,
    0xc020_0000,
    0,
    0x7fc0_0001,
    0x8000_0000,
    0x7f7f_ffff,
];

fn logits(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|b| f32::from_bits(*b)).collect()
}

#[test]
fn logits_digest_depends_on_every_bit_of_every_float() {
    let base = logits_digest(2, 3, &logits(&LOGIT_BITS)).unwrap();
    let mut variants = Vec::new();
    for i in 0..LOGIT_BITS.len() {
        for b in 0..32 {
            let mut bits = LOGIT_BITS;
            bits[i] ^= 1 << b;
            variants.push(logits_digest(2, 3, &logits(&bits)).unwrap());
        }
    }
    assert_eq!(variants.len(), 192);
    all_distinct("logits, one flipped bit", base, &variants);
}

#[test]
fn logits_digest_depends_on_the_shape_and_the_order_of_the_rows() {
    let data = logits(&LOGIT_BITS);
    let base = logits_digest(2, 3, &data).unwrap();
    let mut variants = vec![
        logits_digest(3, 2, &data).unwrap(),
        logits_digest(1, 6, &data).unwrap(),
        logits_digest(6, 1, &data).unwrap(),
    ];
    // the two rows exchanged
    let mut swapped = data.clone();
    swapped.rotate_left(3);
    variants.push(logits_digest(2, 3, &swapped).unwrap());
    // two elements of one row exchanged
    let mut one = data.clone();
    one.swap(0, 1);
    variants.push(logits_digest(2, 3, &one).unwrap());
    all_distinct("logits, shape and order", base, &variants);
    // +0.0 and -0.0 are different bits and so different digests
    let a = logits_digest(1, 1, &[0.0]).unwrap();
    let b = logits_digest(1, 1, &[-0.0]).unwrap();
    assert_ne!(a, b);
}

#[test]
fn logits_digest_refuses_a_count_that_is_not_rows_times_vocab() {
    let data = logits(&LOGIT_BITS);
    for (rows, vocab, slice) in [
        (2u32, 3u32, &data[..5]),
        (2, 3, &data[..0]),
        (2, 2, &data[..]),
        (0, 3, &data[..]),
        (2, 0, &data[..]),
    ] {
        let e = logits_digest(rows, vocab, slice).unwrap_err().to_string();
        assert!(
            e.starts_with("core.logits:") && e.contains(&format!("rows={rows}")),
            "{e}"
        );
    }
    let mut longer = data.clone();
    longer.push(0.0);
    assert!(logits_digest(2, 3, &longer).is_err());
}

#[test]
fn logits_digest_matches_an_independent_statement_of_the_layout() {
    assert_eq!(
        hex(logits_digest(2, 3, &logits(&LOGIT_BITS)).unwrap()),
        "ea8e05a2fa611f3db4f1f18d20c55cd88c10225cc8b9f3f0cb4b61a987f73efb"
    );
}

// ---------------------------------------------------- page and state content

fn page_bytes() -> Vec<u8> {
    (0u8..100).collect()
}

const STATE_BYTES: &[u8] = b"snapshot-bytes\x00\xff";

type ContentDigest = (&'static str, fn(&[u8]) -> Digest32);

fn state_v1(bytes: &[u8]) -> Digest32 {
    state_content_digest(StateScheme::Whole, &[bytes])
}

fn state_v2(bytes: &[u8]) -> Digest32 {
    state_content_digest(StateScheme::Leaves, &[bytes])
}

fn content_digests() -> [ContentDigest; 3] {
    [
        ("page content", page_content_digest),
        ("state content, version 1", state_v1),
        ("state content, version 2", state_v2),
    ]
}

#[test]
fn content_digests_depend_on_every_bit_of_every_byte() {
    for (name, f) in content_digests() {
        for bytes in [page_bytes(), STATE_BYTES.to_vec(), vec![0u8; 33]] {
            let base = f(&bytes);
            let variants: Vec<Digest32> = (0..bytes.len() * 8)
                .map(|bit| f(&flip(&bytes, bit)))
                .collect();
            assert_eq!(variants.len(), bytes.len() * 8);
            all_distinct(&format!("{name}, one flipped bit"), base, &variants);
        }
    }
}

#[test]
fn content_digests_depend_on_the_length_not_only_the_bytes() {
    for (name, f) in content_digests() {
        let bytes = page_bytes();
        let base = f(&bytes);
        let mut variants = Vec::new();
        for n in 0..bytes.len() {
            variants.push(f(&bytes[..n]));
        }
        for extra in [0u8, 1, 0xff] {
            let mut longer = bytes.clone();
            longer.push(extra);
            variants.push(f(&longer));
        }
        let mut prefixed = vec![0u8];
        prefixed.extend_from_slice(&bytes);
        variants.push(f(&prefixed));
        all_distinct(&format!("{name}, length"), base, &variants);
        // runs of zeros of every length are different pages
        let zeros: Vec<Digest32> = (0..16).map(|n| f(&vec![0u8; n])).collect();
        all_distinct(&format!("{name}, zeros"), zeros[0], &zeros[1..]);
    }
}

#[test]
fn the_page_and_state_digests_are_different_kinds_of_digest() {
    let bytes = page_bytes();
    assert_ne!(page_content_digest(&bytes), state_v1(&bytes));
    assert_ne!(page_content_digest(&bytes), state_v2(&bytes));
    assert_ne!(state_v1(&bytes), state_v2(&bytes));
    // and neither is the bare hash of the bytes
    assert_ne!(page_content_digest(&bytes), sha256(&bytes).into_digest());
    assert_ne!(state_v1(&bytes), sha256(&bytes).into_digest());
    assert_ne!(state_v2(&bytes), sha256(&bytes).into_digest());
}

trait IntoDigest {
    fn into_digest(self) -> Digest32;
}
impl IntoDigest for [u8; 32] {
    fn into_digest(self) -> Digest32 {
        digest_of(self)
    }
}

#[test]
fn content_digests_match_an_independent_statement_of_the_layout() {
    assert_eq!(
        hex(page_content_digest(&page_bytes())),
        "bf4e18268eacdce5766f5234cc4a5a2d7b64e303512847ee92d777f472c98569"
    );
    assert_eq!(
        hex(state_v1(STATE_BYTES)),
        "a653c56b36f0828a66be3affe68f67bd5637bc6403a60a162d19976680cecdd1"
    );
    // Version 2: nothing, less than a leaf, one leaf, and enough leaves for
    // two groups of the widest lanes, some left over and a short last one.
    let long: Vec<u8> = (0..35 * 4096 + 9u32).map(|i| (i % 251) as u8).collect();
    for (bytes, want) in [
        (
            &[][..],
            "1b3991b64aeca6f687bba4b93ee893100f363f3906bf63f7b3c7c3e331c033d2",
        ),
        (
            STATE_BYTES,
            "76b4e7d22c342fafcfd7b8d7c2006e47ff5049b4a6e414b5500e8a8a469db0f1",
        ),
        (
            &long[..4096],
            "a4bb5f0b99702aa7d0baa65e2f5cf800e50b197718c4b2fe7afab2e8613e3704",
        ),
        (
            &long[..],
            "04148dddd398fb9063c4c3856b6bbbc77884089a9081f7075b788e6dbca3df56",
        ),
    ] {
        assert_eq!(hex(state_v2(bytes)), want, "{} bytes", bytes.len());
    }
}

/// One flipped bit anywhere in a snapshot of several leaves, two leaves
/// swapped, and a leaf cut off are all another digest.
#[test]
fn every_leaf_of_a_state_counts_and_so_does_its_place() {
    let bytes: Vec<u8> = (0..18 * 4096 + 9u32).map(|i| (i % 251) as u8).collect();
    let mut variants: Vec<Digest32> = (0..bytes.len() * 8)
        .step_by(4099)
        .map(|bit| state_v2(&flip(&bytes, bit)))
        .collect();
    let mut swapped = bytes.clone();
    let (a, b) = swapped.split_at_mut(4096);
    a.swap_with_slice(&mut b[..4096]);
    variants.push(state_v2(&swapped));
    variants.push(state_v2(&bytes[..18 * 4096]));
    variants.push(state_v2(&bytes[..17 * 4096]));
    all_distinct("leaves", state_v2(&bytes), &variants);
}

// ------------------------------------------------------------- request open

fn seeded() -> SamplingRule {
    SamplingRule::Seeded {
        seed: 0xabcd_ef01_2345_6789,
        temperature_bits: 0x3f19_999a,
        top_p_bits: 0x3f66_6666,
        top_k: 40,
        tie: TieRule::LowestTokenId,
    }
}

fn identity_bytes() -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, x) in b.iter_mut().enumerate() {
        *x = i as u8;
    }
    b
}

fn open() -> RequestOpen {
    RequestOpen {
        request_id: 0x0102_0304_0506_0708,
        prompt: vec![5, 259, 7],
        sampling: seeded(),
        token_budget: 64,
        time_budget_ms: 240_000,
        pages_restored: vec![
            PageRef {
                id: 3,
                digest: Digest32(bytes32(0xa0)),
            },
            PageRef {
                id: 0xffff_ffff_0000_0001,
                digest: Digest32(bytes32(0xb1)),
            },
        ],
        snapshots_restored: vec![Digest32(bytes32(0xc2))],
    }
}

fn flip_digest(d: Digest32, bit: usize) -> Digest32 {
    Digest32(flip(&d.0, bit).try_into().unwrap())
}

#[test]
fn request_open_digest_depends_on_every_bit_of_every_input() {
    let id = Digest32(identity_bytes());
    let base_open = open();
    let base = request_open_digest(id, &base_open);
    let mut variants = Vec::new();
    // the identity digest
    for bit in 0..256 {
        variants.push(request_open_digest(flip_digest(id, bit), &base_open));
    }
    // the request id
    for bit in 0..64 {
        let mut o = open();
        o.request_id ^= 1 << bit;
        variants.push(request_open_digest(id, &o));
    }
    // the sampling rule: every bit of every parameter
    for bit in 0..64 {
        let mut o = open();
        if let SamplingRule::Seeded { seed, .. } = &mut o.sampling {
            *seed ^= 1 << bit;
        }
        variants.push(request_open_digest(id, &o));
    }
    for bit in 0..32 {
        for which in 0..3 {
            let mut o = open();
            if let SamplingRule::Seeded {
                temperature_bits,
                top_p_bits,
                top_k,
                ..
            } = &mut o.sampling
            {
                match which {
                    0 => *temperature_bits ^= 1 << bit,
                    1 => *top_p_bits ^= 1 << bit,
                    _ => *top_k ^= 1 << bit,
                }
            }
            variants.push(request_open_digest(id, &o));
        }
    }
    // the budgets
    for bit in 0..32 {
        let mut o = open();
        o.token_budget ^= 1 << bit;
        variants.push(request_open_digest(id, &o));
        let mut o = open();
        o.time_budget_ms ^= 1 << bit;
        variants.push(request_open_digest(id, &o));
    }
    // each prompt token
    for i in 0..base_open.prompt.len() {
        for bit in 0..32 {
            let mut o = open();
            o.prompt[i] ^= 1 << bit;
            variants.push(request_open_digest(id, &o));
        }
    }
    // each restored page: its id and its digest
    for i in 0..base_open.pages_restored.len() {
        for bit in 0..64 {
            let mut o = open();
            o.pages_restored[i].id ^= 1 << bit;
            variants.push(request_open_digest(id, &o));
        }
        for bit in 0..256 {
            let mut o = open();
            o.pages_restored[i].digest = flip_digest(o.pages_restored[i].digest, bit);
            variants.push(request_open_digest(id, &o));
        }
    }
    // each restored snapshot
    for i in 0..base_open.snapshots_restored.len() {
        for bit in 0..256 {
            let mut o = open();
            o.snapshots_restored[i] = flip_digest(o.snapshots_restored[i], bit);
            variants.push(request_open_digest(id, &o));
        }
    }
    assert_eq!(
        variants.len(),
        256 + 64 + 64 + 96 + 64 + 96 + 2 * (64 + 256) + 256
    );
    all_distinct("request open, one flipped bit", base, &variants);
}

#[test]
fn request_open_digest_depends_on_each_count_and_on_order() {
    let id = Digest32(identity_bytes());
    let base = request_open_digest(id, &open());
    let mut variants = Vec::new();
    let with = |f: &dyn Fn(&mut RequestOpen)| {
        let mut o = open();
        f(&mut o);
        request_open_digest(id, &o)
    };
    variants.push(with(&|o| {
        o.prompt.pop();
    }));
    variants.push(with(&|o| o.prompt.clear()));
    variants.push(with(&|o| o.prompt.push(0)));
    variants.push(with(&|o| o.prompt.swap(0, 1)));
    variants.push(with(&|o| {
        o.pages_restored.pop();
    }));
    variants.push(with(&|o| o.pages_restored.clear()));
    variants.push(with(&|o| {
        let p = o.pages_restored[0];
        o.pages_restored.push(p)
    }));
    variants.push(with(&|o| o.pages_restored.swap(0, 1)));
    variants.push(with(&|o| o.snapshots_restored.clear()));
    variants.push(with(&|o| {
        let s = o.snapshots_restored[0];
        o.snapshots_restored.push(s)
    }));
    variants.push(with(&|o| o.sampling = SamplingRule::GREEDY));
    all_distinct("request open, counts and order", base, &variants);
}

/// The same bytes after the same fixed fields, cut into the three lists at
/// different places, are different requests.
#[test]
fn request_open_digest_depends_on_where_one_list_ends_and_the_next_begins() {
    let id = Digest32(identity_bytes());
    let word = |i: u32| 0x0101_0101u32.wrapping_mul(i + 1);
    // 320 bytes are 80 prompt words, 8 pages (40 bytes each) or 10 snapshots
    // (32 bytes each); 160 bytes are 4 pages or 5 snapshots.
    let words: Vec<u32> = (0..80).map(word).collect();
    let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(raw.len(), 320);
    let page = |chunk: &[u8]| PageRef {
        id: u64::from_le_bytes(chunk[..8].try_into().unwrap()),
        digest: Digest32(chunk[8..40].try_into().unwrap()),
    };
    let base = RequestOpen {
        request_id: 1,
        prompt: vec![],
        sampling: SamplingRule::GREEDY,
        token_budget: 1,
        time_budget_ms: 1,
        pages_restored: vec![],
        snapshots_restored: vec![],
    };
    let all_prompt = RequestOpen {
        prompt: words.clone(),
        ..base.clone()
    };
    let all_pages = RequestOpen {
        pages_restored: raw.chunks(40).map(page).collect(),
        ..base.clone()
    };
    let all_snapshots = RequestOpen {
        snapshots_restored: raw
            .chunks(32)
            .map(|c| Digest32(c.try_into().unwrap()))
            .collect(),
        ..base.clone()
    };
    // a boundary moved: the first 10 words are prompt, the rest are pages
    let split_prompt_pages = RequestOpen {
        prompt: words[..10].to_vec(),
        pages_restored: raw[40..].chunks(40).map(page).collect(),
        ..base.clone()
    };
    // and between pages and snapshots: 4 pages (160 bytes) then 5 snapshots
    // (the other 160), against all pages and all snapshots
    let split_pages_snapshots = RequestOpen {
        pages_restored: raw[..160].chunks(40).map(page).collect(),
        snapshots_restored: raw[160..]
            .chunks(32)
            .map(|c| Digest32(c.try_into().unwrap()))
            .collect(),
        ..base.clone()
    };
    let digests: Vec<Digest32> = [
        &all_prompt,
        &all_pages,
        &all_snapshots,
        &split_prompt_pages,
        &split_pages_snapshots,
    ]
    .iter()
    .map(|o| request_open_digest(id, o))
    .collect();
    all_distinct(
        "request open, boundaries",
        request_open_digest(id, &base),
        &digests,
    );
}

#[test]
fn request_open_digest_matches_an_independent_statement_of_the_layout() {
    assert_eq!(
        hex(request_open_digest(Digest32(identity_bytes()), &open())),
        "587cc2223be76ec44f8fdff92bc9493970e0d639e1bcfc79224865afa9a72b05"
    );
}

// ----------------------------------------------------------------- geometry

/// The canonical geometry bytes of the shared model, as an independent
/// program saw them.
const FIXED_GEOMETRY: &str = "6f6d2d636f72652d67656f6d657472790100040000000401000001010120000000020202020102020000000800000000000000000000000000000000010400000001f304b53e01020108000000080000000200401c460000803f020102020000000800000000000000000000000000000000010400000001f304b53e01020108000000080000000200401c460000803f020302000000000000000000000000004000000000000000020202020102020000000800000000000000000000000000000000010400000001f304b53e01020108000000080000000200401c460000803f02";
const FIXED_ELEMENTS: &str = "0101010101010101010101";

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn fixed_geometry() -> Geometry {
    let dir = Dir::new("digests-geometry");
    let inputs = Inputs::new(&dir);
    let geometry = inputs.attach().unwrap().record().parts().geometry.clone();
    assert_eq!(
        geometry.encode().unwrap(),
        unhex(FIXED_GEOMETRY),
        "the canonical geometry bytes the known answers were computed from changed"
    );
    geometry
}

#[test]
fn geometry_digest_depends_on_every_decodable_bit_of_the_encoding() {
    let geometry = fixed_geometry();
    let bytes = geometry.encode().unwrap();
    let base = geometry_digest(&geometry).unwrap();
    let mut variants = Vec::new();
    let mut by_byte = vec![0usize; bytes.len()];
    for bit in 0..bytes.len() * 8 {
        if let Ok(g) = Geometry::decode(&flip(&bytes, bit), 0) {
            assert_ne!(g, geometry, "a flipped bit decoded to the same geometry");
            variants.push(geometry_digest(&g).unwrap());
            by_byte[bit / 8] += 1;
        }
    }
    // the numeric bodies (all but the 12-byte magic, version and tags that
    // refuse) are where flips decode: demand a large share, not a handful
    assert!(
        variants.len() > bytes.len() * 8 / 2,
        "only {} of {} flipped bits decode",
        variants.len(),
        bytes.len() * 8
    );
    // every byte after the header has at least one flip that decodes
    let silent: Vec<usize> = by_byte
        .iter()
        .enumerate()
        .skip(12)
        .filter(|(_, n)| **n == 0)
        .map(|(i, _)| i)
        .collect();
    assert!(
        silent.len() * 4 < bytes.len(),
        "{} bytes have no decodable flip",
        silent.len()
    );
    all_distinct("geometry, one flipped bit", base, &variants);
}

#[test]
fn geometry_digest_depends_on_every_field_the_record_states() {
    let g = fixed_geometry();
    let base = geometry_digest(&g).unwrap();
    let mut variants = Vec::new();
    let with = |f: &dyn Fn(&mut Geometry)| {
        let mut x = g.clone();
        f(&mut x);
        geometry_digest(&x).unwrap()
    };
    variants.push(with(&|x| x.vocab_size += 1));
    variants.push(with(&|x| x.hidden_size = Fact::Known(33)));
    variants.push(with(&|x| x.checkpoint_dtype = Fact::Known(Dtype::Bf16)));
    variants.push(with(&|x| x.norm_eps = Fact::Known(0x358637bd)));
    variants.push(with(&|x| {
        x.logit_softcap = Fact::Known(LogitSoftcap::Tanh(F32Bits::from_bits(0x4220_0000)))
    }));
    variants.push(with(&|x| x.tied_embeddings = Fact::Known(true)));
    for i in 0..g.layers.len() {
        variants.push(with(&|x| x.layers[i].kv_heads += 1));
        variants.push(with(&|x| x.layers[i].head_dim += 1));
        variants.push(with(&|x| x.layers[i].window += 1));
        variants.push(with(&|x| x.layers[i].state_elems += 1));
        variants.push(with(&|x| x.layers[i].kv_source = Some(0)));
    }
    // one layer fewer, one layer more, the first and last layers exchanged
    variants.push(with(&|x| {
        x.layers.pop();
    }));
    variants.push(with(&|x| {
        let l = x.layers[0];
        x.layers.push(l)
    }));
    variants.push(with(&|x| {
        let n = x.layers.len();
        x.layers.swap(2, n - 1)
    }));
    variants.push(with(&|x| x.layers.swap(0, 2)));
    all_distinct("geometry, fields", base, &variants);
}

#[test]
fn geometry_digest_matches_an_independent_statement_of_the_layout() {
    assert_eq!(
        hex(geometry_digest(&fixed_geometry()).unwrap()),
        "10500315f2abd276f3fb4ad103ca1ba07dd261dd35343bf03b0dcc057ff6387e"
    );
}

/// Every other fixture has an even expert count and an even top-k, so a
/// mutant that drops the low bit of either survives them. Here the values
/// are odd. The pinned geometry bytes have `experts = not applicable` (one
/// byte, `02`) at byte 90, the end of layer 0; the expected bytes are those
/// with that byte replaced by `01 count:u32 top_k:u32` (a splice, not the
/// encoder's own output), and the digests are those of an independent
/// program (`sha256("om-core-geometry-digest-v1\0" + bytes)` in Python). The
/// encoder does not check that a layer may have experts; the record does.
#[test]
fn an_odd_expert_count_and_top_k_survive_encode_decode_and_the_digest() {
    let base = fixed_geometry();
    let pinned = unhex(FIXED_GEOMETRY);
    assert_eq!(&pinned[82..91], &unhex("00401c460000803f02")[..]);
    assert_eq!(base.layers[0].experts, Fact::NotApplicable);
    for (count, top_k, digest) in [
        (
            7,
            3,
            "47398193eb45cd5f9bee442dbfd829708bb898c10c35f13b2afd76d2bd1d02c8",
        ),
        (
            7,
            2,
            "869f40f4d2249c189cd4ef4ca2d59c4a8c113c4734cf06dc116289d0bfc98ba3",
        ),
        (
            6,
            3,
            "60e037ff2dd00559fab0379e455020597faaff5c0cbefd8dd48f55a4af034082",
        ),
        (
            7,
            4,
            "9a5da2c16e52778f2d96c9fc11bc76f9c900b0df738036b37fb892b0799bb6d8",
        ),
        (
            7,
            1,
            "398b3d01c26a55101fb2916c1864301ec7fc61e132a659306f69ae2235d667ae",
        ),
        (
            15,
            7,
            "a258cd6171eb585eb19873d607b6c8925507eaecf4d86ce4921cdc23299a2bd8",
        ),
        (
            8,
            2,
            "78b07465a9c505cd53ac575ed906d0d00ae4cbd67903aac742a7ef6974bef11d",
        ),
    ] {
        let mut g = base.clone();
        g.layers[0].experts = Fact::Known(ExpertGeometry { count, top_k });
        let mut want = pinned[..90].to_vec();
        want.push(0x01);
        want.extend_from_slice(&count.to_le_bytes());
        want.extend_from_slice(&top_k.to_le_bytes());
        want.extend_from_slice(&pinned[91..]);
        let bytes = g.encode().unwrap();
        assert_eq!(bytes, want, "count={count} top_k={top_k}: the bytes");
        assert_eq!(
            Geometry::decode(&bytes, 0).unwrap(),
            g,
            "count={count} top_k={top_k}: the round trip"
        );
        assert_eq!(
            hex(geometry_digest(&g).unwrap()),
            digest,
            "count={count} top_k={top_k}: the digest"
        );
    }
}

// ----------------------------------------------------------------- identity

fn parts(adapter: AdapterDigest) -> IdentityParts {
    let geometry = fixed_geometry();
    let geometry_digest = geometry_digest(&geometry).unwrap();
    let elements = elements();
    assert_eq!(elements.encode().unwrap(), unhex(FIXED_ELEMENTS));
    IdentityParts {
        weights: Digest32(bytes32(0x11)),
        vocabulary: Digest32(bytes32(0x22)),
        template: Digest32(bytes32(0x33)),
        geometry,
        geometry_digest,
        elements,
        profile: REFERENCE_PROFILE,
        adapter,
    }
}

fn record(adapter: AdapterDigest) -> IdentityRecord {
    IdentityRecord::new(parts(adapter)).unwrap()
}

/// Flips every bit of the record's canonical encoding; every flip that still
/// reads back as a record is a different input and must be a different digest.
fn every_decodable_flip_changes_the_digest(base: &IdentityRecord) -> usize {
    let bytes = base.encode();
    let digest = identity_digest(base);
    let mut variants = Vec::new();
    let mut decoded_at = Vec::with_capacity(bytes.len() * 8);
    for bit in 0..bytes.len() * 8 {
        let read = IdentityRecord::decode(&flip(&bytes, bit), 0);
        decoded_at.push(read.is_ok());
        if let Ok(r) = read {
            assert_ne!(&r, base);
            variants.push(identity_digest(&r));
        }
    }
    all_distinct("identity, one flipped bit", digest, &variants);
    // the four digests that follow the 18-byte header decode on every flip
    let header_digests = &decoded_at[18 * 8..(18 + 128) * 8];
    assert!(
        header_digests.iter().all(|read| *read),
        "a flipped bit of a stored digest did not read back"
    );
    variants.len()
}

#[test]
fn identity_digest_depends_on_every_bit_of_every_component() {
    let n = every_decodable_flip_changes_the_digest(&record(AdapterDigest::None));
    assert!(n >= 1024, "{n}");
    // with an adapter present its 256 bits are inputs too
    let with_adapter = record(AdapterDigest::Present(Digest32(bytes32(0x44))));
    let n = every_decodable_flip_changes_the_digest(&with_adapter);
    assert!(n >= 1024 + 256, "{n}");
}

#[test]
fn identity_digest_depends_on_each_component_and_on_which_slot_it_fills() {
    let base = record(AdapterDigest::None);
    let digest = identity_digest(&base);
    let mut variants = Vec::new();
    let with = |f: &dyn Fn(&mut IdentityParts)| {
        let mut p = parts(AdapterDigest::None);
        f(&mut p);
        identity_digest(&IdentityRecord::new(p).unwrap())
    };
    let (w, v, t) = (bytes32(0x11), bytes32(0x22), bytes32(0x33));
    // the same three digests in every other order
    for (a, b, c) in [(v, w, t), (w, t, v), (t, v, w), (v, t, w), (t, w, v)] {
        variants.push(with(&|p| {
            p.weights = Digest32(a);
            p.vocabulary = Digest32(b);
            p.template = Digest32(c);
        }));
    }
    // a stored geometry digest equal to the weights digest
    variants.push(with(&|p| p.geometry_digest = p.weights));
    // each element type and the profile
    for dtype in [Dtype::Bf16, Dtype::F16] {
        variants.push(with(&|p| p.elements.kv = Fact::Known(dtype)));
        variants.push(with(&|p| p.elements.activation = Fact::Known(dtype)));
        variants.push(with(&|p| p.elements.accumulation = Fact::Known(dtype)));
    }
    variants.push(with(&|p| {
        p.elements.weights = Fact::Known(WeightFormat::Dense(Dtype::Bf16));
    }));
    variants.push(with(&|p| {
        p.elements.weights = Fact::Known(WeightFormat::Affine {
            bits: 4,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        });
    }));
    // an adapter, equal to a digest another slot already holds
    variants.push(with(&|p| p.adapter = AdapterDigest::Present(p.weights)));
    variants.push(with(&|p| {
        p.adapter = AdapterDigest::Present(Digest32([0; 32]))
    }));
    // geometry, through its fields
    variants.push(with(&|p| p.geometry.vocab_size += 1));
    variants.push(with(&|p| {
        p.geometry.layers.pop();
    }));
    all_distinct("identity, components", digest, &variants);
}

#[test]
fn identity_digest_matches_an_independent_statement_of_the_layout() {
    assert_eq!(
        hex(identity_digest(&record(AdapterDigest::None))),
        "cbe97f8b6107f498543e85a2891bc98502debb1c4135d1578221d29a0adf8138"
    );
    assert_eq!(
        hex(identity_digest(&record(AdapterDigest::Present(Digest32(
            bytes32(0x44)
        ))))),
        "a677fb7042f066f6f15a4dfd9b39504ce879b2313c649112aac588be6993aa87"
    );
}
