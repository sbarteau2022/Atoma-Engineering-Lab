//! The transducer on a real checkpoint's tokenizer files.
//!
//! These tests need the files of Qwen3.5-0.8B, which are not on the main
//! branch (20 MB). Set `OM_TOKENIZER_DIR` to a folder holding `tokenizer.json`
//! and `tokenizer_config.json` (branch `fixtures/qwen35-tokenizer`, folder
//! `tokenizer/qwen3.5-0.8b`) and run
//! `cargo test -p om-transduce -- --include-ignored`. They are marked ignored
//! so that a plain `cargo test` reports them as not run instead of passing or
//! failing without the files; run with the variable unset, they fail.
//!
//! Ids are compared against the reference in `sandbox/tokenizer/parity/`;
//! here the expected ids of a few inputs are written out, taken from that
//! reference on 2026-12-13.
//!
//! Provenance: written in this repository (first added in commit 5d323fb,
//! 2026-12-13, "P2-29, P2-30: typed vocabulary at the edge and the boundary
//! transducer").

use std::path::PathBuf;

use om_transduce::{compile, Egress, TransducerProgram};

const NEEDS: &str = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)";

fn program() -> TransducerProgram {
    let dir = std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding tokenizer.json and \
         tokenizer_config.json of Qwen3.5-0.8B",
        );
    compile(&om_discover::vocabulary(&dir).unwrap()).unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_program_of_the_real_files_has_the_pinned_digest_and_counts() {
    let p = program();
    assert_eq!(p.id_count(), 248_077);
    assert_eq!(p.merge_count(), 247_587);
    assert_eq!(p.added_count(), 33);
    assert_eq!(
        hex(p.digest()),
        "d660b8ea921adfbd19b8bcfd5aec543e71ee6f48ab88222ced10a8f285d65a2a",
        "{NEEDS}"
    );
    assert_eq!(p, program(), "compiling twice must give the same program");
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn known_inputs_give_the_reference_ids() {
    let p = program();
    for (text, want) in EXPECTED {
        let got = p.ingress(text.as_bytes()).unwrap();
        assert_eq!(&got.ids, want, "ids of {text:?}");
    }
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn both_round_trip_laws_hold_and_the_receipt_counts_the_normalizer() {
    let p = program();
    // (input, its NFC form, places the normalizer changes)
    let cases = [
        ("Hello, world!\n", "Hello, world!\n", 0),
        ("Cafe\u{301} nai\u{308}ve", "Caf\u{e9} na\u{ef}ve", 2),
        ("\u{1112}\u{1161}\u{11ab}", "\u{d55c}", 1),
        (
            "<|im_start|>user\nHi<|im_end|>\n",
            "<|im_start|>user\nHi<|im_end|>\n",
            0,
        ),
        (
            "\u{4eca}\u{5929} \u{1f600} it's 42",
            "\u{4eca}\u{5929} \u{1f600} it's 42",
            0,
        ),
    ];
    for (input, normal, changes) in cases {
        let got = p.ingress(input.as_bytes()).unwrap();
        assert_eq!(
            got.receipt.normalizer_changes, changes,
            "changes in {input:?}"
        );
        assert_eq!(got.receipt.bytes_in, input.len());
        assert_eq!(got.receipt.bytes_normalized, normal.len());
        let (text, receipt) = p.egress(&got.ids).unwrap();
        assert_eq!(text, normal, "egress(ingress(b)) = N(b) for {input:?}");
        assert_eq!(receipt.bytes_out, normal.len());
        assert_eq!(
            p.ingress(text.as_bytes()).unwrap().ids,
            got.ids,
            "ingress(egress(i)) = i"
        );
    }
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn egress_one_id_at_a_time_equals_egress_at_once_and_never_splits_a_character() {
    let p = program();
    let input = "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467} \u{4eca}\u{5929}\u{5929}\u{6c14} \u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{20ac}";
    let ids = p.ingress(input.as_bytes()).unwrap().ids;
    let (whole, _) = p.egress(&ids).unwrap();
    assert_eq!(whole, input);
    let mut e = Egress::new(&p);
    let mut joined = String::new();
    let mut held_some = false;
    for &id in &ids {
        // `push` returns a String, so each part is whole UTF-8 by type; what is
        // checked here is that the parts join to the same text.
        let part = e.push(id).unwrap();
        held_some |= part.is_empty();
        joined.push_str(&part);
    }
    assert_eq!(e.finish().unwrap().bytes_held, 0);
    assert_eq!(joined, whole);
    assert!(
        held_some,
        "this input has characters that span ids, so some push must hold bytes"
    );
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn special_and_plain_added_tokens_are_matched_and_flagged() {
    let p = program();
    let got = p.ingress(b"a<|im_end|>b<think>c").unwrap();
    let found: Vec<(usize, u32, bool)> = got
        .receipt
        .added
        .iter()
        .map(|m| (m.byte_offset, m.id, m.special))
        .collect();
    assert_eq!(found, [(1, 248_046, true), (12, 248_068, false)]);
    assert_eq!(got.ids[got.receipt.added[0].index], 248_046);
    assert_eq!(got.ids[got.receipt.added[1].index], 248_068);
}

include!("real_tokenizer_expected.in");
