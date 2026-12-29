//! The transducer's rules on a vocabulary small enough to check by hand: every
//! byte is a piece (id = byte value), "ab" is 256, "abc" is 257, "aa" is 258,
//! and "<x>" is the special added token 259. Parity with a real checkpoint is
//! in `real_tokenizer.rs` and in `sandbox/tokenizer/parity/`.
//!
//! Provenance: written in this repository (first added in commit 5d323fb,
//! 2026-12-13, "P2-29, P2-30: typed vocabulary at the edge and the boundary
//! transducer").

use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SplitPattern, Vocabulary,
    VocabularyParts,
};
use om_ir::OmError;
use om_transduce::{compile, Egress, EgressState, TransducerProgram};

fn parts() -> VocabularyParts {
    let mut piece_bytes: Vec<u8> = (0..=255u8).collect();
    let mut piece_ends: Vec<u32> = (1..=256).collect();
    for piece in [&b"ab"[..], b"abc", b"aa"] {
        piece_bytes.extend_from_slice(piece);
        piece_ends.push(piece_bytes.len() as u32);
    }
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    VocabularyParts {
        piece_bytes,
        piece_ends,
        merges: vec![
            Merge {
                first: a,
                second: b,
                merged: 256,
            },
            Merge {
                first: 256,
                second: c,
                merged: 257,
            },
            Merge {
                first: a,
                second: a,
                merged: 258,
            },
        ],
        normalizer: vec![NormalizerStep::Nfc],
        pre_tokenizer: vec![
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel,
        ],
        model: ModelKind::BytePairOverBytes,
        added: vec![AddedToken {
            id: 259,
            content: b"<x>".to_vec(),
            special: true,
        }],
        bos: None,
        eos: Some(259),
        pad: None,
    }
}

fn program_of(p: VocabularyParts) -> Result<TransducerProgram, OmError> {
    compile(&Vocabulary::new(p, [9; 32])?)
}

fn program() -> TransducerProgram {
    program_of(parts()).unwrap()
}

fn refusal<T: std::fmt::Debug>(r: Result<T, OmError>) -> String {
    match r {
        Err(OmError::Refused(why)) => why,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn ids(text: &str) -> Vec<u32> {
    program().ingress(text.as_bytes()).unwrap().ids
}

#[test]
fn the_lowest_rank_merges_first() {
    // "abc": (a,b) at rank 0, then (ab,c) at rank 1.
    assert_eq!(ids("abc"), [257]);
    // "aab": (a,b) has rank 0 and (a,a) rank 2, so the right pair wins.
    assert_eq!(ids("aab"), [u32::from(b'a'), 256]);
}

#[test]
fn equal_ranks_merge_from_the_left() {
    assert_eq!(ids("aaa"), [258, u32::from(b'a')]);
    assert_eq!(ids("aaaa"), [258, 258]);
}

#[test]
fn merges_do_not_cross_a_word_boundary() {
    // "a" then " b": the split rule puts the space with the word after it.
    assert_eq!(
        ids("a b"),
        [u32::from(b'a'), u32::from(b' '), u32::from(b'b')]
    );
}

#[test]
fn an_added_token_is_found_in_raw_text_and_reported_with_its_place() {
    let got = program().ingress(b"ab<x>ab").unwrap();
    assert_eq!(got.ids, [256, 259, 256]);
    assert_eq!(got.receipt.added.len(), 1);
    let m = got.receipt.added[0];
    assert_eq!((m.byte_offset, m.index, m.id, m.special), (2, 1, 259, true));
    assert_eq!(got.receipt.bytes_in, 7);
    assert_eq!(got.receipt.bytes_normalized, 7);
    assert_eq!(got.receipt.words, 2);
    assert_eq!(got.receipt.ids_out, 3);
}

#[test]
fn the_normalizer_change_is_counted_and_the_round_trip_returns_the_normal_form() {
    let p = program();
    let got = p.ingress("e\u{301}".as_bytes()).unwrap();
    assert_eq!(got.ids, [0xC3, 0xA9]);
    assert_eq!(got.receipt.normalizer_changes, 1);
    assert_eq!(got.receipt.bytes_in, 3);
    assert_eq!(got.receipt.bytes_normalized, 2);
    let (text, receipt) = p.egress(&got.ids).unwrap();
    assert_eq!(text, "\u{e9}");
    assert_eq!(
        (receipt.ids_in, receipt.bytes_out, receipt.bytes_held),
        (2, 2, 0)
    );
}

#[test]
fn input_that_is_not_utf8_is_refused_with_the_offset() {
    assert_eq!(
        refusal(program().ingress(b"ab\xffcd")),
        "transduce.ingress: the input is not UTF-8 (offset=2, bytes=5)"
    );
}

#[test]
fn a_byte_with_no_piece_is_refused_with_the_byte() {
    let mut p = parts();
    // Take the piece for "z" away by making that id stand for two bytes.
    let z = usize::from(b'z');
    p.piece_bytes.insert(z, b'z');
    for end in &mut p.piece_ends[z..] {
        *end += 1;
    }
    let program = program_of(p).unwrap();
    assert_eq!(
        refusal(program.ingress(b"a z")),
        "transduce.ingress: the vocabulary has no piece for a byte of the input (byte=0x7a, offset_after_normalizer=2)"
    );
}

#[test]
fn an_id_outside_the_vocabulary_is_refused_with_the_id() {
    assert_eq!(
        refusal(program().egress(&[256, 260])),
        "transduce.egress: an id is outside the vocabulary (id=260, index=1, ids=260)"
    );
}

#[test]
fn ids_that_do_not_spell_utf8_are_refused_with_the_offset() {
    // 'a', then a continuation byte with no lead byte.
    assert_eq!(
        refusal(program().egress(&[u32::from(b'a'), 0x80])),
        "transduce.egress: the ids do not spell UTF-8 (offset=1, id=128, index=1)"
    );
}

#[test]
fn a_character_split_over_ids_is_held_until_it_is_whole() {
    let p = program();
    let mut e = Egress::new(&p);
    // U+20AC is E2 82 AC.
    assert_eq!(e.push(0xE2).unwrap(), "");
    assert_eq!(e.push(0x82).unwrap(), "");
    assert_eq!(e.push(0xAC).unwrap(), "\u{20ac}");
    assert_eq!(e.push(256).unwrap(), "ab");
    let receipt = e.finish().unwrap();
    assert_eq!(
        (receipt.ids_in, receipt.bytes_out, receipt.bytes_held),
        (4, 5, 0)
    );
}

#[test]
fn ids_that_end_inside_a_character_are_refused_at_the_end() {
    let p = program();
    let mut e = Egress::new(&p);
    assert_eq!(e.push(u32::from(b'a')).unwrap(), "a");
    assert_eq!(e.push(0xE2).unwrap(), "");
    assert_eq!(
        refusal(e.finish()),
        "transduce.egress: the ids end inside a character (offset=1, bytes_held=1)"
    );
}

#[test]
fn a_refused_id_changes_nothing_and_the_egress_goes_on_from_where_it_was() {
    let p = program();
    let mut e = EgressState::new();
    assert_eq!(e.push(&p, u32::from(b'a')).unwrap(), "a");
    // The first byte of U+20AC (E2 82 AC) is held.
    assert_eq!(e.push(&p, 0xE2).unwrap(), "");
    let before = e.clone();
    // 'A' cannot follow that byte, and 260 is no id of this vocabulary.
    assert_eq!(
        refusal(e.push(&p, u32::from(b'A'))),
        "transduce.egress: the ids do not spell UTF-8 (offset=1, id=65, index=2)"
    );
    assert_eq!(e, before);
    assert_eq!(
        refusal(e.push(&p, 260)),
        "transduce.egress: an id is outside the vocabulary (id=260, index=2, ids=260)"
    );
    assert_eq!(e, before);
    // The held byte is still there: the character can still be finished.
    assert_eq!(e.push(&p, 0x82).unwrap(), "");
    assert_eq!(e.push(&p, 0xAC).unwrap(), "\u{20ac}");
    let receipt = e.finish().unwrap();
    assert_eq!(
        (receipt.ids_in, receipt.bytes_out, receipt.bytes_held),
        (4, 4, 0)
    );
}

#[test]
fn an_id_that_ends_with_the_first_byte_of_a_character_gives_what_is_whole_at_once() {
    // A vocabulary with a piece "a" + C3: a merge that cuts inside "é"
    // (C3 A9), as byte-pair vocabularies learned from text do.
    let mut parts = parts();
    parts.piece_bytes.extend_from_slice(b"a\xC3");
    parts.piece_ends.push(parts.piece_bytes.len() as u32);
    parts.merges.push(Merge {
        first: u32::from(b'a'),
        second: 0xC3,
        merged: 259,
    });
    parts.added[0].id = 260;
    parts.eos = Some(260);
    let p = program_of(parts).unwrap();
    let mut e = EgressState::new();
    assert_eq!(e.push(&p, 259).unwrap(), "a");
    assert_eq!(e.receipt().bytes_held, 1);
    assert_eq!(e.push(&p, 0xA9).unwrap(), "\u{e9}");
    // Ended there, the "a" is out and one byte is left over.
    let mut cut = EgressState::new();
    assert_eq!(cut.push(&p, 256).unwrap(), "ab");
    assert_eq!(cut.push(&p, 259).unwrap(), "a");
    let receipt = cut.receipt();
    assert_eq!(
        (receipt.ids_in, receipt.bytes_out, receipt.bytes_held),
        (2, 3, 1)
    );
}

#[test]
fn a_special_id_is_written_out_and_counted() {
    let (text, receipt) = program().egress(&[259, 256]).unwrap();
    assert_eq!(text, "<x>ab");
    assert_eq!(receipt.special_ids, 1);
}

#[test]
fn compiling_twice_gives_the_same_program_and_digest() {
    let (a, b) = (program(), program());
    assert_eq!(a, b);
    assert_eq!(a.digest(), b.digest());
    // Another vocabulary digest gives another program digest.
    let other = compile(&Vocabulary::new(parts(), [8; 32]).unwrap()).unwrap();
    assert_ne!(a.digest(), other.digest());
}

#[test]
fn a_pre_tokenizer_shape_the_compiler_lacks_is_refused_with_the_hole() {
    let mut p = parts();
    p.pre_tokenizer = vec![PreTokenizerStep::ByteLevel];
    assert_eq!(
        refusal(program_of(p)),
        "transduce.compile: the vocabulary uses a step the transducer does not have (hole=H-TOKENIZER-01, step=pre_tokenizer, steps=[ByteLevel])"
    );
}

#[test]
fn a_repeated_normalizer_step_is_refused_with_the_hole() {
    let mut p = parts();
    p.normalizer = vec![NormalizerStep::Nfc, NormalizerStep::Nfc];
    assert_eq!(
        refusal(program_of(p)),
        "transduce.compile: the vocabulary uses a step the transducer does not have (hole=H-TOKENIZER-01, step=normalizer, steps=[Nfc, Nfc])"
    );
}

#[test]
fn two_merges_of_the_same_pair_are_refused_with_both_ranks() {
    let mut p = parts();
    let first = p.merges[0];
    p.merges.push(Merge {
        merged: 258,
        ..first
    });
    assert_eq!(
        refusal(program_of(p)),
        "transduce.compile: two merges join the same pair (ranks=0 and 3, first=97, second=98)"
    );
}

#[test]
fn two_added_tokens_with_the_same_content_are_refused() {
    let mut p = parts();
    p.added.push(AddedToken {
        id: 260,
        content: b"<x>".to_vec(),
        special: false,
    });
    assert_eq!(
        refusal(program_of(p)),
        "transduce.compile: two added tokens have the same content (ids=259 and 260)"
    );
}

#[test]
fn the_crate_has_no_forbidden_dependency() {
    // G-TX-3: no JSON reader, no third-party tokenizer, no regular-expression
    // engine inside the boundary. Read from this crate's own manifest.
    let manifest = include_str!("../Cargo.toml");
    let deps = manifest.split("[dependencies]").nth(1).unwrap();
    let deps = deps.split("[dev-dependencies]").next().unwrap();
    let names: Vec<&str> = deps
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| l.split('=').next().map(str::trim).filter(|n| !n.is_empty()))
        .collect();
    assert_eq!(
        names,
        [
            "om-ir",
            "sha2",
            "unicode-normalization-alignments",
            "unicode-general-category"
        ]
    );
}

/// Text is cut around added tokens at their first and last byte, so a token
/// whose content is not text would cut a character in two.
#[test]
fn an_added_token_whose_content_is_not_utf8_is_refused_by_name() {
    let mut p = parts();
    p.added[0].content = vec![0xa9]; // the second byte of "é"
    let why = refusal(program_of(p));
    assert!(why.contains("not UTF-8") && why.contains("id=259"), "{why}");
}

/// The text of an id is its piece's bytes, so a merge into another spelling
/// would change the text on the way back.
#[test]
fn a_merge_that_does_not_spell_its_pair_is_refused_by_name() {
    for (rank, merged) in [(0, 257), (1, 256), (2, 256)] {
        let mut p = parts();
        p.merges[rank].merged = merged;
        let why = refusal(program_of(p));
        assert!(
            why.contains("does not spell") && why.contains(&format!("rank={rank}")),
            "{why}"
        );
    }
}

/// A word met again gives the ids it gave before, however many other words
/// stand between, in one call: the same as each word on its own.
#[test]
fn a_word_gives_the_same_ids_every_time_it_is_met() {
    let program = program();
    let alone = |word: &str| program.ingress(word.as_bytes()).unwrap().ids;
    // Words of letters only, far more than are remembered, each with a space
    // before it, which the split rule keeps with the word.
    let letters = |mut n: u32| {
        let mut word = " ".to_string();
        for _ in 0..4 {
            word.push(char::from(b'a' + (n % 26) as u8));
            n /= 26;
        }
        word
    };
    let mut words = Vec::new();
    for i in 0..20_000u32 {
        words.push(letters(i));
        words.push([" abc", " aab", " aaaa"][(i % 3) as usize].to_string());
        words.push(letters(i / 7));
        if i % 1_000 == 0 {
            words.push(format!(" {}", "ab".repeat(40)));
            words.push("<x>".to_string());
        }
    }
    let want: Vec<u32> = words.iter().flat_map(|w| alone(w)).collect();
    let got = program.ingress(words.concat().as_bytes()).unwrap();
    assert_eq!(got.ids, want);
}

/// Every byte, then `pieces`, with `merges` in rank order and `<x>` added
/// after the last piece.
fn parts_of(pieces: &[&[u8]], merges: &[(u32, u32, u32)]) -> VocabularyParts {
    let mut p = parts();
    p.piece_bytes.truncate(256);
    p.piece_ends.truncate(256);
    for piece in pieces {
        p.piece_bytes.extend_from_slice(piece);
        p.piece_ends.push(p.piece_bytes.len() as u32);
    }
    p.merges = merges
        .iter()
        .map(|&(first, second, merged)| Merge {
            first,
            second,
            merged,
        })
        .collect();
    let added = p.piece_ends.len() as u32;
    p.added[0].id = added;
    p.eos = Some(added);
    p
}

#[test]
fn a_new_piece_merges_with_the_piece_on_its_left() {
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let p = program_of(parts_of(&[b"ab", b"cab"], &[(a, b, 256), (c, 256, 257)])).unwrap();
    assert_eq!(p.ingress(b"cab").unwrap().ids, [257]);
}

#[test]
fn a_queued_pair_whose_right_side_is_gone_is_passed_over() {
    // (b,c) merges first, then (a,bc); the queued (a,b) then stands at the
    // last piece of the word.
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let p = program_of(parts_of(
        &[b"bc", b"abc", b"ab"],
        &[(b, c, 256), (a, 256, 257), (a, b, 258)],
    ))
    .unwrap();
    assert_eq!(p.ingress(b"abc").unwrap().ids, [257]);
}

#[test]
fn a_refused_id_is_reported_at_the_offset_of_the_first_bad_byte() {
    let p = program_of(parts_of(&[b"z\xff"], &[])).unwrap();
    let mut state = EgressState::new();
    assert_eq!(state.push(&p, u32::from(b'a')).unwrap(), "a");
    let why = refusal(state.push(&p, 256));
    assert!(why.contains("offset=2,"), "{why}");
}

#[test]
fn the_counts_of_merges_and_added_tokens_are_those_of_the_vocabulary() {
    let mut p = parts();
    p.added.push(AddedToken {
        id: 260,
        content: b"<y>".to_vec(),
        special: false,
    });
    let p = program_of(p).unwrap();
    assert_eq!((p.merge_count(), p.added_count()), (3, 2));
}

#[test]
fn the_split_rule_gives_these_many_words() {
    for (text, words) in [
        // A newline does not lead a word.
        ("a\nb", 3),
        // A run of punctuation stops at a letter.
        ("!!a", 2),
        // The contractions, in either case and with the long s.
        ("'sx", 2),
        ("'Sx", 2),
        ("'\u{17F}x", 2),
        ("'rex", 2),
        ("'rxy", 1),
        // The long s is an s only, so it does not end `'re`.
        ("'r\u{17F}x", 1),
    ] {
        let got = program().ingress(text.as_bytes()).unwrap();
        assert_eq!(got.receipt.words, words, "{text:?}");
    }
}

#[test]
fn each_place_the_normalizer_changes_is_counted_and_marks_stay_together() {
    let p = program();
    // Two places, parted by a character that starts a place of its own.
    let got = p.ingress("e\u{301}\u{4e2d}e\u{301}".as_bytes()).unwrap();
    assert_eq!(got.receipt.normalizer_changes, 2);
    // The same where the character that starts the second place is not ASCII.
    let got = p
        .ingress("\u{3b1}\u{301}\u{3b5}\u{301}".as_bytes())
        .unwrap();
    assert_eq!(got.receipt.normalizer_changes, 2);
    // U+05AE is a mark that the form moves before the accent, so it does not
    // start a place.
    let got = p.ingress("q\u{301}\u{5ae}".as_bytes()).unwrap();
    assert_eq!(p.egress(&got.ids).unwrap().0, "q\u{5ae}\u{301}");
}
