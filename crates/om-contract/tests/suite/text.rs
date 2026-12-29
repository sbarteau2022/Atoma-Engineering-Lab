//! The one text of each record: what each reader refuses, what a digest names.
//!
//! Provenance: written in this repository for the crate audit, 2026-12-29; a
//! part is moved from the contract tests of `om-code` (packet WHY-1). No
//! source carried.

use crate::fixtures::{measured, sha, RUN};
use om_contract::{
    digest_of, path_word, Answer, Bound, BoundKind, Cause, Contract, Ends, Handback, Place,
    Redesign, Share, Side, Site, Standing, State, Taken,
};
use om_ir::digest::Digest32;

/// A contract with every form of line it has.
fn contract() -> Contract {
    let mut c = crate::handback::contract();
    c.touched
        .push(("my 100%.rs".into(), "<impl A for B>::c".into()));
    c.places[0].writes.push("total".into());
    c.places[1].sites.push(Site {
        line: 9,
        start: 80,
        end: 84,
    });
    c.places.push(Place {
        side: Side::Dependency,
        class: "claimed".into(),
        path: "my 100%.rs".into(),
        within: "-".into(),
        sites: Vec::new(),
        writes: Vec::new(),
    });
    c
}

/// A bound with every form of line it has.
fn bound() -> Bound {
    let redesign = |attacks, state| Redesign {
        attacks,
        approach: "read it another way".into(),
        predicts: "a gain in warning time".into(),
        fails_if: "there is no gain".into(),
        found_on: "the first runs".into(),
        judged_on: "the later runs".into(),
        state,
    };
    let share = |hits, worlds| Share {
        hits,
        worlds,
        evidence: "run.txt".into(),
    };
    Bound {
        name: "every-line".into(),
        kind: BoundKind::Measured,
        goal: "an earlier warning".into(),
        claim: "no reading gives it".into(),
        null: Some(share(0, 20)),
        power: Some(share(20, 20)),
        assumptions: vec![
            (Standing::Held, "the runs are whole".into()),
            (Standing::Broken, "the clock runs on".into()),
        ],
        causes: vec![Cause::Instrument, Cause::Question],
        why: "the clock was read late".into(),
        evidence: vec![("run.txt".into(), sha(RUN))],
        applies: vec![("every gauge".into(), "it reads late there".into())],
        redesigns: vec![
            redesign(Cause::Instrument, State::Proposed),
            redesign(Cause::Question, State::Kept("run.txt".into())),
            redesign(Cause::Resource, State::Refuted("run.txt".into())),
        ],
        ends: Ends::Owner("may we read it again?".into()),
    }
}

/// A handback with every form of line it has.
fn handback() -> Handback {
    Handback {
        contract: contract().digest(),
        places: vec![
            Answer::Changed,
            Answer::Holds {
                quotes: vec!["x +\ty".into(), "}".into()],
                because: "it adds as before".into(),
            },
            Answer::Unread {
                because: "no time was left".into(),
            },
        ],
        context: vec![
            (Taken::Uses, "it is the ground".into()),
            (Taken::Meets, "the drift is mended".into()),
            (Taken::SetsAside, "it is of another case".into()),
        ],
        also: vec![("a b.toml".into(), "the new flag is set".into())],
        untouched: vec![("my 100%.rs".into(), "c".into(), "it was right".into())],
        bounds: vec![bound(), Bound::parse(&measured()).unwrap()],
    }
}

fn bound_text() -> String {
    format!("{}end\n", bound().render())
}

/// The names of the records as they were before the crate was split: a change
/// of one of these makes every record on file another one.
#[test]
fn a_digest_is_the_same_as_it_was() {
    let hex = |d: Digest32| d.to_string();
    assert_eq!(
        hex(contract().digest()),
        "49468ef94608d496aba9a27f44a388b6b4d0ab72ac49c99dfa61651a85409ca6"
    );
    // A handback has no digest of its own: its text is what is pinned.
    assert_eq!(
        hex(sha(&handback().render())),
        "224f90dcb8be270d6d95ce92aac0cb328fae6e3446e55333274adbaec46f313c"
    );
    assert_eq!(
        hex(bound().digest()),
        "1d59cd15347503372be8a45714075015884989b3bc757797bd7ddebd71e81618"
    );
}

#[test]
fn each_record_reads_back() {
    let c = contract();
    assert_eq!(c.issued_text().as_deref(), Ok(&c.render()[..]));
    assert_eq!(Contract::parse(&c.render()), Ok(c.clone()));
    assert_eq!(Bound::parse(&bound_text()), Ok(bound()));
    let h = handback();
    assert_eq!(Handback::parse(&h.render()), Ok(h));
    for ends in [Ends::Law, Ends::Iterate(2)] {
        let b = Bound { ends, ..bound() };
        assert_eq!(Bound::parse(&format!("{}end\n", b.render())), Ok(b));
    }
    for kind in ["derived", "frozen", "resource"] {
        let text = measured().replace("kind measured", &format!("kind {kind}"));
        assert_eq!(Bound::parse(&text).unwrap().kind.name(), kind);
    }
    let split = Contract {
        packet: "T\n1".into(),
        ..c
    };
    assert!(split.issued_text().is_err());
}

/// Each edit of a text that reads, and what the reader says of it.
fn refused<T: std::fmt::Debug>(
    text: &str,
    read: impl Fn(&str) -> Result<T, om_ir::OmError>,
    edits: &[(&str, &str, &str)],
) {
    assert!(read(text).is_ok(), "{text}");
    for (from, to, words) in edits {
        let changed = text.replacen(from, to, 1);
        assert_ne!(changed, text, "{from:?}");
        let e = match read(&changed) {
            Err(e) => e.to_string(),
            Ok(t) => panic!("{from:?} to {to:?} was taken: {t:?}"),
        };
        assert!(e.contains(words), "{from:?} to {to:?}: {e}");
    }
}

#[test]
fn a_contract_that_is_not_its_one_text_is_refused() {
    let canonical = "not the canonical form";
    let plain = "needs plain text";
    let text = contract().render();
    refused(
        &text,
        Contract::parse,
        &[
            (
                "om-contract v3",
                "om-contract v1",
                "unknown contract version",
            ),
            ("packet T-1\n", "", "need `packet ...`"),
            ("packet T-1", "packet ", plain),
            ("packet T-1", "packet  T-1", plain),
            ("packet T-1", "packet T-1 ", plain),
            ("base c0", "base c\u{200b}0", plain),
            ("graph ", "graph 0", "64 lowercase hex"),
            ("may-leave 0", "may-leave 00", "not a plain number"),
            ("unresolved 2", "unresolved +2", "not a plain number"),
            ("untied 1", "untied 4294967296", "not a plain number"),
            ("touch a.rs push", "touch a.rs", "need `touch PATH SYMBOL`"),
            ("100%25", "100%2", "no byte"),
            ("100%25", "100%+1", "no byte"),
            ("100%25", "100%FF", "no byte"),
            ("100%25", "100%é", "no byte"),
            ("my%20100", "my%2f100", canonical),
            ("my%20100", "my%20%41100", canonical),
            (
                "place caller use c.rs ",
                "place caller use ",
                "need `place SIDE",
            ),
            ("place caller", "place  caller", plain),
            ("place caller", "place nearby", "none of caller, dependency"),
            (":80-84", ":80", "a site is LINE:START-END"),
            (":80-84", ":80-084", "not a plain number"),
            ("writes:push,total", "writes:push,", "no empty name"),
            ("writes:push,total", "writes:,push", "no empty name"),
            ("writes:push,total", "writes:", "no empty name"),
            ("context R-050", "contest R-050", "a last line `end`"),
            ("\nend\n", "\nend", "does not end in a line feed"),
            ("\nend\n", "\n\nend\n", "a last line `end`"),
            ("\nend\n", "\nend\nend\n", "a last line `end`"),
            ("\nend\n", "\n", "a last line `end`"),
        ],
    );
    let cut = &text[..text.find("base").unwrap()];
    let e = Contract::parse(cut).unwrap_err().to_string();
    assert!(e.contains("ends where `base` is needed (line=3)"), "{e}");
    // The line that is named is the line that is wrong.
    let line_of = |from: &str, to: &str| {
        let at = 1 + text[..text.find(from).unwrap()].matches('\n').count();
        let e = Contract::parse(&text.replacen(from, to, 1)).unwrap_err();
        let (e, line) = (e.to_string(), format!("(line={at})"));
        assert!(e.ends_with(&line), "{from:?} to {to:?}: {e}, not {line}");
    };
    line_of("base c0", "base  c0");
    line_of("my%20100", "my%2f100");
    line_of("end\n", "ends\n");
    let less = Contract::parse(&text.replace("context R-050\n", "")).unwrap();
    assert_ne!(less.digest(), contract().digest());
}

#[test]
fn a_bound_that_is_not_its_one_text_is_refused() {
    let number = "not a plain number";
    let shares = "0 <= HITS <= WORLDS";
    refused(
        &bound_text(),
        Bound::parse,
        &[
            ("bound every-line", "bond every-line", "need `bound ...`"),
            ("kind measured", "kind felt", "none of measured"),
            (
                "null 0/20 run.txt",
                "null 0/20",
                "need `HITS/WORLDS EVIDENCE`",
            ),
            ("null 0/20", "null 20", "need HITS/WORLDS"),
            ("null 0/20", "null 00/20", number),
            ("null 0/20", "null 0/020", number),
            ("null 0/20", "null 21/20", shares),
            ("null 0/20", "null 0/0", shares),
            (
                "assume held the runs are whole",
                "assume held",
                "need `assume STANDING",
            ),
            (
                "assume held",
                "assume kept",
                "none of held, broken, untested",
            ),
            ("cause instrument\ncause question\n", "", "need `cause ...`"),
            ("cause question", "cause luck", "none of instrument"),
            ("why the clock was read late\n", "", "need `why ...`"),
            (
                " run.txt\napplies",
                "\napplies",
                "need `evidence SHA256 PATH`",
            ),
            ("evidence ", "evidence 0", "64 lowercase hex"),
            ("there it reads late there\n", "", "need `there ...`"),
            ("redesign instrument", "redesign hope", "none of instrument"),
            ("fails-if there is no gain\n", "", "need `fails-if ...`"),
            ("state proposed", "state tried", "state is proposed, kept"),
            (
                "state proposed",
                "state proposed run.txt",
                "state is proposed, kept",
            ),
            (
                "state kept run.txt",
                "state kept",
                "state is proposed, kept",
            ),
            (
                "ends owner may we read it again?",
                "ends blocked",
                "being blocked is not an end",
            ),
            (
                "ends owner may we read it again?",
                "ends owner",
                "being blocked",
            ),
            (
                "ends owner may we read it again?",
                "ends iterate",
                "being blocked",
            ),
            (
                "ends owner may we read it again?",
                "ends iterate 01",
                number,
            ),
            ("ends owner may we read it again?\n", "", "need `ends ...`"),
            ("\nend\n", "\nwhy more\nend\n", "a last line `end`"),
        ],
    );
}

#[test]
fn a_handback_that_is_not_its_one_text_is_refused() {
    let canonical = "not the canonical form";
    refused(
        &handback().render(),
        Handback::parse,
        &[
            (
                "om-handback v3",
                "om-handback v2",
                "unknown handback version",
            ),
            ("contract ", "contract 0", "64 lowercase hex"),
            ("place 1 changed", "place 1", "need `place N ANSWER`"),
            (
                "place 1 changed",
                "place 1 kept",
                "changed, holds or unread",
            ),
            ("place 1 changed", "place 4 changed", canonical),
            ("quote x +\ty\nquote }\n", "", "need `quote ...`"),
            ("because it adds as before\n", "", "need `because ...`"),
            (
                "because it adds as before",
                "because it adds\tas before",
                "needs plain text",
            ),
            ("because no time was left\n", "", "need `because ...`"),
            ("context 1 uses", "context 1", "need `context N TAKEN`"),
            (
                "context 1 uses",
                "context 1 likes",
                "none of uses, meets, sets-aside",
            ),
            ("context 2 ", "context 1 ", canonical),
            ("also a%20b.toml", "also a b.toml", canonical),
            ("because the new flag is set\n", "", "need `because ...`"),
            (
                "untouched my%20100%25.rs c",
                "untouched c",
                "need `untouched PATH SYMBOL`",
            ),
            ("\nend\n", "\nplace 4 changed\nend\n", "a last line `end`"),
        ],
    );
}

#[test]
fn a_path_is_one_word_and_a_digest_is_hex() {
    assert_eq!(path_word("a/b.rs"), "a/b.rs");
    assert_eq!(path_word("a b%\t\u{200b}é"), "a%20b%25%09%E2%80%8Bé");
    let d = sha(RUN);
    assert_eq!(digest_of(&d.to_string()), Some(d));
    for s in ["", "0", &d.to_string().to_uppercase(), &format!("{d}0")] {
        assert_eq!(digest_of(s), None, "{s}");
    }
}

/// The ends of every range of Default_Ignorable_Code_Point in Unicode 18.0.0,
/// the controls, and the two separators that turn a line.
const UNSEEN: &[u32] = &[
    0x00, 0x1F, 0x7F, 0x85, 0x9F, 0xAD, 0x34F, 0x61C, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B,
    0x180F, 0x200B, 0x200F, 0x2028, 0x2029, 0x202A, 0x202E, 0x2060, 0x206F, 0x3164, 0xFE00, 0xFE0F,
    0xFEFF, 0xFFA0, 0xFFF0, 0xFFF8, 0x1BCA0, 0x1BCA3, 0x1D173, 0x1D17A, 0xE0000, 0xE0001, 0xE0041,
    0xE0100, 0xE01EF, 0xE0FFF, 0x2800, 0xFFF9, 0xFFFB,
];

/// What stands beside those ranges and is seen.
const SEEN: &[u32] = &[
    0x7E, 0xA1, 0xAC, 0xAE, 0x34E, 0x350, 0x61B, 0x61D, 0x115E, 0x1161, 0x17B3, 0x17B6, 0x180A,
    0x1810, 0x200A, 0x2010, 0x2027, 0x202F, 0x205F, 0x2070, 0x3163, 0x3165, 0xFDFF, 0xFE10, 0xFF9F,
    0xFFA1, 0xFFEF, 0x27FF, 0x2801, 0xFFFC, 0x1BC9F, 0x1BCA4, 0x1D172, 0x1D17B, 0xDFFFF, 0xE1000,
];

#[test]
fn a_character_nobody_sees_is_refused_by_name() {
    let goal = |c: char| Bound::parse(&measured().replace("goal a key", &format!("goal a{c} key")));
    for &n in UNSEEN {
        let c = char::from_u32(n).unwrap();
        // A line feed makes two lines, and the second has no key.
        let e = goal(c).unwrap_err().to_string();
        let name = format!("U+{n:04X}");
        assert!(e.contains(&name), "{name}: {e}");
        assert_ne!(path_word(&c.to_string()), c.to_string(), "{name}");
    }
    for &n in SEEN {
        let c = char::from_u32(n).unwrap();
        assert!(goal(c).is_ok(), "U+{n:04X}");
    }
    assert!(Bound::parse(&measured().replace("goal a key", "goal é 键 ≤ a key")).is_ok());
}

/// A line of the source may hold a tab, and an emoji its selector.
#[test]
fn a_quote_may_hold_a_tab_and_an_emoji() {
    let quoted = |quote: &str| {
        let mut h = handback();
        h.places[1] = Answer::Holds {
            quotes: vec![quote.into()],
            because: "it prints as before".into(),
        };
        let text = h.render();
        Handback::parse(&text).map(|h2| assert_eq!(h2, h))
    };
    assert!(quoted("say(\"\u{2764}\u{fe0f}\u{fe0e}\",\t1);").is_ok());
    for c in ['\u{fe0d}', '\u{200d}', '\u{e0041}', '\u{200b}'] {
        let e = quoted(&format!("say(\"{c}\");")).unwrap_err().to_string();
        let name = format!("U+{:04X}", u32::from(c));
        assert!(e.contains(&name), "{name}: {e}");
    }
    // Nowhere else.
    let text = handback().render();
    let e = Handback::parse(&text.replace("as before", "as before\u{fe0f}"));
    assert!(e.unwrap_err().to_string().contains("U+FE0F"));
}

/// A fixed seed, so a failure comes back.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// A character changed, put in or taken out; a line dropped, doubled or
/// swapped with another.
fn edit(text: &str, r: &mut Rng) -> String {
    const ODD: &[char] = &[
        ' ', ' ', '\n', '\t', '0', '1', '9', '/', ':', '-', ',', '%', '+', '?', 'a', 'e', 'é',
        '\r', '\0', '\u{200b}', '\u{fe0f}',
    ];
    if r.below(2) == 0 {
        let mut chars: Vec<char> = text.chars().collect();
        let at = r.below(chars.len().max(1)).min(chars.len());
        match r.below(3) {
            0 if at < chars.len() => chars[at] = ODD[r.below(ODD.len())],
            1 if at < chars.len() => {
                chars.remove(at);
            }
            _ => chars.insert(at, ODD[r.below(ODD.len())]),
        }
        return chars.into_iter().collect();
    }
    let mut lines: Vec<&str> = text.split('\n').collect();
    let (one, other) = (r.below(lines.len()), r.below(lines.len()));
    match r.below(3) {
        0 => {
            lines.remove(one);
        }
        1 => lines.insert(other, lines[one]),
        _ => lines.swap(one, other),
    }
    lines.join("\n")
}

/// No reader stops the program, and what one takes it would have written.
#[test]
fn edited_texts_are_refused_or_read_back_to_the_byte() {
    let rounds = if cfg!(debug_assertions) {
        3_000
    } else {
        200_000
    };
    let records = [contract().render(), handback().render(), bound_text()];
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut taken = 0;
    for n in 0..rounds {
        let mut text = records[n % records.len()].clone();
        for _ in 0..=r.below(3) {
            text = edit(&text, &mut r);
        }
        let mut again = Vec::new();
        again.extend(Contract::parse(&text).map(|c| c.render()));
        again.extend(Handback::parse(&text).map(|h| h.render()));
        again.extend(Bound::parse(&text).map(|b| format!("{}end\n", b.render())));
        taken += again.len();
        for a in again {
            assert_eq!(a, text, "round {n}");
        }
    }
    // The edits are not all nonsense.
    assert!(taken > rounds / 100, "{taken} of {rounds}");
}
