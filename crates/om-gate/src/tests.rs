//! The records' bytes, the policy's rules and the one decision.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1; version 2
//! and the roles 2026-12-25, packet GATE).

use crate::decision::{presented, DecisionBody, Presented, MAX_DECISION_BYTES};
use crate::policy::{decide, MAX_TOKEN_BYTES};
use crate::testing::{bearer, one, people, Class, Said, OWNER, TOKEN, VIEWER};
use crate::wire::sha256;
use crate::*;
use om_ir::OmError;

const CLASSES: [(Class, u8); 4] = [
    (Class::Health, 1),
    (Class::Describe, 2),
    (Class::Generate, 3),
    (Class::Unknown, 4),
];

fn policies() -> [Policy; 3] {
    [
        Policy::open_to_all::<Class>(&Said).unwrap(),
        Policy::of::<Class>(&one()).unwrap(),
        Policy::of::<Class>(&people()).unwrap(),
    ]
}

fn every_decision() -> Vec<DecisionBody> {
    let c = CredentialDigest::of(TOKEN);
    let shown = [
        Presented::None,
        Presented::Malformed,
        Presented::TooLong,
        Presented::Bearer(c),
        Presented::Unread,
    ];
    let mut verdicts = vec![
        Verdict::Admit(Who::Anonymous),
        Verdict::Admit(Who::Principal(c)),
    ];
    verdicts.extend(DenyCause::ALL.map(Verdict::Deny));
    let mut out = Vec::new();
    for (_, route) in CLASSES {
        for shown in shown {
            for verdict in &verdicts {
                out.push(DecisionBody {
                    seq: u64::MAX - out.len() as u64,
                    prev: sha256(b"prev"),
                    policy: sha256(b"policy"),
                    route,
                    shown,
                    verdict: *verdict,
                });
            }
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Result<DecisionBody, OmError> {
    DecisionBody::decode_at(bytes, 0, 4)
}

fn read_policy(bytes: &[u8]) -> Result<Policy, OmError> {
    Policy::decode_at(bytes, 0)
}

fn says<T: std::fmt::Debug>(got: Result<T, OmError>, words: &str) {
    let text = got.unwrap_err().to_string();
    assert!(text.contains(words), "{text:?} does not say {words:?}");
}

#[test]
fn auth_records_come_back_as_they_were_and_only_so() {
    for p in policies() {
        let bytes = p.encode();
        assert_eq!(read_policy(&bytes), Ok(p));
        for n in 0..bytes.len() {
            assert!(read_policy(&bytes[..n]).is_err(), "cut at {n}");
        }
        says(
            read_policy(&[&bytes[..], &[0]].concat()),
            &format!(
                "bytes follow the end of the policy (offset={}, extra=1)",
                bytes.len()
            ),
        );
    }
    let mut longest = 0;
    for d in every_decision() {
        let bytes = d.encode();
        longest = longest.max(bytes.len());
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n]).is_err(), "cut at {n}");
        }
        assert!(decode(&[&bytes[..], &[1]].concat()).is_err());
        assert_eq!(decode(&bytes), Ok(d));
    }
    assert_eq!(longest, MAX_DECISION_BYTES);
}

/// The whole of one policy, byte by byte, so that no field moves unseen.
#[test]
fn gate_policy_bytes_are_as_written_down() {
    let mut want = b"om-edge-policy\x02\x00\x09test-edge\x04".to_vec();
    want.extend(b"\x06health\x08describe\x08generate\x07unknown\x01\x00\x03\x00");
    // By name: ci, stand-in, wall.
    for (role, name, token, routes) in [
        (2, "ci", TOKEN, 0b1110),
        (3, "stand-in", OWNER, 0b1110),
        (1, "wall", VIEWER, 0b0010),
    ] {
        want.extend([role, name.len() as u8]);
        want.extend(name.as_bytes());
        want.extend(CredentialDigest::of(token).digest().0);
        want.extend([routes, 0]);
    }
    let policy = Policy::of::<Class>(&people()).unwrap();
    assert_eq!(policy.encode(), want);
    assert_eq!(policy.digest(), sha256(&want));
}

#[test]
fn auth_decoders_name_the_byte_they_refuse() {
    let policy = Policy::of::<Class>(&one()).unwrap().encode();
    let decision = every_decision()[3].encode();
    let at = |bytes: &[u8], i: usize, v: u8| {
        let mut b = bytes.to_vec();
        b[i] = v;
        b
    };
    let p = |i, v| read_policy(&at(&policy, i, v));
    let d = |i, v| decode(&at(&decision, i, v));
    says(p(3, b'x'), "not a policy (offset=0)");
    for version in [0, 1, 3] {
        let words = format!("unknown policy version {version}, this build reads 2 (offset=14)");
        says(p(14, version), &words);
    }
    says(p(16, 0), "no name for the edge (offset=16)");
    says(p(17, b'-'), "no name for the edge (offset=16)");
    says(p(27, 0), "no name for a route class (offset=27)");
    says(p(28, b'H'), "no name for a route class (offset=27)");
    for tag in [0, 4, 255] {
        says(p(64, tag), "unknown role (offset=64)");
    }
    says(p(66, b' '), "no name for a principal (offset=65)");
    says(d(0, b'x'), "not a decision (offset=0)");
    for version in [0, 1, 3] {
        let words = format!("unknown decision version {version}, this build reads 2 (offset=16)");
        says(d(16, version), &words);
    }
    for tag in [0, 5, 255] {
        says(d(90, tag), "unknown route (offset=90)");
    }
    for tag in [0, 6, 255] {
        says(d(91, tag), "unknown shown value (offset=91)");
    }
    // `every_decision()[3]` showed nothing and was denied: its verdict and
    // cause are the last two bytes.
    for tag in [0, 3] {
        says(d(92, tag), "unknown verdict (offset=92)");
    }
    for tag in [0, 6] {
        says(d(93, tag), "unknown cause (offset=93)");
    }
    let mut admitted = decision.clone();
    admitted[92..94].copy_from_slice(&[1, 3]);
    says(decode(&admitted), "unknown principal (offset=93)");
    says(d(92, 1), "input ends inside a field");
    // An edge of three classes has no fourth.
    let fourth = every_decision().pop().unwrap().encode();
    assert!(decode(&fourth).is_ok());
    says(
        DecisionBody::decode_at(&fourth, 0, 3),
        "unknown route (offset=90)",
    );
}

/// Every rule of a policy, broken alone in bytes that are otherwise right.
#[test]
fn gate_a_policy_that_breaks_a_rule_is_read_by_nobody() {
    struct Raw {
        classes: Vec<&'static str>,
        public: u16,
        principals: Vec<(String, &'static [u8], u16)>,
    }
    fn read(edit: impl Fn(&mut Raw)) -> Result<Policy, OmError> {
        let mut raw = Raw {
            classes: vec!["open", "read", "act"],
            public: 0b001,
            principals: vec![
                ("a".into(), b"token a", 0b010),
                ("b".into(), b"token b", 0b110),
            ],
        };
        edit(&mut raw);
        let mut out = b"om-edge-policy\x02\x00\x01e".to_vec();
        out.push(raw.classes.len() as u8);
        for class in raw.classes {
            out.push(class.len() as u8);
            out.extend(class.as_bytes());
        }
        out.extend(raw.public.to_le_bytes());
        out.extend((raw.principals.len() as u16).to_le_bytes());
        for (name, token, routes) in raw.principals {
            out.extend([1, name.len() as u8]);
            out.extend(name.as_bytes());
            out.extend(CredentialDigest::of(token).digest().0);
            out.extend(routes.to_le_bytes());
        }
        read_policy(&out)
    }
    assert!(read(|_| {}).is_ok());
    // A principal that no class is open to: allowed, it may ask nothing.
    assert!(read(|p| p.principals[0].2 = 0).is_ok());
    says(
        read(|p| p.classes[2] = "read"),
        "two route classes have one word",
    );
    says(
        read(|p| {
            p.classes = vec![];
            p.public = 0;
            p.principals = vec![]
        }),
        "1 to 16 route classes",
    );
    says(
        read(|p| p.public = 0b1001),
        "a public class that the edge does not have",
    );
    let only = "principals are named when a class is not public, and only then";
    says(read(|p| p.principals = vec![]), only);
    says(read(|p| p.public = 0b111), only);
    let class = "a principal's class is public, or none the edge has";
    says(read(|p| p.principals[1].2 = 0b1010), class);
    says(read(|p| p.principals[1].2 = 0b011), class);
    let order = "not in ascending order by name, each once";
    says(read(|p| p.principals.swap(0, 1)), order);
    says(read(|p| p.principals[1].0 = "a".into()), order);
    says(
        read(|p| p.principals[1].1 = b"token a"),
        "two principals have one credential",
    );
    let many = |count: usize| {
        read(|p| {
            let one = |i| (format!("n{i:03}"), format!("t{i}").leak().as_bytes(), 0b010);
            p.principals = (0..count).map(one).collect()
        })
    };
    assert_eq!(many(256).unwrap().principals().len(), 256);
    says(many(257), "more than 256 principals");
}

#[test]
fn gate_a_tag_names_its_class_and_a_cause_says_what_was_wrong() {
    let policy = Policy::of::<Class>(&one()).unwrap();
    let words = [0, 1, 2, 3, 4, 5].map(|tag| policy.class(tag));
    let (health, unknown) = (Some("health"), Some("unknown"));
    let want = [
        None,
        health,
        Some("describe"),
        Some("generate"),
        unknown,
        None,
    ];
    assert_eq!(words, want);
    for (cause, words) in [
        (DenyCause::NoCredential, "needs an Authorization"),
        (DenyCause::MalformedCredential, "not one Bearer"),
        (DenyCause::CredentialTooLong, "longer than any"),
        (DenyCause::WrongCredential, "not this server's"),
        (DenyCause::RoleMayNot, "role may not use"),
    ] {
        assert!(cause.words().contains(words), "{cause:?}");
    }
}

/// The same rules hold an edge's own table: a list that cannot be a policy
/// opens no gate.
#[test]
fn gate_an_edge_with_a_bad_table_has_no_policy() {
    macro_rules! edge {
        ($name:ident, $edge:expr, $all:expr, $word:expr) => {
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            struct $name(u8);
            impl Route for $name {
                const EDGE: &'static str = $edge;
                const ALL: &'static [$name] = $all;
                type NoGate = ();
                fn word(self) -> &'static str {
                    let word: fn(u8) -> &'static str = $word;
                    word(self.0)
                }
                fn public(self) -> bool {
                    self.0 == 0
                }
                fn opens_to(self, _: Role) -> bool {
                    true
                }
            }
        };
    }
    const WORDS: [&str; 17] = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q",
    ];
    edge!(None0, "e", &[], |_| "a");
    edge!(
        Sixteen,
        "e",
        &{
            let mut all = [Sixteen(0); 16];
            let mut i = 0;
            while i < 16 {
                all[i] = Sixteen(i as u8);
                i += 1;
            }
            all
        },
        |n| WORDS[n as usize]
    );
    edge!(
        Seventeen,
        "e",
        &{
            let mut all = [Seventeen(0); 17];
            let mut i = 0;
            while i < 17 {
                all[i] = Seventeen(i as u8);
                i += 1;
            }
            all
        },
        |n| WORDS[n as usize]
    );
    edge!(Twice, "e", &[Twice(0), Twice(1)], |_| "same");
    edge!(BadWord, "e", &[BadWord(0), BadWord(1)], |n| ["a", "B"]
        [n as usize]);
    edge!(BadEdge, "An edge", &[BadEdge(0), BadEdge(1)], |n| WORDS
        [n as usize]);
    says(Policy::of::<None0>(&one()), "1 to 16 route classes");
    says(Policy::open_to_all::<None0>(&()), "1 to 16 route classes");
    says(Policy::of::<Seventeen>(&one()), "1 to 16 route classes");
    says(Policy::of::<Twice>(&one()), "two route classes");
    says(Policy::of::<BadWord>(&one()), "is no name");
    says(Policy::of::<BadEdge>(&one()), "is no name");
    // Sixteen is the most: the last class has the last bit.
    let full = Policy::of::<Sixteen>(&one()).unwrap();
    let c = CredentialDigest::of(TOKEN);
    let shown = Presented::Bearer(c);
    assert_eq!(decide(&full, 16, &shown), Verdict::Admit(Who::Principal(c)));
    for beyond in [0, 17, 255] {
        assert_eq!(
            decide(&full, beyond, &shown),
            Verdict::Deny(DenyCause::RoleMayNot)
        );
        assert_eq!(
            decide(&full, beyond, &Presented::None),
            Verdict::Deny(DenyCause::NoCredential)
        );
    }
    assert!(Policy::open_to_all::<Sixteen>(&()).unwrap().is_open());
}

#[test]
fn auth_reads_one_bearer_credential_and_nothing_near_it() {
    let ok = Presented::Bearer(CredentialDigest::of(TOKEN));
    assert_eq!(presented(Shown::Absent), Presented::None);
    assert_eq!(presented(Shown::Many), Presented::Malformed);
    for scheme in ["Bearer", "bearer", "BEARER"] {
        let v = [scheme.as_bytes(), b" ", TOKEN].concat();
        assert_eq!(presented(Shown::One(&v)), ok, "{scheme}");
    }
    for bad in [
        &b""[..],
        b"Bearer",
        b"Bearer ",
        b"Bearer  two-spaces",
        b"Bearer a b",
        b"Bearer tab\there",
        b"Bearer caf\xc3\xa9",
        b"Bearer\tx",
        b"BearerX abc",
        b"Basic dXNlcjpwYXNz",
        // As long as `Bearer`.
        b"Digest dXNlcjpwYXNz",
        b"0123456789abcdef0123456789abcdef",
    ] {
        assert_eq!(presented(Shown::One(bad)), Presented::Malformed, "{bad:?}");
    }
    let longest = bearer(&[b'a'; MAX_TOKEN_BYTES]);
    assert!(matches!(
        presented(Shown::One(&longest)),
        Presented::Bearer(_)
    ));
    let over = bearer(&[b'a'; MAX_TOKEN_BYTES + 1]);
    assert_eq!(presented(Shown::One(&over)), Presented::TooLong);
    // The digest is tagged: it is not the plain SHA-256 of the token.
    assert_ne!(CredentialDigest::of(TOKEN).digest(), sha256(TOKEN));
}

/// No token gives a digest this near another's, so the comparison is
/// tried on digests made for it: one bit apart, at every bit.
#[test]
fn auth_digests_are_compared_to_the_last_bit() {
    let c = CredentialDigest::of(TOKEN);
    assert!(c == CredentialDigest::of(TOKEN));
    for bit in 0..256 {
        let mut near = c;
        near.0 .0[bit / 8] ^= 1 << (bit % 8);
        assert!(c != near, "bit {bit}");
    }
}

/// Every class, every role and every way to show a credential. The digests
/// one bit from a right one are nobody's, first and last bit.
#[test]
fn auth_decides_by_the_whole_table() {
    let policy = Policy::of::<Class>(&people()).unwrap();
    let open = Policy::open_to_all::<Class>(&Said).unwrap();
    assert!(open.is_open() && !policy.is_open());
    let everyone = Verdict::Admit(Who::Anonymous);
    let deny = Verdict::Deny;
    for (class, tag) in CLASSES {
        let expect = |v| if class == Class::Health { everyone } else { v };
        for (shown, cause) in [
            (Presented::None, DenyCause::NoCredential),
            (Presented::Unread, DenyCause::NoCredential),
            (Presented::Malformed, DenyCause::MalformedCredential),
            (Presented::TooLong, DenyCause::CredentialTooLong),
        ] {
            assert_eq!(decide(&policy, tag, &shown), expect(deny(cause)));
            assert_eq!(decide(&open, tag, &shown), everyone);
        }
        for (token, role) in [
            (VIEWER, Role::Viewer),
            (TOKEN, Role::Operator),
            (OWNER, Role::Owner),
        ] {
            let c = CredentialDigest::of(token);
            let may = class == Class::Describe || role != Role::Viewer;
            let want = if may {
                Verdict::Admit(Who::Principal(c))
            } else {
                deny(DenyCause::RoleMayNot)
            };
            let got = decide(&policy, tag, &Presented::Bearer(c));
            assert_eq!(got, expect(want), "{class:?} {role:?}");
            assert_eq!(decide(&open, tag, &Presented::Bearer(c)), everyone);
            for bit in [0, 255] {
                let mut near = c;
                near.0 .0[bit / 8] ^= 1 << (bit % 8);
                let got = decide(&policy, tag, &Presented::Bearer(near));
                assert_eq!(got, expect(deny(DenyCause::WrongCredential)));
            }
        }
    }
}

/// What a person reads of a policy: the public classes, then who may use
/// what, by name.
#[test]
fn gate_a_policy_says_who_may_use_what() {
    let policy = Policy::of::<Class>(&people()).unwrap();
    let table: Vec<_> = policy
        .table()
        .map(|(who, classes)| (who.map(|p| (p.role().word(), p.name())), classes))
        .collect();
    let all = vec!["describe", "generate", "unknown"];
    assert_eq!(
        table,
        [
            (None, vec!["health"]),
            (Some(("operator", "ci")), all.clone()),
            (Some(("owner", "stand-in")), all),
            (Some(("viewer", "wall")), vec!["describe"]),
        ]
    );
    assert_eq!(policy.edge(), "test-edge");
    let holder = |token: &[u8]| {
        let p = policy.principal(&CredentialDigest::of(token));
        p.map(|p| p.name().to_string())
    };
    assert_eq!(holder(OWNER).as_deref(), Some("stand-in"));
    assert_eq!(holder(b"nobody's"), None);
}
