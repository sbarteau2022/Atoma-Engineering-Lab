//! Coordinator policy codec tests (moved from `ir/harness_loop/bus.rs`) plus PLAN-1 IR tests.
//!
//! Provenance: written in this repository (2027-01-01, packet PLAN-1, ONE_MIND.md §8.4.43).

use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::{
    AnswererPolicy, CoordinatorPolicy, PlanFirstPolicy, SpendEnvelope, COORD_POLICY_MAGIC,
};

fn policy() -> CoordinatorPolicy {
    CoordinatorPolicy {
        envelope: Some(SpendEnvelope {
            tokens: 120_000,
            runs: 9,
            margin_permille: 1500,
        }),
        answerer: AnswererPolicy::Model {
            identity: Digest32([7; 32]),
        },
        ..CoordinatorPolicy::with_defaults(6)
    }
}

#[test]
fn a_policy_round_trips_byte_for_byte_and_refuses_cuts() {
    let pf = CoordinatorPolicy {
        plan_first: Some(PlanFirstPolicy {
            tranche: 2000,
            brigade_tokens: 10_000,
        }),
        ..CoordinatorPolicy::with_defaults(4)
    };
    for p in [CoordinatorPolicy::with_defaults(4), policy(), pf] {
        let bytes = p.encode().unwrap();
        assert!(bytes.starts_with(COORD_POLICY_MAGIC));
        let back = CoordinatorPolicy::decode(&bytes).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.encode().unwrap(), bytes);
        for cut in 0..bytes.len() {
            assert!(
                CoordinatorPolicy::decode(&bytes[..cut]).is_err(),
                "cut {cut}"
            );
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(CoordinatorPolicy::decode(&longer).is_err());
    }
}

#[test]
fn the_defaults_are_the_cards() {
    let p = CoordinatorPolicy::with_defaults(2);
    assert_eq!(
        (
            p.repeat_window,
            p.repeat_count,
            p.failing_streak,
            p.grace_turns
        ),
        (8, 3, 4, 3)
    );
    assert_eq!(p.envelope, None);
    assert_eq!(p.answerer, AnswererPolicy::Rule);
    assert_eq!(p.plan_first, None);
}

#[test]
fn the_encoder_and_the_decoder_refuse_the_same_values() {
    let base = CoordinatorPolicy::with_defaults(3);
    let bad_policies = [
        CoordinatorPolicy {
            repeat_count: 1,
            ..base
        },
        CoordinatorPolicy {
            repeat_count: 17,
            repeat_window: 20,
            ..base
        },
        CoordinatorPolicy {
            repeat_window: 2,
            ..base
        },
        CoordinatorPolicy {
            repeat_window: 65,
            ..base
        },
        CoordinatorPolicy {
            failing_streak: 0,
            ..base
        },
        CoordinatorPolicy {
            failing_streak: 17,
            ..base
        },
        CoordinatorPolicy {
            grace_turns: 0,
            ..base
        },
        CoordinatorPolicy {
            grace_turns: 1025,
            ..base
        },
        CoordinatorPolicy {
            envelope: Some(SpendEnvelope {
                tokens: 0,
                runs: 1,
                margin_permille: 1000,
            }),
            ..base
        },
        CoordinatorPolicy {
            answerer: AnswererPolicy::Model {
                identity: Digest32([0; 32]),
            },
            ..base
        },
        CoordinatorPolicy {
            redesign_bound: 0,
            ..base
        },
    ];
    let good = base.encode().unwrap();
    for p in bad_policies {
        assert!(p.encode().is_err(), "{p:?}");
        let mut bytes = good.clone();
        let h = COORD_POLICY_MAGIC.len() + 2;
        bytes[h..h + 4].copy_from_slice(&p.repeat_window.to_le_bytes());
        bytes[h + 4..h + 8].copy_from_slice(&p.repeat_count.to_le_bytes());
        bytes[h + 8..h + 12].copy_from_slice(&p.failing_streak.to_le_bytes());
        bytes[h + 12..h + 16].copy_from_slice(&p.grace_turns.to_le_bytes());
        let tail = bytes.len() - 4;
        bytes[tail..].copy_from_slice(&p.redesign_bound.to_le_bytes());
        if p.envelope.is_none() && p.answerer == AnswererPolicy::Rule {
            let e = CoordinatorPolicy::decode(&bytes).unwrap_err().to_string();
            assert!(e.contains("coordinator policy"), "{e}");
        }
    }
    let mut bytes = good.clone();
    let tag_at = COORD_POLICY_MAGIC.len() + 2 + 16;
    bytes[tag_at] = 0x03;
    let e = CoordinatorPolicy::decode(&bytes).unwrap_err().to_string();
    assert!(e.contains("envelope"), "{e}");
}

#[test]
fn the_envelope_is_the_nearest_rank_p75_times_the_margin() {
    let e = SpendEnvelope::from_spends(&[400, 100, 300, 200], 1000).unwrap();
    assert_eq!((e.tokens, e.runs, e.margin_permille), (300, 4, 1000));
    let e = SpendEnvelope::from_spends(&[10, 20, 30, 40, 50], 1500).unwrap();
    assert_eq!(e.tokens, 60);
    let e = SpendEnvelope::from_spends(&[7], 2000).unwrap();
    assert_eq!(e.tokens, 14);
    assert!(SpendEnvelope::from_spends(&[], 1000).is_err());
    assert!(SpendEnvelope::from_spends(&[5], 0).is_err());
    assert!(SpendEnvelope::from_spends(&[1], 500).is_err());
    let e = SpendEnvelope::from_spends(&[u64::MAX], 3000).unwrap();
    assert_eq!(e.tokens, u64::MAX);
}

mod bus_message_tests {
    use om_harness::ir::harness::Digest32;
    use om_harness::ir::harness_loop::bus::{
        Ask, AskKind, BusBody, BusMessage, CallAt, CoordEntryBody, CoordKind, Proposal,
        SeatRefusal, Signal, Trigger, Verdict, MAX_NUDGE_TEXT_BYTES,
    };

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn proposal() -> Proposal {
        Proposal {
            goal: d(1),
            number: 1,
            trigger: Trigger::StallLimit { stalled: 2 },
            tried: vec![(1, d(2)), (2, d(3))],
            findings: vec![d(4), d(5)],
            failed_calls: vec![CallAt { turn: 3, call: 0 }, CallAt { turn: 4, call: 1 }],
            known: vec![d(6)],
            why: b"the test still fails on the empty input".to_vec(),
            approach: b"handle the empty input before the parse".to_vec(),
            research: Some(d(7)),
            hypothesis: None,
            ask: Some(Ask {
                kind: AskKind::Question,
                text: b"is the empty input in scope?".to_vec(),
            }),
            grant: None,
        }
    }

    fn all_bodies() -> Vec<BusBody> {
        vec![
            BusBody::Proposal(Box::new(proposal())),
            BusBody::Proposal(Box::new(Proposal {
                trigger: Trigger::Ordered { order: d(9) },
                tried: vec![],
                findings: vec![],
                failed_calls: vec![],
                known: vec![],
                research: None,
                ask: None,
                ..proposal()
            })),
            BusBody::Proposal(Box::new(Proposal {
                trigger: Trigger::SameApproach { refusals: 2 },
                ..proposal()
            })),
            BusBody::Done {
                head: d(8),
                entries: 12,
            },
            BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 1, call: 0 }, CallAt { turn: 2, call: 0 }],
                text: b"the same call three times".to_vec(),
            },
            BusBody::Order {
                signal: Signal::FailingCalls,
                nudge: d(10),
                evidence: vec![CallAt { turn: 5, call: 2 }],
            },
            BusBody::Answer {
                proposal: d(11),
                verdict: Verdict::Approve,
            },
            BusBody::Answer {
                proposal: d(11),
                verdict: Verdict::Amend(b"read the parser first".to_vec()),
            },
            BusBody::Answer {
                proposal: d(11),
                verdict: Verdict::Stop(b"another agent holds this".to_vec()),
            },
            BusBody::Cancel,
            BusBody::Nudge {
                signal: Signal::Seat,
                evidence: Vec::new(),
                text: b"check the empty input first".to_vec(),
            },
            BusBody::Order {
                signal: Signal::Seat,
                nudge: d(13),
                evidence: Vec::new(),
            },
        ]
    }

    fn message(body: BusBody) -> BusMessage {
        BusMessage {
            agent: b"slice-a".to_vec(),
            run: d(12),
            seq: 3,
            body,
        }
    }

    #[test]
    fn a_seat_nudge_holds_no_evidence_and_a_monitor_nudge_some() {
        let with = |signal, evidence: Vec<CallAt>| {
            message(BusBody::Nudge {
                signal,
                evidence,
                text: b"t".to_vec(),
            })
        };
        let e = with(Signal::Seat, vec![CallAt { turn: 1, call: 0 }])
            .encode()
            .unwrap_err()
            .to_string();
        assert!(e.contains("count=1, min=0, max=0"), "{e}");
        let e = with(Signal::RepeatedCall, Vec::new())
            .encode()
            .unwrap_err()
            .to_string();
        assert!(e.contains("count=0, min=1"), "{e}");
        let mut bytes = with(Signal::RepeatedCall, vec![CallAt { turn: 1, call: 0 }])
            .encode()
            .unwrap();
        let at = bytes.iter().rposition(|b| *b == 0x11).unwrap() + 1;
        assert_eq!(bytes[at], 0x01);
        bytes[at] = 0x04;
        let e = BusMessage::decode(&bytes).unwrap_err().to_string();
        assert!(e.contains("evidence"), "{e}");
    }

    #[test]
    fn every_body_round_trips_byte_for_byte() {
        for body in all_bodies() {
            let m = message(body);
            let bytes = m.encode().unwrap();
            let back = BusMessage::decode(&bytes).unwrap();
            assert_eq!(back, m);
            assert_eq!(back.encode().unwrap(), bytes);
        }
    }

    #[test]
    fn every_cut_and_every_extra_byte_is_refused() {
        for body in all_bodies() {
            let bytes = message(body).encode().unwrap();
            for cut in 0..bytes.len() {
                assert!(BusMessage::decode(&bytes[..cut]).is_err(), "cut at {cut}");
            }
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(BusMessage::decode(&longer).is_err());
        }
    }

    #[test]
    fn up_and_down_are_told_apart_by_the_tag() {
        let up: Vec<bool> = all_bodies().iter().map(BusBody::is_up).collect();
        assert_eq!(
            up,
            [true, true, true, true, false, false, false, false, false, false, false, false]
        );
    }

    #[test]
    fn the_encoder_refuses_what_the_decoder_would_refuse() {
        let bad_messages = [
            BusMessage {
                agent: b"has space".to_vec(),
                ..message(BusBody::Cancel)
            },
            BusMessage {
                run: Digest32([0; 32]),
                ..message(BusBody::Cancel)
            },
            BusMessage {
                seq: 0,
                ..message(BusBody::Cancel)
            },
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![],
                text: b"x".to_vec(),
            }),
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 2, call: 0 }, CallAt { turn: 1, call: 0 }],
                text: b"x".to_vec(),
            }),
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 0, call: 0 }],
                text: b"x".to_vec(),
            }),
            message(BusBody::Nudge {
                signal: Signal::RepeatedCall,
                evidence: vec![CallAt { turn: 1, call: 0 }],
                text: vec![b'x'; MAX_NUDGE_TEXT_BYTES + 1],
            }),
            message(BusBody::Proposal(Box::new(Proposal {
                number: 0,
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                why: vec![],
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                approach: vec![0xff],
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                tried: vec![(2, d(1)), (1, d(1))],
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                trigger: Trigger::StallLimit { stalled: 0 },
                ..proposal()
            }))),
            message(BusBody::Proposal(Box::new(Proposal {
                known: vec![Digest32([0; 32])],
                ..proposal()
            }))),
            message(BusBody::Done {
                head: d(1),
                entries: 1,
            }),
            message(BusBody::Answer {
                proposal: Digest32([0; 32]),
                verdict: Verdict::Approve,
            }),
            message(BusBody::Answer {
                proposal: d(1),
                verdict: Verdict::Amend(vec![]),
            }),
        ];
        for m in bad_messages {
            assert!(m.encode().is_err(), "{m:?}");
        }
    }

    #[test]
    fn a_hand_made_bad_tag_is_refused_with_its_offset() {
        let mut bytes = message(BusBody::Cancel).encode().unwrap();
        let last = bytes.len() - 1;
        bytes[last] = 0x15;
        let e = BusMessage::decode(&bytes).unwrap_err().to_string();
        assert!(e.contains("message body"), "{e}");
    }

    fn entries() -> Vec<CoordEntryBody> {
        let kinds = vec![
            CoordKind::Open {
                policy: d(1),
                agents: vec![b"a".to_vec(), b"b".to_vec()],
            },
            CoordKind::Read {
                agent: b"a".to_vec(),
                run: d(2),
                upto: 7,
                head: d(3),
            },
            CoordKind::Sent {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x11,
                seq: 1,
            },
            CoordKind::Took {
                agent: b"b".to_vec(),
                message: d(5),
                body: 0x01,
                seq: 1,
            },
            CoordKind::Close { sent: 1, took: 1 },
            CoordKind::Asked {
                agent: b"b".to_vec(),
                proposal: d(6),
                request: d(7),
                reply: Some(d(8)),
            },
            CoordKind::Asked {
                agent: b"b".to_vec(),
                proposal: d(6),
                request: d(7),
                reply: None,
            },
            CoordKind::Seat {
                agent: b"a".to_vec(),
                act: d(9),
                seq: 1,
            },
            CoordKind::lost(b"a", "its tap (file=x)"),
            CoordKind::lost(b"a", ""),
            CoordKind::lost(b"a", &format!("x\n{}", "\u{20ac}".repeat(1000))),
        ];
        let refused = SeatRefusal::ALL.map(|why| CoordKind::SeatRefused {
            agent: b"a".to_vec(),
            act: d(9),
            seq: 2,
            why,
        });
        kinds
            .into_iter()
            .chain(refused)
            .enumerate()
            .map(|(i, kind)| CoordEntryBody {
                prev: d(i as u8 + 20),
                seq: i as u64,
                kind,
            })
            .collect()
    }

    #[test]
    fn coordinator_entries_round_trip_and_refuse_cuts() {
        for e in entries() {
            let bytes = e.encode().unwrap();
            let back = CoordEntryBody::decode(&bytes).unwrap();
            assert_eq!(back, e);
            assert_eq!(back.encode().unwrap(), bytes);
            for cut in 0..bytes.len() {
                assert!(CoordEntryBody::decode(&bytes[..cut]).is_err());
            }
        }
    }

    #[test]
    fn a_coordinator_sends_down_and_takes_up_only() {
        let wrong = [
            CoordKind::Sent {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x01,
                seq: 1,
            },
            CoordKind::Took {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x11,
                seq: 1,
            },
            CoordKind::Open {
                policy: d(1),
                agents: vec![b"b".to_vec(), b"a".to_vec()],
            },
        ];
        for kind in wrong {
            let e = CoordEntryBody {
                prev: d(0),
                seq: 0,
                kind,
            };
            assert!(e.encode().is_err());
        }
        let mut bytes = entries()[2].encode().unwrap();
        let body_at = bytes.len() - 5;
        assert_eq!(bytes[body_at], 0x11);
        bytes[body_at] = 0x01;
        assert!(CoordEntryBody::decode(&bytes).is_err());
    }

    #[test]
    fn ask_words_and_tags_agree() {
        for k in [
            AskKind::Question,
            AskKind::Tools,
            AskKind::Slice,
            AskKind::Well,
            AskKind::Budget,
        ] {
            assert_eq!(AskKind::from_word(k.word().as_bytes()), Some(k));
            assert_eq!(AskKind::from_tag(k.tag()), Some(k));
        }
        assert_eq!(AskKind::from_word(b"more"), None);
        for s in [
            Signal::RepeatedCall,
            Signal::FailingCalls,
            Signal::SpendWithoutMovement,
        ] {
            assert_eq!(Signal::from_tag(s.tag()), Some(s));
        }
    }
}

mod work_script_tests {
    use om_harness::ir::work_script::cut_by;

    #[test]
    fn a_script_that_cuts_what_it_prints_is_named_by_what_cuts_it() {
        for (script, by) in [
            ("cargo test 2>&1 | tail -40", "tail"),
            ("cargo test | tail", "tail"),
            ("cargo test 2>&1 | grep -E 'test result|FAILED'", "grep"),
            ("cargo test |& /usr/bin/head -n 5", "head"),
            ("cargo test | grep error | sort | tail -3", "tail"),
            ("cargo test | tail -5 2>&1", "tail"),
            ("cargo test | tail -5 2>/dev/null", "tail"),
            ("cargo test | LC_ALL=C grep ok", "grep"),
            ("a | tail -1; echo done", "tail"),
            ("a | head -1 && b", "head"),
            ("a | head -1 || b", "head"),
            ("a |\n  tail -1\nb", "tail"),
            ("a # why | not\nb | tail", "tail"),
            ("echo \"$(a \"b\")\" | tail", "tail"),
            ("{ a; b; } | tail", "tail"),
            ("cat <<< x | tail", "tail"),
            ("a & b | rg x", "rg"),
        ] {
            assert_eq!(cut_by(script), Some(by), "{script}");
        }
    }

    #[test]
    fn one_that_prints_all_it_has_or_asks_a_question_is_not() {
        for script in [
            "cargo test",
            "cargo test 2>&1",
            "tail -5 log",
            "grep -c x file && head -1 y",
            "cargo test | grep -q 'ok'",
            "cargo test | grep -Fq ok",
            "cargo test | grep --quiet ok",
            "cargo test | wc -l",
            "a | grep x | wc -l",
            "a | head -1 | cat",
            "test \"$(a | tail -1)\" = 3",
            "n=$(a | grep x | tail -1); test $n = 3",
            "n=`a | tail -1`",
            "x=\"$(echo \"a | tail\")\"",
            "echo 'a | tail'",
            "echo \"a | tail\"",
            "echo a \\| tail",
            "a || tail x",
            "a # | tail",
            "a | tail -5 > out; diff out want",
            "a | tail -5 >> out",
            "a | tail -5 &> out",
            "if a | grep x; then exit 1; fi",
            "! a | grep x",
            "(a | tail)",
            "cat > f <<'E'\na | tail\nE",
            "",
            "'",
            "\\",
            "a |",
            "#",
        ] {
            assert_eq!(cut_by(script), None, "{script}");
        }
    }
}
