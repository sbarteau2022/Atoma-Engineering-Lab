//! Hardening tests for the scheduler's ABI-facing step plan: exact slices
//! (query tokens, pages, drafts), relay flags, each invalid relay clause
//! refused alone, embed span overlaps, page and sampling boundaries, and the
//! fast determinism mode. Added by the
//! om-sched adversarial audit to kill mutation survivors; see
//! `evidence/review/om-sched-audit-R15.txt`.
//!
//! Provenance: written in this repository (first added in commit 933effe,
//! 2026-12-20, "audit om-sched: revert om-torus contamination; add abi
//! hardening tests").

use om_sched::abi::{EmbedRef, PageRef, PlanLimits, Sampling, SeqStep, StepPlan};
use om_sched::determinism::Mode;
use std::collections::BTreeMap;

fn limits() -> PlanLimits {
    PlanLimits {
        page_tokens: 2,
        page_count: 10,
        snapshot_count: 4,
        vocab_size: 10,
        has_recurrent: false,
    }
}

fn two_seq_plan() -> StepPlan {
    let seqs = vec![
        SeqStep {
            seq_id: 1,
            tokens: vec![1, 2],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        },
        SeqStep {
            seq_id: 2,
            tokens: vec![3, 4, 5],
            context_len: 1,
            pages: vec![
                PageRef {
                    index: 1,
                    generation: 1,
                },
                PageRef {
                    index: 2,
                    generation: 1,
                },
                PageRef {
                    index: 3,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![7],
            emit_logits: false,
            embed_spans: vec![],
        },
    ];
    StepPlan::build(42, Mode::Deterministic, seqs, &limits()).unwrap()
}

#[test]
fn query_tokens_slices_are_exact() {
    let p = two_seq_plan();
    assert_eq!(p.query_tokens(0), Some([1u32, 2].as_slice()));
    assert_eq!(p.query_tokens(1), Some([3u32, 4, 5].as_slice()));
    assert_eq!(p.query_tokens(2), None);
}

#[test]
fn pages_of_slices_are_exact() {
    let p = two_seq_plan();
    assert_eq!(
        p.pages_of(0).unwrap(),
        &[PageRef {
            index: 0,
            generation: 1
        }]
    );
    assert_eq!(
        p.pages_of(1).unwrap(),
        &[
            PageRef {
                index: 1,
                generation: 1
            },
            PageRef {
                index: 2,
                generation: 1
            },
            PageRef {
                index: 3,
                generation: 1
            }
        ]
    );
    assert_eq!(p.pages_of(2), None);
}

#[test]
fn drafts_of_slices_are_exact() {
    let p = two_seq_plan();
    assert_eq!(p.drafts_of(0), Some([].as_slice()));
    assert_eq!(p.drafts_of(1), Some([7u32].as_slice()));
    assert_eq!(p.drafts_of(2), None);
}

fn valid_relay_plan() -> StepPlan {
    let seqs = vec![SeqStep {
        seq_id: 1,
        tokens: vec![0],
        context_len: 2,
        pages: vec![
            PageRef {
                index: 0,
                generation: 1,
            },
            PageRef {
                index: 1,
                generation: 1,
            },
        ],
        snapshot_in: None,
        snapshot_out: None,
        sample: Sampling::Greedy,
        drafts: vec![],
        emit_logits: false,
        embed_spans: vec![],
    }];
    StepPlan::build(7, Mode::Deterministic, seqs, &limits()).unwrap()
}

#[test]
fn relay_flags_are_exact() {
    let p = valid_relay_plan();
    assert!(!p.has_relay());
    assert!(!p.is_relay(0));
    let relayed = p.clone().with_relay(&[1]).unwrap();
    assert!(relayed.has_relay());
    assert!(relayed.is_relay(0));
    let resolved = relayed.resolve_relays(&BTreeMap::from([(1u64, 9u32)]));
    assert!(!resolved.has_relay());
    assert!(!resolved.is_relay(0));
    assert_eq!(resolved.query_tokens(0), Some([9u32].as_slice()));
    // A second non-relay sequence keeps its own token and flag.
    let two = {
        // append a second seq by rebuilding with two entries
        let seqs = vec![
            SeqStep {
                seq_id: 1,
                tokens: vec![0],
                context_len: 2,
                pages: vec![
                    PageRef {
                        index: 0,
                        generation: 1,
                    },
                    PageRef {
                        index: 1,
                        generation: 1,
                    },
                ],
                snapshot_in: None,
                snapshot_out: None,
                sample: Sampling::Greedy,
                drafts: vec![],
                emit_logits: false,
                embed_spans: vec![],
            },
            SeqStep {
                seq_id: 2,
                tokens: vec![3, 4],
                context_len: 0,
                pages: vec![PageRef {
                    index: 2,
                    generation: 1,
                }],
                snapshot_in: None,
                snapshot_out: None,
                sample: Sampling::Greedy,
                drafts: vec![],
                emit_logits: false,
                embed_spans: vec![],
            },
        ];
        StepPlan::build(8, Mode::Deterministic, seqs, &limits()).unwrap()
    };
    let r = two.with_relay(&[1]).unwrap();
    let out = r.resolve_relays(&BTreeMap::from([(1u64, 9u32)]));
    assert_eq!(out.query_tokens(1), Some([3u32, 4].as_slice()));
}

#[test]
fn with_relay_refuses_each_invalid_clause_alone() {
    // query_len != 1
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![0, 1],
            context_len: 2,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let p = StepPlan::build(1, Mode::Deterministic, seqs, &limits()).unwrap();
        assert!(p.with_relay(&[1]).is_err());
    }
    // drafts non-empty
    {
        // rebuild with one draft
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![0],
            context_len: 2,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![5],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let p = StepPlan::build(2, Mode::Deterministic, seqs, &limits()).unwrap();
        assert!(p.with_relay(&[1]).is_err());
    }
    // embed_spans non-empty
    {
        use om_sched::abi::EmbedSpan;
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![0],
            context_len: 2,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![EmbedSpan {
                query_offset: 0,
                rows: 1,
                embed: om_sched::abi::EmbedRef {
                    index: 1,
                    generation: 1,
                },
                embed_row: 0,
                reserved: 0,
            }],
        }];
        let p = StepPlan::build(3, Mode::Deterministic, seqs, &limits()).unwrap();
        assert!(p.with_relay(&[1]).is_err());
    }
    // context_len == 0
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![0],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let p = StepPlan::build(4, Mode::Deterministic, seqs, &limits()).unwrap();
        assert!(p.with_relay(&[1]).is_err());
    }
    // missing seq id
    {
        let p = valid_relay_plan();
        assert!(p.with_relay(&[9]).is_err());
    }
    // duplicate seq id
    {
        let p = valid_relay_plan();
        assert!(p.with_relay(&[1, 1]).is_err());
    }
    // token not placeholder
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![5],
            context_len: 2,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let p = StepPlan::build(5, Mode::Deterministic, seqs, &limits()).unwrap();
        assert!(p.with_relay(&[1]).is_err());
    }
}

#[test]
fn embed_span_overlaps_are_refused() {
    use om_sched::abi::EmbedSpan;
    let make = |a: (u32, u32), b: (u32, u32)| {
        let sp = |off, rows| EmbedSpan {
            query_offset: off,
            rows,
            embed: EmbedRef {
                index: 1,
                generation: 1,
            },
            embed_row: 0,
            reserved: 0,
        };
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![0, 1, 2, 3],
            context_len: 0,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![sp(a.0, a.1), sp(b.0, b.1)],
        }];
        (seqs, limits())
    };
    // overlapping ranges
    let (seqs, lim) = make((0, 2), (1, 1));
    assert!(StepPlan::build(10, Mode::Deterministic, seqs, &lim).is_err());
    // adjacent (touching) is allowed: range [0,2] and [2,4]
    let (seqs, lim) = make((0, 2), (2, 2));
    assert!(StepPlan::build(11, Mode::Deterministic, seqs, &lim).is_ok());
    // rows == 0 refused
    {
        let sp = om_sched::abi::EmbedSpan {
            query_offset: 0,
            rows: 0,
            embed: om_sched::abi::EmbedRef {
                index: 1,
                generation: 1,
            },
            embed_row: 0,
            reserved: 0,
        };
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1, 2],
            context_len: 0,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![sp],
        }];
        assert!(StepPlan::build(12, Mode::Deterministic, seqs, &limits()).is_err());
    }
}

#[test]
fn pages_needed_boundary() {
    use om_sched::abi::pages_needed;
    assert_eq!(pages_needed(0, 1, 2), 1);
    assert_eq!(pages_needed(2, 0, 2), 1);
    assert_eq!(pages_needed(2, 1, 2), 2);
    assert_eq!(pages_needed(0, 0, 2), 0);
    assert_eq!(pages_needed(1, 0, 0), u32::MAX);
}

#[test]
fn accessors_and_status_are_exact() {
    use om_sched::abi::StepResult;
    let p = valid_relay_plan();
    assert_eq!(p.mode(), om_sched::determinism::Mode::Deterministic.raw());
    assert_eq!(p.reserved_v3(), 0);
    // embed_spans round-trips through build
    let embeds = p.embed_spans();
    assert!(embeds.is_empty());
    // non-empty path: embed spans round-trip
    let seqs = vec![SeqStep {
        seq_id: 1,
        tokens: vec![1, 2],
        context_len: 0,
        pages: vec![PageRef {
            index: 0,
            generation: 1,
        }],
        snapshot_in: None,
        snapshot_out: None,
        sample: Sampling::Greedy,
        drafts: vec![],
        emit_logits: false,
        embed_spans: vec![om_sched::abi::EmbedSpan {
            query_offset: 0,
            rows: 1,
            embed: om_sched::abi::EmbedRef {
                index: 1,
                generation: 1,
            },
            embed_row: 0,
            reserved: 0,
        }],
    }];
    let p2 = StepPlan::build(77, Mode::Deterministic, seqs, &limits()).unwrap();
    assert_eq!(p2.embed_spans().len(), 1);
    // StepResult::from_answers: first non-OK status wins, even with later failures
    let sr = StepResult::from_answers(1, &[(1, 0, vec![5]), (2, 7, vec![6]), (3, 9, vec![7])]);
    assert_eq!(sr.status, 7);
    let sr2 = StepResult::from_answers(2, &[(1, 0, vec![5]), (2, 0, vec![6])]);
    assert_eq!(sr2.status, 0);
    // PlanError display is non-empty
    let e = om_sched::abi::PlanError {
        seq: None,
        field: "f",
        message: "m".to_string(),
    };
    assert!(!e.to_string().is_empty());
}

#[test]
fn seeded_sampling_and_snapshot_validation() {
    use om_sched::abi::Sampling;
    // invalid temperature
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Seeded {
                temperature: -1.0,
                top_p: 0.5,
                top_k: 0,
                seed: 1,
            },
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(1, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // invalid top_p
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Seeded {
                temperature: 1.0,
                top_p: 0.0,
                top_k: 0,
                seed: 1,
            },
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(2, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // top_p > 1
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Seeded {
                temperature: 1.0,
                top_p: 1.5,
                top_k: 0,
                seed: 1,
            },
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(3, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // non-finite temperature
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Seeded {
                temperature: f32::NAN,
                top_p: 0.5,
                top_k: 0,
                seed: 1,
            },
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(4, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // check_snapshot: snapshot index >= count
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: Some(om_sched::abi::SnapRef {
                index: 99,
                generation: 1,
            }),
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let lim = PlanLimits {
            has_recurrent: true,
            ..limits()
        };
        assert!(StepPlan::build(5, Mode::Deterministic, seqs, &lim).is_err());
    }
    // recurrent: context_len 0 with snapshot_in Some
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: Some(om_sched::abi::SnapRef {
                index: 1,
                generation: 1,
            }),
            snapshot_out: Some(om_sched::abi::SnapRef {
                index: 1,
                generation: 1,
            }),
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let lim = PlanLimits {
            has_recurrent: true,
            ..limits()
        };
        assert!(StepPlan::build(6, Mode::Deterministic, seqs, &lim).is_err());
    }
    // recurrent: context_len > 0 with snapshot_in None
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 2,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: Some(om_sched::abi::SnapRef {
                index: 1,
                generation: 1,
            }),
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let lim = PlanLimits {
            has_recurrent: true,
            ..limits()
        };
        assert!(StepPlan::build(7, Mode::Deterministic, seqs, &lim).is_err());
    }
    // recurrent: snapshot_out None
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1],
            context_len: 2,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 1,
                    generation: 1,
                },
            ],
            snapshot_in: Some(om_sched::abi::SnapRef {
                index: 1,
                generation: 1,
            }),
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        let lim = PlanLimits {
            has_recurrent: true,
            ..limits()
        };
        assert!(StepPlan::build(8, Mode::Deterministic, seqs, &lim).is_err());
    }
}

#[test]
fn more_validation_boundaries() {
    // vocab boundary: token == vocab_size refused
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![10],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(20, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // token above vocab also refused
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![11],
            context_len: 0,
            pages: vec![PageRef {
                index: 0,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(21, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // shared written page across two sequences refused
    {
        let seqs = vec![
            SeqStep {
                seq_id: 1,
                tokens: vec![1, 2],
                context_len: 4,
                pages: vec![
                    PageRef {
                        index: 0,
                        generation: 1,
                    },
                    PageRef {
                        index: 1,
                        generation: 1,
                    },
                    PageRef {
                        index: 2,
                        generation: 1,
                    },
                ],
                snapshot_in: None,
                snapshot_out: None,
                sample: Sampling::Greedy,
                drafts: vec![],
                emit_logits: false,
                embed_spans: vec![],
            },
            SeqStep {
                seq_id: 2,
                tokens: vec![3, 4],
                context_len: 4,
                pages: vec![
                    PageRef {
                        index: 0,
                        generation: 1,
                    },
                    PageRef {
                        index: 1,
                        generation: 1,
                    },
                    PageRef {
                        index: 2,
                        generation: 1,
                    },
                ],
                snapshot_in: None,
                snapshot_out: None,
                sample: Sampling::Greedy,
                drafts: vec![],
                emit_logits: false,
                embed_spans: vec![],
            },
        ];
        assert!(StepPlan::build(22, Mode::Deterministic, seqs, &limits()).is_err());
    }
    // duplicate page within one sequence refused
    {
        let seqs = vec![SeqStep {
            seq_id: 1,
            tokens: vec![1, 2, 3, 4],
            context_len: 0,
            pages: vec![
                PageRef {
                    index: 0,
                    generation: 1,
                },
                PageRef {
                    index: 0,
                    generation: 1,
                },
            ],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: vec![],
            emit_logits: false,
            embed_spans: vec![],
        }];
        assert!(StepPlan::build(23, Mode::Deterministic, seqs, &limits()).is_err());
    }
}

#[test]
fn fast_mode_is_distinct() {
    let seqs = vec![SeqStep {
        seq_id: 1,
        tokens: vec![1],
        context_len: 0,
        pages: vec![PageRef {
            index: 0,
            generation: 1,
        }],
        snapshot_in: None,
        snapshot_out: None,
        sample: Sampling::Greedy,
        drafts: vec![],
        emit_logits: false,
        embed_spans: vec![],
    }];
    let p = StepPlan::build(99, Mode::Fast, seqs, &limits()).unwrap();
    assert_eq!(p.mode(), 2);
    assert_ne!(p.mode(), om_sched::determinism::Mode::Deterministic.raw());
}
