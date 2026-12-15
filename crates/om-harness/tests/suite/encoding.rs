//! The canonical encoding, on plans and receipts that real runs produced,
//! and the plan digest that rests on it.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::{plan_digest, ReceiptLog};
use om_ir::harness::{
    Action, Budget, Command, Digest32, JudgeKind, Outcome, Packet, Plan, ReceiptBody,
};
use om_ir::OmError;

fn refusal(e: OmError) -> String {
    match e {
        OmError::Refused(text) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn real_run() -> (Plan, ReceiptLog) {
    let dir = TempDir::new("encoding-real");
    let mut s = store(dir.path(), "a");
    let plan = three_packet_plan();
    let log = run_real(&plan, dir.path(), &mut s).log().clone();
    (plan, log)
}

#[test]
fn plans_and_receipt_bodies_from_real_runs_decode_to_themselves_and_to_the_same_bytes() {
    let (plan, log) = real_run();
    let bytes = plan.encode();
    let back = Plan::decode(&bytes).unwrap();
    assert_eq!(back, plan);
    assert_eq!(back.encode(), bytes);
    assert_eq!(plan_digest(&back), plan_digest(&plan));

    for receipt in log.receipts() {
        let body = receipt.body();
        let encoded = body.encode();
        let again = ReceiptBody::decode(&encoded, 0).unwrap();
        assert_eq!(&again, body);
        assert_eq!(again.encode(), encoded);
    }
    let whole = ReceiptLog::decode_verified(&log.encode(), log.head()).unwrap();
    assert_eq!(whole, log);
}

#[test]
fn every_truncation_of_a_real_plan_and_a_real_receipt_is_refused_with_an_offset() {
    let (plan, log) = real_run();
    let bytes = plan.encode();
    for cut in 0..bytes.len() {
        let text = refusal(Plan::decode(&bytes[..cut]).unwrap_err());
        assert!(text.starts_with("harness.decode: "), "{text}");
        assert!(text.contains("(offset="), "{text}");
    }
    let body = log.receipts()[1].body().encode();
    for cut in 0..body.len() {
        let text = refusal(ReceiptBody::decode(&body[..cut], 0).unwrap_err());
        assert!(text.contains("(offset="), "{text}");
    }
    // The exact place: the plan cut right after its header ends inside the
    // packet count at offset 17.
    let text = refusal(Plan::decode(&bytes[..17]).unwrap_err());
    assert!(text.contains("(offset=17, field=packet count"), "{text}");
}

#[test]
fn a_trailing_byte_is_refused_at_the_offset_of_the_first_extra_byte() {
    let (plan, log) = real_run();
    let mut bytes = plan.encode();
    let end = bytes.len();
    bytes.push(0xff);
    let text = refusal(Plan::decode(&bytes).unwrap_err());
    assert_eq!(
        text,
        format!("harness.decode: bytes follow the end of the plan (offset={end}, extra=1)")
    );
    let mut body = log.receipts()[0].body().encode();
    let end = body.len();
    body.extend_from_slice(&[1, 2]);
    let text = refusal(ReceiptBody::decode(&body, 0).unwrap_err());
    assert_eq!(
        text,
        format!("harness.decode: bytes follow the end of the receipt (offset={end}, extra=2)")
    );
}

#[test]
fn an_unknown_tag_is_refused_at_the_tags_offset() {
    let (plan, log) = real_run();
    // Packet 0 of the plan: label "hello" (4+5), no dependencies (4), judge
    // count (4), then the first judge's tag. 21 is header 17 plus count 4.
    let tag_at = 21 + 9 + 4 + 4;
    let mut bytes = plan.encode();
    assert_eq!(bytes[tag_at], 0x01);
    bytes[tag_at] = 0x2a;
    let text = refusal(Plan::decode(&bytes).unwrap_err());
    assert_eq!(
        text,
        format!("harness.decode: unknown judge tag (offset={tag_at}, tag=0x2a)")
    );

    let mut body = log.receipts()[0].body().encode();
    body[60] = 0x09;
    let text = refusal(ReceiptBody::decode(&body, 0).unwrap_err());
    assert_eq!(
        text,
        "harness.decode: unknown outcome tag (offset=60, tag=0x09)"
    );
    let mut body = log.receipts()[0].body().encode();
    body[93] = 0x00;
    let text = refusal(ReceiptBody::decode(&body, 0).unwrap_err());
    assert_eq!(
        text,
        "harness.decode: unknown termination tag (offset=93, tag=0x00)"
    );
}

#[test]
fn an_unknown_version_is_refused_for_plans_and_receipts_and_another_kind_at_offset_0() {
    let (plan, log) = real_run();
    let mut bytes = plan.encode();
    bytes[15] = 3;
    let text = refusal(Plan::decode(&bytes).unwrap_err());
    assert_eq!(
        text,
        "harness.decode: unknown plan encoding version (offset=15, version=3, supported=2)"
    );
    // Version 1 bytes are not read: the refusal names version 1.
    bytes[15] = 1;
    let text = refusal(Plan::decode(&bytes).unwrap_err());
    assert_eq!(
        text,
        "harness.decode: unknown plan encoding version (offset=15, version=1, supported=2)"
    );
    let mut body = log.receipts()[0].body().encode();
    body[18] = 3;
    let text = refusal(ReceiptBody::decode(&body, 0).unwrap_err());
    assert_eq!(
        text,
        "harness.decode: unknown receipt encoding version (offset=18, version=3, supported=2)"
    );
    body[18] = 1;
    let text = refusal(ReceiptBody::decode(&body, 0).unwrap_err());
    assert_eq!(
        text,
        "harness.decode: unknown receipt encoding version (offset=18, version=1, supported=2)"
    );
    // A receipt is not a plan, and a plan is not a receipt.
    let receipt_bytes = log.receipts()[0].body().encode();
    let text = refusal(Plan::decode(&receipt_bytes).unwrap_err());
    assert!(
        text.contains("the input is not a plan encoding (offset=0,"),
        "{text}"
    );
    let text = refusal(ReceiptBody::decode(&plan.encode(), 0).unwrap_err());
    assert!(
        text.contains("the input is not a receipt encoding (offset=0,"),
        "{text}"
    );
}

#[test]
fn zero_judges_and_a_forward_dependency_are_refused_at_the_offset_of_the_field() {
    let (plan, _) = real_run();
    let first = plan.packets()[0].encode().len();
    let second = &plan.packets()[1];
    // Packet 1: label "onetwo" (4+6), dependency count (4), dependency 0 (4),
    // then the judge count.
    let packet_1_at = 21 + first;
    let dependency_at = packet_1_at + 10 + 4;
    let judge_count_at = dependency_at + 4;
    assert_eq!(second.dependencies, vec![0]);

    let mut forward = plan.encode();
    forward[dependency_at..dependency_at + 4].copy_from_slice(&1u32.to_le_bytes());
    let text = refusal(Plan::decode(&forward).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.decode: a dependency is not an earlier packet \
             (offset={dependency_at}, packet=1, dependency=1)"
        )
    );

    let mut zero = plan.encode();
    zero[judge_count_at..judge_count_at + 4].copy_from_slice(&0u32.to_le_bytes());
    let text = refusal(Plan::decode(&zero).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.decode: a packet has no judge (offset={judge_count_at}, packet=1, count=0)"
        )
    );
}

// ---- the plan digest

fn base_packets() -> Vec<Packet> {
    vec![
        packet(
            "first",
            &[],
            vec![
                exit_is(0),
                contains("needle"),
                JudgeKind::OutputLengthWithin { lo: 1, hi: 9 },
                JudgeKind::OutputDigestEquals(hex(HELLO_SHA)),
            ],
            program("/bin/echo", &["a", "b"]),
        ),
        packet("second", &[0], vec![exit_is(0)], sh("echo two")),
        packet("third", &[0, 1], vec![exit_is(0)], sh("echo three")),
    ]
}

fn digest_of(packets: Vec<Packet>) -> Digest32 {
    plan_digest(&plan(packets))
}

#[test]
fn the_plan_digest_is_sha256_of_the_canonical_bytes_and_is_stable_across_runs() {
    let one = digest_of(base_packets());
    let two = digest_of(base_packets());
    assert_eq!(one, two);
    assert_eq!(one, sha(&plan(base_packets()).encode()));
    // A plan decoded from its bytes has the same digest.
    let decoded = Plan::decode(&plan(base_packets()).encode()).unwrap();
    assert_eq!(plan_digest(&decoded), one);
}

#[test]
fn the_plan_digest_of_a_known_plan_is_the_sha256_of_bytes_written_out_by_hand() {
    let known = plan(vec![Packet {
        label: b"L".to_vec(),
        dependencies: vec![],
        judges: vec![exit_is(0)],
        action: Action::Process(Command {
            program: b"/bin/echo".to_vec(),
            args: vec![b"hi".to_vec()],
        }),
        budget: Budget {
            tool_calls: 1,
            wall_millis: 1000,
        },
    }]);
    let by_hand: Vec<u8> = [
        &b"om-harness-plan"[..],
        &[2, 0][..],             // version
        &[1, 0, 0, 0][..],       // one packet
        &[1, 0, 0, 0, b'L'][..], // label
        &[0, 0, 0, 0][..],       // no dependencies
        &[1, 0, 0, 0][..],       // one judge
        &[1, 0, 0, 0, 0][..],    // exit code equals 0
        &[1][..],                // action: process
        &[9, 0, 0, 0][..],
        &b"/bin/echo"[..], // program
        &[1, 0, 0, 0][..], // one argument
        &[2, 0, 0, 0, b'h', b'i'][..],
        &[1, 0, 0, 0][..],                // tool calls
        &[0xe8, 3, 0, 0, 0, 0, 0, 0][..], // 1000 ms
        &[0, 0, 0, 0][..],                // no capability
    ]
    .concat();
    assert_eq!(by_hand.len(), 79);
    assert_eq!(known.encode(), by_hand);
    // `sha256sum` of those 79 bytes.
    let golden = "883dfd7b94bed9a8f0cbda787d57a40ebb5537e3b9264401183524d6dd9707a5";
    assert_eq!(plan_digest(&known), hex(golden));
    // And the digest of that one judge's definition, likewise.
    assert_eq!(
        judge_definition(&exit_is(0)),
        hex("7d78dcf20a43d826bc3dd2ed5e2465f0f975784b4f0e1bccb02a8f9f7753e469")
    );
    assert_eq!(
        om_harness::judge_digest(&exit_is(0)),
        judge_definition(&exit_is(0))
    );
}

#[test]
fn the_plan_digest_changes_when_a_judge_parameter_changes() {
    let base = digest_of(base_packets());
    let with = |edit: &dyn Fn(&mut Vec<JudgeKind>)| {
        let mut packets = base_packets();
        edit(&mut packets[0].judges);
        digest_of(packets)
    };
    let changed = [
        with(&|j| j[0] = exit_is(1)),
        with(&|j| j[1] = contains("needlf")),
        with(&|j| j[2] = JudgeKind::OutputLengthWithin { lo: 2, hi: 9 }),
        with(&|j| j[2] = JudgeKind::OutputLengthWithin { lo: 1, hi: 10 }),
        with(&|j| j[3] = JudgeKind::OutputDigestEquals(hex(THREE_SHA))),
        with(&|j| j.swap(0, 1)),
        with(&|j| j.truncate(3)),
    ];
    for (i, d) in changed.iter().enumerate() {
        assert_ne!(*d, base, "change {i}");
        for other in &changed[i + 1..] {
            assert_ne!(d, other);
        }
    }
}

#[test]
fn the_plan_digest_changes_when_a_command_argument_changes() {
    let base = digest_of(base_packets());
    let with = |edit: &dyn Fn(&mut Command)| {
        let mut packets = base_packets();
        let Action::Process(command) = &mut packets[0].action else {
            panic!("not a process packet")
        };
        edit(command);
        digest_of(packets)
    };
    let changed = [
        with(&|c| c.args[1] = b"c".to_vec()),
        with(&|c| c.args.push(Vec::new())),
        with(&|c| c.args.pop().map(drop).unwrap_or(())),
        with(&|c| c.program = b"/bin/cat".to_vec()),
    ];
    for (i, d) in changed.iter().enumerate() {
        assert_ne!(*d, base, "change {i}");
    }
}

#[test]
fn moving_a_byte_between_adjacent_arguments_changes_the_plan_digest() {
    let with = |args: &[&str]| {
        let mut packets = base_packets();
        let Action::Process(command) = &mut packets[0].action else {
            panic!("not a process packet")
        };
        command.args = args.iter().map(|a| a.as_bytes().to_vec()).collect();
        digest_of(packets)
    };
    // The concatenation of the arguments is the same text in all three; only
    // the length prefixes tell them apart.
    let digests = [
        with(&["ab", "c"]),
        with(&["a", "bc"]),
        with(&["abc"]),
        with(&["abc", ""]),
    ];
    for (i, d) in digests.iter().enumerate() {
        for other in &digests[i + 1..] {
            assert_ne!(d, other);
        }
    }
}

#[test]
fn the_plan_digest_changes_when_a_dependency_changes() {
    let base = digest_of(base_packets());
    let with = |edit: &dyn Fn(&mut Vec<Packet>)| {
        let mut packets = base_packets();
        edit(&mut packets);
        digest_of(packets)
    };
    let changed = [
        with(&|p| p[2].dependencies = vec![1]),
        with(&|p| p[2].dependencies = vec![0]),
        with(&|p| p[2].dependencies = vec![]),
        with(&|p| p[1].dependencies = vec![]),
    ];
    for (i, d) in changed.iter().enumerate() {
        assert_ne!(*d, base, "change {i}");
        for other in &changed[i + 1..] {
            assert_ne!(d, other);
        }
    }
}

#[test]
fn the_plan_digest_changes_when_a_budget_changes() {
    let base = digest_of(base_packets());
    let with = |edit: &dyn Fn(&mut Budget)| {
        let mut packets = base_packets();
        edit(&mut packets[1].budget);
        digest_of(packets)
    };
    let more_calls = with(&|b| b.tool_calls += 1);
    let more_time = with(&|b| b.wall_millis += 1);
    let less_time = with(&|b| b.wall_millis -= 1);
    assert_ne!(more_calls, base);
    assert_ne!(more_time, base);
    assert_ne!(less_time, base);
    assert_ne!(more_time, less_time);
}

#[test]
fn the_plan_digest_changes_when_the_label_or_the_order_of_packets_changes() {
    let base = digest_of(base_packets());
    let mut renamed = base_packets();
    renamed[1].label = b"2nd".to_vec();
    assert_ne!(digest_of(renamed), base);
    let mut longer = base_packets();
    longer.push(packet("fourth", &[], vec![exit_is(0)], sh("echo four")));
    assert_ne!(digest_of(longer), base);
}

#[test]
fn every_field_of_a_receipt_body_changes_the_receipt_digest() {
    let (_, log) = real_run();
    let body = log.receipts()[1].body().clone();
    let digest = |b: &ReceiptBody| sha(&b.encode());
    let base = digest(&body);
    assert_eq!(log.receipts()[1].digest(), base);

    let mut variants: Vec<ReceiptBody> = Vec::new();
    let mut vary = |edit: &dyn Fn(&mut ReceiptBody)| {
        let mut b = body.clone();
        edit(&mut b);
        variants.push(b);
    };
    vary(&|b| b.plan = Digest32([0x11; 32]));
    vary(&|b| b.packet += 1);
    vary(&|b| b.attempt += 1);
    vary(&|b| b.outcome = Outcome::Escalate);
    vary(&|b| b.executor = Digest32([0x22; 32]));
    vary(&|b| b.termination = om_ir::harness::Termination::Ran(om_ir::harness::Ended::Exited(1)));
    vary(&|b| b.termination = om_ir::harness::Termination::Ran(om_ir::harness::Ended::TimedOut));
    vary(&|b| b.output = Digest32([0x33; 32]));
    vary(&|b| b.output_len += 1);
    vary(&|b| b.judges[0].definition = Digest32([0x44; 32]));
    vary(&|b| b.judges[0].verdict = om_ir::harness::Verdict::Fail);
    vary(&|b| {
        b.judges.pop();
    });
    vary(&|b| b.tool_calls_used += 1);
    vary(&|b| b.prev = Digest32([0x55; 32]));
    vary(&|b| b.seq += 1);

    let mut seen = vec![base];
    for (i, v) in variants.iter().enumerate() {
        let d = digest(v);
        assert!(
            !seen.contains(&d),
            "field change {i} did not change the digest"
        );
        seen.push(d);
    }
    assert_eq!(seen.len(), 16);
}
