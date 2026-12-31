//! The HTTP client and the port, against the real protocol peer process. The
//! peer is a protocol conformance fixture: nothing it sends is a model's
//! answer.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use super::common::*;
use om_harness::ir::harness_loop::{
    Message, ModelFailureKind, ModelReply, ModelRequest, ParamDecl, ParamType, Sampling,
    StopReason, ToolOffer,
};
use om_harness::{ModelError, ModelPort};
use om_harness_model::{wire::Asked, ExchangeOutcome, HttpConfig, HttpModelPort, WindowSource};
use om_hosted::endpoint::Secret;
use std::time::{Duration, Instant};

/// A token of `value`, read the only way the type is made: from a variable
/// of the environment. Each caller names its own variable, so tests that run
/// at once do not write the same one.
fn token(var: &str, value: &str) -> Secret {
    std::env::set_var(var, value);
    Secret::from_env(var).unwrap()
}

pub(crate) fn request() -> ModelRequest {
    ModelRequest {
        messages: vec![
            Message::System(b"be brief".to_vec()),
            Message::User(b"say hi".to_vec()),
        ],
        tools: vec![ToolOffer {
            name: b"echo".to_vec(),
            description: b"repeat".to_vec(),
            params: vec![ParamDecl {
                name: b"text".to_vec(),
                ty: ParamType::Str { max_bytes: 100 },
                description: b"what to repeat".to_vec(),
                required: true,
                default: None,
                format: None,
            }],
        }],
        sampling: Sampling {
            temperature_milli: 200,
            top_p_milli: 950,
            max_output_tokens: 64,
            seed: Some(5),
        },
    }
}

fn complete(fixture: &[&str], wall: u64) -> Result<ModelReply, ModelError> {
    let peer = Peer::start(fixture);
    let mut port = port_for(&peer);
    port.complete(&request(), wall)
}

#[test]
fn a_well_formed_reply_is_read_into_the_typed_form_with_its_raw_bytes() {
    let peer = Peer::start(&["text\thello there"]);
    let mut port = port_for(&peer);
    let reply = port.complete(&request(), 5000).unwrap();
    assert_eq!(reply.text, b"hello there");
    assert_eq!(reply.stop, StopReason::Stop);
    assert!(!reply.truncated);
    assert_eq!(
        (reply.usage.prompt_tokens, reply.usage.completion_tokens),
        (11, 7)
    );
    assert!(reply.calls.is_empty());
    // The raw reply is the body as it came, byte for byte.
    let exchanges = port.take_exchanges();
    assert_eq!(exchanges.len(), 1);
    let ExchangeOutcome::Response {
        status,
        content_type,
        body,
    } = &exchanges[0].outcome
    else {
        panic!("no response recorded");
    };
    assert_eq!(*status, 200);
    assert_eq!(content_type.as_deref(), Some("application/json"));
    assert_eq!(reply.raw, *body);
    // And the request recorded is what the peer received.
    assert_eq!(exchanges[0].request, peer.request_body(1));
    assert!(port.take_exchanges().is_empty());
}

#[test]
fn the_request_has_the_head_the_client_documents() {
    let peer = Peer::start(&["text\tx"]);
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(100);
    config.bearer = Some(token("OM_LOOP_TEST_TOKEN_HEAD", "secret-token"));
    let (mut port, _) = HttpModelPort::connect(config).unwrap();
    port.complete(&request(), 5000).unwrap();
    let bytes = peer.request(1);
    let at = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8(bytes[..at].to_vec()).unwrap();
    let body = &bytes[at + 4..];
    let mut lines = head.split("\r\n");
    assert_eq!(lines.next(), Some("POST /v1/chat/completions HTTP/1.1"));
    let headers: Vec<&str> = lines.collect();
    assert!(
        headers.contains(&format!("Host: {}", peer.addr).as_str()),
        "{headers:?}"
    );
    assert!(headers.contains(&"Connection: close"), "{headers:?}");
    assert!(
        headers.contains(&"Content-Type: application/json"),
        "{headers:?}"
    );
    assert!(
        headers.contains(&"Authorization: Bearer secret-token"),
        "{headers:?}"
    );
    assert!(
        headers.contains(&format!("Content-Length: {}", body.len()).as_str()),
        "{headers:?}"
    );
    // No bearer without one configured.
    let peer = Peer::start(&["text\tx"]);
    port_for(&peer).complete(&request(), 5000).unwrap();
    let head = String::from_utf8_lossy(&peer.request(1)).to_ascii_lowercase();
    assert!(!head.contains("authorization"), "{head}");
}

#[test]
fn every_protocol_fault_is_a_typed_failure_of_the_right_kind() {
    use ModelFailureKind::*;
    let cases: Vec<(Vec<&str>, ModelFailureKind)> = vec![
        (vec!["http\t500"], ServerError),
        (vec!["http\t503"], ServerError),
        (vec!["http\t429"], RateLimited),
        (vec!["http\t408"], TimedOut),
        (vec!["http\t401"], Auth),
        (vec!["http\t403"], Auth),
        (vec!["http\t404"], Unsupported),
        (vec!["http\t405"], Unsupported),
        (vec!["http\t415"], Unsupported),
        (vec!["http\t422"], Unsupported),
        (vec!["http-302"], Unsupported),
        (vec!["http\t400"], BadRequest),
        (vec!["http\t418"], BadRequest),
        (vec!["http-400-context"], ContextLength),
        (vec!["malformed-json"], Malformed),
        (vec!["trailing-garbage"], Malformed),
        (vec!["duplicate-member"], Malformed),
        (vec!["wrong-content-type"], Malformed),
        (vec!["no-usage"], Malformed),
        (vec!["two-choices"], Malformed),
        (vec!["no-finish-reason"], Malformed),
        (vec!["tool-calls-empty"], Malformed),
        (vec!["args-object"], Malformed),
        (vec!["call-no-id"], Malformed),
        (vec!["cut-body"], Connection),
        (vec!["chunked-cut"], Connection),
        (vec!["chunked-bad"], Malformed),
        (vec!["te-and-cl"], Malformed),
        (vec!["huge-header"], Malformed),
        (vec!["status-garbage"], Malformed),
        (vec!["content-encoding"], Malformed),
        (vec!["reset"], Connection),
    ];
    for (script, expected) in cases {
        let err = complete(&script, 5000).expect_err(script[0]);
        assert_eq!(err.kind, expected, "{script:?}: {}", err.detail);
        assert!(!err.detail.is_empty());
    }
}

#[test]
fn the_wall_budget_cuts_a_slow_reply_and_a_stalled_one() {
    for script in [vec!["slow\t3000"], vec!["stall\t3000"]] {
        // The peer stands before the clock starts: the first start of one
        // asks cargo for its program, which waits while another test's
        // cargo holds the build.
        let peer = Peer::start(&script);
        let mut port = port_for(&peer);
        let started = Instant::now();
        let err = port.complete(&request(), 300).unwrap_err();
        let took = started.elapsed();
        assert_eq!(
            err.kind,
            ModelFailureKind::TimedOut,
            "{script:?}: {}",
            err.detail
        );
        assert!(
            took < Duration::from_millis(2500),
            "{script:?} took {took:?}"
        );
    }
}

#[test]
fn a_dead_address_is_a_connection_failure() {
    let mut config = HttpConfig::new(&dead_base(), "peer-model");
    config.context_window = Some(100);
    let (mut port, _) = HttpModelPort::connect(config).unwrap();
    let err = port.complete(&request(), 2000).unwrap_err();
    assert_eq!(err.kind, ModelFailureKind::Connection, "{}", err.detail);
    // The failed exchange is recorded too.
    let ex = port.take_exchanges();
    assert!(matches!(ex[0].outcome, ExchangeOutcome::Failed(_)));
}

#[test]
fn chunked_and_close_delimited_bodies_are_read_whole() {
    for fixture in ["chunked", "close-delimited"] {
        let reply = complete(&[fixture], 5000).unwrap();
        assert_eq!(reply.text, b"protocol fixture text", "{fixture}");
        assert_eq!(reply.usage.completion_tokens, 7);
    }
}

#[test]
fn reply_members_the_reader_does_not_know_are_ignored_and_null_or_absent_content_is_empty() {
    let r = complete(&["unknown-members"], 5000).unwrap();
    assert_eq!(r.text, b"hi");
    assert_eq!((r.usage.prompt_tokens, r.usage.completion_tokens), (4, 5));
    for fixture in ["content-null", "content-absent"] {
        let r = complete(&[fixture], 5000).unwrap();
        assert_eq!(r.text, b"", "{fixture}");
        assert_eq!(r.usage.prompt_tokens, 2);
    }
}

#[test]
fn finish_reasons_are_mapped_and_a_length_stop_is_truncated() {
    for (fixture, stop, truncated) in [
        ("length", StopReason::Length, true),
        ("filtered", StopReason::Filtered, false),
        ("other-finish", StopReason::Other, false),
    ] {
        let r = complete(&[fixture], 5000).unwrap();
        assert_eq!(r.stop, stop, "{fixture}");
        assert_eq!(r.truncated, truncated, "{fixture}");
    }
}

#[test]
fn a_window_is_read_only_from_the_entry_of_the_model_asked_for() {
    // Hand-built /v1/models bodies, in the documented shape.
    use om_harness_model::NoWindow;
    let window = om_harness_model::window_from_models;
    let not_listed = |listed: &[&str], count: usize| {
        Err(NoWindow::NotListed {
            listed: listed.iter().map(|s| s.to_string()).collect(),
            count,
        })
    };
    // The entry of the model, among others.
    let two = br#"{"data":[{"id":"a","max_model_len":1},{"id":"b","context_length":4096}]}"#;
    assert_eq!(window(two, "b"), Ok(4096));
    assert_eq!(window(two, "a"), Ok(1));
    assert_eq!(window(two, "c"), not_listed(&["a", "b"], 2));
    // A server that lists one model, and it is another: its window is not
    // this model's, and the answer names what is listed.
    let one = br#"{"data":[{"id":"other","max_model_len":8192}]}"#;
    assert_eq!(window(one, "mine"), not_listed(&["other"], 1));
    assert_eq!(window(one, "other"), Ok(8192));
    // Under `meta` (llama.cpp), and the entry's own member first.
    let meta = br#"{"data":[{"id":"m","meta":{"n_ctx":2048}}]}"#;
    assert_eq!(window(meta, "m"), Ok(2048));
    let both = br#"{"data":[{"id":"m","context_window":512,"meta":{"n_ctx":2048}}]}"#;
    assert_eq!(window(both, "m"), Ok(512));
    // Listed, and no member a window is read from.
    assert_eq!(
        window(br#"{"data":[{"id":"m","owned_by":"x"}]}"#, "m"),
        Err(NoWindow::NoMember)
    );
    // Zero, a negative, a fraction, a string and a number past u32 are said
    // to be what they are.
    for bad in ["0", "-4", "4096.5", "\"4096\"", "4294967296"] {
        let body = format!("{{\"data\":[{{\"id\":\"m\",\"max_model_len\":{bad}}}]}}");
        assert_eq!(
            window(body.as_bytes(), "m"),
            Err(NoWindow::BadValue {
                key: "max_model_len",
                value: bad.to_string()
            }),
            "{bad}"
        );
    }
    // The first member present decides: a bad one is not passed over for a
    // good one further on.
    let mixed = br#"{"data":[{"id":"m","context_window":0,"meta":{"n_ctx":2048}}]}"#;
    assert_eq!(
        window(mixed, "m"),
        Err(NoWindow::BadValue {
            key: "context_window",
            value: "0".to_string()
        })
    );
    assert_eq!(
        window(br#"{"data":[{"id":"m","max_model_len":4294967295}]}"#, "m"),
        Ok(u32::MAX)
    );
    // Not the shape at all.
    assert_eq!(window(b"[]", "m"), Err(NoWindow::NoList));
    assert_eq!(window(br#"{"data":{}}"#, "m"), Err(NoWindow::NoList));
    assert!(
        matches!(window(b"not json", "m"), Err(NoWindow::NotJson(_))),
        "{:?}",
        window(b"not json", "m")
    );
    // The words an operator reads say which case it is and what to do.
    let said = |body: &[u8]| window(body, "mine").unwrap_err().to_string();
    assert_eq!(
        said(one),
        "the model is not listed (listed=[\"other\"], count=1); ask for a listed id, or state the context window"
    );
    assert!(said(b"not json").starts_with("the answer is not JSON ("));
    assert_eq!(
        said(br#"{"data":[{"id":"mine"}]}"#),
        "the model's entry names no context window (members read: max_model_len, context_length, context_window, max_context_length, n_ctx, also under `meta`); state the context window"
    );
    assert_eq!(
        said(br#"{"data":[{"id":"mine","n_ctx":-1}]}"#),
        "the model's entry gives a context window that is not a whole number from 1 to 4294967295 (n_ctx=-1)"
    );
    // A long list is cut to its first eight ids, with the count.
    let many: Vec<String> = (0..20).map(|i| format!("{{\"id\":\"m{i}\"}}")).collect();
    let body = format!("{{\"data\":[{}]}}", many.join(","));
    assert_eq!(
        window(body.as_bytes(), "mine"),
        not_listed(&["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"], 20)
    );
}

#[test]
fn the_context_window_is_asked_of_the_endpoint_or_stated_by_the_operator() {
    // Asked: /v1/models names a window for the configured model.
    let peer = Peer::start(&["models", "text\tx"]);
    let (mut port, note) =
        HttpModelPort::connect(HttpConfig::new(&peer.base(), "peer-model")).unwrap();
    assert_eq!(port.context_window(), Some(8192));
    assert_eq!(port.window_source(), Some(WindowSource::Endpoint));
    assert!(
        note.contains("8192") && note.contains("/v1/models"),
        "{note}"
    );
    let probe = String::from_utf8(peer.request(1)).unwrap();
    assert!(probe.starts_with("GET /v1/models HTTP/1.1\r\n"), "{probe}");
    port.complete(&request(), 5000).unwrap();

    // The endpoint names none: the window is unreported.
    let peer = Peer::start(&["models-none"]);
    let (port, note) = HttpModelPort::connect(HttpConfig::new(&peer.base(), "peer-model")).unwrap();
    assert_eq!(port.context_window(), None);
    assert!(
        note.contains("gives no context window for peer-model: "),
        "{note}"
    );

    // The endpoint fails: unreported, with the reason.
    let peer = Peer::start(&["http\t500"]);
    let (port, note) = HttpModelPort::connect(HttpConfig::new(&peer.base(), "peer-model")).unwrap();
    assert_eq!(port.context_window(), None);
    assert!(note.contains("status 500"), "{note}");
    let (port, note) = HttpModelPort::connect(HttpConfig::new(&dead_base(), "peer-model")).unwrap();
    assert_eq!(port.context_window(), None);
    assert!(note.contains("failed"), "{note}");

    // Stated: no probe is made (the peer's script has only the chat reply).
    let peer = Peer::start(&["text\tx"]);
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(4096);
    let (mut port, _) = HttpModelPort::connect(config).unwrap();
    assert_eq!(port.window_source(), Some(WindowSource::Operator));
    port.complete(&request(), 5000).unwrap();
    assert!(String::from_utf8(peer.request(1))
        .unwrap()
        .starts_with("POST "));
}

#[test]
fn the_identity_depends_on_what_changes_the_requests_and_not_on_the_token() {
    let id = |f: &dyn Fn(&mut HttpConfig)| {
        let mut c = HttpConfig::new("http://127.0.0.1:9", "m");
        c.context_window = Some(100);
        f(&mut c);
        HttpModelPort::connect(c).unwrap().0.identity()
    };
    let base = id(&|_| {});
    assert_eq!(base, id(&|_| {}));
    assert_ne!(base, id(&|c| c.model = "other".to_string()));
    assert_ne!(base, id(&|c| c.base = "http://127.0.0.1:10".to_string()));
    assert_ne!(base, id(&|c| c.context_window = Some(101)));
    assert_ne!(
        base,
        id(&|c| c.bearer = Some(token("OM_LOOP_TEST_TOKEN_ID_A", "a")))
    );
    assert_eq!(
        id(&|c| c.bearer = Some(token("OM_LOOP_TEST_TOKEN_ID_A", "a"))),
        id(&|c| c.bearer = Some(token("OM_LOOP_TEST_TOKEN_ID_B", "b"))),
        "the token is not in the identity"
    );
    assert_ne!(base.0, [0u8; 32]);
}

// Packet SC-3. A lane is in the identity (it changes the requests sent), set
// at connect or after it to the same effect; a port with none keeps the
// identity ports had before lanes, which is SHA-256 of the base bytes.
#[test]
fn a_lane_is_in_the_identity_and_in_every_request_body() {
    use om_ir::lane::{Lane, LaneClass};
    use std::num::NonZeroU64;
    let lane = Lane {
        class: LaneClass::BACKGROUND,
        agent: NonZeroU64::new(4),
        workflow: NonZeroU64::new(u64::MAX),
    };
    let connect = |l: Option<Lane>| {
        let mut c = HttpConfig::new("http://127.0.0.1:9", "m");
        c.context_window = Some(100);
        c.lane = l;
        HttpModelPort::connect(c).unwrap().0
    };
    let none = connect(None);
    assert_eq!(none.lane(), None);
    let at_connect = connect(Some(lane));
    let mut after = connect(None);
    after.set_lane(lane);
    assert_eq!(at_connect.identity(), after.identity());
    assert_ne!(at_connect.identity(), none.identity());
    assert_ne!(
        connect(Some(Lane::interactive())).identity(),
        at_connect.identity()
    );
    assert_eq!(after.lane(), Some(lane));

    // What the endpoint receives carries the lane, as the wire module says.
    let peer = Peer::start(&["text\tx"]);
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(100);
    config.lane = Some(lane);
    let (mut port, _) = HttpModelPort::connect(config).unwrap();
    port.complete(&request(), 5000).unwrap();
    let sent: serde_json::Value = serde_json::from_slice(&peer.request_body(1)).unwrap();
    assert_eq!(
        sent["lane"],
        serde_json::json!({"class": 1, "agent": 4, "workflow": u64::MAX})
    );
}

// Packet SC-3. The harness run's own lane: interactive, no agent (fan-out is
// not built), the workflow id from the plan digest, and a digest that cannot
// give an id refused by name.
#[test]
fn a_run_is_interactive_with_its_workflow_from_the_plan_digest() {
    use om_ir::digest::Digest32;
    let mut d = [0u8; 32];
    d[0] = 0x2a;
    d[8] = 0xff;
    let lane = om_harness_model::run_lane(&Digest32(d)).unwrap();
    assert_eq!(lane.class, om_ir::lane::LaneClass::INTERACTIVE);
    assert_eq!(lane.agent, None);
    assert_eq!(lane.workflow.map(|w| w.get()), Some(0x2a));
    let mut zero = [0u8; 32];
    zero[8] = 1;
    let e = om_harness_model::run_lane(&Digest32(zero)).unwrap_err();
    assert!(e.to_string().contains("no workflow id"), "{e}");
}

#[test]
fn a_configuration_that_cannot_be_used_is_refused_at_connect() {
    for bad in [
        HttpConfig::new("https://x", "m"),
        HttpConfig::new("http://x/v1", "m"),
        HttpConfig::new("x", "m"),
        HttpConfig::new("http://x", ""),
    ] {
        let mut c = bad;
        c.context_window = Some(10);
        assert!(HttpModelPort::connect(c).is_err());
    }
    let mut c = HttpConfig::new("http://127.0.0.1:9", "m");
    c.context_window = Some(0);
    assert!(HttpModelPort::connect(c).is_err());
}

/// Packet HARDEN-1. This client has no TLS, so a token goes in the clear.
/// With a token, a host that is not written as a loopback address is refused
/// at connect and nothing is sent to it: not the request, and not the
/// `/v1/models` probe that asks for the window. The peer here listens on
/// 127.0.0.1 and is named `localhost`, which this machine resolves to it, so
/// a request would arrive if one were sent.
#[test]
fn a_token_is_not_sent_in_the_clear_to_a_host_that_is_not_this_machine() {
    let peer = Peer::start(&["models\t8192", "text\tx"]);
    let port = peer.addr.rsplit_once(':').unwrap().1;
    let arrived = || {
        std::fs::read_dir(peer.dir.path().join("requests"))
            .unwrap()
            .count()
    };
    // The control (review finding HC-6): `localhost` reaches the peer from
    // this machine, shown by a connect with no token and no stated window,
    // whose probe arrives. Without it "nothing arrived" below would say
    // nothing on a machine where the name does not resolve to 127.0.0.1.
    let _ = HttpModelPort::connect(HttpConfig::new(
        &format!("http://localhost:{port}"),
        "peer-model",
    ));
    assert_eq!(
        arrived(),
        1,
        "`localhost` does not reach the peer on this machine, so this test cannot show that a refused token sent nothing"
    );
    for base in [
        format!("http://localhost:{port}"),
        format!("http://LOCALHOST:{port}"),
        "http://10.0.0.5:8080".to_string(),
        "http://192.168.1.2".to_string(),
        "http://0.0.0.0:8080".to_string(),
        "http://127.1:8080".to_string(),
        "http://api.example.com".to_string(),
        "http://[2001:db8::1]:80".to_string(),
        "http://[::ffff:127.0.0.1]:80".to_string(),
    ] {
        // No window is stated, so a connect that went on would probe.
        let mut config = HttpConfig::new(&base, "peer-model");
        config.bearer = Some(token("OM_LOOP_TEST_TOKEN_CLEAR", "secret-token-clear"));
        let Err(e) = HttpModelPort::connect(config) else {
            panic!("{base}: a token was accepted for a host that is not this machine");
        };
        assert_eq!(e.kind, ModelFailureKind::Unrenderable, "{base}");
        let said = e.to_string();
        assert!(
            said.contains(
                "a bearer token is not sent over plain http to a host that is not this machine"
            ),
            "{base}: {said}"
        );
        assert!(
            said.contains(&base),
            "the refusal names the endpoint: {said}"
        );
        assert!(!said.contains("secret-token-clear"), "{said}");
    }
    assert_eq!(
        arrived(),
        1,
        "a refused configuration reached the peer after the control's one request"
    );

    // The same hosts without a token are this client's ordinary business.
    let mut plain = HttpConfig::new(&format!("http://localhost:{port}"), "peer-model");
    plain.context_window = Some(100);
    HttpModelPort::connect(plain).unwrap();
    // And a token goes to this machine written as an address, v4 or v6.
    for base in ["http://127.0.0.1:9", "http://127.8.9.1:9", "http://[::1]:9"] {
        let mut config = HttpConfig::new(base, "m");
        config.context_window = Some(100);
        config.bearer = Some(token("OM_LOOP_TEST_TOKEN_CLEAR", "secret-token-clear"));
        HttpModelPort::connect(config).unwrap_or_else(|e| panic!("{base}: {e}"));
    }
}

/// Packet HARDEN-1. No `{:?}` of a configuration prints the token: the type
/// that holds it prints the variable's name.
#[test]
fn a_configuration_printed_for_debugging_does_not_hold_the_token() {
    let mut config = HttpConfig::new("http://127.0.0.1:9", "m");
    config.bearer = Some(token("OM_LOOP_TEST_TOKEN_DEBUG", "secret-token-debug"));
    let printed = format!("{config:?}");
    assert!(!printed.contains("secret-token-debug"), "{printed}");
    assert!(printed.contains("OM_LOOP_TEST_TOKEN_DEBUG"), "{printed}");
    assert!(printed.contains("withheld"), "{printed}");
}

/// LOOP-2 part A: the port reads om-server's `x-om-request-id` from each
/// answer and forgets it at the next call; a value that is not a decimal
/// `u64` is absent, and the kept exchange is the same bytes either way.
#[test]
fn the_port_reads_the_request_id_of_each_answer_and_forgets_it_at_the_next_call() {
    let peer = Peer::start(&[
        "served\t42\ttext\tone",
        "text\ttwo",
        "served\tnot-a-number\ttext\tthree",
        "served\t7\thttp\t503",
        "reset",
    ]);
    let mut port = port_for(&peer);
    assert_eq!(port.served_id(), None);
    port.complete(&request(), 5000).unwrap();
    assert_eq!(port.served_id(), Some(42));
    port.complete(&request(), 5000).unwrap();
    assert_eq!(port.served_id(), None, "a plain answer carries no id");
    port.complete(&request(), 5000).unwrap();
    assert_eq!(port.served_id(), None, "an unreadable id is absent");
    assert!(port.complete(&request(), 5000).is_err());
    assert_eq!(
        port.served_id(),
        Some(7),
        "a refused answer still names its request"
    );
    assert!(port.complete(&request(), 5000).is_err());
    assert_eq!(
        port.served_id(),
        None,
        "no answer, no id: the last one is not kept"
    );
    assert_eq!(port.take_exchanges().len(), 5);
}

#[test]
fn a_reply_names_its_record_and_ticket_only_when_both_are_well_formed() {
    use om_harness_model::port::served_at_of;
    let record = "0a".repeat(32);
    let (at, ticket) = served_at_of(Some(&record), Some(" 7 ")).unwrap();
    assert_eq!((at.0, ticket), ([10; 32], 7));
    let signed = format!("+a{}", &record[2..]);
    let zero = "0".repeat(64);
    for bad in [
        record.to_ascii_uppercase().as_str(),
        &record[1..],
        &signed,
        &zero,
        "",
    ] {
        assert_eq!(served_at_of(Some(bad), Some("7")), None, "{bad}");
    }
    assert_eq!(served_at_of(Some(&record), Some("7x")), None);
    assert_eq!(served_at_of(Some(&record), None), None);
    assert_eq!(served_at_of(None, Some("7")), None);
}

/// An event stream is mostly framing: its bytes on the wire may be more than
/// a run records, when what they assemble to is not.
#[test]
fn a_stream_with_much_framing_and_a_short_reply_is_read() {
    use om_harness::ir::harness_loop::MAX_RAW_REPLY_BYTES;
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        let mut request = [0; 65536];
        let _ = peer.read(&mut request).unwrap();
        let padding = format!(": {}\n", "p".repeat(1021));
        let mut body = padding.repeat(MAX_RAW_REPLY_BYTES / 1024 + 1);
        body += "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\
                 \"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        let _ = peer
            .write_all(head.as_bytes())
            .and_then(|()| peer.write_all(body.as_bytes()));
    });
    let mut config = HttpConfig::new(&base, "m");
    config.context_window = Some(8192);
    config.reply = Asked::Streamed;
    let mut port = HttpModelPort::connect(config).unwrap().0;
    let reply = port.complete(&request(), 60_000).unwrap();
    assert_eq!(reply.text, b"hi");
    server.join().unwrap();
}

/// The port takes a reply of the most raw bytes a run records, to the byte.
/// One more is not read: the port stops and does not hold and parse more.
#[test]
fn a_reply_longer_than_the_harness_takes_is_not_read() {
    use om_harness::ir::harness_loop::MAX_RAW_REPLY_BYTES;
    use std::io::{Read, Write};
    for more in [0, 1] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut peer, _) = listener.accept().unwrap();
            let mut request = [0; 65536];
            let _ = peer.read(&mut request).unwrap();
            let mut body = br#"{"choices":[{"index":0,"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#.to_vec();
            body.resize(MAX_RAW_REPLY_BYTES + more, b' ');
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n",
                body.len()
            );
            // The port may close before all of it is taken.
            let _ = peer
                .write_all(head.as_bytes())
                .and_then(|()| peer.write_all(&body));
        });
        let mut config = HttpConfig::new(&base, "m");
        config.context_window = Some(8192);
        let mut port = HttpModelPort::connect(config).unwrap().0;
        match port.complete(&request(), 60_000) {
            Ok(reply) => assert!(more == 0 && reply.text == b"hi", "{more}"),
            Err(refused) => {
                let said = format!("{refused:?}");
                assert!(more == 1 && said.contains("33554432"), "{more}: {said}");
            }
        }
        server.join().unwrap();
    }
}

/// Neither a header's name nor its value can end the line it goes on.
#[test]
fn a_header_that_would_end_its_line_is_not_sent() {
    let listening = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/x", listening.local_addr().unwrap());
    let url = om_harness_model::http::Url::parse(&base).unwrap();
    for (name, value) in [("a\nb", "v"), ("a:b", "v"), ("a", "v\r\nX: y")] {
        let headers = [(name.to_string(), value.to_string())];
        let said = om_harness_model::http::get(&url, &headers, Duration::from_secs(5), 8);
        let said = format!("{:?}", said.map(|_| ()));
        assert!(
            said.contains("control character"),
            "{name:?} {value:?}: {said}"
        );
    }
}

/// What the endpoint says it had cached reaches the run's times log.
#[test]
fn the_cached_tokens_of_a_reply_are_in_the_times_log() {
    let peer = Peer::start(&["unknown-members", "finish-call"]);
    let dir = TempDir::new("http-cached");
    let out = dir.path().join("run");
    let o = record(
        &peer,
        &out,
        &task_file(&dir),
        &["--tokens-unlimited", "--context-window", "8192"],
    );
    assert!(o.status.success(), "{o:?}");
    let times = om_times::read(&out).unwrap().unwrap();
    let cached: Vec<_> = times
        .frames
        .iter()
        .filter_map(|f| match &f.what {
            om_times::What::Call(c) => Some(c.cached),
            _ => None,
        })
        .collect();
    assert_eq!(cached, [Some(0), None]);
}

/// The bound is on the reply a run records, streamed pieces put together.
#[test]
fn a_stream_that_assembles_to_too_long_a_reply_is_refused() {
    use om_harness::ir::harness_loop::MAX_RAW_REPLY_BYTES;
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        let mut request = [0; 65536];
        let _ = peer.read(&mut request).unwrap();
        let piece = |content: &str| {
            format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{content}\"}}}}]}}\n\n")
        };
        let mut body = piece(&"a".repeat(1 << 20)).repeat(MAX_RAW_REPLY_BYTES >> 20);
        body += &piece(&"a".repeat(64));
        body += "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\
                 \"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        let _ = peer
            .write_all(head.as_bytes())
            .and_then(|()| peer.write_all(body.as_bytes()));
    });
    let mut config = HttpConfig::new(&base, "m");
    config.context_window = Some(8192);
    config.reply = Asked::Streamed;
    let mut port = HttpModelPort::connect(config).unwrap().0;
    let refused = port.complete(&request(), 60_000).unwrap_err();
    let said = format!("{refused:?}");
    assert!(said.contains("33554432"), "{said}");
    server.join().unwrap();
}
