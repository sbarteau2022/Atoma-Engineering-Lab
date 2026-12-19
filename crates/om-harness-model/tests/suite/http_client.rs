//! The HTTP client and the port, against the real protocol peer process. The
//! peer is a protocol conformance fixture: nothing it sends is a model's
//! answer.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use super::common::*;
use om_harness::{ModelError, ModelPort};
use om_harness_model::{ExchangeOutcome, HttpConfig, HttpModelPort, WindowSource};
use om_ir::harness_loop::{
    Message, ModelFailureKind, ModelReply, ModelRequest, ParamDecl, ParamType, Sampling,
    StopReason, ToolOffer,
};
use std::time::{Duration, Instant};

fn request() -> ModelRequest {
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
    config.bearer = Some("secret-token".to_string());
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
        let started = Instant::now();
        let err = complete(&script, 300).unwrap_err();
        assert_eq!(
            err.kind,
            ModelFailureKind::TimedOut,
            "{script:?}: {}",
            err.detail
        );
        assert!(
            started.elapsed() < Duration::from_millis(2500),
            "{script:?} took {:?}",
            started.elapsed()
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
    assert_ne!(base, id(&|c| c.bearer = Some("a".to_string())));
    assert_eq!(
        id(&|c| c.bearer = Some("a".to_string())),
        id(&|c| c.bearer = Some("b".to_string())),
        "the token is not in the identity"
    );
    assert_ne!(base.0, [0u8; 32]);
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
