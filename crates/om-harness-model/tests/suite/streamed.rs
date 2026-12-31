//! Streamed replies and the times of a run (packet TAP, ONE_MIND.md §8.4.64),
//! over a real socket: the port and the command against the protocol peer,
//! which sends the events a test chose at the pace it chose. No model.
//!
//! One test asks `om-server`'s own chat route, the engine's side played by the
//! test, so that the bytes read are the bytes that server writes.
//!
//! Provenance: written in this repository (packet TAP, 2026-12-25).

use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use super::http_client::request;
use om_harness::ir::harness_loop::{ModelFailureKind, ModelReply};
use om_harness::{sha256, ModelError, ModelPort};
use om_harness_model::wire::Asked;
use om_harness_model::{HttpConfig, HttpModelPort};
use om_ir::digest::Digest32;
use om_times::{Call, How, Side, What, Writer};

const TEXT: &str = concat!(
    r#"{"id":"r","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}"#,
    "\t",
    r#"{"id":"r","choices":[{"index":0,"delta":{"content":"one "}}]}"#,
    "\t",
    r#"{"id":"r","choices":[{"index":0,"delta":{"content":"two"}}]}"#,
    "\t",
    r#"{"id":"r","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
    "\t",
    r#"{"id":"r","choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":8},"completion_tokens_details":{"reasoning_tokens":0}}}"#,
    "\t[DONE]"
);

fn port(peer: &Peer, reply: Asked) -> HttpModelPort {
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(100_000);
    config.reply = reply;
    HttpModelPort::connect(config).unwrap().0
}

/// Asks `script` one call a line, timed; the answers and the calls' times.
fn timed(script: &[&str], reply: Asked) -> (Vec<Result<ModelReply, ModelError>>, Vec<Call>) {
    let peer = Peer::start(script);
    let dir = TempDir::new("tap-port");
    let mut port = port(&peer, reply);
    port.set_times(Writer::create(dir.path(), Side::Harness, Digest32::ZERO).unwrap());
    let got = script
        .iter()
        .map(|_| port.complete(&request(), 5000))
        .collect();
    port.close_times().unwrap().unwrap();
    let times = om_times::read(dir.path()).unwrap().unwrap();
    assert!(times.closed);
    let calls: Vec<Call> = times.calls().map(|(_, c)| c.clone()).collect();
    for (i, (call, sent)) in calls.iter().zip(port.take_exchanges()).enumerate() {
        assert_eq!(call.n as usize, i + 1);
        assert_eq!(call.request, sha256(&sent.request));
        assert_eq!(sent.request, peer.request_body(i + 1));
    }
    (got, calls)
}

#[test]
fn a_streamed_reply_is_the_whole_one_and_each_piece_has_its_time() {
    let (whole, _) = timed(&["text\tone two"], Asked::Whole);
    let whole = whole[0].as_ref().unwrap();
    let slow = format!("stream\t40\t{TEXT}");
    let bytes = format!("stream-bytes\t{TEXT}");
    let (got, calls) = timed(&[&slow, &bytes], Asked::Streamed);
    for reply in &got {
        let reply = reply.as_ref().unwrap();
        assert_eq!(
            (&reply.text, reply.stop, reply.usage),
            (&whole.text, whole.stop, whole.usage)
        );
    }
    for call in &calls {
        assert_eq!((call.how, call.pieces.len()), (How::Streamed, 2));
        assert_eq!((call.cached, call.thinking), (Some(8), Some(0)));
        let answered = call.answered.unwrap();
        assert!(call.sent <= answered && answered <= call.pieces[0]);
        assert!(call.pieces[0] <= call.pieces[1]);
    }
    // The peer waits 40 ms before each event: the piece with "one" is the
    // second event and "two" the third, so neither can be sooner.
    let ms = 1_000_000;
    let slow = &calls[0];
    assert!(slow.pieces[0] - slow.sent >= 80 * ms, "{slow:?}");
    assert!(slow.pieces[1] - slow.sent >= 120 * ms, "{slow:?}");
}

#[test]
fn a_streamed_request_says_so_and_has_another_identity() {
    let peer = Peer::start(&[&format!("stream\t0\t{TEXT}"), "text\tx"]);
    let mut streamed = port(&peer, Asked::Streamed);
    streamed.complete(&request(), 5000).unwrap();
    let mut whole = port(&peer, Asked::Whole);
    whole.complete(&request(), 5000).unwrap();
    let body = |n| String::from_utf8(peer.request_body(n)).unwrap();
    let end = r#","stream":true,"stream_options":{"include_usage":true}}"#;
    let same = body(1).strip_suffix(end).map(str::to_string);
    assert_eq!(same.as_deref(), body(2).strip_suffix(r#","stream":false}"#));
    assert!(same.is_some());
    assert_ne!(streamed.identity(), whole.identity());
}

#[test]
fn what_has_no_time_is_written_without_one() {
    let half = r#"{"choices":[{"delta":{"content":"half"}}]}"#;
    let cut = format!("stream-cut\t0\t{half}");
    let unfinished = format!("stream\t0\t{half}");
    let (got, calls) = timed(
        &["text\tx", &cut, &unfinished, "http\t500\tno", "reset"],
        Asked::Streamed,
    );
    // An endpoint that answers whole all the same.
    assert_eq!(got[0].as_ref().unwrap().text, b"x");
    let how: Vec<How> = calls.iter().map(|c| c.how).collect();
    assert_eq!(
        how,
        [
            How::AnsweredWhole,
            How::NoReply,
            How::Streamed,
            How::NoReply,
            How::NoReply
        ]
    );
    let kinds: Vec<_> = got[1..]
        .iter()
        .map(|r| r.as_ref().unwrap_err().kind)
        .collect();
    assert_eq!(kinds[0], ModelFailureKind::Connection);
    assert_eq!(kinds[1], ModelFailureKind::Connection);
    let pieces: Vec<usize> = calls.iter().map(|c| c.pieces.len()).collect();
    assert_eq!(pieces, [0, 0, 1, 0, 0]);
    assert_eq!((calls[0].cached, calls[0].thinking), (None, None));
    assert!(calls[0].answered.is_some() && calls[4].answered.is_none());

    let (_, calls) = timed(&["text\tx"], Asked::Whole);
    assert_eq!(calls[0].how, How::NotAsked);
}

#[test]
fn a_run_that_can_no_longer_be_timed_asks_no_more() {
    let peer = Peer::start(&["text\tone", "text\ttwo"]);
    let dir = TempDir::new("tap-broken");
    let mut log = Writer::create(dir.path(), Side::Harness, Digest32::ZERO).unwrap();
    // A log that takes no frame any more, as after a full disk.
    log.close().unwrap();
    let mut port = port(&peer, Asked::Whole);
    port.set_times(log);
    port.complete(&request(), 5000).unwrap();
    let e = port.complete(&request(), 5000).unwrap_err();
    assert_eq!(e.kind, ModelFailureKind::Unrenderable);
    assert!(format!("{e:?}").contains("can no longer be timed"), "{e:?}");
    assert_eq!(port.take_exchanges().len(), 1);
    assert!(port.close_times().unwrap().is_err());
}

#[test]
fn the_tap_option_times_a_run_that_replays_the_same() {
    let call = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"finish","arguments":"{\"summary\":"}}]}}]}"#;
    let rest = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"done\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":6}}"#;
    let line = format!("stream\t5\t{call}\t{rest}\t[DONE]");
    let dir = TempDir::new("tap-run");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Say it is done.").unwrap();
    let run = |name: &str, script: &str, flags: &[&str]| {
        let peer = Peer::start(&[script]);
        let out = dir.path().join(name);
        let done = om_loop(&peer, &out, &task, flags);
        (out, done)
    };
    let (out, done) = run("streamed", &line, &["--tap"]);
    ok(&done);
    let said = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(said.contains("replay: the same chain"), "{said}");
    let (plan, _) = read_run(&out);
    assert!(plan.parts().policy.hooks);
    let times = om_times::read(&out).unwrap().unwrap();
    assert_eq!(
        (times.side, times.beside),
        (Side::Harness, sha256(&plan.encode()))
    );
    assert!(said.contains(&format!("times_head: {}\n", times.head)));
    let [What::Call(call), What::Closed] = &times
        .frames
        .iter()
        .map(|f| f.what.clone())
        .collect::<Vec<_>>()[..]
    else {
        panic!("{:?}", times.frames);
    };
    assert_eq!((call.how, call.pieces.len()), (How::Streamed, 2));
    // The transcript keeps the stream as it came.
    let kept = std::fs::read(out.join("transcript/001-response.body")).unwrap();
    assert!(kept.starts_with(b"data: {"));

    let (out, done) = run("whole", "finish-call", &["--tap", "--whole-replies"]);
    ok(&done);
    let times = om_times::read(&out).unwrap().unwrap();
    assert_eq!(times.calls().next().unwrap().1.how, How::NotAsked);

    // Packet TAP-ON: with no option the run is still timed, asking for a
    // whole reply as before; `--whole-replies` alone says the same.
    for (name, flags) in [("plain", &[][..]), ("alone", &["--whole-replies"][..])] {
        let (out, done) = run(name, "finish-call", flags);
        ok(&done);
        let times = om_times::read(&out).unwrap().unwrap();
        assert_eq!(times.calls().next().unwrap().1.how, How::NotAsked);
    }
}

/// Serves the chat route over an engine that says `reply`, one byte a token.
fn says(reply: &'static str, asked: Asked) -> Result<ModelReply, ModelError> {
    use super::reference_model::{template, vocabulary};
    use om_server::{EngineHandle, Event, FinishReason, ServerConfig, TextEdge};
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (engine, mut asks) = EngineHandle::channel(4);
    rt.spawn(async move {
        while let Some(ask) = asks.recv().await {
            let ids = reply.bytes().map(u32::from).chain([259]);
            for event in [Event::Admitted]
                .into_iter()
                .chain(ids.map(Event::Token))
                .chain([Event::Done {
                    reason: FinishReason::Stop,
                    prefix_hit_tokens: 0,
                }])
            {
                let _ = ask.events.send(event).await;
            }
        }
    });
    let edge = TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        template(),
        vec![259],
    );
    let config = ServerConfig {
        text: Some(std::sync::Arc::new(edge)),
        ..ServerConfig::default()
    };
    let bind = tokio::net::TcpListener::bind("127.0.0.1:0");
    let listener = rt.block_on(bind).unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    rt.spawn(om_server::serve(
        listener,
        engine,
        config,
        std::future::pending(),
    ));
    let mut config = HttpConfig::new(&base, "ignored");
    config.context_window = Some(100_000);
    config.typed_calls = true;
    config.reply = asked;
    let (mut port, _) = HttpModelPort::connect(config).unwrap();
    let mut request = request();
    request.sampling.temperature_milli = 0;
    request.sampling.max_output_tokens = 400;
    let dir = TempDir::new("tap-server");
    port.set_times(Writer::create(dir.path(), Side::Harness, Digest32::ZERO).unwrap());
    let got = port.complete(&request, 10_000);
    port.close_times().unwrap().unwrap();
    let times = om_times::read(dir.path()).unwrap().unwrap();
    let (_, call) = times.calls().next().unwrap();
    match asked {
        Asked::Whole => assert_eq!(call.how, How::NotAsked),
        Asked::Streamed => {
            assert_eq!(call.how, How::Streamed);
            assert!(!call.pieces.is_empty());
        }
    }
    got
}

#[test]
fn our_own_server_says_the_same_streamed_as_whole() {
    const CALL: &str = "<tool_call>\n<function=echo>\n<parameter=text>\nhi\n</parameter>\n</function>\n</tool_call>";
    const BROKEN: &str = "Well, <tool_call>\n<function=echo>\n<parameter=text>\nhi";
    let mut calls = Vec::new();
    for reply in ["plain words, \u{e9}\u{2028}", CALL, BROKEN] {
        let whole = says(reply, Asked::Whole).unwrap();
        let mut streamed = says(reply, Asked::Streamed).unwrap();
        calls.push(whole.calls.len());
        streamed.raw.clone_from(&whole.raw);
        assert_eq!(streamed, whole, "{reply}");
    }
    assert_eq!(calls[..2], [0, 1]);
}

/// The model's own commands cannot read when things happened: the log is in
/// the run's folder, and the jail opens the scratch directory in it alone.
#[test]
fn a_command_of_the_run_cannot_read_the_times() {
    let look = "call\tc1\tshell\t{\"script\":\"exec 2>&1; cat ../times.log && echo READ-IT; ls ..; echo x >> ../times.log && echo WROTE-IT; true\"}";
    let peer = Peer::start(&[look, "finish-call"]);
    let dir = TempDir::new("tap-jail");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Look.").unwrap();
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &["--tap", "--whole-replies"]));
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    let told = &second[second.find("\"role\":\"tool\"").unwrap()..];
    let refused = if MAC {
        "Operation not permitted"
    } else {
        "ermission denied"
    };
    assert!(told.contains(refused), "{told}");
    assert!(
        !told.contains("READ-IT") && !told.contains("WROTE-IT"),
        "{told}"
    );
    assert!(om_times::read(&out).unwrap().unwrap().closed);
    // Nor is it told of the log.
    for n in [1, 2] {
        let body = String::from_utf8(peer.request_body(n)).unwrap();
        assert!(!body.replace("../times.log", "").contains("times.log"));
    }
}
