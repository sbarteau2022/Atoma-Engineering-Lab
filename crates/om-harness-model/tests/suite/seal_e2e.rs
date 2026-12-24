//! Packet SEAL end to end: `om-loop --seal` against this repository's own
//! server (the CPU reference executor, in process, over HTTP), then the seal
//! made from both run directories, verified, and refused by name after each
//! edit: a flipped byte, a swapped request id, a cut tail, an edited server
//! admission log, and a signature asked for and not carried.
//!
//! The model is the small dense checkpoint om-server's own tests use (a case
//! of the format, not a trained model), so what it says is noise; what is
//! tested is that every call it served joins on four independent facts.
//! The checkpoint, vocabulary and template helpers are those of
//! crates/om-server/tests/common/mod.rs, kept here as the shortest copy that
//! builds (a test crate cannot import another's test module).
//!
//! Provenance: written in this repository (packet SEAL, 2026-12-24).

use super::common::*;
use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SpanKind, SplitPattern,
    Template, TemplateParts, ToolLayout, TurnLayout, TurnPiece, Vocabulary, VocabularyParts,
};
use om_seal::{build, steps, verify, LoopRun, Requirement, Seal, ServerRun};
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::{serve, ServerConfig, TextEdge};
use std::path::Path;
use std::sync::Arc;

fn config_json(vocab: u32) -> String {
    serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": vocab,
        "intermediate_size": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "torch_dtype": "float32",
        "max_position_embeddings": 8192
    })
    .to_string()
}

fn weight_file() -> Vec<u8> {
    let header =
        r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend((0..16u8).map(|i| i.wrapping_mul(7).wrapping_add(1)));
    out
}

fn vocabulary() -> Vocabulary {
    let mut piece_bytes: Vec<u8> = (0..=255u8).collect();
    let mut piece_ends: Vec<u32> = (1..=256).collect();
    for piece in [&b"ab"[..], b"abc", b"aa"] {
        piece_bytes.extend_from_slice(piece);
        piece_ends.push(piece_bytes.len() as u32);
    }
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let merge = |first, second, merged| Merge {
        first,
        second,
        merged,
    };
    let parts = VocabularyParts {
        piece_bytes,
        piece_ends,
        merges: vec![merge(a, b, 256), merge(256, c, 257), merge(a, a, 258)],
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
    };
    let digest = om_discover::vocab_digest(&parts);
    Vocabulary::new(parts, digest).unwrap()
}

fn template() -> Template {
    let lit = |s: &str| TurnPiece::Literal(s.into());
    let turn = |kind, head: &str| TurnLayout {
        kind,
        pieces: vec![lit(head), TurnPiece::Content, lit(";")],
    };
    Template::new(TemplateParts {
        source_digest: [1; 32],
        system: turn(SpanKind::System, "<x>s:"),
        user: turn(SpanKind::UserTurn, "<x>u:"),
        assistant: turn(SpanKind::AssistantTurn, "<x>a:"),
        assistant_after_query: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![
                lit("<x>A:"),
                TurnPiece::Reasoning,
                lit("|"),
                TurnPiece::Content,
                lit(";"),
            ],
        },
        generation_prompt: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![lit("<x>a:")],
        },
        reasoning_open: "(".into(),
        reasoning_close: ")".into(),
        response_open: "{".into(),
        response_close: "}".into(),
        // A tool layout of short marks, so the harness's tool list renders
        // (om-server's own small template has none).
        tools: Some(ToolLayout {
            schema_open: "<x>[t".into(),
            schema_item: "|".into(),
            schema_close: "t]".into(),
            schema_system: "s".into(),
            schema_end: ";".into(),
            call_open: "[c".into(),
            call_name_end: ":".into(),
            argument_open: "(".into(),
            argument_name_end: "=".into(),
            argument_close: ")".into(),
            call_close: "c]".into(),
            call_after_text: " ".into(),
            call_between: ",".into(),
            result_header: "<x>r".into(),
            result_lead: ":".into(),
            result_open: "[r".into(),
            result_close: "r]".into(),
            result_end: ";".into(),
        }),
    })
    .unwrap()
}

/// Serves the reference executor on 127.0.0.1 until `om-loop` ends, then
/// drains and closes the run record. Returns `om-loop`'s output.
fn sealed_run(model_dir: &Path, run_dir: &Path, out: &Path, task: &Path) -> std::process::Output {
    std::fs::write(model_dir.join("config.json"), config_json(260)).unwrap();
    std::fs::write(model_dir.join("model.safetensors"), weight_file()).unwrap();
    let (identity, spec) = attach(
        om_discover::discover(model_dir).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (backend, engine) = {
        let _guard = rt.enter();
        start_reference(identity, spec, ReferenceConfig::default(), run_dir).unwrap()
    };
    let text = Arc::new(TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        template(),
        vec![259],
    ));
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let cfg = ServerConfig {
        text: Some(text),
        ..ServerConfig::default()
    };
    let server = rt.spawn(serve(listener, engine, cfg, async move {
        let _ = stopped.await;
    }));
    let output = std::process::Command::new(recorder_path())
        .args([
            "--endpoint",
            &format!("http://{addr}"),
            "--model",
            "reference",
        ])
        .arg("--out")
        .arg(out)
        .args([
            "--context-window",
            "8192",
            "--max-output-tokens",
            "4",
            "--max-turns",
            "2",
            "--seal",
            "--tokens-unlimited",
        ])
        .arg(task)
        .output()
        .expect("om-loop did not start");
    let _ = stop.send(());
    rt.block_on(server).unwrap().unwrap();
    rt.block_on(backend.shutdown()).unwrap();
    output
}

fn refused(r: Result<impl std::fmt::Debug, om_ir::OmError>) -> String {
    r.expect_err("refused").to_string()
}

#[test]
fn a_sealed_run_joins_every_served_call_and_any_edit_is_refused_by_name() {
    let dir = TempDir::new("seal-e2e");
    let model = dir.path().join("model");
    std::fs::create_dir_all(&model).unwrap();
    let run_dir = dir.path().join("server-run");
    let out = dir.path().join("loop");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "Say ab.").unwrap();
    let o = sealed_run(&model, &run_dir, &out, &task);
    let say = format!(
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        out.join("loop.head").is_file(),
        "om-loop left no run: {say}"
    );

    let run = LoopRun::open(&out).unwrap();
    let servers = vec![ServerRun::open(&run_dir).unwrap()];
    let body = build(&run, &servers).unwrap();
    assert!(!body.calls.is_empty(), "{say}");
    let served = body.calls.iter().filter(|c| c.at.is_some()).count();
    assert!(served > 0, "no call reached the driver: {body:?}\n{say}");
    for c in body.calls.iter().filter_map(|c| c.at.as_ref()) {
        assert!(
            c.core.is_some(),
            "a drained run closes every request: {c:?}"
        );
    }
    let seal = Seal {
        body,
        auth: Vec::new(),
    };
    let bytes = seal.encode();
    assert_eq!(Seal::decode(&bytes).unwrap(), seal);
    let v = verify(&bytes, &run, &servers, Requirement::Unsigned).unwrap();
    assert_eq!(
        (v.calls, v.served, v.closed),
        (seal.body.calls.len(), served, served)
    );
    let lines = steps(&seal.body, &servers, 1);
    assert!(lines[0].contains("steps="), "{lines:?}");

    // A signature asked for and not carried.
    let e = refused(verify(&bytes, &run, &servers, Requirement::Signed));
    assert!(e.contains("a signed seal was required"), "{e}");
    // A signature this build cannot check is never skipped.
    let mut signed = seal.clone();
    signed.auth.push(om_seal::AuthEntry {
        alg: 7,
        key_id: [3; 32],
        bytes: vec![1, 2, 3],
    });
    let e = refused(verify(
        &signed.encode(),
        &run,
        &servers,
        Requirement::Unsigned,
    ));
    assert!(e.contains("alg=7"), "{e}");
    // A flipped byte of the loop head.
    let mut flipped = bytes.clone();
    flipped[10 + 32] ^= 1;
    let e = refused(verify(&flipped, &run, &servers, Requirement::Unsigned));
    assert!(e.contains("field=loop_head"), "{e}");
    // A swapped request id.
    let mut swapped = seal.clone();
    let c = swapped
        .body
        .calls
        .iter_mut()
        .find(|c| c.request_id.is_some())
        .unwrap();
    c.request_id = Some(c.request_id.unwrap() + 1);
    let e = refused(verify(
        &swapped.encode(),
        &run,
        &servers,
        Requirement::Unsigned,
    ));
    assert!(e.contains(".request_id"), "{e}");
    // A cut tail.
    let e = refused(verify(
        &bytes[..bytes.len() - 3],
        &run,
        &servers,
        Requirement::Unsigned,
    ));
    assert!(e.contains("ends inside a field"), "{e}");
    // An edited admission log on the server side.
    let edge = run_dir.join(om_server::edge_log::FILE_EDGE_LOG);
    let mut log = std::fs::read(&edge).unwrap();
    let at = om_server::edge_log::EDGE_HEADER_LEN + 20;
    log[at] ^= 1;
    std::fs::write(&edge, &log).unwrap();
    let e = refused(ServerRun::open(&run_dir).map(|_| ()));
    assert!(e.contains("frame=1"), "{e}");
}
