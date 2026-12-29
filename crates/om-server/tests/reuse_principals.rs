//! Prefix reuse stays with the principal that filled the cache (finding
//! SRV-1; ONE_MIND 3.9: one store serves one principal).
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2).

mod common;

use common::*;
use hyper::Version;
use om_sched::{InputEvent, InputLog};
use om_server::auth::Gate;
use om_server::backend::PrefixChoice;
use om_server::reference::ReferenceConfig;
use om_server::ServerConfig;
use std::sync::Arc;

const ALICE: &str = "a-first-person-0123456789-0123456789-abcdef";
const CAROL: &str = "a-third-person-0123456789-0123456789-abcdef";

/// The six ways a generation is asked for, each answering with the count of
/// prompt tokens found in the cache. On the reference engine the text routes
/// answer with ids; the text replies of a real engine take the same path to
/// the engine, which a unit test of `http.rs` holds to.
const ROUTES: [(&str, bool); 6] = [
    ("/v1/generate", false),
    ("/v1/generate", true),
    ("/v1/completions", false),
    ("/v1/completions", true),
    ("/v1/chat/completions", false),
    ("/v1/chat/completions", true),
];

fn body(route: &str, stream: bool, word: &str) -> String {
    let text = word.repeat(20);
    let mut b = match route {
        "/v1/generate" => serde_json::json!({
            "prompt_tokens": text.bytes().map(u32::from).collect::<Vec<_>>(),
        }),
        "/v1/completions" => serde_json::json!({ "prompt": text }),
        _ => serde_json::json!({ "messages": [{"role": "user", "content": text}] }),
    };
    let max = if route == "/v1/generate" {
        "max_new_tokens"
    } else {
        "max_tokens"
    };
    b[max] = 3.into();
    if route != "/v1/generate" {
        b["temperature"] = 0.into();
    }
    b["stream"] = stream.into();
    if stream && route != "/v1/generate" {
        b["stream_options"] = serde_json::json!({ "include_usage": true });
    }
    b.to_string()
}

/// Every `prefix_hit_tokens` anywhere in an answer.
fn counts(v: &serde_json::Value, out: &mut Vec<u64>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, v) in m {
                if k == "prefix_hit_tokens" {
                    out.extend(v.as_u64());
                }
                counts(v, out);
            }
        }
        serde_json::Value::Array(a) => a.iter().for_each(|v| counts(v, out)),
        _ => {}
    }
}

async fn hits(srv: &Running, token: Option<&str>, route: &str, stream: bool, word: &str) -> u64 {
    let mut req = post(srv.addr, route, &body(route, stream, word));
    if let Some(t) = token {
        let bearer = format!("Bearer {t}").parse().unwrap();
        req.headers_mut().insert("authorization", bearer);
    }
    let ans = send(Version::HTTP_11, req).await;
    assert_eq!(ans.status, 200, "{route}: {:?}", ans.body);
    let mut found = Vec::new();
    if stream {
        for line in std::str::from_utf8(&ans.body).unwrap().lines() {
            if let Some(Ok(v)) = line.strip_prefix("data: ").map(serde_json::from_str) {
                counts(&v, &mut found);
            }
        }
    } else {
        counts(&ans.json(), &mut found);
    }
    assert_eq!(found.len(), 1, "{route} stream={stream}: {:?}", ans.body);
    found[0]
}

async fn server(name: &str, prefix: PrefixChoice, people: &[(&str, &str, &str)]) -> (Running, Dir) {
    let auth = Dir::new(&format!("{name}-auth"));
    std::fs::create_dir_all(&auth.0).unwrap();
    let gate = (!people.is_empty()).then(|| {
        let who = om_gate::Principals::parse(principals_text(people).as_bytes()).unwrap();
        Arc::new(Gate::open(&who, &auth.file("auth.log")).unwrap())
    });
    let srv = start(
        name,
        Options {
            reference: ReferenceConfig {
                prefix,
                ..ReferenceConfig::default()
            },
            server: ServerConfig {
                auth: gate,
                drain_timeout: WAIT,
                ..ServerConfig::default()
            },
            ..Options::default()
        },
    )
    .await;
    (srv, auth)
}

/// Shuts the server down, holds its record to a replay and gives the salt of
/// every submit and the bytes of the input log.
async fn recorded(mut srv: Running) -> (Vec<Vec<u8>>, Vec<u8>, Vec<u8>) {
    let end = srv.backend.take().unwrap().shutdown().await.unwrap();
    let rec = end.record.unwrap();
    verify(&rec.dir, rec.digest, &srv.spec).unwrap();
    let bytes = std::fs::read(rec.dir.join(om_drive::run::FILE_INPUTS)).unwrap();
    let log = InputLog::decode_verified(&bytes, rec.manifest.heads.input).unwrap();
    let salts = log
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            InputEvent::Submit(req) | InputEvent::SubmitTyped { request: req, .. } => {
                Some(req.cache_salt.clone())
            }
            _ => None,
        })
        .collect();
    (salts, bytes, srv.identity.digest().0.to_vec())
}

fn holds(all: &[u8], part: &[u8]) -> bool {
    all.windows(part.len()).any(|w| w == part)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_principal_reuses_its_own_prefix_and_no_other_principals() {
    for prefix in [PrefixChoice::Pages, PrefixChoice::Dag] {
        let people = [("operator", "alice", ALICE), ("operator", "carol", CAROL)];
        let (srv, _auth) = server("two", prefix, &people).await;
        for (n, (route, stream)) in ROUTES.into_iter().enumerate() {
            // A prompt of its own for each way of asking.
            let word = format!("secret{n} ");
            assert_eq!(hits(&srv, Some(ALICE), route, stream, &word).await, 0);
            assert!(
                hits(&srv, Some(ALICE), route, stream, &word).await > 0,
                "{route}"
            );
            assert_eq!(
                hits(&srv, Some(CAROL), route, stream, &word).await,
                0,
                "{route}"
            );
        }
        let (salts, inputs, identity) = recorded(srv).await;
        let (alice, carol) = (&salts[0], &salts[2]);
        assert_eq!(salts.len(), 18);
        for three in salts.chunks(3) {
            assert_eq!(three, [alice.clone(), alice.clone(), carol.clone()]);
        }
        assert_ne!(alice, carol);
        assert_ne!(alice, &identity);
        for (name, token) in [("alice", ALICE), ("carol", CAROL)] {
            let digest = om_gate::CredentialDigest::of(token.as_bytes()).digest();
            for secret in [name.as_bytes(), token.as_bytes(), &digest.0] {
                assert!(!holds(&inputs, secret), "{name} is in the input log");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_principal_or_no_gate_keeps_the_salt_it_had() {
    let one = [("operator", "alice", ALICE)];
    for people in [&one[..], &[]] {
        let (srv, _auth) = server("one", PrefixChoice::Pages, people).await;
        let token = (!people.is_empty()).then_some(ALICE);
        hits(&srv, token, "/v1/generate", false, "word ").await;
        assert!(hits(&srv, token, "/v1/generate", false, "word ").await > 0);
        let (salts, _, identity) = recorded(srv).await;
        assert_eq!(salts, [identity.clone(), identity]);
    }
}
