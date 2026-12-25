//! What a socket cannot show: the class of each path, the caps on streams,
//! and that no answer of a route is made without an admission.
//!
//! Provenance: written in this repository (packet EDGE-2, 2026-12-25).

use super::*;

#[test]
fn a_path_has_the_class_of_its_row_and_everything_else_is_unknown() {
    use hyper::Method as M;
    let of = |m: &M, p: &str| class_of(named(m, p));
    let id = "a".repeat(64);
    for (method, pattern, class) in ROUTES {
        let path = pattern.replace("{run}", &id).replace("{digest}", &id);
        let (m, other) = match method {
            Method::Get => (M::GET, M::DELETE),
            Method::Post => (M::POST, M::PUT),
        };
        assert_eq!(of(&m, &path), Class::from(*class), "{pattern}");
        assert_eq!(of(&other, &path), Class::Unknown, "{pattern}");
        assert!(matches!(named(&other, &path), Named::OtherMethod(_)));
        for near in [format!("{path}/"), format!("/{path}"), format!("{path}x/y")] {
            assert_eq!(of(&m, &near), Class::Unknown, "{near}");
        }
    }
    assert_eq!(of(&M::HEAD, "/v1/runs"), Class::Read);
    assert_eq!(
        named(&M::PUT, "/v1/runs"),
        Named::OtherMethod("GET, HEAD, POST")
    );
    for p in [
        "",
        "/",
        "*",
        "/V1/runs",
        "/v1//runs",
        "/v1/runs/%2e%2e/events/x",
    ] {
        assert_eq!(of(&M::GET, p), Class::Unknown, "{p}");
    }
}

#[test]
fn the_roles_open_what_the_design_says() {
    let opens = |c: Class| Role::ALL.map(|r| c.opens_to(r));
    assert_eq!(opens(Class::Read), [true, true, true]);
    assert_eq!(opens(Class::Act), [false, true, true]);
    assert_eq!(opens(Class::Unknown), [false, true, true]);
    assert_eq!(opens(Class::Own), [false, false, true]);
    assert_eq!(Role::ALL, [Role::Viewer, Role::Operator, Role::Owner]);
    let public: Vec<_> = Class::ALL.iter().filter(|c| c.public()).collect();
    assert_eq!(public, [&Class::Public]);
}

#[test]
fn one_place_too_many_of_one_and_of_all_is_refused_until_one_ends() {
    let s = Places::new("streams", MAX_STREAMS_EACH, MAX_STREAMS);
    let refused = |who, words: &str| {
        let f = s.take([who; 32]).err().unwrap();
        assert_eq!((f.status.as_u16(), f.code), (429, "streams"));
        assert!(f.detail.contains(words), "{}", f.detail);
    };
    let mut open: Vec<Place> = (0..8).map(|_| s.take([1; 32]).unwrap()).collect();
    refused(1, "this principal has as many streams open as allowed (8)");
    for who in 2..=8 {
        open.extend((0..8).map(|_| s.take([who; 32]).unwrap()));
    }
    refused(9, "the edge has as many streams open as allowed (64)");
    drop(open.remove(0));
    let again = s.take([1; 32]).unwrap();
    // An answer that is dropped half sent gives its place back.
    let answer = Answer::Events {
        rest: Vec::new().into_iter(),
        _place: again,
    };
    assert!(s.take([1; 32]).is_err());
    drop(answer);
    assert!(s.take([1; 32]).is_ok());
    drop(open);
    assert!(s.open.lock().unwrap().is_empty());
}

#[test]
fn a_query_is_the_run_lists_alone_and_exact() {
    let runs = named(&hyper::Method::GET, "/v1/runs");
    let id = "0f".repeat(32);
    let ok = |q: &str| page(runs, Some(q)).unwrap();
    assert_eq!(page(runs, None).unwrap().limit, 100);
    assert_eq!(ok("limit=7").limit, 7);
    let both = ok(&format!("after={id}&limit=1"));
    assert_eq!((both.after, both.limit), (Some(RunId([15; 32])), 1));
    let upper = id.to_uppercase();
    for q in [
        "",
        "limit=0",
        "limit=101",
        "limit=07",
        "limit=+7",
        "limit=",
        "limit=1&limit=1",
        "after=",
        "after=x",
        &format!("after={upper}"),
        "limit=1&",
        "access_token=s3cret",
        "x",
    ] {
        let e = page(runs, Some(q)).unwrap_err();
        assert_eq!(e.status, StatusCode::BAD_REQUEST, "{q}");
        assert!(!e.detail.contains("s3cret"));
    }
    let post = named(&hyper::Method::POST, "/v1/runs");
    for other in [post, named(&hyper::Method::GET, "/healthz"), Named::Nothing] {
        assert!(page(other, Some("limit=1")).is_err());
    }
}

/// An edge over a root of its own with one committed run in it, and the
/// folder all of it is in.
fn edge(tag: &str) -> (Arc<Edge>, PathBuf) {
    let dir = std::env::temp_dir().join(format!("om-ares-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    om_private::keep(&dir).unwrap();
    let file = dir.join("principals");
    let digest = |t: &str| om_gate::CredentialDigest::of(t.as_bytes()).digest();
    let text = format!(
        "{}\noperator ann {}\nowner olga {}\n",
        om_gate::FILE_HEADER,
        digest(ANN),
        digest(OLGA)
    );
    let mut own = om_private::new_own(&file).unwrap();
    std::io::Write::write_all(&mut own, text.as_bytes()).unwrap();
    let principals = om_gate::Principals::read(&file).unwrap();
    let root = dir.join("root");
    let run = root.join("runs/one");
    std::fs::create_dir_all(run.join("store")).unwrap();
    let from = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../evidence/m1/harness/three-step"
    );
    let from = Path::new(from);
    for f in ["loop.log", "loop.head", "plan.bin"] {
        std::fs::copy(from.join(f), run.join(f)).unwrap();
    }
    for f in std::fs::read_dir(from.join("store")).unwrap() {
        let f = f.unwrap();
        std::fs::copy(f.path(), run.join("store").join(f.file_name())).unwrap();
    }
    crate::root::add(&root, &principals, "ann", "one").unwrap();
    let (edge, said) = Edge::open(Config {
        root,
        gate: Gate::open(&principals, &dir.join("auth.log")).unwrap(),
        hosts: HostPolicy::local(),
        facts: None,
    })
    .unwrap();
    assert_eq!(said, Vec::<String>::new());
    (Arc::new(edge), dir)
}

const ANN: &str = "an-operator-of-the-app-edge-0123456789ab";
const OLGA: &str = "an-owner-of-the-app-edge-0123456789abcde";

async fn ask_replay(edge: &Arc<Edge>, token: &str) -> (u16, Bytes) {
    let id = Digest(edge.runs[0].run.0);
    let req = Request::post(format!("/v1/runs/{id}/replay"))
        .header("host", "127.0.0.1")
        .header("authorization", format!("Bearer {token}"))
        .body(String::new())
        .unwrap();
    let resp = served(edge, req).await.unwrap_or_else(Response::from);
    let status = resp.status().as_u16();
    let Answer::Whole(body) = resp.into_body() else {
        panic!("not one document")
    };
    (status, body)
}

fn code(body: &Bytes) -> String {
    from_json::<EdgeError>(body).unwrap().code
}

#[test]
fn a_second_replay_of_one_and_a_third_of_all_wait_for_none() {
    let (edge, dir) = edge("caps");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let ann = om_gate::CredentialDigest::of(ANN.as_bytes()).digest().0;
        let hers = edge.replays.take(ann).unwrap();
        let (status, body) = ask_replay(&edge, ANN).await;
        assert_eq!((status, code(&body)), (429, "replays".into()));
        assert_eq!(ask_replay(&edge, OLGA).await.0, 200);
        let other = edge.replays.take([1; 32]).unwrap();
        assert_eq!(ask_replay(&edge, OLGA).await.0, 429);
        drop((hers, other));
        // Each gives its place back when it is done.
        for _ in 0..3 {
            assert_eq!(ask_replay(&edge, ANN).await.0, 200);
        }
    });
    assert!(edge.replays.open.lock().unwrap().is_empty());
    assert_eq!(edge.acts.lock().unwrap().replays().len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The caller goes away while the replay runs: the work keeps its place and
/// is written down.
#[test]
fn a_replay_whose_caller_is_gone_keeps_its_place_and_is_written_down() {
    let (edge, dir) = edge("gone");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        // Held, so that the work cannot end before it was looked at.
        let acts = edge.acts.lock().unwrap();
        let mut asked = Box::pin(ask_replay(&edge, ANN));
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(asked.as_mut().poll(&mut cx).is_pending());
        drop(asked);
        assert_eq!(edge.replays.open.lock().unwrap().len(), 1);
        drop(acts);
        while !edge.replays.open.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    });
    assert_eq!(edge.acts.lock().unwrap().replays().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_verdict_that_cannot_be_written_down_is_not_given() {
    let (edge, dir) = edge("unwritten");
    let log = dir.join("root/edge.log");
    edge.acts.lock().unwrap().unwritable(&log);
    let before = std::fs::read(&log).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for words in ["cannot write the entry", "no act is taken"] {
        let (status, body) = runtime.block_on(ask_replay(&edge, OLGA));
        assert_eq!((status, code(&body)), (503, "not_recorded".into()));
        let e: EdgeError = from_json(&body).unwrap();
        assert!(e.detail.contains(words), "{}", e.detail);
    }
    assert_eq!(std::fs::read(&log).unwrap(), before);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_replay_did_not_pass_by_what_nobody_looked_at() {
    use crate::view::{LegVerdict as V, ReplayLeg};
    let of = |all: &[V]| {
        let legs: Vec<_> = all
            .iter()
            .map(|v| ReplayLeg {
                name: "x".into(),
                verdict: *v,
                first_fault: None,
            })
            .collect();
        verdict(&legs)
    };
    assert_eq!(of(&[V::Pass, V::Pass]), V::Pass);
    assert_eq!(of(&[V::Pass, V::NotRun]), V::NotRun);
    assert_eq!(of(&[V::NotRun, V::Fail, V::Pass]), V::Fail);
    assert_eq!(of(&[]), V::NotRun);
}

/// The command refuses the address before this is asked; this is asked of
/// the socket that is really there.
#[test]
fn a_socket_that_is_not_loopback_is_not_served() {
    let (edge, dir) = edge("any");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let e = runtime.block_on(async {
        let any = TcpListener::bind("0.0.0.0:0").await.unwrap();
        serve(any, edge, std::future::ready(())).await
    });
    assert!(e.unwrap_err().contains("not a loopback address"));
    let _ = std::fs::remove_dir_all(&dir);
}
