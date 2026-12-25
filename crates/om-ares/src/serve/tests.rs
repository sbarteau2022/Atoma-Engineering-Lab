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
fn a_ninth_stream_of_one_and_a_65th_of_all_are_refused_until_one_ends() {
    let s = Streams::default();
    let mut open: Vec<Place> = (0..8).map(|_| s.take([1; 32]).unwrap()).collect();
    assert!(s.take([1; 32]).err().unwrap().contains("this principal"));
    for who in 2..=8 {
        open.extend((0..8).map(|_| s.take([who; 32]).unwrap()));
    }
    assert!(s.take([9; 32]).err().unwrap().contains("in all"));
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
    assert!(s.0.lock().unwrap().is_empty());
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

/// The command refuses the address before this is asked; this is asked of
/// the socket that is really there.
#[test]
fn a_socket_that_is_not_loopback_is_not_served() {
    let dir = std::env::temp_dir().join(format!("om-ares-any-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    om_private::keep(&dir).unwrap();
    let file = dir.join("principals");
    let digest = om_gate::CredentialDigest::of(&[b't'; 32]).digest();
    let text = format!("{}\nviewer vic {digest}\n", om_gate::FILE_HEADER);
    let mut own = om_private::new_own(&file).unwrap();
    std::io::Write::write_all(&mut own, text.as_bytes()).unwrap();
    let principals = om_gate::Principals::read(&file).unwrap();
    let (edge, _) = Edge::open(Config {
        root: dir.join("root"),
        gate: Gate::open(&principals, &dir.join("auth.log")).unwrap(),
        hosts: HostPolicy::local(),
        facts: None,
    })
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let e = runtime.block_on(async {
        let any = TcpListener::bind("0.0.0.0:0").await.unwrap();
        serve(any, Arc::new(edge), std::future::ready(())).await
    });
    assert!(e.unwrap_err().contains("not a loopback address"));
    let _ = std::fs::remove_dir_all(&dir);
}
