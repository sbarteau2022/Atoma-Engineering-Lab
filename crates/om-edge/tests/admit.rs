//! What a caller is told before and at the gate: each status, code, header
//! and challenge, from real requests and a real gate with its log.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-edge).

mod common;

use common::{again, gate, Class, Dir, CHILD, OWNER, VIEWER};
use hyper::{Request, StatusCode, Version};
use om_edge::admit::{admit, meant_for_us, Denied, AUTH_SEQ};
use om_gate::origin::HostPolicy;
use om_gate::{Gate, RefusalRate};

const UNRECORDED: &str = "edge.auth: the sign-in could not be recorded, so nothing is admitted";

fn request(fields: &[(&str, &str)]) -> Request<()> {
    let mut req = Request::builder().uri("/");
    for (name, value) in fields {
        req = req.header(*name, *value);
    }
    req.body(()).unwrap()
}

fn bearer(token: &str) -> Request<()> {
    request(&[("authorization", &format!("Bearer {token}"))])
}

fn header<'a>(denied: &'a Denied, name: &str) -> Option<&'a str> {
    let found = denied.headers.iter().find(|(n, _)| n == name);
    found.map(|(_, v)| v.to_str().unwrap())
}

#[test]
fn a_request_that_is_not_meant_for_us_is_refused_before_the_gate() {
    let hosts = HostPolicy::local();
    let here = ("host", "127.0.0.1:1");
    let told = |fields: &[(&str, &str)]| {
        meant_for_us(&request(fields), &hosts, false)
            .map_err(|d| (d.status.as_u16(), d.code, d.headers.len()))
    };
    assert_eq!(told(&[here]), Ok(()));
    assert_eq!(
        told(&[here, ("transfer-encoding", "gzip, chunked")]),
        Err((501, "transfer_coding", 0))
    );
    assert_eq!(
        told(&[here, ("origin", "http://a.example")]),
        Err((403, "cross_origin", 0))
    );
    assert_eq!(
        told(&[here, ("sec-fetch-site", "cross-site")]),
        Err((403, "cross_origin", 0))
    );
    assert_eq!(
        told(&[("host", "a.example")]),
        Err((421, "host_not_served", 0))
    );
    assert_eq!(told(&[("host", "a b")]), Err((400, "host_invalid", 0)));
    assert_eq!(told(&[]), Err((400, "host_invalid", 0)));

    let https = Request::builder()
        .uri("https://127.0.0.1:1/")
        .header("host", "127.0.0.1:1")
        .body(())
        .unwrap();
    let d = meant_for_us(&https, &hosts, false).unwrap_err();
    assert_eq!(
        (d.status, d.code),
        (StatusCode::MISDIRECTED_REQUEST, "scheme_not_served")
    );
    assert!(d.detail.starts_with("edge.origin: "), "{}", d.detail);
    assert_eq!(meant_for_us(&https, &hosts, true), Ok(()));
    // HTTP/1.0 may name no host, but then the target must.
    let mut old = https;
    *old.version_mut() = Version::HTTP_10;
    old.headers_mut().clear();
    assert_eq!(meant_for_us(&old, &hosts, true), Ok(()));
}

#[test]
fn each_refusal_of_the_gate_has_its_status_challenge_and_frame() {
    let dir = Dir::new("admit");
    let gate = gate(&dir, RefusalRate::STATED);
    let owner = admit(&gate, Class::Act, bearer(OWNER)).unwrap();
    assert_eq!(owner.principal().unwrap().name(), "o");
    assert!(admit(&gate, Class::Public, request(&[])).is_ok());

    let realm = r#"Bearer realm="test-edge""#;
    let invalid = r#"Bearer realm="test-edge", error="invalid_token""#;
    let long = format!("Bearer {}", "x".repeat(5_000));
    let cases = [
        (request(&[]), 401, "unauthenticated", realm),
        (
            request(&[("authorization", "Basic abc")]),
            401,
            "unauthenticated",
            realm,
        ),
        (
            request(&[("authorization", "a"), ("authorization", "b")]),
            401,
            "unauthenticated",
            realm,
        ),
        (bearer("not-a-token"), 401, "unauthenticated", invalid),
        (
            request(&[("authorization", &long)]),
            401,
            "unauthenticated",
            invalid,
        ),
        (
            bearer(VIEWER),
            403,
            "forbidden",
            r#"Bearer realm="test-edge", error="insufficient_scope""#,
        ),
    ];
    for (req, status, code, challenge) in cases {
        let (next, _) = gate.head();
        let d = admit(&gate, Class::Act, req).unwrap_err();
        assert_eq!((d.status.as_u16(), d.code), (status, code), "{}", d.detail);
        assert!(d.detail.starts_with("edge.auth: "), "{}", d.detail);
        assert_eq!(header(&d, "www-authenticate"), Some(challenge));
        assert_eq!(header(&d, AUTH_SEQ), Some(next.to_string().as_str()));
    }
}

#[test]
fn over_the_rate_the_answer_is_429_with_no_frame() {
    let dir = Dir::new("rate");
    let rate = RefusalRate {
        per_second: 1,
        burst: 1,
    };
    let gate = gate(&dir, rate);
    let first = admit(&gate, Class::Act, request(&[])).unwrap_err();
    assert_eq!(first.status, StatusCode::UNAUTHORIZED);
    let d = admit(&gate, Class::Act, request(&[])).unwrap_err();
    assert_eq!(
        (d.status.as_u16(), d.code),
        (429, "refusals_over_rate"),
        "{}",
        d.detail
    );
    assert!(d.detail.contains("(1 a second)"), "{}", d.detail);
    assert_eq!(header(&d, "retry-after"), Some("1"));
    assert_eq!(header(&d, AUTH_SEQ), None);
    assert_eq!(header(&d, "www-authenticate"), None);
}

fn unrecorded(gate: &Gate<Class>) -> Box<Denied> {
    let d = admit(gate, Class::Act, bearer(OWNER)).unwrap_err();
    assert_eq!((d.status.as_u16(), d.code), (503, "auth_log"));
    assert!(d.headers.is_empty());
    d
}

#[test]
fn a_log_that_cannot_be_written_tells_the_caller_nothing_of_this_machine() {
    if std::env::var_os(CHILD).is_some() {
        // In the child: files stop growing, so a write of the log fails with
        // the system's own words.
        let dir = Dir::new("full");
        let rate = RefusalRate {
            per_second: 1,
            burst: 100,
        };
        let gate = gate(&dir, rate);
        // The smallest frame until none fits, then until the rate is spent.
        for status in [401, 503] {
            let mut asked = 0;
            while admit(&gate, Class::Act, request(&[])).unwrap_err().status == status {
                asked += 1;
                assert!(asked < 200, "still {status}");
            }
            assert!(asked > 0, "never {status}");
        }
        for _ in 0..5 {
            assert_eq!(unrecorded(&gate).detail, UNRECORDED);
            // Over the rate this is answered with no frame, which does not
            // show that the log can be written again.
            admit(&gate, Class::Act, request(&[])).unwrap_err();
        }
        // A log that can be written, and then the fault again.
        let other = Dir::new("not-full");
        admit(&self::gate(&other, rate), Class::Act, bearer(OWNER)).unwrap();
        unrecorded(&gate);
        return;
    }
    let name = "a_log_that_cannot_be_written_tells_the_caller_nothing_of_this_machine";
    let out = again(name, "ulimit -f 1; trap '' XFSZ").output().unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{said}{}",
        String::from_utf8_lossy(&out.stdout)
    );
    // The operator is told what the system said, once each time it starts.
    let told: Vec<_> = said
        .lines()
        .filter(|l| l.contains("File too large"))
        .collect();
    assert_eq!(told.len(), 2, "{said}");
}

#[test]
fn a_log_cut_under_the_gate_is_503() {
    let dir = Dir::new("cut");
    let gate = gate(&dir, RefusalRate::STATED);
    let log = std::fs::File::options().write(true).open(gate.path());
    log.unwrap().set_len(0).unwrap();
    assert_eq!(unrecorded(&gate).detail, UNRECORDED);
}
