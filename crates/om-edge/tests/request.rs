//! What is read of one request, from real `hyper` requests.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-edge).

use hyper::{Request, Version};
use om_edge::request::{field, other_transfer_coding, seen, shown};
use om_gate::origin::Field;
use om_gate::Shown;

fn request(version: Version, uri: &str, fields: &[(&str, &str)]) -> Request<()> {
    let mut req = Request::builder().version(version).uri(uri);
    for (name, value) in fields {
        req = req.header(*name, *value);
    }
    req.body(()).unwrap()
}

fn with(fields: &[(&str, &str)]) -> Request<()> {
    request(Version::HTTP_11, "/", fields)
}

#[test]
fn a_field_is_absent_one_or_many() {
    assert_eq!(field(&with(&[]), "host"), Field::Absent);
    assert_eq!(field(&with(&[("Host", "a")]), "host"), Field::One(b"a"));
    let twice = with(&[("host", "a"), ("host", "a")]);
    assert_eq!(field(&twice, "host"), Field::Many);

    assert!(matches!(shown(&with(&[])), Shown::Absent));
    let one = with(&[("authorization", "Bearer t")]);
    assert!(matches!(shown(&one), Shown::One(b"Bearer t")));
    let two = with(&[("authorization", "a"), ("authorization", "b")]);
    assert!(matches!(shown(&two), Shown::Many));
}

#[test]
fn only_one_chunked_is_a_transfer_coding_that_is_read() {
    let coded = |values: &[&str]| {
        let fields: Vec<_> = values.iter().map(|v| ("transfer-encoding", *v)).collect();
        other_transfer_coding(&with(&fields))
    };
    assert!(!coded(&[]));
    assert!(!coded(&["chunked"]));
    assert!(!coded(&[" CHUNKED "]));
    assert!(coded(&["gzip, chunked"]));
    assert!(coded(&["chunked, chunked"]));
    assert!(coded(&["identity"]));
    assert!(coded(&["chunked", "chunked"]));
}

#[test]
fn what_the_host_rule_is_shown_follows_the_protocol() {
    let fields = [
        ("host", "h"),
        ("origin", "o"),
        ("sec-fetch-site", "s"),
        ("sec-fetch-site", "t"),
    ];
    let req = request(Version::HTTP_11, "/", &fields);
    let s = seen(&req, false);
    assert!(s.host_required && !s.tls);
    assert_eq!((s.scheme, s.authority), (None, None));
    assert_eq!((s.host, s.origin), (Field::One(b"h"), Field::One(b"o")));
    assert_eq!(s.fetch_site, Field::Many);

    for (version, uri, tls, required, scheme) in [
        (Version::HTTP_10, "/", false, false, None),
        (Version::HTTP_11, "https://a:1/", false, true, Some("https")),
        // A front that ends TLS passes the scheme on over clear HTTP/2.
        (Version::HTTP_2, "https://a:1/", false, false, None),
        (Version::HTTP_2, "https://a:1/", true, false, Some("https")),
        (Version::HTTP_2, "http://a:1/", false, false, Some("http")),
    ] {
        let req = request(version, uri, &[]);
        let s = seen(&req, tls);
        assert_eq!(
            (s.tls, s.host_required, s.scheme),
            (tls, required, scheme),
            "{version:?} {uri}"
        );
        let authority = (uri != "/").then_some(b"a:1".as_slice());
        assert_eq!(s.authority, authority);
    }
}
