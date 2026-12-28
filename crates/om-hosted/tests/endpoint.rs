//! The TLS rule and the shape of an endpoint.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).
//! The older cases are moved whole from the unit tests of `src/endpoint.rs`.

use om_hosted::endpoint::{Endpoint, Secret};

fn refused(url: &str) -> String {
    match Endpoint::parse(url, "--url") {
        Err(e) => e.to_string(),
        Ok(e) => panic!("{url} was accepted: {e:?}"),
    }
}

#[test]
fn plain_http_is_loopback_only() {
    for ok in [
        "http://127.0.0.1:6333",
        "http://127.9.9.9:1",
        "http://[::1]:4318",
    ] {
        let e = Endpoint::parse(ok, "--url").unwrap();
        assert!(!e.tls);
    }
    for bad in [
        "http://10.0.0.5:6333",
        "http://192.168.1.2",
        "http://library.example.com",
        "http://[2001:db8::1]:80",
        "http://0.0.0.0:6333",
    ] {
        let why = refused(bad);
        assert!(
            why.contains("loopback host only") && why.contains("flag=--url"),
            "{bad}: {why}"
        );
    }
}

#[test]
fn https_needs_the_tls_feature_or_parses() {
    let r = Endpoint::parse("https://library.example.com/base/", "--url");
    if cfg!(feature = "tls") {
        let e = r.unwrap();
        assert!(e.tls);
        assert_eq!((e.port, e.prefix.as_str()), (443, "/base"));
    } else {
        let why = r.unwrap_err().to_string();
        assert!(why.contains("feature=tls"), "{why}");
    }
}

#[test]
fn other_shapes_are_refused_by_name() {
    assert!(refused("ftp://x.example").contains("scheme"));
    assert!(refused("library.example.com").contains("scheme"));
    assert!(refused("http://user:pw@127.0.0.1:1").contains("user information"));
    assert!(refused("http://127.0.0.1:1/?api-key=k").contains("query"));
    assert!(refused("http://127.0.0.1:0").contains("port"));
    assert!(refused("http://127.0.0.1:99999").contains("port"));
    assert!(refused("http://127.0.0.1:1/a b").contains("path prefix"));
}

/// HOS-9: a host with a colon is an IPv6 address in brackets, and
/// brackets hold nothing else.
#[test]
fn brackets_hold_an_ipv6_address_and_only_they_hold_colons() {
    for bad in [
        "http://::1",
        "http://127.0.0.1:1:2",
        "http://[127.0.0.1]:1",
        "http://[localhost]:1",
        "http://[::1:2:3:4:5:6:7:8]",
        "https://::1",
        "https://[example.com]",
        "https://a:b:443",
    ] {
        let why = refused(bad);
        assert!(why.contains("IPv6"), "{bad}: {why}");
    }
}

#[test]
fn a_missing_variable_is_named() {
    let name = "OM_HOSTED_TEST_UNSET_VARIABLE_7F3A";
    let why = Secret::from_env(name).unwrap_err().to_string();
    assert!(why.contains(name) && why.contains("not set"), "{why}");
    assert!(Secret::from_env("A-B").is_err());
}
