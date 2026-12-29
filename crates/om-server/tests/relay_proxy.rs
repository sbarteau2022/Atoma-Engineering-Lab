//! Provenance: written 2026-12-29 (planted faults of crate 26).
//! What the relay's client sends to an upstream and through a proxy: `HTTPS_PROXY`,
//! `NO_PROXY`, the `CONNECT` exchange and its limit, the request's head, the size of
//! a reply and the connection of a call that is dropped. No TLS is needed: a tunnel
//! that opened ends in the word `tls` in a build without the feature, and in one with
//! it when the proxy of this test closes.

use om_server::relay::{self, UpstreamUrl};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::time::Duration;

/// Read by the child: it makes one call and prints what came of it.
const CHILD: &str = "OM_RELAY_PROXY_CHILD";

fn ask(url: &str, body: &[u8]) -> Result<relay::Answer, relay::Fault> {
    let url = UpstreamUrl::parse(url).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(relay::request(&url, "GET", "/models", None, body.to_vec()))
}

fn head_of(s: &mut TcpStream) -> String {
    let (mut head, mut b) = (Vec::new(), [0u8; 1]);
    while !head.ends_with(b"\r\n\r\n") && s.read(&mut b).unwrap_or(0) == 1 {
        head.push(b[0]);
    }
    String::from_utf8(head).unwrap()
}

/// A server that reads one head, sends `answer` and closes; the head comes back.
fn once(answer: Vec<u8>) -> (u16, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let thread = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let head = head_of(&mut s);
        let _ = s.write_all(&answer);
        let _ = s.shutdown(std::net::Shutdown::Write);
        let _ = s.read_to_end(&mut Vec::new());
        head
    });
    (port, thread)
}

/// The words of a call to `up.invalid`, which no name resolves, under this
/// environment.
fn child(env: &[(&str, &str)]) -> String {
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args([
        "--exact",
        "the_proxy_variables_are_read_as_stated",
        "--nocapture",
    ]);
    for name in ["HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"] {
        c.env_remove(name);
    }
    let out = c
        .env(CHILD, "1")
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let said = text.split("SAID ").nth(1).expect("the child's answer");
    said.lines().next().unwrap().to_string()
}

#[test]
fn the_proxy_variables_are_read_as_stated() {
    if std::env::var_os(CHILD).is_some() {
        let said = ask("https://up.invalid/v1", b"").map_or_else(
            |f| format!("{}: {}", f.word(), f.message()),
            |a| a.status.to_string(),
        );
        println!("SAID {said}");
        return;
    }
    // Not a proxy address: refused by name; an empty one is none.
    for (proxy, words) in [
        ("https://h:1", "not an http:// address"),
        ("http://u@h:1", "user info"),
        ("http://h", "names no port"),
        ("http://h:x", "not a number"),
    ] {
        let said = child(&[("HTTPS_PROXY", proxy)]);
        assert!(said.starts_with("proxy"), "{proxy}: {said}");
        assert!(said.contains(words), "{proxy}: {said}");
    }
    let direct = child(&[("HTTPS_PROXY", "")]);
    assert!(direct.starts_with("connect"), "{direct}");

    // The proxy is asked, unless `NO_PROXY` names the host.
    let ok = b"HTTP/1.1 200 Connection established\r\n\r\n";
    for (no, proxied) in [
        ("", true),
        ("other, p.invalid", true),
        ("x.up.invalid", true),
        ("up.invalid", false),
        ("a,.up.invalid", false),
        ("invalid", false),
        ("*.invalid", false),
        ("*", false),
    ] {
        let (port, seen) = once(ok.to_vec());
        let proxy = format!("http://127.0.0.1:{port}/");
        let said = child(&[("https_proxy", &proxy), ("no_proxy", no)]);
        if proxied {
            assert!(said.starts_with("tls"), "{no:?}: {said}");
            assert_eq!(
                seen.join().unwrap(),
                "CONNECT up.invalid:443 HTTP/1.1\r\nHost: up.invalid:443\r\n\r\n"
            );
        } else {
            assert!(said.starts_with("connect"), "{no:?}: {said}");
        }
    }

    // What the proxy answers, up to 16 KiB and one byte of head.
    let long = |total: usize| {
        let start = "HTTP/1.1 200 OK\r\nx: ";
        let pad = "a".repeat(total - start.len() - 4);
        format!("{start}{pad}\r\n\r\n").into_bytes()
    };
    for (answer, word, words) in [
        (
            b"HTTP/1.1 403 Forbidden\r\n\r\n".to_vec(),
            "proxy",
            "403 Forbidden",
        ),
        (b"HTTP/1.1 200".to_vec(), "proxy", "closed the connection"),
        (long(16 * 1024 + 1), "tls", ""),
        (long(16 * 1024 + 2), "proxy", "no end"),
    ] {
        let len = answer.len();
        let (port, _seen) = once(answer);
        let said = child(&[("HTTPS_PROXY", &format!("http://127.0.0.1:{port}"))]);
        assert!(
            said.starts_with(word) && said.contains(words),
            "{len}: {said}"
        );
    }
}

#[test]
fn the_request_names_the_host_and_port_and_says_a_type_only_for_a_body() {
    let reply = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}";
    for body in [&b""[..], b"{}"] {
        let (port, seen) = once(reply.to_vec());
        ask(&format!("http://127.0.0.1:{port}/v1"), body).unwrap();
        let head = seen.join().unwrap().to_ascii_lowercase();
        assert!(head.starts_with("get /v1/models http/1.1\r\n"), "{head}");
        assert!(
            head.contains(&format!("host: 127.0.0.1:{port}\r\n")),
            "{head}"
        );
        assert_eq!(head.contains("content-type:"), !body.is_empty(), "{head}");
    }
}

#[test]
fn a_reply_of_megabytes_is_read_whole() {
    let mut reply = b"HTTP/1.1 200 OK\r\ncontent-length: 2097152\r\n\r\n".to_vec();
    reply.resize(reply.len() + 2 * 1024 * 1024, b'x');
    let (port, _seen) = once(reply);
    let answer = ask(&format!("http://127.0.0.1:{port}"), b"").unwrap();
    assert_eq!(answer.body.len(), 2 * 1024 * 1024);
}

#[test]
fn a_call_that_is_dropped_closes_its_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let closed = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        head_of(&mut s);
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        matches!(s.read(&mut [0u8; 1]), Ok(0))
    });
    let url = UpstreamUrl::parse(&format!("http://127.0.0.1:{port}")).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let call = relay::request(&url, "GET", "/x", None, Vec::new());
        let ran_out = tokio::time::timeout(Duration::from_millis(200), call).await;
        assert!(ran_out.is_err());
        // The runtime stays up: the connection is closed by the drop alone.
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(closed.is_finished() && closed.join().unwrap());
    });
}
