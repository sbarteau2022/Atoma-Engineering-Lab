//! `--mcp-url URL [--mcp-key-env VAR] --mcp-tool NAME...` (packet
//!   MCP-HTTP, contract rules C32 and C33): the same, from a server over
//!   Streamable HTTP (`om_harness_mcp::http`) instead of a program. URL is
//!   `https://` (a build with `hosted-tls`) or `http://` to a loopback host,
//!   with no query, user information, `.`/`..` segment, encoded `/`, `\` or
//!   `.`, backslash or `;`; it is the one place the MCP tools reach, and it is
//!   in the executor's identity and in `run.txt` (`mcp_url:`). VAR names the
//!   variable the bearer key is read from (`mcp_key_env:` records the name,
//!   never the value). `--mcp-arg`, `--mcp-env` and `--mcp-env-from` are of a
//!   process and refused beside it, and so is `--mcp-server`. The rule is the
//!   MCP edge's only: the run's own network is the shell's policy.
//!
//! The bytes of `om-loop --mcp-url`: [`om_harness_mcp::HttpPost`] over
//! `om-hosted`'s client (packet MCP-HTTP, 2026-12-24).
//!
//! Provenance: written in this repository. The protocol is
//! `om_harness_mcp::http`; this file only carries its requests. TLS, the
//! loopback rule for plain `http://`, the strict answer reader and the
//! scrubbing of the key from every error are `om-hosted`'s, unchanged: the
//! harness has one HTTP client at its edges.

use om_harness_mcp::{check_url, cover, HttpAnswer, HttpPost, PostFault};
use om_hosted::endpoint::{Endpoint, Secret};
use om_hosted::http::{Client, Fault};
use om_ir::OmError;
use std::path::Path;
use std::time::Duration;

/// One declared MCP URL and, if given, its bearer key.
pub struct HostedPost {
    client: Client,
    bearer: Option<(String, String)>,
}

impl std::fmt::Debug for HostedPost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostedPost")
            .field("endpoint", self.client.endpoint())
            .field("bearer", &self.bearer.as_ref().map(|_| "withheld"))
            .finish()
    }
}

impl HostedPost {
    /// The poster of `url` (checked by the MCP egress rule, then by
    /// `om-hosted`'s endpoint rule), with the bearer key read from the
    /// variable `key_env` when one is named, and extra trust roots `ca`.
    pub fn new(url: &str, key_env: Option<&str>, ca: Option<&Path>) -> Result<HostedPost, OmError> {
        check_url(url)?;
        let endpoint = Endpoint::parse(url, "--mcp-url")?;
        let bearer = match key_env {
            Some(name) => {
                let (n, v) = Secret::from_env(name)?.bearer_header();
                Some((n.to_ascii_lowercase(), v))
            }
            None => None,
        };
        let client = Client::new(endpoint, None, Duration::from_secs(30), ca)?;
        Ok(HostedPost { client, bearer })
    }

    fn with_key<'a>(&'a self, headers: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
        let mut h = headers.to_vec();
        if let Some((n, v)) = &self.bearer {
            h.push((n.as_str(), v.as_str()));
        }
        h
    }

    /// The key alone; empty when there is none.
    fn key(&self) -> &str {
        let value = self.bearer.as_ref().map_or("", |(_, v)| v);
        value.strip_prefix("Bearer ").unwrap_or(value)
    }

    fn scrub(&self, text: String) -> String {
        let mut bytes = text.into_bytes();
        cover(&mut bytes, self.key());
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

impl HttpPost for HostedPost {
    fn post(
        &mut self,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
        timeout: Duration,
    ) -> Result<HttpAnswer, PostFault> {
        let headers = self.with_key(headers);
        match self
            .client
            .try_exchange("POST", "", &headers, Some(body), max_body, timeout)
        {
            Ok(mut r) => {
                // A server that echoes the key would put it into a refusal, a
                // record or before the model.
                cover(&mut r.body, self.key());
                Ok(HttpAnswer {
                    status: r.status,
                    headers: r
                        .headers
                        .into_iter()
                        .map(|(n, v)| (n, self.scrub(v)))
                        .collect(),
                    body: r.body,
                })
            }
            Err(e) if e.fault == Fault::TooLarge => Err(PostFault::TooLarge(self.scrub(e.text))),
            Err(e) => Err(PostFault::Failed(self.scrub(e.text))),
        }
    }

    fn delete(&mut self, headers: &[(&str, &str)], timeout: Duration) -> Result<u16, PostFault> {
        let headers = self.with_key(headers);
        self.client
            .try_exchange("DELETE", "", &headers, None, 4096, timeout)
            .map(|r| r.status)
            .map_err(|e| PostFault::Failed(self.scrub(e.text)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    /// A server that echoes the bearer key, with its scheme and without, in a
    /// header and in the body: the answer has the same length and no key.
    #[test]
    fn a_key_the_server_echoes_does_not_come_back() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let n = s.read(&mut [0; 4096]).unwrap();
            assert!(n > 0);
            s.write_all(
                b"HTTP/1.1 401 No\r\nX-Saw: Bearer sk-echo-1\r\nContent-Length: 28\r\n\r\n\
                  Bearer sk-echo-1 / sk-echo-1",
            )
            .unwrap();
        });
        std::env::set_var("OM_MCP_HTTP_TEST_ECHO", "sk-echo-1");
        let url = format!("http://127.0.0.1:{port}/mcp");
        let mut post = HostedPost::new(&url, Some("OM_MCP_HTTP_TEST_ECHO"), None).unwrap();
        let got = post.post(&[], b"{}", 100, Duration::from_secs(5)).unwrap();
        server.join().unwrap();
        assert_eq!(got.body, b"Bearer ********* / *********");
        assert!(!format!("{:?}", got.headers).contains("sk-echo"));
    }
}
