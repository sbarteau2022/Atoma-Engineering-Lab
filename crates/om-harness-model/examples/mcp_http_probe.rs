//! Connects to an MCP server over Streamable HTTP, lists its tools and
//! makes the same call twice (with `PROBE_PAUSE` set it waits for a line on
//! stdin between them): `mcp_http_probe URL TOOL ARGS_JSON [KEY_ENV]`. The
//! conformance run of packet MCP-HTTP against the official TypeScript SDK's
//! server (`evidence/harness/mcp-http/`) is this program. Never shipped.
//!
//! Provenance: written in this repository (packet MCP-HTTP, 2026-12-24).

use om_harness::{CallLimits, ToolTransport, TransportReply};
use om_harness_mcp::{McpClient, McpHttpConfig};
use om_harness_model::mcp_http::HostedPost;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: mcp_http_probe URL TOOL ARGS_JSON [KEY_ENV]");
        std::process::exit(2);
    }
    let poster = HostedPost::new(&a[1], a.get(4).map(String::as_str), None).unwrap_or_else(|e| {
        eprintln!("refused: {e}");
        std::process::exit(1)
    });
    let mut client = McpClient::connect_http(McpHttpConfig::new(a[1].clone()), Box::new(poster))
        .unwrap_or_else(|e| {
            eprintln!("refused: {e}");
            std::process::exit(1)
        });
    println!(
        "server {:?} {:?} protocol {} identity {}",
        client.server_name(),
        client.server_version(),
        client.protocol_version(),
        client.identity()
    );
    for t in client.listed_tools() {
        println!(
            "tool {} schema={}",
            t.name,
            String::from_utf8_lossy(&t.input_schema)
        );
    }
    let Some(id) = client.tool_id_of(&a[2]) else {
        eprintln!("no tool {}", a[2]);
        std::process::exit(1)
    };
    let limits = CallLimits {
        wall_millis: 10_000,
        max_output_bytes: 1 << 16,
    };
    for n in 0..2 {
        if n == 1 && std::env::var_os("PROBE_PAUSE").is_some() {
            // The expiry check: the server is restarted while this waits.
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
        }
        match client.call(&id, a[3].as_bytes(), &limits) {
            Ok(TransportReply::Returned(b)) => {
                println!("call {n} returned {}", String::from_utf8_lossy(&b))
            }
            Ok(TransportReply::Failed(b)) => {
                println!("call {n} failed {}", String::from_utf8_lossy(&b))
            }
            Ok(other) => println!("call {n} {other:?}"),
            Err(e) => println!("call {n} refused: {e}"),
        }
    }
}
