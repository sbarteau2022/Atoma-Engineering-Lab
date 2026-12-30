//! Bounds and refusals that public functions hold, each at its edge.
//!
//! Provenance: written in this repository (2026-12-30), for planted faults
//! that no other test noticed.

use super::common::TempDir;
use om_harness::ir::harness::Digest32;
use om_harness_model::{campaign, gate, meter, steps, tree};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, UNIX_EPOCH};

/// The day after 28 February in a year of 365 days, before 2000: the one
/// place where the century term of the calendar arithmetic shows.
#[test]
fn a_time_is_written_as_its_civil_date() {
    let at = UNIX_EPOCH + Duration::from_secs(920_246_400);
    assert_eq!(campaign::utc(at).unwrap(), "1999-03-01T00:00:00.000Z");
}

#[test]
fn a_gate_refuses_a_piped_command_string_and_no_other_pipe() {
    let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        gate::refuse_shell("grep", &args(&["-E", "a|b", "f"])),
        Ok(())
    );
    assert!(gate::refuse_shell("su", &args(&["-c", "a|b"])).is_err());
}

/// A record that is there and cannot be read is an error, never "none".
#[test]
fn a_record_that_cannot_be_read_is_not_taken_for_absent() {
    let dir = TempDir::new("unreadable-record");
    let plan = Digest32([7; 32]);
    fs::create_dir(dir.path().join(steps::FILE_STEPS)).unwrap();
    assert!(steps::Steps::read(dir.path(), plan).is_err());
}

#[test]
fn a_model_name_is_read_up_to_its_length_and_no_further() {
    let dir = TempDir::new("model-name");
    let file = dir.path().join(meter::FILE_MODEL_NAME);
    for (len, held) in [
        (meter::MAX_NAME, true),
        (meter::MAX_NAME + 1, false),
        (meter::MAX_NAME + 9, false),
    ] {
        let text = format!(
            "om-model-name v1\nidentity {}\nname {}\n",
            "0".repeat(64),
            "m".repeat(len)
        );
        fs::write(&file, text).unwrap();
        assert_eq!(meter::read_model_name(dir.path()).is_ok(), held, "{len}");
    }
}

/// A tree a script closed to its owner is still measured as far as it can be
/// read, and still removed. (As root nothing is closed, and this shows only
/// that both work.)
#[test]
fn a_closed_directory_is_passed_over_when_measuring_and_opened_to_remove() {
    let dir = TempDir::new("closed-tree");
    let top = dir.path().join("t");
    let set = |p: &std::path::Path, mode| {
        fs::set_permissions(p, fs::Permissions::from_mode(mode)).unwrap()
    };
    fs::create_dir_all(top.join("shut")).unwrap();
    fs::write(top.join("shut/f"), b"12345").unwrap();
    // Listed but not searched: its names are seen, their lengths are not.
    set(&top.join("shut"), 0o600);
    let sized = tree::size(&top);
    assert!(sized.is_ok(), "{sized:?}");
    set(&top.join("shut"), 0o500);
    tree::remove(&top).unwrap();
    assert!(!top.exists());
}

#[test]
fn an_ipv6_url_needs_no_port() {
    let url = om_harness_model::http::Url::parse("http://[::1]/v1").unwrap();
    assert_eq!((url.host.as_str(), url.port), ("::1", 80));
}

#[test]
fn a_pack_names_an_mcp_tool_only_in_its_form() {
    let pack = |mcp: &str| {
        let text = format!("---\nname: p\ndescription: d\nmcp: {mcp}\n---\nbody\n");
        om_harness_model::kit_pack::pack_of("packs/p/PACK.md", "p", text.as_bytes())
    };
    pack("excel_v2.run").unwrap();
    assert!(pack("rm -rf").unwrap_err().contains("names \"rm -rf\""));
}

/// Ending a hosted MCP session sends the server its `DELETE`.
#[test]
fn a_hosted_session_is_ended_at_the_server() {
    use om_harness_mcp::HttpPost;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let mut head = [0; 4096];
        let n = s.read(&mut head).unwrap();
        s.write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
        head[..n].starts_with(b"DELETE /mcp ")
    });
    let mut post = om_harness_model::mcp_http::HostedPost::new(&url, None, None).unwrap();
    assert_eq!(post.delete(&[], Duration::from_secs(5)).ok(), Some(204));
    assert!(server.join().unwrap());
}
