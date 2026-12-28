//! The pinned identity: program digest, spawn environment, and the identity
//! digest that covers them.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::{ToolTransport, TransportReply};
use om_harness_mcp::{file_sha256, EnvFrom, McpClient, McpConfig};
use om_ir::digest::Digest32;
use std::os::unix::fs::PermissionsExt;

fn text_of(reply: TransportReply) -> String {
    let TransportReply::Returned(bytes) = reply else {
        panic!("{reply:?}");
    };
    let node = om_json::parse(&bytes).unwrap();
    let content = node.get("content").unwrap().value.as_array().unwrap();
    content[0]
        .get("text")
        .unwrap()
        .value
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn a_program_that_is_not_the_pinned_one_is_refused_before_it_is_started() {
    let rig = Rig::new("pin");
    let mut config = rig.config("honest");
    config.program_sha256 = Digest32([7u8; 32]);
    let text = message(McpClient::start(config).err().expect("refused"));
    assert!(text.contains("not the pinned program"), "{text}");
    assert!(
        text.contains(
            "expected_sha256=0707070707070707070707070707070707070707070707070707070707070707"
        ),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            "found_sha256={}",
            file_sha256(&server_path()).unwrap()
        )),
        "{text}"
    );
    assert!(
        !rig.pidfile.exists(),
        "the program ran although its digest did not match"
    );
}

#[test]
fn a_copy_with_one_more_byte_is_refused_although_it_is_executable() {
    let rig = Rig::new("onebyte");
    let copy = rig.dir.path().join("server-copy");
    let mut bytes = std::fs::read(server_path()).unwrap();
    std::fs::copy(server_path(), &copy).unwrap();
    // The pin is the original's digest; the copy is the original plus a byte
    // at the end (ELF loaders ignore trailing bytes, so it would run).
    bytes.push(0);
    std::fs::write(&copy, &bytes).unwrap();
    std::fs::set_permissions(&copy, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut config = rig.config("honest");
    config.program = copy;
    let text = message(McpClient::start(config).err().expect("refused"));
    assert!(text.contains("not the pinned program"), "{text}");
    assert!(!rig.pidfile.exists());
}

#[test]
fn a_copy_with_the_same_bytes_at_another_path_is_accepted_and_has_another_identity() {
    let rig = Rig::new("samebytes");
    let copy = rig.dir.path().join("server-copy");
    std::fs::copy(server_path(), &copy).unwrap();
    std::fs::set_permissions(&copy, std::fs::Permissions::from_mode(0o755)).unwrap();
    let original = rig.start("honest");
    let mut config = rig.config("honest");
    config.program = copy;
    let other = McpClient::start(config).unwrap();
    assert_ne!(original.identity(), other.identity());
}

#[test]
fn a_symlink_to_the_pinned_program_is_refused() {
    let rig = Rig::new("symlink");
    let link = rig.dir.path().join("server-link");
    std::os::unix::fs::symlink(server_path(), &link).unwrap();
    let mut config = rig.config("honest");
    config.program = link;
    let text = message(McpClient::start(config).err().expect("refused"));
    assert!(text.contains("is a symlink"), "{text}");
    assert!(!rig.pidfile.exists());
}

#[test]
fn a_relative_program_path_a_directory_and_a_file_without_execute_are_refused() {
    let rig = Rig::new("shape");
    let mut config = rig.config("honest");
    config.program = "om-mcp-test-server".into();
    assert!(message(McpClient::start(config).err().unwrap()).contains("not absolute"));

    let mut config = rig.config("honest");
    config.program = rig.dir.path().to_path_buf();
    assert!(message(McpClient::start(config).err().unwrap()).contains("not a regular file"));

    let plain = rig.dir.path().join("plain");
    std::fs::write(&plain, b"data").unwrap();
    std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o644)).unwrap();
    let mut config = rig.config("honest");
    config.program = plain.clone();
    config.program_sha256 = file_sha256(&plain).unwrap();
    assert!(message(McpClient::start(config).err().unwrap()).contains("no execute bit"));

    let mut config = rig.config("honest");
    config.working_dir = "relative".into();
    assert!(message(McpClient::start(config).err().unwrap())
        .contains("working directory is not absolute"));
}

#[test]
fn a_configuration_outside_its_bounds_is_refused() {
    let rig = Rig::new("bounds");
    for (what, edit) in [
        (
            "max_line_bytes",
            Box::new(|c: &mut McpConfig| c.max_line_bytes = 10) as Box<dyn Fn(&mut McpConfig)>,
        ),
        (
            "max_line_bytes",
            Box::new(|c: &mut McpConfig| c.max_line_bytes = usize::MAX),
        ),
        (
            "startup_millis",
            Box::new(|c: &mut McpConfig| c.startup_millis = 0),
        ),
        (
            "startup_millis",
            Box::new(|c: &mut McpConfig| c.startup_millis = u64::MAX),
        ),
        (
            "environment variable is given twice",
            Box::new(|c: &mut McpConfig| {
                c.env = vec![("A".into(), "1".into()), ("A".into(), "2".into())]
            }),
        ),
        (
            "environment entry",
            Box::new(|c: &mut McpConfig| c.env = vec![("A=B".into(), "1".into())]),
        ),
        (
            "environment entry",
            Box::new(|c: &mut McpConfig| c.env = vec![(String::new(), "1".into())]),
        ),
        (
            "NUL",
            Box::new(|c: &mut McpConfig| c.args.push("a\0b".into())),
        ),
    ] {
        let mut config = rig.config("honest");
        edit(&mut config);
        let text = message(McpClient::start(config).err().expect(what));
        assert!(text.contains(what), "{what}: {text}");
    }
    assert!(!rig.pidfile.exists());
}

#[test]
fn the_environment_is_cleared_and_holds_exactly_the_given_pairs() {
    // Set in this process so that an inherited environment would show.
    std::env::set_var("OM_MCP_TEST_LEAK", "leaked");
    let rig = Rig::new("env");
    let mut config = rig.config("honest");
    config.env = vec![
        ("ZED".to_string(), "last".to_string()),
        ("ALPHA".to_string(), "a b=c".to_string()),
    ];
    let mut transport = McpClient::start(config).unwrap();
    let text = text_of(call(&mut transport, "env", "{}", &easy()).unwrap());
    assert_eq!(text, "ALPHA=a b=c\nZED=last");
    assert!(!text.contains("PATH") && !text.contains("LEAK"));
}

/// Packet HARDEN-1: a variable given by name reaches the child, and the
/// identity, `{:?}` and every refusal know its two names and not its value.
#[test]
fn a_variable_given_by_name_reaches_the_child_and_its_value_nothing_else() {
    // Variables of this test alone: the suite is one process.
    std::env::set_var("OM_MCP_TEST_FROM_A", "the-value-one");
    std::env::set_var("OM_MCP_TEST_FROM_B", "the-value-one");
    std::env::set_var("OM_MCP_TEST_FROM_EMPTY", "");
    let rig = Rig::new("env-from");
    let bare = rig.start("honest").identity();
    let start = |key: &str, from: &str| {
        let mut config = rig.config("honest");
        config.env = vec![("ALPHA".to_string(), "1".to_string())];
        config.env_from = vec![EnvFrom::read(key, from).unwrap()];
        let debug = format!("{config:?}");
        assert!(
            debug.contains(from) && !debug.contains("the-value"),
            "{debug}"
        );
        McpClient::start(config).unwrap()
    };
    let mut one = start("TOKEN", "OM_MCP_TEST_FROM_A");
    assert_eq!(
        text_of(call(&mut one, "env", "{}", &easy()).unwrap()),
        "ALPHA=1\nTOKEN=the-value-one"
    );

    // The names are in the identity: the child's, and this process's.
    let mut pair = rig.config("honest");
    pair.env = vec![("ALPHA".to_string(), "1".to_string())];
    let without = McpClient::start(pair.clone()).unwrap().identity();
    pair.env
        .push(("TOKEN".to_string(), "the-value-one".to_string()));
    let as_a_pair = McpClient::start(pair).unwrap().identity();
    let other_key = start("TOKEN2", "OM_MCP_TEST_FROM_A").identity();
    let other_name = start("TOKEN", "OM_MCP_TEST_FROM_B").identity();
    let all = [
        bare,
        without,
        as_a_pair,
        one.identity(),
        other_key,
        other_name,
    ];
    for (at, identity) in all.iter().enumerate() {
        assert!(!all[..at].contains(identity), "{at}");
    }
    // The value is not.
    std::env::set_var("OM_MCP_TEST_FROM_A", "the-value-two");
    let mut two = start("TOKEN", "OM_MCP_TEST_FROM_A");
    assert_eq!(
        text_of(call(&mut two, "env", "{}", &easy()).unwrap()),
        "ALPHA=1\nTOKEN=the-value-two"
    );
    assert_eq!(two.identity(), one.identity());

    // A server that says it aloud does not put it into a refusal, whole, cut
    // or escaped, nor into what later calls are told.
    for value in ["the-value-two", "the-\"valve\\two\u{e4}"] {
        std::env::set_var("OM_MCP_TEST_FROM_SAID", value);
        let said = |mode| {
            let mut config = rig.config(mode);
            config.env_from = vec![EnvFrom::read("TOKEN", "OM_MCP_TEST_FROM_SAID").unwrap()];
            McpClient::start(config)
        };
        let mut teller = said("tells").unwrap();
        for _ in 0..2 {
            let text = message(call(&mut teller, "env", "{}", &easy()).unwrap_err());
            assert!(text.contains("*** is not json"), "{text}");
            assert!(text.contains("-*****"), "{text}");
            assert!(!text.contains("the-") && !text.contains("valve"), "{text}");
        }
        let text = message(said("tells-init").err().unwrap());
        assert!(text.contains("-*****"), "{text}");
        assert!(!text.contains("the-") && !text.contains("valve"), "{text}");
    }

    // What cannot be read is refused by its names.
    for (from, want) in [
        ("OM_MCP_TEST_FROM_NOT_THERE", "is not set"),
        ("OM_MCP_TEST_FROM_EMPTY", "is empty"),
        ("", "no variable can have the name"),
        ("A=B", "no variable can have the name"),
    ] {
        let text = message(EnvFrom::read("TOKEN", from).unwrap_err());
        assert!(
            text.contains(want) && text.contains("TOKEN") && text.contains(&format!("{from:?}")),
            "{from}: {text}"
        );
    }
    // A key that is there twice, or that no variable can have.
    for (key, want) in [
        ("ALPHA", "environment variable is given twice"),
        ("TOKEN", "environment variable is given twice"),
        ("", "environment entry"),
        ("A=B", "environment entry"),
    ] {
        let mut config = rig.config("honest");
        config.env = vec![("ALPHA".to_string(), "1".to_string())];
        config.env_from = vec![
            EnvFrom::read("TOKEN", "OM_MCP_TEST_FROM_A").unwrap(),
            EnvFrom::read(key, "OM_MCP_TEST_FROM_B").unwrap(),
        ];
        let text = message(McpClient::start(config).err().expect(key));
        assert!(
            text.contains(want) && !text.contains("the-value"),
            "{key}: {text}"
        );
    }
}

#[test]
fn the_working_directory_and_arguments_are_the_configured_ones() {
    let rig = Rig::new("cwd");
    let mut config = rig.config("honest");
    config.args.push("--unknown-extra".to_string());
    let mut transport = McpClient::start(config).unwrap();
    assert_eq!(
        text_of(call(&mut transport, "cwd", "{}", &easy()).unwrap()),
        std::fs::canonicalize(rig.dir.path())
            .unwrap()
            .display()
            .to_string()
    );
    let args = text_of(call(&mut transport, "args", "{}", &easy()).unwrap());
    assert!(args.starts_with("--mode\nhonest\n--tee\n"), "{args}");
    assert!(args.ends_with("--unknown-extra"), "{args}");
}

#[test]
fn the_identity_is_the_same_for_the_same_pins_and_changes_with_each_one() {
    let rig = Rig::new("identity");
    let base = rig.start("honest").identity();
    // The same configuration again: another process, the same identity.
    assert_eq!(rig.start("honest").identity(), base);

    let mut seen = vec![base];
    let mut check = |label: &str, edit: &dyn Fn(&mut McpConfig), mode: &str| {
        let mut config = rig.config(mode);
        edit(&mut config);
        let identity = McpClient::start(config).unwrap().identity();
        assert!(
            !seen.contains(&identity),
            "{label} did not change the identity"
        );
        seen.push(identity);
    };
    check("an argument", &|c| c.args.push("--extra".into()), "honest");
    check(
        "an environment pair",
        &|c| c.env.push(("K".into(), "V".into())),
        "honest",
    );
    check(
        "another environment value",
        &|c| c.env.push(("K".into(), "W".into())),
        "honest",
    );
    check(
        "the working directory",
        &|c| c.working_dir = std::env::temp_dir(),
        "honest",
    );
    check("the line bound", &|c| c.max_line_bytes = 2048, "honest");
    check(
        "the server version",
        &|c| c.args.extend(["--server-version".into(), "2.0.0".into()]),
        "honest",
    );
}

#[test]
fn the_identity_covers_what_the_server_says_about_itself_and_nothing_in_the_command_line() {
    // The mode is read from a file the command line only names, so every
    // run below has the same program, arguments, environment and directory.
    // Only what the server says differs.
    let rig = Rig::new("says");
    let mode_file = rig.dir.path().join("mode");
    let started = |mode: &str| {
        std::fs::write(&mode_file, mode).unwrap();
        let mut config = rig.config("honest");
        config.args = vec!["--mode-file".to_string(), mode_file.display().to_string()];
        McpClient::start(config).unwrap()
    };
    let base = started("honest");
    assert_eq!(started("honest").identity(), base.identity());
    let mut seen = vec![base.identity()];
    for (what, mode) in [
        ("the server's name", "other-name"),
        ("the server's version", "other-version"),
        ("the protocol revision", "old-version"),
        ("the tool list (an extra tool)", "extra-tool"),
        ("a tool's input schema", "schema-v2"),
        ("the paging of the list", "paged"),
    ] {
        let identity = started(mode).identity();
        assert!(
            !seen.contains(&identity),
            "{what} did not change the identity"
        );
        seen.push(identity);
    }
}

#[test]
fn a_changed_schema_changes_that_tool_s_id_and_no_other() {
    let rig = Rig::new("schema");
    let honest = rig.start("honest");
    let changed = Rig::new("schema2").start("schema-v2");
    assert_ne!(honest.tool_id_of("sha256"), changed.tool_id_of("sha256"));
    for name in ["echo", "sleep", "fail", "env", "cwd", "args"] {
        assert_eq!(honest.tool_id_of(name), changed.tool_id_of(name), "{name}");
    }
}

/// PREREG A4: the identities themselves, so that a change of one byte in what
/// is hashed, on any machine, is seen. The server is a shell script at a fixed
/// path, because the path and the program's bytes are in the identity.
mod pinned {
    use super::*;
    use om_harness::agent::TurnPort;
    use om_harness_mcp::{split, HttpAnswer, HttpPost, McpHttpConfig, PostFault};
    use std::time::Duration;

    const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"pinned","version":"1"}}}"#;
    const LIST: &str = r#"{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","inputSchema":{"type": "object","properties":{"text":{"type":"string"}}}},{"name":"next_turn","inputSchema":{"type":"object"}}]}}"#;

    struct Canned;

    impl HttpPost for Canned {
        fn post(
            &mut self,
            _: &[(&str, &str)],
            body: &[u8],
            _: usize,
            _: Duration,
        ) -> Result<HttpAnswer, PostFault> {
            let body = String::from_utf8_lossy(body);
            let answer = if body.contains("\"initialize\"") {
                INIT
            } else if body.contains("tools/list") {
                LIST
            } else {
                ""
            };
            Ok(HttpAnswer {
                status: if answer.is_empty() { 202 } else { 200 },
                headers: vec![("content-type".to_string(), "application/json".to_string())],
                body: answer.as_bytes().to_vec(),
            })
        }
        fn delete(&mut self, _: &[(&str, &str)], _: Duration) -> Result<u16, PostFault> {
            Ok(204)
        }
    }

    fn script() -> McpConfig {
        let dir = std::path::PathBuf::from("/tmp/om-harness-mcp-pinned");
        std::fs::create_dir_all(&dir).unwrap();
        let program = dir.join("server.sh");
        let text = format!(
            "#!/bin/sh\nwhile IFS= read -r line; do\ncase $line in\n*'\"initialize\"'*) printf '%s\\n' '{INIT}';;\n*'tools/list'*) printf '%s\\n' '{LIST}';;\nesac\ndone\n"
        );
        if std::fs::read_to_string(&program).ok().as_deref() != Some(&text) {
            let new = dir.join(format!("server.{}", std::process::id()));
            std::fs::write(&new, &text).unwrap();
            std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755)).unwrap();
            std::fs::rename(&new, &program).unwrap();
        }
        let digest = file_sha256(&program).unwrap();
        let mut config = McpConfig::new(program, digest, dir);
        config.args = vec!["-x".to_string()];
        config.env = vec![("K".to_string(), "v".to_string())];
        std::env::set_var("OM_MCP_TEST_PINNED", "secret");
        config.env_from = vec![EnvFrom::read("T", "OM_MCP_TEST_PINNED").unwrap()];
        config
    }

    /// The turn port's identity over `server`, as text.
    fn port_of(server: McpClient) -> String {
        let limits = limits(1000, 4096);
        let (_shared, port) = split(server, Some("next_turn"), limits).unwrap();
        port.unwrap().identity().to_string()
    }

    /// Runs under `scripts/verify/crate_bits.sh` too: no process is started.
    /// (qemu-user refuses the subreaper call, so no stdio server starts there.)
    #[test]
    fn over_http_the_identities_are_the_pinned_ones() {
        let config = McpHttpConfig::new("https://pinned.example/mcp");
        let http = McpClient::connect_http(config, Box::new(Canned)).unwrap();
        let echo = http.tool_id_of("echo").unwrap();
        assert_eq!(
            [
                http.identity().to_string(),
                http.tools_digest().to_string(),
                echo.schema.to_string(),
                echo.name.to_string(),
                port_of(http),
            ],
            [
                // The server, the tool list, echo's schema and name, the port.
                "9861777dc846929cd1e2f096085d887d081691cb43f551484f3360cacb5a3c49",
                "74ba1ff085a423871cac13b1aa09f12ce198cef5479588c0b2d9e4d732d8d248",
                "1572feeb263ec41bbd9393c8a9cead741459d9dfea9841c59a23db970d794a9c",
                "4355b7334b9ff5b05c2919c6216aab0ca8a750b6fcefa194005023d9a8187ff8",
                "de8f63f4b23295927e2224c8772cabe0fa4196f14aa6331441f0ae84b3422804",
            ]
        );
    }

    #[test]
    fn over_stdio_the_identities_are_the_pinned_ones() {
        let stdio = McpClient::start(script()).unwrap();
        assert_eq!(
            [stdio.identity().to_string(), port_of(stdio)],
            [
                "b63f92617e19b0b7c7ecb4f901d200d05767d15eacb86ff230cc1e099dfe6c1b",
                "cf2afdd15cbfc6d143bdd96c9eeabee12b1608961133f18d71ac39463998b71d",
            ]
        );
    }
}

#[test]
fn a_variable_given_by_name_says_both_names() {
    let entry = EnvFrom::read("CHILD_PATH", "PATH").unwrap();
    assert_eq!((entry.key(), entry.from()), ("CHILD_PATH", "PATH"));
}
