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
