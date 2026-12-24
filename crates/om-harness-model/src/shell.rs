//! The `shell` tool `om-loop` offers: `/bin/bash -o pipefail -c <script>`.
//!
//! With `/bin/sh -c`, `cargo test | tail` exits 0 whatever cargo did, so the
//! model is told `exit_code=0` for a failed check, and nothing that reads the
//! run later can tell a pass from a failure (ONE_MIND.md §8.4.31: 406 check
//! scripts in the 96 recorded sessions of corpus c3). `pipefail` gives a
//! pipeline the status of its last command that failed. `/bin/sh` is not
//! enough: it is dash on Debian and Ubuntu, which refuses the option.
//!
//! What it does not repair: `a; b`, `a || b` and a line break still let a later
//! command answer for an earlier one; the tool's description says to use `&&`.
//! What it costs: a command whose reader stops early (`| head`) can now end by
//! SIGPIPE, and the pipeline says 141 where it used to say 0. That errs toward
//! a visible failure, never toward a false pass.
//!
//! # The jail (finding F-C1, PR-COORD-1, 2026-12-23)
//!
//! `om-loop` runs this tool's commands in a jail (om-jail, Landlock): they
//! can change files only in `DIR/work` and `DIR/shell-tmp` (`$TMPDIR`), read
//! the system directories, and reach nothing else, so a run cannot read a
//! host checkout or write a shared start state. The system message
//! ([`JAILED_SYSTEM_OPENING`]) and the description ([`JAIL_NOTE`]) say so. A
//! machine without Landlock is refused at start. `--shell-read PATH` and
//! `--shell-write PATH` (each repeatable, absolute) grant more, e.g. a
//! toolchain. `--unjailed-shell` runs as before, with the system message and
//! description of before, byte for byte. All three are refused beside
//! `--no-builtin-tools`, and the paths beside `--unjailed-shell`.
//!
//! # The second jail (HARDEN-1 finding H-7, 2026-12-24)
//!
//! The jail above limits files. Its commands still had the network, every
//! device of `/dev` and, where the harness ran as root, root's
//! capabilities. From 2026-12-24 the commands of this tool, of a work plan
//! and of a kit tool run in om-jail's second jail ([`JailChoice`]): no
//! device node, no capability, and of the network the internet only.
//! `--offline-shell` closes the network for them too. It covers these
//! commands and no other part of a run: the gate's command and the MCP
//! server have no jail, and the model's requests go to its endpoint. The
//! start line and `run.txt` name the option.
//!
//! The internet is open unless the option is given. It was first built the
//! other way round, closed unless an option opened it; the owner decided on
//! 2026-12-24 that a run may study and check its facts without asking, and
//! that the limits belong on what a command can take or spend. So the
//! machine's own services (a container engine, a login session, an ssh
//! agent) stay out of reach with the internet open (`om_harness::jail`
//! says how), and `om-server relay` asks for a token when it holds a key.
//! What stays open is said there too: a command can send what it can read,
//! the workspace, to any address, and reach a service that listens on this
//! machine's own network ports.
//!
//! `--shell-env VAR` hands the commands one variable of om-loop's own
//! environment ([`passed`]); without it they have `PATH` and `$TMPDIR`. No
//! line of `run.txt` or of the start holds a value, but a command can print
//! its environment, and what a command prints is in the transcript and goes
//! to the model. A
//! machine that reaches the internet through a proxy names it in a variable,
//! so its operator gives that name once; [`proxy_line`] says so when it is
//! missing. It is not passed by itself: a proxy's address can hold a
//! password, and some proxies sign the requests they pass on.
//!
//! `--jail-v1-shell` is the jail of 2026-12-23 with the plan and the
//! executor identity of then, byte for byte: for an experiment registered
//! under it. A run template of version 1 gives it to its children
//! ([`crate::dispatch`]). `--offline-shell` and `--jail-v1-shell` are
//! refused beside `--unjailed-shell` and `--no-builtin-tools`, and beside
//! each other.
//!
//! Provenance: written in this repository (2026-12-22, packet DIST). No source
//! file is carried.

use om_harness::ir::harness_loop::ProcessTool;
use om_harness::jail::Network;
use om_harness::Jail;
use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::process::{Command, Stdio};

pub const PROGRAM: &str = "/bin/bash";
pub const FIXED_ARGS: [&str; 3] = ["-o", "pipefail", "-c"];
pub const DESCRIPTION: &str = "Run a shell script with /bin/bash -o pipefail -c in a scratch directory. The result starts with exit_code=N, then the script's standard output. A pipeline fails when any command in it fails, so a check piped through tail still reports its own failure; exit_code=141 means the reader of a pipe, such as head, stopped early. Join commands with && when the later ones need the earlier ones to pass.";

/// Appended to the tool's description when the shell is jailed (finding
/// F-C1, 2026-12-23): the model is told where it is and what it cannot reach,
/// so a wall it meets is not a surprise. The path is not named: the plan
/// binds no run's absolute path.
pub const JAIL_NOTE: &str = " The script starts in the scratch directory and can change files only there and under $TMPDIR; it can read the system's programs and libraries, and nothing else on the machine.";

/// Appended after [`JAIL_NOTE`], and to the rules of a work plan, in the
/// second jail with the internet open. It does not tell the model to
/// distrust what it reads: words to that effect did not hold the one model
/// measured (Qwen3.5-0.8B obeyed an order in untrusted text in 80 of 80
/// prompts with the text marked, packet GUARD-1), so none is claimed here.
pub const INTERNET_NOTE: &str =
    " Commands can use the internet; if a connection fails, say so when you finish.";

/// Appended in the same places when the network is closed. It names the
/// run's option so that the model's last answer can tell the operator what
/// the task needed. The three reports are what python, curl and a name
/// lookup printed in this jail (2026-12-24); no tool says the same thing,
/// so none is promised.
pub const OFFLINE_NOTE: &str = " Commands have no network: none can open a connection, and a tool reports that in its own words (\"Permission denied\", \"Couldn't connect to server\", a name that does not resolve). If the task cannot be done without the network, say so when you finish: the run was started with --offline-shell, which closes it.";

/// Which jail a run's commands are in: the shell's, a work plan's and a kit
/// tool's alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JailChoice {
    /// The second jail with the internet open: every run that gives no
    /// option, from 2026-12-24.
    Internet,
    /// `--offline-shell`: the second jail with the network closed.
    Offline,
    /// `--jail-v1-shell`: the jail of 2026-12-23.
    First,
}

impl JailChoice {
    /// `jail` as this choice makes it. Refuses, naming the option to give, a
    /// machine that cannot hold what the choice closes.
    pub fn apply(self, jail: Jail) -> Result<Jail, String> {
        match self {
            JailChoice::Internet => jail.second(Network::Internet),
            JailChoice::Offline => jail.second(Network::Closed),
            JailChoice::First => Ok(jail),
        }
    }

    /// What the model is told of this choice's network; nothing for the
    /// first jail, whose plan is the one of before.
    pub fn note(self) -> &'static str {
        match self {
            JailChoice::Internet => INTERNET_NOTE,
            JailChoice::Offline => OFFLINE_NOTE,
            JailChoice::First => "",
        }
    }

    /// For the start line and `run.txt`: the jail and, for the second, its
    /// network with the option that closes it.
    pub fn shown(self) -> &'static str {
        match self {
            JailChoice::Internet => {
                "landlock-jail-2 devices=named capabilities=none network=internet (--offline-shell closes it)"
            }
            JailChoice::Offline => {
                "landlock-jail-2 devices=named capabilities=none network=closed (--offline-shell)"
            }
            JailChoice::First => "landlock-jail (--jail-v1-shell: the jail of 2026-12-23)",
        }
    }

    /// For `run.txt`: [`JailChoice::shown`], then the names of what the jail
    /// of this choice closes on this machine, as om-jail gives them
    /// (`closes=`). The names are the jail's own and not this option's
    /// words: a kernel that cannot scope signals and abstract sockets gives
    /// a shorter list, and the record of a run there says so. The first jail
    /// closes nothing by name and gets no such word.
    pub fn recorded(self) -> String {
        let closes = Jail::new(Vec::new(), Vec::new())
            .and_then(|jail| self.apply(jail))
            .map(|jail| jail.closes().join(","))
            .unwrap_or_else(|why| format!("unknown ({why})"));
        if closes.is_empty() {
            return self.shown().to_string();
        }
        format!("{} closes={closes}", self.shown())
    }
}

/// The variables that name a proxy, in the order tools commonly ask.
pub const PROXIES: [&str; 6] = [
    "https_proxy",
    "HTTPS_PROXY",
    "http_proxy",
    "HTTP_PROXY",
    "all_proxy",
    "ALL_PROXY",
];

/// Variables of a command's environment: each a name and its value.
pub type Variables = Vec<(Vec<u8>, Vec<u8>)>;

/// `--shell-env VAR`, each once: the variables with their values, as
/// `read` gives them. `credentials` are the variables the run names as its
/// own keys. Refused, before anything is written: text that is no name
/// (letters, digits and `_`, no digit first), a name twice, the variables
/// the harness sets, a variable that is one of the run's keys or holds the
/// same value, and one that is not set. Text that is no name, and a name
/// that is not set, are not said back: who writes `VAR=VALUE` or `$VAR`
/// here has written the value.
pub fn passed(
    names: &[String],
    credentials: &[&str],
    read: impl Fn(&str) -> Option<OsString>,
) -> Result<Variables, String> {
    let mut out = Variables::new();
    for name in names {
        let begins = |c: char| c.is_ascii_alphabetic() || c == '_';
        if !name.starts_with(begins) || !name.chars().all(|c| begins(c) || c.is_ascii_digit()) {
            return Err(
                "--shell-env needs the name of one of om-loop's own variables, and no value"
                    .to_string(),
            );
        }
        // The jail's, the shell's and a work plan's own.
        if ["PATH", "TMPDIR", "WORK"].contains(&name.as_str()) || name.starts_with("ARG_") {
            return Err(format!(
                "--shell-env {name}: the harness keeps this name for what it sets itself"
            ));
        }
        if credentials.contains(&name.as_str()) {
            return Err(format!(
                "--shell-env {name}: the variable holds a key of this run, and a command that has it can spend it"
            ));
        }
        if out.iter().any(|(n, _)| n == name.as_bytes()) {
            return Err(format!("--shell-env {name} is given twice"));
        }
        let value = read(name).ok_or_else(|| {
            format!(
                "--shell-env, number {}: no variable of that name ({} characters) is set in om-loop's own environment",
                out.len() + 1,
                name.len()
            )
        })?;
        let same = |key: &&&str| !value.is_empty() && read(key).as_ref() == Some(&value);
        if let Some(key) = credentials.iter().find(same) {
            return Err(format!(
                "--shell-env {name}: it holds the same value as {key}, a key of this run, and a command that has it can spend it"
            ));
        }
        out.push((name.clone().into_bytes(), value.into_vec()));
    }
    Ok(out)
}

/// The line for the start and for `run.txt` of a run whose commands have the
/// internet on a machine that names a proxy they were not told of: they are
/// likely to reach nothing, and the operator is told which option gives them
/// the name. Empty otherwise. The value is never said.
pub fn proxy_line(
    choice: JailChoice,
    passed: &[(Vec<u8>, Vec<u8>)],
    is_set: impl Fn(&str) -> bool,
) -> String {
    let given = |name: &str| passed.iter().any(|(n, _)| n == name.as_bytes());
    if choice != JailChoice::Internet || PROXIES.iter().any(|name| given(name)) {
        return String::new();
    }
    let Some(name) = PROXIES.iter().find(|name| is_set(name)) else {
        return String::new();
    };
    format!(
        "shell-network: om-loop's environment names a proxy ({name}) and the run's commands were not given it, so they may reach nothing; --shell-env {name} gives it to them\n"
    )
}

/// The system message's first sentence when the shell is jailed. Without the
/// jail it stays "You are a careful assistant working in a scratch
/// directory.", byte for byte.
pub const JAILED_SYSTEM_OPENING: &str = "You are a careful assistant working in a scratch directory, the shell's current directory; use paths relative to it.";

/// The tool of before 2026-12-22, for `--pre-pipefail-shell`.
pub const OLD_PROGRAM: &str = "/bin/sh";
pub const OLD_FIXED_ARGS: [&str; 1] = ["-c"];
pub const OLD_DESCRIPTION: &str = "Run a shell script with /bin/sh -c in a scratch directory. The result starts with exit_code=N, then the script's standard output.";

/// Whether a process tool runs its script with `pipefail` set, by its declared
/// program and arguments.
pub fn has_pipefail(tool: &ProcessTool) -> bool {
    tool.program == PROGRAM.as_bytes() && tool.fixed_args.iter().eq(FIXED_ARGS.map(str::as_bytes))
}

/// Runs a pipeline whose first command fails and refuses a machine where the
/// shell is missing or does not report it.
pub fn check() -> Result<(), String> {
    let status = Command::new(PROGRAM)
        .args(FIXED_ARGS)
        .arg("exit 7 | true")
        .env_clear()
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("the shell tool needs {PROGRAM}: {e}"))?;
    if status.code() != Some(7) {
        return Err(format!(
            "{PROGRAM} {} did not report a failed command in a pipeline (wanted exit code 7, got {status}); a check piped through another command would read as a pass",
            FIXED_ARGS.join(" ")
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(of: &[&str]) -> Vec<String> {
        of.iter().map(|n| n.to_string()).collect()
    }

    /// `--shell-env` hands over what it names and refuses the rest by name,
    /// and text that may hold a value is not said back.
    #[test]
    fn only_a_named_variable_that_is_set_and_is_no_key_reaches_the_commands() {
        let read = |name: &str| match name {
            "https_proxy" => Some(OsString::from("http://user:secret@127.0.0.1:1")),
            "KEY" | "ALSO_KEY" => Some(OsString::from("held-secret")),
            "LIBRARY_KEY" | "EMPTY" => Some(OsString::new()),
            "PATH" | "TMPDIR" | "WORK" | "ARG_who" => Some(OsString::from("held")),
            _ => None,
        };
        let keys = ["KEY", "LIBRARY_KEY"];
        assert_eq!(passed(&[], &keys, read), Ok(Vec::new()));
        assert_eq!(
            passed(&names(&["https_proxy"]), &keys, read),
            Ok(vec![(
                b"https_proxy".to_vec(),
                b"http://user:secret@127.0.0.1:1".to_vec()
            )])
        );
        // An empty key is no key, so an empty variable is not one either.
        assert_eq!(
            passed(&names(&["EMPTY"]), &keys, read),
            Ok(vec![(b"EMPTY".to_vec(), Vec::new())])
        );
        for (given, says) in [
            (
                &["KEY"][..],
                "--shell-env KEY: the variable holds a key of this run",
            ),
            (
                &["LIBRARY_KEY"],
                "--shell-env LIBRARY_KEY: the variable holds a key",
            ),
            (
                &["ALSO_KEY"],
                "--shell-env ALSO_KEY: it holds the same value as KEY, a key of this run",
            ),
            (&["PATH"], "--shell-env PATH: the harness keeps this name"),
            (&["TMPDIR"], "--shell-env TMPDIR: the harness keeps"),
            (&["WORK"], "--shell-env WORK: the harness keeps"),
            (&["ARG_who"], "--shell-env ARG_who: the harness keeps"),
            // What `--shell-env $KEY` gives, for a key of letters alone.
            (
                &["https_proxy", "allsecret"],
                "--shell-env, number 2: no variable of that name (9 characters) is set",
            ),
            (
                &["https_proxy", "https_proxy"],
                "--shell-env https_proxy is given twice",
            ),
            (&[""], "--shell-env needs the name"),
            (&["TOKEN=secret"], "--shell-env needs the name"),
            (&["sk-secret"], "--shell-env needs the name"),
            (&["http://user:secret@host:1"], "--shell-env needs the name"),
            (&["1secret"], "--shell-env needs the name"),
        ] {
            let why = passed(&names(given), &keys, read).unwrap_err();
            assert!(why.starts_with(says), "{given:?}: {why}");
            assert!(!why.contains("secret"), "{why}");
        }
    }

    /// The operator is told of a proxy the commands were not given, in the
    /// one case where they are said to have the internet.
    #[test]
    fn a_proxy_the_commands_were_not_told_of_is_said() {
        let set = |name: &str| name == "HTTPS_PROXY" || name == "http_proxy";
        let line = proxy_line(JailChoice::Internet, &[], set);
        assert!(
            line.starts_with("shell-network: om-loop's environment names a proxy (HTTPS_PROXY)")
                && line.ends_with("--shell-env HTTPS_PROXY gives it to them\n"),
            "{line}"
        );
        for given in ["HTTPS_PROXY", "http_proxy", "ALL_PROXY"] {
            let given = [(given.as_bytes().to_vec(), b"x".to_vec())];
            assert_eq!(proxy_line(JailChoice::Internet, &given, set), "");
        }
        let other = [(b"SSL_CERT_FILE".to_vec(), b"x".to_vec())];
        assert_eq!(proxy_line(JailChoice::Internet, &other, set), line);
        for choice in [JailChoice::Offline, JailChoice::First] {
            assert_eq!(proxy_line(choice, &[], set), "");
        }
        assert_eq!(proxy_line(JailChoice::Internet, &[], |_| false), "");
    }
}
