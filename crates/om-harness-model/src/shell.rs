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
//! # The jail (findings F-C1 and H-7; one jail for each system 2026-12-25)
//!
//! `om-loop` runs this tool's commands, those of a work plan and those of a
//! kit tool in the jail of om-jail that the machine has: Landlock and
//! seccomp on Linux, a rented GPU machine included, and Seatbelt on macOS.
//! It takes no virtual machine and no image. The commands can change files
//! only in `DIR/work` and `DIR/shell-tmp` (`$TMPDIR`), read the system
//! directories, and reach no other file, no device but the named ones and,
//! of the network, the internet only. The system message
//! ([`JAILED_SYSTEM_OPENING`]) and the description ([`JAIL_NOTE`]) say so. A
//! machine where the jail cannot be made is refused at start.
//!
//! `--shell-read PATH` and `--shell-write PATH` (each repeatable, absolute)
//! grant more, e.g. a toolchain. What a granted folder holds that other
//! programs run or obey, a project's `.git` first, a Mac's jail keeps
//! read-only and Landlock cannot ([`control_line`]). `--offline-shell`
//! closes the network too. `--shell-gpu` adds this machine's NVIDIA GPUs,
//! by name ([`JailChoice`]); without it a command cannot start CUDA.
//! `--unjailed-shell` runs with no jail, with a system message and
//! description that name none; it is refused beside the options that shape
//! a jail, and all of them are refused beside `--no-builtin-tools`. The
//! jail covers these commands and no other part of a run: the gate's
//! command and the MCP server have none, and the model's requests go to its
//! endpoint. The start line and `run.txt` name the option.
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
//! Provenance: written in this repository (2026-12-22, packet DIST). No source
//! file is carried.

use om_harness::ir::harness_loop::ProcessTool;
use om_harness::jail::{Network, CONTROL_NAMES, KEEPS_CONTROL_FILES};
use om_harness::Jail;
use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const PROGRAM: &str = "/bin/bash";
pub const FIXED_ARGS: [&str; 3] = ["-o", "pipefail", "-c"];
pub const DESCRIPTION: &str = "Run a shell script with /bin/bash -o pipefail -c in a scratch directory. The result starts with exit_code=N, then the script's standard output. A pipeline fails when any command in it fails, so a check piped through tail still reports its own failure; exit_code=141 means the reader of a pipe, such as head, stopped early. Join commands with && when the later ones need the earlier ones to pass.";

/// Appended to the tool's description when the shell is jailed (finding
/// F-C1, 2026-12-23): the model is told where it is and what it cannot reach,
/// so a wall it meets is not a surprise. The path is not named: the plan
/// binds no run's absolute path.
pub const JAIL_NOTE: &str = " The script starts in the scratch directory and can change files only there and under $TMPDIR; it can read the system's programs and libraries, and nothing else on the machine.";

/// Appended after [`JAIL_NOTE`], and to the rules of a work plan, with the
/// internet open. It does not tell the model to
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

/// Appended after the network's note when the commands have the GPU.
pub const GPU_NOTE: &str = " Commands can use this machine's NVIDIA GPU.";

/// What the jail of a run's commands leaves open: the shell's, a work
/// plan's and a kit tool's alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JailChoice {
    /// The internet, unless `--offline-shell` closes the network.
    pub network: Network,
    /// `--shell-gpu`: the machine's NVIDIA GPUs.
    pub gpu: bool,
}

impl JailChoice {
    /// The jail of this choice, which grants `read` and `write` beyond the
    /// workspace ([`also`]). Refuses, naming the option to give, a machine
    /// that cannot hold it.
    pub fn jail(self, read: Vec<PathBuf>, write: Vec<PathBuf>) -> Result<Jail, String> {
        let jail = also(
            Jail::new(Vec::new(), Vec::new(), self.network)?,
            read,
            write,
        )?;
        match self.gpu {
            true => jail.with_gpu(),
            false => Ok(jail),
        }
    }

    /// What the model is told of this choice.
    pub fn note(self) -> String {
        let network = match self.network {
            Network::Internet => INTERNET_NOTE,
            Network::Closed => OFFLINE_NOTE,
        };
        format!("{network}{}", if self.gpu { GPU_NOTE } else { "" })
    }

    /// For the start line and `run.txt`: this system's jail, its network
    /// with the option that closes it, and the GPU where it was asked for.
    pub fn shown(self) -> String {
        let jail = match (cfg!(target_os = "macos"), self.gpu) {
            (true, _) => "seatbelt-jail",
            (false, false) => "landlock-jail-2 devices=named capabilities=none",
            (false, true) => "landlock-jail-2 devices=named,nvidia (--shell-gpu) capabilities=none",
        };
        let network = match self.network {
            Network::Internet => "network=internet (--offline-shell closes it)",
            Network::Closed => "network=closed (--offline-shell)",
        };
        format!("{jail} {network}")
    }

    /// For `run.txt`: [`JailChoice::shown`], then the names of what the jail
    /// of this choice closes on this machine, as om-jail gives them
    /// (`closes=`), and what was granted for the GPU (`gpu=`). The names are the
    /// jail's own and not this option's words: a kernel that cannot scope
    /// signals and abstract sockets gives a shorter list, and the record of
    /// a run there says so.
    pub fn recorded(self) -> String {
        let shown = self.shown();
        match self.jail(Vec::new(), Vec::new()) {
            Err(why) => format!("{shown} closes=unknown ({why})"),
            Ok(jail) => {
                let gpu: Vec<_> = jail.gpu().iter().map(|f| f.to_string_lossy()).collect();
                let gpu = match gpu.is_empty() {
                    true => String::new(),
                    false => format!(" gpu={}", gpu.join(",")),
                };
                format!("{shown} closes={}{gpu}", jail.closes().join(","))
            }
        }
    }
}

/// `jail` with `read` and `write` granted too. On a system whose jail can,
/// the control files of what may be written are kept ([`control_line`]).
pub fn also(jail: Jail, read: Vec<PathBuf>, write: Vec<PathBuf>) -> Result<Jail, String> {
    let jail = jail.also(read, write)?;
    match KEEPS_CONTROL_FILES && jail.write().len() != 0 {
        true => jail.keep_control_files(false),
        false => Ok(jail),
    }
}

/// How the line of `run.txt` begins that says where the operator's paths led
/// when the run was given them (audit JAI-1, 2026-12-26). A run holds its
/// paths from its start, but a run started later follows the same names
/// anew, after the commands of the first may have put links there. So
/// whoever starts one after another says where they led at first, and a run
/// they lead elsewhere for refuses to start ([`same_lead`]).
pub const LEAD: &str = "shell-grants-lead: ";

/// Set for the runs of a dispatch, an arms run and a trial: their [`LEAD`]
/// line, as the command found it before its first run.
pub const LEAD_VAR: &str = "OM_LOOP_SHELL_GRANTS_LEAD";

fn lead(leads: [Vec<&Path>; 2]) -> String {
    if leads.iter().all(Vec::is_empty) {
        return String::new();
    }
    let [read, write] = leads;
    format!("{LEAD}read={read:?} write={write:?} (where those paths led when the run began, which is what every command had)\n")
}

/// The [`LEAD`] line of a run whose commands are given `grants`. Empty when
/// the operator gave no path.
pub fn lead_line(grants: &Jail) -> String {
    lead(grants.leads())
}

/// The [`LEAD`] line of a run with the options `args`, were it started now.
pub fn lead_of(args: &[String]) -> Result<String, String> {
    let of = |flag: &str| {
        args.windows(2)
            .filter(|w| w[0] == flag)
            .map(|w| std::fs::canonicalize(&w[1]).map_err(|e| format!("{flag} {}: {e}", w[1])))
            .collect::<Result<Vec<PathBuf>, String>>()
    };
    let (read, write) = (of("--shell-read")?, of("--shell-write")?);
    // As the line of a jail, which has the same paths by the same names.
    Ok(lead(
        [&read, &write].map(|of| of.iter().map(PathBuf::as_path).collect()),
    ))
}

/// Refuses paths that lead elsewhere than `was`, the line of a run or a
/// command before this one.
pub fn same_lead(was: &str, now: &str) -> Result<(), String> {
    match was.trim_end() == now.trim_end() {
        true => Ok(()),
        false => Err(format!(
            "a path of --shell-read or --shell-write does not lead where it led before, so a command may have put something else at its name; then: {:?}, now: {:?}",
            was.trim_end(),
            now.trim_end()
        )),
    }
}

/// The line for the start and for `run.txt` of a run whose commands may
/// write in folders the run did not make: whether the jail keeps the files
/// there that other programs run or obey ([`CONTROL_NAMES`]). Empty without
/// such a folder.
pub fn control_line(write: &[PathBuf]) -> String {
    let names = CONTROL_NAMES.join(", ");
    match (write.is_empty(), KEEPS_CONTROL_FILES) {
        (true, _) => String::new(),
        (false, true) => format!(
            "control-files: kept (in what --shell-write names a command reads {names} and changes none, unless the option names it itself)\n"
        ),
        (false, false) => format!(
            "control-files: open (this system's jail cannot hold back {names} in what --shell-write names; look at them before git, an editor or an agent outside the jail does)\n"
        ),
    }
}

/// The line for `run.txt` of a run with `--work-dir` (packet ACP-1):
/// whether the jail keeps the control files of that folder ([`CONTROL_NAMES`])
/// from the run's commands. Where it cannot, `om-loop acp` names a change to
/// them after each prompt. `jailed` is false when the commands have no jail
/// (`--unjailed-shell`): then nothing is kept, whatever the system can do.
pub fn work_control_line(jailed: bool) -> String {
    let names = CONTROL_NAMES.join(", ");
    if !jailed {
        return format!(
            "work-control-files: none (no jail: the commands can change {names} in --work-dir like any file)\n"
        );
    }
    match KEEPS_CONTROL_FILES {
        true => format!(
            "work-control-files: kept (in --work-dir a command reads {names} and changes none)\n"
        ),
        false => format!(
            "work-control-files: open (this system's jail cannot hold back {names} in --work-dir; om-loop acp names a change to them after each prompt)\n"
        ),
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
    if choice.network != Network::Internet || PROXIES.iter().any(|name| given(name)) {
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

/// The opening under `--work-dir` (packet ACP-1): the shell's directory is
/// the person's own project, not a scratch directory, and the model is told
/// so.
pub const PROJECT_SYSTEM_OPENING: &str = "You are a careful assistant working in the user's own project, the shell's current directory; use paths relative to it, and change only what the task needs.";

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
        let of = |network| JailChoice {
            network,
            gpu: false,
        };
        let open = of(Network::Internet);
        let line = proxy_line(open, &[], set);
        assert!(
            line.starts_with("shell-network: om-loop's environment names a proxy (HTTPS_PROXY)")
                && line.ends_with("--shell-env HTTPS_PROXY gives it to them\n"),
            "{line}"
        );
        for given in ["HTTPS_PROXY", "http_proxy", "ALL_PROXY"] {
            let given = [(given.as_bytes().to_vec(), b"x".to_vec())];
            assert_eq!(proxy_line(open, &given, set), "");
        }
        let other = [(b"SSL_CERT_FILE".to_vec(), b"x".to_vec())];
        assert_eq!(proxy_line(open, &other, set), line);
        assert_eq!(proxy_line(of(Network::Closed), &[], set), "");
        assert_eq!(proxy_line(open, &[], |_| false), "");
    }

    /// The words of `run.txt` for a jail with no GPU are those of the runs
    /// recorded since 2026-12-24, byte for byte, and the GPU is said to the
    /// operator and to the model where it was given and nowhere else.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_words_of_a_choice_are_its_own() {
        for (network, shown, note) in [
            (
                Network::Internet,
                "landlock-jail-2 devices=named capabilities=none network=internet (--offline-shell closes it)",
                INTERNET_NOTE,
            ),
            (
                Network::Closed,
                "landlock-jail-2 devices=named capabilities=none network=closed (--offline-shell)",
                OFFLINE_NOTE,
            ),
        ] {
            let plain = JailChoice {
                network,
                gpu: false,
            };
            assert_eq!(plain.shown(), shown);
            assert_eq!(plain.note(), note);
            let recorded = plain.recorded();
            let closes = recorded.strip_prefix(shown).unwrap();
            assert!(
                closes.starts_with(" closes=om-jail-devices-closed-v1,"),
                "{recorded}"
            );
            assert!(!recorded.contains("gpu="), "{recorded}");
            let with = JailChoice { network, gpu: true };
            assert!(with.shown().contains("devices=named,nvidia (--shell-gpu)"));
            assert_eq!(with.note(), format!("{note}{GPU_NOTE}"));
            // The option reaches the jail: its files where this machine has a
            // GPU, and a refusal that names the GPU where it has none.
            let jail = |choice: JailChoice| choice.jail(Vec::new(), Vec::new());
            assert!(jail(plain).unwrap().gpu().is_empty());
            match jail(with) {
                Ok(jail) => assert!(!jail.gpu().is_empty()),
                Err(why) => assert!(why.contains("the GPU was asked for"), "{why}"),
            }
        }
    }
}
