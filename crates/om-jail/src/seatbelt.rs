//! The text of the jail on macOS: a Seatbelt profile that closes everything
//! and then allows what a run's commands need, and the parameters that fill
//! in the run's paths. Text only, so it is built and tested on every machine
//! the tests run on; `macos.rs` hands it to the system.
//!
//! How a profile is read: `(deny default)` refuses the operations, but not
//! all of them. WebKit's and Firefox's profiles say of `process-info*`, and
//! Firefox's of `nvram*`, `iokit-get-properties` and `file-map-executable`,
//! that it does not reach them, so the first three are refused by name. The
//! fourth is left: a file has to be opened for reading before it is mapped.
//! Then each `(allow OPERATION FILTER...)` opens an operation where a filter
//! fits, and the last line that fits decides. A path is given as
//! `(param "NAME")`, whose value is passed beside the text and never read as
//! part of it, so no path can add a rule. The kernel compares paths as it
//! names them itself, with links followed: the caller passes them so.
//!
//! What is open, beside what [`Jail`](super::Jail) grants:
//! - starting programs, only from the paths that may be read;
//! - the names, sizes and modes of files anywhere, not what they hold and
//!   not what is in a directory (the root directory's own names but
//!   excepted). The Linux jail does not hold these either;
//! - signals and process details within the jail. Another process's
//!   arguments and environment are not among the system values a command may
//!   ask for;
//! - semaphores by name (POSIX), which Python's process pools need. One that
//!   another program of the user made can be taken or removed by a command
//!   that knows its name;
//! - Homebrew's whole folder but its `var`, where its services keep their
//!   data. Its `etc` is read, and so is a password a service keeps there;
//! - `/dev/null`, `/dev/zero`, `/dev/random`, `/dev/urandom` and the
//!   command's own open files, no terminal;
//! - one service, which turns user ids into names;
//! - with the internet open: IP sockets of every address, the resolver's
//!   socket, and the services that check a certificate and tell the
//!   network's settings. No other Unix socket by name (a container engine,
//!   an ssh agent) and not the keychain.
//!
//! Everything else is closed by the first rule: another application by Apple
//! events, the window server, the clipboard, the GPU, preferences, a
//! terminal. So is an operation a later macOS adds, unless that system too
//! leaves it out of the first rule.
//!
//! Of a folder whose control files are kept, `regex-quote` puts the path
//! into a pattern as it is, as Firefox's SandboxPolicyContent.h does with the
//! home folder's.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried. The operations and filters are ones that published profiles for
//! current macOS use: OpenAI's description of the Codex sandbox
//! (openai.com/index/inside-the-codex-sandbox, 2026-11-18) and the profiles
//! derived from it in the crate zerobox-sandboxing 0.3.0 (the list of system
//! values began as the one there: less what names a user's processes, and
//! with every value about the hardware where it names some), the crate
//! birdcage 0.8.1, and the owner's own profile of 2026-11-17
//! (SemDag-IR-BM25, Tools/seatbelt/no_network.sb, tested on macOS 27.0.1).
//! Read on 2026-12-25 for single rules: WebKit's com.apple.WebProcess.sb.in
//! and Firefox's SandboxPolicyContent.h and SandboxPolicyUtility.h (what the
//! first rule does not reach), Codex's seatbelt_base_policy.sbpl
//! (`kern.sysv.semmns`), and two reports of what a jailed tool lacked:
//! mschulkind-oss/yolo-jail pull request 61 (Xcode's licence record) and
//! anthropics/claude-code issue 116328 (the `sysctl.` names).

use super::{Network, CONTROL_NAMES};
use std::ffi::OsString;
use std::path::PathBuf;

/// The directories every jail lets a command read, list and execute: the
/// programs, their libraries, the system's configuration and the developer
/// tools. Not the whole of `/System`: the user's files are under it a
/// second time (`/System/Volumes/Data`).
pub const SYSTEM_READ: &[&str] = &[
    "/usr",
    "/bin",
    "/sbin",
    "/private/etc",
    "/System/Library",
    "/System/iOSSupport",
    "/System/Cryptexes",
    "/System/Volumes/Preboot/Cryptexes",
    "/Library/Apple",
    "/Library/Developer",
    "/Library/Frameworks",
    "/Library/Java",
    "/Applications/Xcode.app",
    "/opt/homebrew",
    "/private/var/db/timezone",
    "/private/var/db/DarwinDirectory/local/recordStore.data",
    "/private/var/db/xcode_select_link",
    "/private/var/select",
];

/// The device files a jail grants for reading and writing.
pub const DEVICE_FILES: &[&str] = &["/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"];

/// What every profile starts with.
const BASE: &[&str] = &[
    "(version 1)",
    "(deny default)",
    // The operations the first rule does not reach (module text).
    "(deny process-info*)",
    "(deny nvram*)",
    "(deny iokit-get-properties)",
    "(allow process-fork)",
    "(allow signal (target same-sandbox))",
    "(allow process-info* (target same-sandbox))",
    // `stat` and `access` of any path, as under Landlock.
    "(allow file-read-metadata file-test-existence)",
    // Programs open the root directory to find where they are.
    r#"(allow file-read* (literal "/"))"#,
    // With Xcode selected, `git`, `python3`, `cc` and `make` in /usr/bin
    // first look here whether its licence was accepted, and end with 69
    // when they cannot.
    r#"(allow file-read* (literal "/Library/Preferences/com.apple.dt.Xcode.plist"))"#,
    r#"(allow file-read* file-write-data (subpath "/dev/fd"))"#,
    // The C library asks this service for a user's name and home.
    r#"(allow mach-lookup (global-name "com.apple.system.opendirectoryd.libinfo"))"#,
    // The locks of Python's process pools.
    "(allow ipc-posix-sem)",
];

/// The system values a command may ask for, by whole name and by the start
/// of one: the machine's processor and memory, the system's version and
/// limits. `kern.procargs2`, by which one process of a user reads another's
/// arguments and environment, is not here, nor is any list of processes.
const VALUES: &[&str] = &[
    "kern.argmax",
    "kern.hostname",
    "kern.maxfilesperproc",
    "kern.maxproc",
    "kern.osproductversion",
    "kern.osrelease",
    "kern.ostype",
    "kern.osvariant_status",
    "kern.osversion",
    "kern.secure_kernel",
    // How many semaphores there may be: Python's ProcessPoolExecutor asks.
    "kern.sysv.semmns",
    "kern.usrstack64",
    "kern.version",
    "vm.loadavg",
];
/// `sysctl.` is how a value's name is turned into its number and its form,
/// which the program `sysctl` asks before the value itself.
const VALUE_STARTS: &[&str] = &["hw.", "machdep.cpu.", "sysctl."];

/// Under the system directories, and not the system's: the data of the
/// services Homebrew runs (its folder is /usr/local on an Intel Mac).
const NOT_READ: &[&str] = &["/opt/homebrew/var", "/usr/local/var"];

/// What the open network adds. An address is not looked at: Seatbelt knows
/// only `localhost` and any.
const INTERNET: &[&str] = &[
    r#"(allow network-outbound (remote ip "*:*"))"#,
    r#"(allow network-bind (local ip "*:*"))"#,
    r#"(allow network-inbound (local ip "*:*"))"#,
    // Names are resolved by a service that listens on this one Unix socket.
    "(allow system-socket (socket-domain AF_UNIX))",
    r#"(allow network-outbound (remote unix-socket (path-literal "/private/var/run/mDNSResponder")))"#,
    r#"(allow file-read* (literal "/private/var/run/resolv.conf"))"#,
    // The kernel's own socket the network library asks for the routes.
    "(allow system-socket (require-all (socket-domain AF_SYSTEM) (socket-protocol 2)))",
    r#"(allow sysctl-read (sysctl-name-prefix "net.routetable"))"#,
    // Whether a certificate is trusted, and the network's settings.
    r#"(allow mach-lookup (global-name "com.apple.trustd") (global-name "com.apple.trustd.agent") (global-name "com.apple.SystemConfiguration.configd") (global-name "com.apple.SystemConfiguration.DNSConfiguration"))"#,
];

/// A profile and the values of its parameters, in the order the text names
/// them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub text: String,
    pub params: Vec<(String, PathBuf)>,
}

impl Profile {
    /// The parameters as `sandbox-exec` takes them.
    pub fn definitions(&self) -> impl Iterator<Item = OsString> + '_ {
        self.params.iter().map(|(name, path)| {
            let mut definition = OsString::from(format!("-D{name}="));
            definition.push(path);
            definition
        })
    }
}

/// What a command may do with a file it reads: use it as a library and run
/// it as well, as the Linux jail's read grant lets it.
const READ: &str = "file-read* file-map-executable process-exec*";

/// What follows a folder's own path in the path of one of its control files:
/// [`CONTROL_NAMES`] at any depth, in any case, since a Mac's volume usually
/// takes `.GIT` for `.git`.
fn control_files() -> String {
    let either = |c: char| match c.is_ascii_alphabetic() {
        true => format!("[{c}{}]", c.to_ascii_uppercase()),
        false => format!("[{c}]"),
    };
    let names = CONTROL_NAMES.map(|name| name.chars().map(either).collect::<String>());
    format!("/(.*/)?({})(/|$)", names.join("|"))
}

/// The profile that grants `full` (every right on files), `kept` (the same,
/// but its control files are only read) and `read` (read, list and execute)
/// beside the system directories, with the sockets of `network`. Every path
/// is as the kernel names it.
pub fn profile(full: &[PathBuf], kept: &[PathBuf], read: &[PathBuf], network: Network) -> Profile {
    let mut lines: Vec<String> = BASE.iter().map(|line| line.to_string()).collect();
    let quoted = |filter: &str, names: &[&str]| -> String {
        names
            .iter()
            .map(|name| format!(" ({filter} \"{name}\")"))
            .collect()
    };
    lines.push(format!(
        "(allow file-read* file-write-data{})",
        quoted("literal", DEVICE_FILES)
    ));
    lines.push(format!(
        "(allow sysctl-read{}{})",
        quoted("sysctl-name", VALUES),
        quoted("sysctl-name-prefix", VALUE_STARTS)
    ));
    lines.push(format!("(allow {READ}{})", quoted("subpath", SYSTEM_READ)));
    // Before the run's own paths, so a grant inside one of these holds.
    lines.push(format!(
        "(deny file-read-data{})",
        quoted("subpath", NOT_READ)
    ));
    let mut params = Vec::new();
    for (kind, operations, paths) in [
        ("FULL", format!("{READ} file-write*"), full),
        ("KEPT", READ.to_string(), kept),
        ("READ", READ.to_string(), read),
    ] {
        for (at, path) in paths.iter().enumerate() {
            let name = format!("{kind}_{at}");
            lines.push(format!("(allow {operations} (subpath (param \"{name}\")))"));
            params.push((name, path.clone()));
        }
    }
    // Allowed but for the control files, and not refused after: so a grant
    // of one of them by its own path holds, in whatever order they stand.
    let control = control_files();
    for at in 0..kept.len() {
        let folder = format!("(param \"KEPT_{at}\")");
        lines.push(format!(
            "(allow file-write* (require-all (subpath {folder}) (require-not (regex (string-append \"^\" (regex-quote {folder}) \"{control}\")))))"
        ));
        // Moved into another grant, the folder's files would have paths that
        // no rule names.
        lines.push(format!("(deny file-write-unlink (literal {folder}))"));
    }
    if network == Network::Internet {
        lines.extend(INTERNET.iter().map(|line| line.to_string()));
    }
    lines.push(String::new());
    Profile {
        text: lines.join("\n"),
        params,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(network: Network) -> Profile {
        profile(
            &["/private/w (1)\")", "/t"].map(PathBuf::from),
            &[],
            &[PathBuf::from("/r")],
            network,
        )
    }

    /// With a folder whose control files are kept.
    fn keeping() -> Profile {
        profile(&[], &[PathBuf::from("/p.q (1)")], &[], Network::Closed)
    }

    /// FNV-1a, 64 bits: enough to notice an edit.
    fn mark(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// An executor's identity binds the profile by its name
    /// ([`super::super::SEATBELT`] and the network's), so a rule that
    /// changes needs a new name: this fails on any edit of the text.
    #[test]
    fn a_changed_rule_needs_a_new_name() {
        for (network, name, expected) in [
            (
                Network::Closed,
                crate::SEATBELT_OFFLINE,
                13_487_572_712_816_496_251,
            ),
            (
                Network::Internet,
                crate::SEATBELT_INTERNET,
                17_677_777_176_281_894_013,
            ),
        ] {
            assert_eq!(
                mark(&sample(network).text),
                expected,
                "the profile changed; give {} or {name} a new name and put its mark here",
                crate::SEATBELT
            );
        }
        let kept = crate::CONTROL_FILES_KEPT;
        let mark = mark(&keeping().text);
        assert_eq!(
            mark, 744_927_188_911_091_317,
            "the rule changed; give {kept} and its sister new names"
        );
    }

    /// The rule for the control files, read by `grep -E`: which paths of a
    /// granted folder a command may not change.
    #[test]
    fn the_control_files_are_kept_at_any_depth_and_in_any_case() {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let kept = [
            "/.git",
            "/.GIT/hooks/x",
            "/a/b/.git",
            "/a/.vscode/tasks.json",
        ];
        let kept = [
            &kept[..],
            &[
                "/.zed/a b",
                "/.mcp.json",
                "/.Claude/x",
                "/.codex",
                "/.agents/",
            ],
        ];
        let open = [
            "",
            "/",
            "/a.git",
            "/.gitignore",
            "/.github/x",
            "/xgit/y",
            "/git",
            "/.zedx",
        ];
        let open = [&open[..], &["/a/mcp.json", "/.mcp.json5", "/src/.git-keep"]];
        // A folder that lies in one so named itself: only what follows counts.
        for folder in ["/p", "/h/.claude/worktrees/w"] {
            let mut grep = Command::new("grep")
                .args(["-E", &format!("^{folder}{}", control_files())])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let lines = |of: [&[&str]; 2]| -> String {
                of.concat()
                    .iter()
                    .map(|p| format!("{folder}{p}\n"))
                    .collect()
            };
            let asked = lines(open) + &lines(kept);
            grep.stdin
                .take()
                .unwrap()
                .write_all(asked.as_bytes())
                .unwrap();
            let said = grep.wait_with_output().unwrap().stdout;
            assert_eq!(String::from_utf8(said).unwrap(), lines(kept));
        }
    }

    /// A kept folder's files are written by one rule only, which leaves the
    /// control files out; its path is asked for and never text.
    #[test]
    fn a_kept_folder_is_written_by_one_rule_that_leaves_its_control_files_out() {
        let made = keeping();
        assert_eq!(
            made.params,
            [("KEPT_0".to_string(), PathBuf::from("/p.q (1)"))]
        );
        assert!(!made.text.contains("p.q"), "{}", made.text);
        let rules: Vec<&str> = made.text.lines().filter(|l| l.contains("KEPT_0")).collect();
        let written = concat!(
            r#"(allow file-write* (require-all (subpath (param "KEPT_0")) (require-not "#,
            r#"(regex (string-append "^" (regex-quote (param "KEPT_0")) "PATTERN")))))"#
        );
        assert_eq!(
            rules,
            [
                format!(r#"(allow {READ} (subpath (param "KEPT_0")))"#).as_str(),
                &written.replace("PATTERN", &control_files()),
                r#"(deny file-write-unlink (literal (param "KEPT_0")))"#,
            ]
        );
        assert_eq!(made.text.matches("file-write*").count(), 1);
    }

    /// No path is in the text, so none can add a rule to it.
    #[test]
    fn a_path_is_a_parameter_and_never_text() {
        let made = sample(Network::Internet);
        assert!(!made.text.contains("w (1)"), "{}", made.text);
        let definitions: Vec<_> = made.definitions().collect();
        assert_eq!(
            definitions,
            ["-DFULL_0=/private/w (1)\")", "-DFULL_1=/t", "-DREAD_0=/r"].map(OsString::from)
        );
        for (name, _) in &made.params {
            let asked = format!("(param \"{name}\")");
            assert_eq!(made.text.matches(&asked).count(), 1, "{name}");
        }
        assert_eq!(made.text.matches("(param ").count(), made.params.len());
    }

    /// Closed first, and every rule after it only allows, but for the one
    /// that takes back what lies under a system directory and is not the
    /// system's, which comes before the run's own paths. The parentheses
    /// close on each line, outside of quotes.
    #[test]
    fn every_line_is_one_whole_rule_and_the_first_closes_everything() {
        for (text, moves) in [
            (sample(Network::Closed).text, 0),
            (sample(Network::Internet).text, 0),
            (keeping().text, 1),
        ] {
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(
                lines[..5],
                [
                    "(version 1)",
                    "(deny default)",
                    "(deny process-info*)",
                    "(deny nvram*)",
                    "(deny iokit-get-properties)",
                ]
            );
            for line in &lines {
                let (mut depth, mut in_quotes) = (0i32, false);
                for (at, c) in line.char_indices() {
                    match c {
                        '"' => in_quotes = !in_quotes,
                        '(' if !in_quotes => depth += 1,
                        ')' if !in_quotes => depth -= 1,
                        _ => {}
                    }
                    assert!(depth > 0 || at + 1 == line.len(), "{line}");
                }
                assert!(depth == 0 && !in_quotes, "{line}");
            }
            let denied: Vec<usize> = (5..lines.len())
                .filter(|at| !lines[*at].starts_with("(allow "))
                .collect();
            // The last keeps a folder whose control files are kept in its place.
            assert_eq!(denied.len(), 1 + moves, "{text}");
            let taken_back = denied[0];
            assert_eq!(
                lines[taken_back],
                r#"(deny file-read-data (subpath "/opt/homebrew/var") (subpath "/usr/local/var"))"#
            );
            let first_grant = lines.iter().position(|l| l.contains("(param ")).unwrap();
            assert!(taken_back < first_grant, "{text}");
        }
    }

    /// What the text must not hold: a write or a run where only the run's
    /// own paths may have it, a socket in the closed network, and the ways
    /// out that the module text says are closed.
    #[test]
    fn only_the_runs_paths_are_written_and_only_the_open_network_has_sockets() {
        for network in [Network::Closed, Network::Internet] {
            let text = sample(network).text;
            for line in text.lines() {
                if line.contains("file-write*") {
                    assert!(line.contains("(param \"FULL_"), "{line}");
                }
                if line.contains("process-exec") {
                    assert!(line.contains("(subpath "), "{line}");
                }
                if line.contains("network-") || line.contains("system-socket") {
                    assert_eq!(network, Network::Internet, "{line}");
                }
            }
            for closed in [
                "kern.procargs",
                "kern.proc.",
                "com.apple.SecurityServer",
                "appleevent",
                "/dev/tty",
                "/dev/ptmx",
                "(allow iokit",
                "(allow nvram",
                "(allow process-info* (target others",
                "job-creation",
                "(allow default",
                "/System/Volumes/Data",
                "(subpath \"/System\")",
                "(subpath \"/private/var\")",
                "(subpath \"/\")",
            ] {
                assert!(!text.contains(closed), "{closed}\n{text}");
            }
        }
        let sockets = |network| sample(network).text.matches("unix-socket").count();
        assert_eq!(
            (sockets(Network::Closed), sockets(Network::Internet)),
            (0, 1)
        );
    }
}
