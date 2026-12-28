//! The code graph of the files a package touches: what each defines, calls,
//! imports, reads and writes ([`graph`]).
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
//! No source file is carried. `om-code` keeps proven links apart from claimed
//! ones for Rust and C; the work of this competition is mostly Python, so the
//! graph here is made with Python's own parser, in the task container, by
//! `py/codegraph.py`. It keeps the same rule: a call is shown as proven only
//! when its name can mean one definition that was read. Files of a language
//! it has no reader for are named, not passed over.

use crate::deliverables::quoted;
use crate::packet::clip;
use crate::session::Session;

const PROGRAM: &str = include_str!("py/codegraph.py");
/// The most of a graph that is shown.
const MOST: usize = 12_000;

/// The graph of the code at or under `paths`, with `root` before them on the
/// disk; of what has `asked` in its name, when it is not empty. Empty when
/// there is no code there. A container that cannot make it says so in the
/// text: a missing graph never stops a package.
pub fn graph(session: &Session, root: &str, asked: &str, paths: &[String]) -> String {
    if paths.is_empty() {
        return String::new();
    }
    let paths: Vec<String> = paths.iter().map(|p| quoted(p)).collect();
    let command = format!(
        "command -v python3 >/dev/null || {{ echo 'the container has no python3, so no code is graphed'; exit 0; }}; python3 -I -c {} {} {} {}",
        quoted(PROGRAM),
        quoted(root),
        quoted(asked),
        paths.join(" ")
    );
    match session.exec(&command, 60) {
        Ok(ran) if ran.exit_code == 0 && !ran.timed_out => clip(ran.output.trim_end(), MOST),
        Ok(ran) => format!(
            "the code was not graphed: exit_code={} {}",
            ran.exit_code,
            clip(ran.output.lines().last().unwrap_or(""), 300)
        ),
        Err(e) => format!("the code was not graphed: {e}"),
    }
}
