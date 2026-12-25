//! Whether a script cuts what it prints (packet KIT-3, RECALL-CHECK of
//! ONE_MIND.md §8.4.43): the rule a check's script is held to in its type.
//!
//! An agent that wants to see another part of what a test printed runs the
//! test again with another filter behind it, and to everything that looks at
//! the script it is another check. So a check prints all it has, the run
//! keeps it, and what to look at in it is said apart.
//!
//! The rule is about form. It takes the script's pipelines as bash does, by
//! its quotes, brackets, comments and separators, and looks at the last
//! program of each. It stops reading at a here-document, whose lines it would
//! take for commands: a cut found before that point is named, nothing after it
//! is judged. It says nothing of a pipeline inside parentheses, `$(…)` or
//! backticks.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

/// The first program that cuts the script's output, if one does: `tail`,
/// `head` or a `grep` that prints, last in a pipeline whose output goes
/// nowhere else and that no `if`, `elif`, `while`, `until` or `!` asks.
pub fn cut_by(script: &str) -> Option<&str> {
    let at = |i: usize| script.as_bytes().get(i).copied().unwrap_or(0);
    // What closes each quote and bracket that is open.
    let mut open: Vec<u8> = Vec::new();
    let mut line = Pipeline::default();
    let (mut from, mut i) = (0, 0);
    while i < script.len() {
        let c = at(i);
        let quoted = open.last() == Some(&b'"');
        let word = i == 0 || at(i - 1).is_ascii_whitespace() || b";|&(".contains(&at(i - 1));
        // How long a separator starts here, and whether it is a pipe.
        let mut ends = None;
        match c {
            b'\\' => i += 1,
            _ if open.last() == Some(&c) => {
                open.pop();
            }
            b'$' if at(i + 1) == b'(' => {
                open.push(b')');
                i += 1;
            }
            b'`' => open.push(c),
            _ if quoted => {}
            b'"' => open.push(c),
            b'(' => open.push(b')'),
            b'\'' => i += 1 + script[i + 1..].find('\'').unwrap_or(script.len()),
            b'#' if word => i += script[i..].find('\n').unwrap_or(script.len()) - 1,
            _ if !open.is_empty() => {}
            b'<' if at(i + 1) == b'<' => match at(i + 2) {
                b'<' => i += 2,
                _ => return None,
            },
            b'>' if at(i + 1) == b'&' => i += 1,
            b'&' if at(i + 1) == b'>' => i += 1,
            b'|' if at(i + 1) != b'|' => ends = Some((1 + usize::from(at(i + 1) == b'&'), true)),
            b'|' | b'&' => ends = Some((1 + usize::from(at(i + 1) == c), false)),
            b';' | b'\n' => ends = Some((1, false)),
            _ => {}
        }
        i += 1;
        if let Some((len, pipe)) = ends {
            if let Some(by) = line.command(&script[from..i - 1], pipe) {
                return Some(by);
            }
            i += len - 1;
            from = i;
        }
    }
    line.command(script.get(from..).unwrap_or_default(), false)
}

/// The pipeline being read.
#[derive(Default)]
struct Pipeline {
    /// A command stands before a pipe already.
    piped: bool,
    /// Its status is asked for.
    asked: bool,
}

impl Pipeline {
    /// Takes the pipeline's next command; `more` when a pipe follows it.
    fn command<'a>(&mut self, command: &'a str, more: bool) -> Option<&'a str> {
        // A pipeline goes on over a line's end after a pipe.
        if self.piped && command.trim().is_empty() {
            return None;
        }
        let mut words = command.split_whitespace();
        if !self.piped {
            let first = words.clone().next();
            self.asked = first.is_some_and(|w| ["if", "elif", "while", "until", "!"].contains(&w));
        }
        let last = self.piped && !self.asked && !more;
        self.piped = more;
        if !last || prints_elsewhere(command) {
            return None;
        }
        let program = words.find(|w| !w.contains('='))?;
        let name = program.rsplit('/').next().unwrap_or(program);
        let quiet = |w: &str| {
            let short = w.starts_with('-') && !w.starts_with("--") && w.contains('q');
            short || w == "--quiet" || w == "--silent"
        };
        let cuts = match name {
            "tail" | "head" => true,
            "grep" | "egrep" | "fgrep" | "rg" => !words.any(quiet),
            _ => false,
        };
        cuts.then_some(name)
    }
}

/// Whether a command's own output goes to a file.
fn prints_elsewhere(command: &str) -> bool {
    let bytes = command.as_bytes();
    let to_file = |(i, _): (usize, &str)| {
        let before = i.checked_sub(1).map_or(b' ', |b| bytes[b]);
        bytes.get(i + 1) != Some(&b'&') && !(before == b'2' || before == b'>')
    };
    command.match_indices('>').any(to_file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_script_that_cuts_what_it_prints_is_named_by_what_cuts_it() {
        for (script, by) in [
            ("cargo test 2>&1 | tail -40", "tail"),
            ("cargo test | tail", "tail"),
            ("cargo test 2>&1 | grep -E 'test result|FAILED'", "grep"),
            ("cargo test |& /usr/bin/head -n 5", "head"),
            ("cargo test | grep error | sort | tail -3", "tail"),
            ("cargo test | tail -5 2>&1", "tail"),
            ("cargo test | tail -5 2>/dev/null", "tail"),
            ("cargo test | LC_ALL=C grep ok", "grep"),
            ("a | tail -1; echo done", "tail"),
            ("a | head -1 && b", "head"),
            ("a | head -1 || b", "head"),
            ("a |\n  tail -1\nb", "tail"),
            ("a # why | not\nb | tail", "tail"),
            ("echo \"$(a \"b\")\" | tail", "tail"),
            ("{ a; b; } | tail", "tail"),
            ("cat <<< x | tail", "tail"),
            ("a & b | rg x", "rg"),
        ] {
            assert_eq!(cut_by(script), Some(by), "{script}");
        }
    }

    #[test]
    fn one_that_prints_all_it_has_or_asks_a_question_is_not() {
        for script in [
            "cargo test",
            "cargo test 2>&1",
            "tail -5 log",
            "grep -c x file && head -1 y",
            "cargo test | grep -q 'ok'",
            "cargo test | grep -Fq ok",
            "cargo test | grep --quiet ok",
            "cargo test | wc -l",
            "a | grep x | wc -l",
            "a | head -1 | cat",
            "test \"$(a | tail -1)\" = 3",
            "n=$(a | grep x | tail -1); test $n = 3",
            "n=`a | tail -1`",
            "x=\"$(echo \"a | tail\")\"",
            "echo 'a | tail'",
            "echo \"a | tail\"",
            "echo a \\| tail",
            "a || tail x",
            "a # | tail",
            "a | tail -5 > out; diff out want",
            "a | tail -5 >> out",
            "a | tail -5 &> out",
            "if a | grep x; then exit 1; fi",
            "! a | grep x",
            "(a | tail)",
            "cat > f <<'E'\na | tail\nE",
            "",
            "'",
            "\\",
            "a |",
            "#",
        ] {
            assert_eq!(cut_by(script), None, "{script}");
        }
    }
}
