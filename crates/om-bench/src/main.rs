//! `om-bench` binary. Subcommands: `mem3 measure`, `mem3 controls`,
//! `mem3 extract-code`, `mem3 run`, `mem3 read`, `sig run`, `sig read`,
//! `dim run` and `dim read`.
//!
//! Provenance: written in this repository (the `mem3` commands: packets
//! P8-01, P8-02, P8-03 and P8-05, ONE_MIND.md §6 PR-MEM-3 and §8.4.4; `sig`:
//! PR-SIG-1; `dim`: PR-DIM-1). No source file is carried.
//!
//! Consumer of [`om_bench`]. A refusal exits 1, a usage or file-read error
//! exits 2, each with the cause on stderr. A successful run writes its text
//! to stdout and exits zero.

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: om-bench mem3 measure <edge file>
       om-bench mem3 controls <edges> --out <dir>
       om-bench mem3 extract-code <repository root> <commit> --out <dir>
       om-bench mem3 run <graphs-dir> --out <dir>
       om-bench mem3 read <raw-dir>
       om-bench sig run <edge file> --out <dir>
       om-bench sig read <dir>
       om-bench dim run <edge file> --out <dir>
       om-bench dim read <raw file>...";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("mem3") => dispatch_mem3(&args[1..]),
        Some("sig") => dispatch_sig(&args[1..]),
        Some("dim") => dispatch_dim(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn dispatch_mem3(rest: &[String]) -> ExitCode {
    match rest.first().map(String::as_str) {
        Some("measure") => measure(&rest[1..]),
        Some("controls") => controls(&rest[1..]),
        Some("extract-code") => extract_code(&rest[1..]),
        Some("run") => run(&rest[1..]),
        Some("read") => read(&rest[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// PR-DIM-1: `dim run` fits one graph and writes `<edge file stem>.raw.txt`;
/// `dim read` prints the reading over every raw file given.
fn dispatch_dim(rest: &[String]) -> ExitCode {
    let done = match rest.first().map(String::as_str) {
        Some("run") => match split_out(&rest[1..]) {
            Some((pos, out)) if pos.len() == 1 => dim_run(&PathBuf::from(&pos[0]), &out),
            _ => Err(USAGE.to_string()),
        },
        Some("read") if rest.len() > 1 => dim_read(&rest[1..]),
        _ => Err(USAGE.to_string()),
    };
    match done {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("refused: {e}");
            ExitCode::from(1)
        }
    }
}

fn dim_run(edges: &std::path::Path, out: &std::path::Path) -> Result<String, String> {
    let bytes = std::fs::read(edges).map_err(|e| format!("{}: {e}", edges.display()))?;
    let stem = edges
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("the edge file has no name")?;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let raw = om_bench::dims::run(&bytes, threads).map_err(|e| e.to_string())?;
    let to = out.join(format!("{stem}.raw.txt"));
    std::fs::create_dir_all(out)
        .and_then(|()| std::fs::write(&to, raw))
        .map_err(|e| format!("{}: {e}", to.display()))?;
    Ok(format!("{}\n", to.display()))
}

fn dim_read(files: &[String]) -> Result<String, String> {
    let mut graphs = Vec::new();
    for f in files {
        let path = PathBuf::from(f);
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or(f);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{f}: {e}"))?;
        graphs.push((name.trim_end_matches(".raw.txt").to_string(), text));
    }
    om_bench::dims::read(&graphs).map_err(|e| e.to_string())
}

/// PR-SIG-1 (packet M-9): `sig run` fits and writes `raw.txt`; `sig read` prints the reading.
fn dispatch_sig(rest: &[String]) -> ExitCode {
    match rest.first().map(String::as_str) {
        Some("run") => {
            let Some((pos, out)) = split_out(&rest[1..]) else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            if pos.len() != 1 {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
            match om_bench::signature::run_file(PathBuf::from(&pos[0]).as_path(), &out) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("refused: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("read") if rest.len() == 2 => {
            match om_bench::signature::read_dir(PathBuf::from(&rest[1]).as_path()) {
                Ok(text) => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("refused: {e}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn measure(rest: &[String]) -> ExitCode {
    let Some(path) = rest.first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if rest.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("read failed: {path}: {e}");
            return ExitCode::from(2);
        }
    };
    match om_bench::run_mem3_measure(&bytes) {
        Ok(out) => {
            print!("{out}");
            ExitCode::SUCCESS
        }
        Err(refuse) => {
            eprintln!("refused: {refuse}");
            ExitCode::from(1)
        }
    }
}

fn controls(rest: &[String]) -> ExitCode {
    let Some((pos, out)) = split_out(rest) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if pos.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let bytes = match std::fs::read(&pos[0]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("read failed: {}: {e}", pos[0]);
            return ExitCode::from(2);
        }
    };
    match om_bench::controls::write_controls(&bytes, &out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("refused: {e}");
            ExitCode::from(1)
        }
    }
}

fn extract_code(rest: &[String]) -> ExitCode {
    let Some((pos, out)) = split_out(rest) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if pos.len() != 2 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let root = PathBuf::from(&pos[0]);
    match om_bench::corpus_code::extract_checkout(&root, &pos[1]) {
        Ok(ext) => match om_bench::corpus_code::write_extraction(&out, &ext) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("refused: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("refused: {e}");
            ExitCode::from(1)
        }
    }
}

fn run(rest: &[String]) -> ExitCode {
    let Some((pos, out)) = split_out(rest) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if pos.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    match om_bench::mem3::run_dir(PathBuf::from(&pos[0]).as_path(), &out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("refused: {e}");
            ExitCode::from(1)
        }
    }
}

fn read(rest: &[String]) -> ExitCode {
    if rest.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    match om_bench::mem3::read_dir(PathBuf::from(&rest[0]).as_path()) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("refused: {e}");
            ExitCode::from(1)
        }
    }
}

/// Split `--out <dir>` off `args`. The other arguments stay in order.
fn split_out(args: &[String]) -> Option<(Vec<String>, PathBuf)> {
    let mut pos = Vec::new();
    let mut out = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--out" {
            let dir = args.get(i + 1)?;
            if out.is_some() {
                return None;
            }
            out = Some(PathBuf::from(dir));
            i += 2;
        } else if args[i].starts_with("--") {
            return None;
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }
    Some((pos, out?))
}
