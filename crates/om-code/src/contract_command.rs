//! `om-code contract`: issue, check and judge (packet WHY-1).
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried.
//!
//! `issue` reads the tree at `<root>`, links it, writes the contract for a
//! change to the named symbols and prints its digest, which the orchestrator
//! keeps. `check` takes that digest, so that a contract edited on the way is
//! not the one checked; links both trees; computes the contract again from the
//! base tree; finds every symbol and every listed file that differs between
//! the two; and prints what is wrong with the handback, or that it is taken.
//! `bound` judges bound reports alone and prints what each leaves open.
//! Evidence is a regular file of the tree, by a path that stays inside it, and
//! for a handback one the submitted list names.
//! Exit status: 0 when taken, 1 when not or on an error, 2 on a usage error.

use super::{read_list, Fail};
use om_code::contract::{check, issue, Ask, Tree};
use om_code::port::LinkedCode;
use om_contract::{
    digest_of, judge_bound, open_points, Answer, Bound, Contract, Ends, Handback, Side,
    MAX_EVIDENCE,
};
use om_harness::agent::code::CodePort;
use std::collections::BTreeSet;
use std::path::{Component, Path};

#[derive(Default)]
struct Args {
    roots: Vec<String>,
    list: Option<String>,
    sent_list: Option<String>,
    contract: Option<String>,
    digest: Option<String>,
    handback: Option<String>,
    out: Option<String>,
    commit: String,
    ask: Ask,
}

fn parse(args: &[String]) -> Result<Args, Fail> {
    let mut a = Args::default();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if !flag.starts_with("--") {
            a.roots.push(flag.clone());
            continue;
        }
        let v = it
            .next()
            .cloned()
            .ok_or_else(|| Fail::Usage(format!("{flag} needs a value")))?;
        match flag.as_str() {
            "--list" => a.list = Some(v),
            "--sent-list" => a.sent_list = Some(v),
            "--contract" => a.contract = Some(v),
            "--digest" => a.digest = Some(v),
            "--handback" => a.handback = Some(v),
            "--out" => a.out = Some(v),
            "--commit" => a.commit = v,
            "--packet" => a.ask.packet = v,
            "--context" => a.ask.context.push(v),
            "--may-leave" => {
                a.ask.may_leave = v
                    .parse()
                    .map_err(|_| Fail::Usage(format!("--may-leave {v}: need a count")))?;
            }
            "--touch" => {
                let (path, name) = v
                    .split_once('#')
                    .ok_or_else(|| Fail::Usage(format!("--touch {v}: need PATH#SYMBOL")))?;
                a.ask.touched.push((path.to_string(), name.to_string()));
            }
            _ => return Err(Fail::Usage(format!("contract: unknown option {flag}"))),
        }
    }
    Ok(a)
}

fn need<'a>(v: &'a Option<String>, flag: &str) -> Result<&'a str, Fail> {
    v.as_deref()
        .ok_or_else(|| Fail::Usage(format!("contract needs {flag}")))
}

fn read(path: &str) -> Result<String, Fail> {
    std::fs::read_to_string(path).map_err(|e| Fail::Error(format!("cannot read {path}: {e}")))
}

fn build(root: &str, paths: &BTreeSet<String>, commit: &str) -> Result<LinkedCode, Fail> {
    LinkedCode::build(paths, commit.as_bytes(), &mut |p| plain(root, p))
        .map_err(|e| Fail::Error(e.to_string()))
}

fn refused(e: om_ir::OmError) -> Fail {
    Fail::Error(e.to_string())
}

pub fn run(args: &[String]) -> Result<(), Fail> {
    let (cmd, rest) = args
        .split_first()
        .ok_or_else(|| Fail::Usage("contract needs issue, check or bound".to_string()))?;
    let a = parse(rest)?;
    match (cmd.as_str(), a.roots.as_slice()) {
        ("issue", [root]) => issue_cmd(root, &a),
        ("check", [base, sent]) => check_cmd(base, sent, &a),
        ("bound", [root, files @ ..]) if !files.is_empty() => bound_cmd(root, files),
        _ => Err(Fail::Usage(format!(
            "contract {cmd}: wrong command or arguments"
        ))),
    }
}

fn issue_cmd(root: &str, a: &Args) -> Result<(), Fail> {
    if a.ask.touched.is_empty() || a.ask.packet.is_empty() {
        return Err(Fail::Usage(
            "contract issue needs --packet and at least one --touch".to_string(),
        ));
    }
    let out = need(&a.out, "--out")?;
    let paths = read_list(need(&a.list, "--list")?)?;
    let code = build(root, &paths, &a.commit)?;
    let mut ask = a.ask.clone();
    ask.base = if a.commit.is_empty() {
        "-".to_string()
    } else {
        a.commit.clone()
    };
    let contract = issue(&code, &ask).map_err(Fail::Error)?;
    let text = contract.issued_text().map_err(refused)?;
    std::fs::write(out, &text).map_err(|e| Fail::Error(format!("cannot write {out}: {e}")))?;
    let callers = contract
        .places
        .iter()
        .filter(|p| p.side == Side::Caller)
        .count();
    println!("contract {} digest {}", contract.packet, contract.digest());
    println!(
        "places {}: {callers} callers, {} dependencies; {} context nodes; left out: {} names the \
         graph could not resolve, {} files that write a touched name and cannot reach \
         what it names",
        contract.places.len(),
        contract.places.len() - callers,
        contract.context.len(),
        contract.unresolved,
        contract.untied
    );
    Ok(())
}

/// The bytes of a regular file of the tree at `root`: no path that leaves it,
/// no link, no pipe or device, nothing over [`MAX_EVIDENCE`] bytes. A tree
/// under review is another's work, and every file of it is read through here.
pub(crate) fn plain(root: &str, path: &str) -> Result<Vec<u8>, String> {
    let inside = |c| matches!(c, Component::Normal(_));
    if path.is_empty() || !Path::new(path).components().all(inside) {
        return Err("the path leaves the tree".into());
    }
    let mut at = Path::new(root).to_path_buf();
    let mut meta = None;
    for part in Path::new(path).components() {
        at.push(part);
        let found = at.symlink_metadata().map_err(|e| e.to_string())?;
        if found.is_symlink() {
            return Err("it is a link, or lies behind one".into());
        }
        meta = Some(found);
    }
    if !meta.is_some_and(|m| m.is_file() && m.len() <= MAX_EVIDENCE) {
        return Err(format!(
            "it is no regular file of at most {MAX_EVIDENCE} bytes"
        ));
    }
    std::fs::read(at).map_err(|e| e.to_string())
}

fn in_tree(root: &str, path: &str) -> Option<Vec<u8>> {
    plain(root, path).ok()
}

/// Whether the file may be run; `None` where [`in_tree`] reads nothing.
fn mode(root: &str, path: &str) -> Option<bool> {
    in_tree(root, path)?;
    let meta = Path::new(root).join(path).metadata().ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        Some(meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        Some(!meta.permissions().readonly())
    }
}

/// A folder with the list of its files.
struct Listed<'a> {
    root: &'a str,
    paths: BTreeSet<String>,
    code: LinkedCode,
}

impl<'a> Listed<'a> {
    /// The tree the change was asked over: every listed code file and
    /// manifest of it has to be there as a plain file.
    fn base(root: &'a str, list: &str, commit: &str) -> Result<Listed<'a>, Fail> {
        let paths = read_list(list)?;
        let code = build(root, &paths, commit)?;
        Ok(Listed { root, paths, code })
    }

    /// The submitted tree. A listed path that is there and is no plain file
    /// is left out of the graph; the comparison reports it as a difference.
    fn sent(root: &'a str, list: &str, commit: &str) -> Result<Listed<'a>, Fail> {
        let paths = read_list(list)?;
        let there = |p: &String| Path::new(root).join(p).symlink_metadata().is_ok();
        let readable = paths
            .iter()
            .filter(|p| !there(p) || plain(root, p).is_ok())
            .cloned()
            .collect();
        let code = build(root, &readable, commit)?;
        Ok(Listed { root, paths, code })
    }
}

impl Tree for Listed<'_> {
    fn code(&self) -> &LinkedCode {
        &self.code
    }
    fn paths(&self) -> &BTreeSet<String> {
        &self.paths
    }
    fn read(&self, path: &str) -> Option<Vec<u8>> {
        self.paths
            .contains(path)
            .then(|| in_tree(self.root, path))?
    }
    fn runs(&self, path: &str) -> Option<bool> {
        mode(self.root, path)
    }
}

fn check_cmd(base_root: &str, sent_root: &str, a: &Args) -> Result<(), Fail> {
    let contract = Contract::parse(&read(need(&a.contract, "--contract")?)?).map_err(refused)?;
    let issued = need(&a.digest, "--digest")?;
    if digest_of(issued) != Some(contract.digest()) {
        return Err(Fail::Error(format!(
            "the contract is not the one issued: its digest is {}",
            contract.digest()
        )));
    }
    if contract.base != "-" && contract.base != a.commit {
        return Err(Fail::Error(format!(
            "the contract is of commit {} and the base tree is said to be {:?}",
            contract.base, a.commit
        )));
    }
    let handback = Handback::parse(&read(need(&a.handback, "--handback")?)?).map_err(refused)?;
    let base = Listed::base(base_root, need(&a.list, "--list")?, &a.commit)?;
    let sent = Listed::sent(sent_root, need(&a.sent_list, "--sent-list")?, &a.commit)?;
    let (v, differs) = check(&contract, &handback, &base, &sent).map_err(Fail::Error)?;
    println!(
        "packet {} base {} may-leave {} contract {issued}",
        contract.packet, contract.base, contract.may_leave
    );
    for (path, name) in &contract.touched {
        println!("touch {path} {name}");
    }
    println!(
        "places {}: changed {}, held {} for {} reasons, unread {}; left out by the graph: {} \
         names, {} files; context {}; symbols changed {}, only reworded {}; files also {}; bounds {}; graph {}",
        contract.places.len(),
        v.changed,
        v.held,
        v.reasons,
        v.unread,
        contract.unresolved,
        contract.untied,
        handback.context.len(),
        differs.moved.len(),
        differs.reworded.len(),
        differs.also.len(),
        handback.bounds.len(),
        base.code.graph_digest()
    );
    for (n, (p, a)) in contract.places.iter().zip(&handback.places).enumerate() {
        if let Answer::Unread { because } = a {
            println!("unread {} {} {}: {because}", n + 1, p.path, p.within);
        }
    }
    for (path, name, because) in &handback.untouched {
        println!("untouched {path} {name}: {because}");
    }
    for (path, name) in &v.reworded {
        println!("reworded {path} {name}: its code is as it was");
    }
    for b in &handback.bounds {
        print_bound(b);
    }
    verdict(&v.wrong)
}

fn print_bound(b: &Bound) {
    let ends = match &b.ends {
        Ends::Law => "law".to_string(),
        Ends::Owner(q) => format!("owner: {q}"),
        Ends::Iterate(n) => b
            .redesigns
            .get((*n as usize).wrapping_sub(1))
            .map_or(format!("iterate {n}"), |r| {
                format!("iterate: {}", r.approach)
            }),
    };
    let causes: Vec<&str> = b.causes.iter().map(|c| c.name()).collect();
    println!(
        "bound {} {} cause {} digest {}\n  why {}\n  {ends}",
        b.name,
        b.kind.name(),
        causes.join(" and "),
        b.digest(),
        b.why
    );
    for o in open_points(b) {
        println!("  open: {o}");
    }
}

fn verdict(wrong: &[String]) -> Result<(), Fail> {
    for w in wrong {
        println!("wrong: {w}");
    }
    if wrong.is_empty() {
        println!("TAKEN");
        Ok(())
    } else {
        Err(Fail::Error(format!("not taken: {} points", wrong.len())))
    }
}

fn bound_cmd(root: &str, files: &[String]) -> Result<(), Fail> {
    let mut wrong = Vec::new();
    for f in files {
        let b = Bound::parse(&read(f)?).map_err(|e| Fail::Error(format!("{f}: {e}")))?;
        print_bound(&b);
        wrong.extend(judge_bound(&b, &|p| in_tree(root, p)));
    }
    verdict(&wrong)
}
