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
use om_code::contract::{issue, seen, Ask};
use om_code::port::LinkedCode;
use om_harness::agent::code::CodePort;
use om_harness::coord::contract::{
    check_handback, digest_of, judge_bound, open_points, Answer, Bound, Contract, Ends, Handback,
    Side, MAX_EVIDENCE,
};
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

fn build(root: &str, list: &str, commit: &str) -> Result<LinkedCode, Fail> {
    let paths = read_list(list)?;
    LinkedCode::build(&paths, commit.as_bytes(), &mut |p| {
        std::fs::read(Path::new(root).join(p)).map_err(|e| e.to_string())
    })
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
    let code = build(root, need(&a.list, "--list")?, &a.commit)?;
    let mut ask = a.ask.clone();
    ask.base = if a.commit.is_empty() {
        "-".to_string()
    } else {
        a.commit.clone()
    };
    let contract = issue(&code, &ask).map_err(Fail::Error)?;
    let text = contract.render();
    // What is written is what the other side will read back.
    Contract::parse(&text).map_err(refused)?;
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
/// no link, no device, nothing over the limit.
fn in_tree(root: &str, path: &str) -> Option<Vec<u8>> {
    let inside = |c| matches!(c, Component::Normal(_));
    if path.is_empty() || !Path::new(path).components().all(inside) {
        return None;
    }
    let mut at = Path::new(root).to_path_buf();
    for part in Path::new(path).components() {
        at.push(part);
        if at.symlink_metadata().ok()?.is_symlink() {
            return None;
        }
    }
    let meta = at.metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_EVIDENCE {
        return None;
    }
    std::fs::read(at).ok()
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
    let (list, sent_list) = (need(&a.list, "--list")?, need(&a.sent_list, "--sent-list")?);
    let base = build(base_root, list, &a.commit)?;
    let sent = build(sent_root, sent_list, &a.commit)?;
    let ask = Ask {
        packet: contract.packet.clone(),
        base: contract.base.clone(),
        touched: contract.touched.clone(),
        context: contract.context.clone(),
        may_leave: contract.may_leave,
    };
    let again = issue(&base, &ask).map_err(Fail::Error)?;
    if again != contract {
        return Err(Fail::Error(
            "the contract is not the one this base tree gives for its symbols".to_string(),
        ));
    }
    let (listed, sent_listed) = (read_list(list)?, read_list(sent_list)?);
    let of = |sent: bool| {
        if sent {
            (sent_root, &sent_listed)
        } else {
            (base_root, &listed)
        }
    };
    let both = |sent: bool, p: &str| {
        let (root, listed) = of(sent);
        listed.contains(p).then(|| in_tree(root, p))?
    };
    // A path that is listed and is no regular file has no bytes to compare, so
    // it counts as a difference, in one tree or in both.
    let same = |p: &String| {
        let kind = |sent| of(sent).1.contains(p).then(|| mode(of(sent).0, p));
        let read = (both(false, p), both(true, p));
        read.0.is_some() && read.0 == read.1 && kind(false) == kind(true)
    };
    let all = listed.union(&sent_listed);
    let differ: BTreeSet<String> = all.filter(|p| !same(p)).cloned().collect();
    // Where the bytes are the same and the kind or the mode is not, the graph
    // has nothing to say of it and the file is named.
    let mut differs = seen(&base, &sent, &differ, &both);
    let bytes_same = |p: &&String| both(false, p) == both(true, p);
    differs
        .also
        .extend(differ.iter().filter(bytes_same).cloned());
    differs.also.sort();
    differs.also.dedup();
    let v = check_handback(
        &contract,
        &handback,
        &|p| in_tree(base_root, p),
        // Of the submitted tree only what its list names is kept.
        &|p| both(true, p),
        &differs,
    );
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
        base.graph_digest()
    );
    for (n, (p, a)) in contract.places.iter().zip(&handback.places).enumerate() {
        if let Answer::Unread { because } = a {
            println!("unread {} {} {}: {because}", n + 1, p.path, p.within);
        }
    }
    for (path, name, because) in &handback.untouched {
        println!("untouched {path} {name}: {because}");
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
