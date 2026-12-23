//! `om-code contract`: issue, check and judge (packet WHY-1).
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried.
//!
//! `issue` reads the tree at `<root>`, links it and writes the contract for a
//! change to the named symbols. `check` links both trees, computes the
//! contract's places again from the base tree, finds every symbol that
//! differs between the two, and prints what is wrong with the handback, or
//! that it is taken. `bound` judges bound reports alone. Exit status: 0 when
//! taken, 1 when not or on an error, 2 on a usage error.

use super::{read_list, Fail};
use om_code::contract::{issue, moved, Ask};
use om_code::port::LinkedCode;
use om_harness::agent::code::CodePort;
use om_harness::coord::contract::{
    check_handback, judge_bound, Answer, Bound, Contract, Ends, Handback,
};
use std::path::Path;

#[derive(Default)]
struct Args {
    roots: Vec<String>,
    list: Option<String>,
    sent_list: Option<String>,
    contract: Option<String>,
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
    let (contract, left_out) = issue(&code, &ask).map_err(Fail::Error)?;
    let text = contract.render();
    // What is written is what the other side will read back.
    Contract::parse(&text).map_err(refused)?;
    std::fs::write(out, &text).map_err(|e| Fail::Error(format!("cannot write {out}: {e}")))?;
    let callers = contract
        .places
        .iter()
        .filter(|p| p.side == om_harness::coord::contract::Side::Caller)
        .count();
    println!("contract {} digest {}", contract.packet, contract.digest());
    println!(
        "places {}: {callers} callers, {} dependencies; {} context nodes; left out: {} names the \
         graph could not resolve, {} files that write a touched name and cannot reach \
         what it names",
        contract.places.len(),
        contract.places.len() - callers,
        contract.context.len(),
        left_out.unresolved,
        left_out.untied
    );
    Ok(())
}

fn check_cmd(base_root: &str, sent_root: &str, a: &Args) -> Result<(), Fail> {
    let contract = Contract::parse(&read(need(&a.contract, "--contract")?)?).map_err(refused)?;
    let handback = Handback::parse(&read(need(&a.handback, "--handback")?)?).map_err(refused)?;
    let base = build(base_root, need(&a.list, "--list")?, &a.commit)?;
    let sent = build(sent_root, need(&a.sent_list, "--sent-list")?, &a.commit)?;
    let ask = Ask {
        packet: contract.packet.clone(),
        base: contract.base.clone(),
        touched: contract.touched.clone(),
        context: contract.context.clone(),
        may_leave: contract.may_leave,
    };
    let (again, _) = issue(&base, &ask).map_err(Fail::Error)?;
    if again != contract {
        return Err(Fail::Error(
            "the contract is not the one this base tree gives for its symbols".to_string(),
        ));
    }
    let of = |root: &str| {
        let root = Path::new(root).to_path_buf();
        move |p: &str| std::fs::read(root.join(p)).ok()
    };
    let (in_base, in_sent) = (of(base_root), of(sent_root));
    let changed = moved(&base, &sent);
    let v = check_handback(&contract, &handback, &in_base, &in_sent, &changed);
    println!(
        "places {}: changed {}, held {}, unread {}; context {}; symbols changed {}; bounds {}; \
         graph {}",
        contract.places.len(),
        v.changed,
        v.held,
        v.unread,
        handback.context.len(),
        changed.len(),
        handback.bounds.len(),
        base.graph_digest()
    );
    for (n, (p, a)) in contract.places.iter().zip(&handback.places).enumerate() {
        if let Answer::Unread { because } = a {
            println!("unread {} {} {}: {because}", n + 1, p.path, p.within);
        }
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
    println!(
        "bound {} {} cause {} digest {}\n  why {}\n  {ends}",
        b.name,
        b.kind.name(),
        b.cause.name(),
        b.digest(),
        b.why
    );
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
    let root = Path::new(root);
    let mut wrong = Vec::new();
    for f in files {
        let b = Bound::parse(&read(f)?).map_err(|e| Fail::Error(format!("{f}: {e}")))?;
        print_bound(&b);
        wrong.extend(judge_bound(&b, &|p| std::fs::read(root.join(p)).ok()));
    }
    verdict(&wrong)
}
