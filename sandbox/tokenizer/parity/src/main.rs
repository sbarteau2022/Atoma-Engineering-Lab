//! Parity of the boundary transducer with the reference tokenizer. See
//! `evidence/intake/tokenizer/parity/CRITERION.txt` for what is compared and
//! what passing means.

mod cases;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use om_transduce::{Egress, TransducerProgram};
use sha2::{Digest, Sha256};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn ids_hash(ids: &[u32]) -> String {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    hex(&h.finalize())
}

/// Runs every comparison of the criterion on one case. Returns the id count
/// and the list of comparisons that failed.
fn check(
    program: &TransducerProgram,
    reference: &om_tokenizer::Tokenizer,
    text: &str,
    trace: &mut String,
    name: &str,
    ids_seen: &mut Sha256,
) -> (usize, Vec<String>) {
    let mut failed = Vec::new();
    let want = match reference.encode(text) {
        Ok(ids) => ids,
        Err(e) => return (0, vec![format!("reference encode failed: {e}")]),
    };
    for id in &want {
        ids_seen.update(id.to_le_bytes());
    }
    let got = match program.ingress(text.as_bytes()) {
        Ok(i) => i,
        Err(e) => {
            let _ = writeln!(
                trace,
                "{name}\tbytes={}\tours=refused\tref_ids={}",
                text.len(),
                want.len()
            );
            return (want.len(), vec![format!("ingress refused: {e}")]);
        }
    };
    let _ = writeln!(
        trace,
        "{name}\tbytes={}\tids={}\tours={}\tref_ids={}\tref={}",
        text.len(),
        got.ids.len(),
        ids_hash(&got.ids),
        want.len(),
        ids_hash(&want)
    );
    if got.ids != want {
        let at = got
            .ids
            .iter()
            .zip(&want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.ids.len().min(want.len()));
        failed.push(format!(
            "ids differ at index {at}: ours {:?} reference {:?}",
            got.ids.get(at),
            want.get(at)
        ));
        return (want.len(), failed);
    }
    let (out, receipt) = match program.egress(&got.ids) {
        Ok(x) => x,
        Err(e) => return (want.len(), vec![format!("egress refused: {e}")]),
    };
    if got.receipt.added.is_empty() {
        match reference.decode(&want) {
            Ok(d) if d == out => {}
            Ok(d) => failed.push(format!(
                "decode differs: ours {} bytes, reference {} bytes",
                out.len(),
                d.len()
            )),
            Err(e) => failed.push(format!("reference decode failed: {e}")),
        }
    }
    match program.ingress(out.as_bytes()) {
        Ok(again) if again.ids == got.ids => {}
        Ok(_) => failed.push("law 2: ingress(egress(ids)) differs from ids".into()),
        Err(e) => failed.push(format!("law 2: ingress of the egress text refused: {e}")),
    }
    let mut stream = Egress::new(program);
    let mut joined = String::new();
    for &id in &got.ids {
        match stream.push(id) {
            Ok(part) => joined.push_str(&part),
            Err(e) => {
                failed.push(format!("stream: push refused: {e}"));
                break;
            }
        }
    }
    if joined != out || stream.finish().is_err() {
        failed.push("stream: one id at a time differs from all at once".into());
    }
    let r = &got.receipt;
    if r.bytes_in != text.len() || r.ids_out != got.ids.len() || r.bytes_normalized != out.len() {
        failed.push(format!(
            "receipt counts: bytes_in={} ids_out={} bytes_normalized={} against {} {} {}",
            r.bytes_in,
            r.ids_out,
            r.bytes_normalized,
            text.len(),
            got.ids.len(),
            out.len()
        ));
    }
    if (r.normalizer_changes == 0) != (out == text) {
        failed.push(format!(
            "receipt: normalizer_changes={} but egress text {} the input",
            r.normalizer_changes,
            if out == text {
                "equals"
            } else {
                "differs from"
            }
        ));
    }
    if receipt.ids_in != got.ids.len() || receipt.bytes_out != out.len() || receipt.bytes_held != 0
    {
        failed.push("egress receipt counts".into());
    }
    (want.len(), failed)
}

fn run(tok_dir: &Path, prompts_dir: &Path, out_dir: &Path) -> Result<bool, String> {
    let vocab = om_discover::vocabulary(tok_dir).map_err(|e| e.to_string())?;
    let program = om_transduce::compile(&vocab).map_err(|e| e.to_string())?;
    let reference = om_tokenizer::Tokenizer::from_dir(tok_dir).map_err(|e| e.to_string())?;

    let mut groups: Vec<(&str, Vec<cases::Case>)> = Vec::new();
    let mut prompts = Vec::new();
    for i in 1..=5 {
        let path = prompts_dir.join(format!("p{i}.txt"));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        prompts.push(cases::Case {
            name: format!("prompt-p{i}"),
            text,
        });
    }
    groups.push(("prompts", prompts));
    groups.push(("named", cases::named()));
    groups.push(("spaces", cases::spaces()));
    groups.push(("sampled", cases::sampled()));

    let mut trace = String::new();
    let mut receipt = String::new();
    let _ = writeln!(
        receipt,
        "Parity of om-transduce with the reference tokenizer"
    );
    let _ = writeln!(
        receipt,
        "vocabulary digest ({}): {}",
        om_discover::VOCAB_DIGEST_SCHEME,
        hex(vocab.digest())
    );
    let _ = writeln!(
        receipt,
        "program digest ({}): {}",
        om_transduce::PROGRAM_DIGEST_SCHEME,
        hex(program.digest())
    );
    let _ = writeln!(
        receipt,
        "pieces={} merges={} added={}",
        vocab.piece_count(),
        vocab.merges().len(),
        vocab.added().len()
    );
    let mut all_pass = true;
    for (group, list) in &groups {
        let mut pass = 0;
        let mut ids = 0;
        for c in list {
            let (n, failed) = check(
                &program,
                &reference,
                &c.text,
                &mut trace,
                &c.name,
                &mut Sha256::new(),
            );
            ids += n;
            if failed.is_empty() {
                pass += 1;
            } else {
                all_pass = false;
                for f in failed {
                    let _ = writeln!(
                        receipt,
                        "FAIL {} ({:?}): {f}",
                        c.name,
                        c.text.chars().take(60).collect::<String>()
                    );
                }
            }
            if *group == "prompts" {
                let _ = writeln!(receipt, "{} ids={n}", c.name);
            }
        }
        let _ = writeln!(
            receipt,
            "group {group}: cases={} passed={pass} failed={} reference_ids={ids}",
            list.len(),
            list.len() - pass
        );
    }
    let _ = writeln!(
        receipt,
        "trace sha256 (first four groups): {}",
        hex(&Sha256::digest(trace.as_bytes()))
    );

    // The two groups of amendment 1. Their per-case lines are not kept; one
    // hash over all the reference ids stands for the group.
    let every_scalar =
        cases::scalars().map(|c| (format!("U+{:04X}", c as u32), cases::scalar_case(c)));
    let random = cases::random().into_iter().map(|c| (c.name, c.text));
    let big: [(&str, Box<dyn Iterator<Item = (String, String)>>); 2] = [
        ("every-scalar", Box::new(every_scalar)),
        ("random", Box::new(random)),
    ];
    for (group, list) in big {
        let (mut count, mut pass, mut ids) = (0usize, 0usize, 0usize);
        let mut seen = Sha256::new();
        let mut scratch = String::new();
        for (name, text) in list {
            scratch.clear();
            let (n, failed) = check(&program, &reference, &text, &mut scratch, &name, &mut seen);
            count += 1;
            ids += n;
            if failed.is_empty() {
                pass += 1;
            } else {
                all_pass = false;
                for f in failed {
                    let _ = writeln!(
                        receipt,
                        "FAIL {name} ({:?}): {f}",
                        text.chars().take(60).collect::<String>()
                    );
                }
            }
        }
        let _ = writeln!(
            receipt,
            "group {group}: cases={count} passed={pass} failed={} reference_ids={ids} reference_ids_sha256={}",
            count - pass,
            hex(&seen.finalize())
        );
    }

    let _ = writeln!(
        receipt,
        "RESULT: {}",
        if all_pass { "PASS" } else { "FAIL" }
    );
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    std::fs::write(out_dir.join("trace.txt"), &trace).map_err(|e| e.to_string())?;
    std::fs::write(out_dir.join("receipt.txt"), &receipt).map_err(|e| e.to_string())?;
    print!("{receipt}");
    Ok(all_pass)
}

/// The reference's ids for the pinned inputs, as Rust source. Only the
/// reference is consulted, so the workspace test that includes this compares
/// the transducer against ids it did not produce.
fn expected(tok_dir: &Path) -> Result<String, String> {
    let reference = om_tokenizer::Tokenizer::from_dir(tok_dir).map_err(|e| e.to_string())?;
    let mut out = String::from(
        "// Written by `sandbox-tokenizer-parity expected <tokenizer dir>`: the ids the reference\n\
         // tokenizer gives for each input. Do not edit by hand.\n\
         const EXPECTED: &[(&str, &[u32])] = &[\n",
    );
    for text in cases::PINNED {
        let ids = reference.encode(text).map_err(|e| e.to_string())?;
        let _ = writeln!(out, "    ({text:?}, &{ids:?}),");
    }
    out.push_str("];\n");
    Ok(out)
}

fn main() -> ExitCode {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if let [cmd, tok] = args.as_slice() {
        if cmd.as_os_str() == "expected" {
            return match expected(tok) {
                Ok(text) => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("parity: {e}");
                    ExitCode::from(2)
                }
            };
        }
    }
    let [tok, prompts, out] = args.as_slice() else {
        eprintln!("usage: sandbox-tokenizer-parity <tokenizer dir> <prompts dir> <out dir>");
        eprintln!("       sandbox-tokenizer-parity expected <tokenizer dir>");
        return ExitCode::from(2);
    };
    match run(tok, prompts, out) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("parity: {e}");
            ExitCode::from(2)
        }
    }
}
