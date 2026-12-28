// The gate's public API as one small program, for the predictions that need a
// process to kill or a release build to time (A4, A5) and for a head write
// that fails.
//
// Provenance: written in this repository (2026-12-28, crate audit of om-gate).
use om_gate::{issue, CredentialDigest, Gate, Principals, RefusalRate, Role, Route, Shown, TokenAt};
use om_ir::digest::hex;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Act;

impl Route for Act {
    const EDGE: &'static str = "probe";
    const ALL: &'static [Act] = &[Act];
    type NoGate = std::convert::Infallible;
    fn word(self) -> &'static str {
        "act"
    }
    fn public(self) -> bool {
        false
    }
    fn opens_to(self, _: Role) -> bool {
        true
    }
}

fn principals(n: usize) -> (Principals, Vec<Vec<u8>>) {
    let mut text = format!("{}\n", om_gate::FILE_HEADER);
    let mut fields = Vec::new();
    for i in 0..n {
        let token = format!("probe-token-{i:0>40}");
        let digest = hex(&CredentialDigest::of(token.as_bytes()).digest().0);
        text += &format!("operator p{i:0>31} {digest}\n");
        fields.push(format!("Bearer {token}").into_bytes());
    }
    (Principals::parse(text.as_bytes()).unwrap(), fields)
}

/// `n` decisions, each timed, and the median and 99th percentile in ns.
fn time(gate: &Gate<Act>, fields: &[Vec<u8>], n: usize) -> (u128, u128) {
    let mut ns: Vec<u128> = (0..n)
        .map(|i| {
            let shown = Shown::One(&fields[i * 97 % fields.len()]);
            let at = Instant::now();
            let checked = gate.check(Act, shown, at);
            let took = at.elapsed().as_nanos();
            assert!(checked.is_ok());
            took
        })
        .collect();
    ns.sort_unstable();
    (ns[n / 2], ns[n * 99 / 100])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "issue" => {
            let token = TokenAt::New(args[3].clone().into());
            issue(Path::new(&args[2]), Role::Viewer, "added", &token).unwrap();
        }
        "finish" => {
            let gate = Gate::<Act>::open(&principals(1).0, Path::new(&args[2])).unwrap();
            match gate.finish() {
                Ok((_, head)) => println!("head written: {head}"),
                Err(e) => println!("{e}"),
            }
        }
        "time" => {
            let (who, right) = principals(256);
            let gate = Gate::<Act>::open(&who, Path::new(&args[2])).unwrap();
            let (median, p99) = time(&gate, &right, 20_000);
            println!("256 principals, admitted: median {median} ns, p99 {p99} ns, 20000 decisions");
            let wide = RefusalRate {
                per_second: u32::MAX,
                burst: u32::MAX,
            };
            let other = format!("{}.refused", args[2]);
            let gate = Gate::<Act>::open_at_rate(&who, Path::new(&other), wide).unwrap();
            let wrong = vec![b"Bearer no-principal's-token-0123456789abcdef".to_vec()];
            let (median, p99) = time(&gate, &wrong, 20_000);
            println!("256 principals, refused and written: median {median} ns, p99 {p99} ns");
        }
        other => panic!("unknown command {other}"),
    }
}
