//! What a test subagent hands back: the contract its dispatcher will issue,
//! computed as the dispatcher computes it, and answers read off the tree.
//!
//! Provenance: written in this repository (packet GOVERN-2, 2026-12-24). No
//! code from other repositories.

use super::dispatch::COMMIT;
use om_code::contract::{differences, issue, issue_over, moved, Tree};
use om_contract::{Answer, Contract, Handback, Place, Side, Taken};
use om_harness_model::govern::Prediction;
use om_harness_model::handback::{ask_for, HeldTree};
use om_harness_model::slice_command::{canonical_exclusions, commit_hex};
use std::path::Path;

pub fn tree(dir: &Path) -> HeldTree {
    let commit = commit_hex(COMMIT).unwrap();
    let exclusions = canonical_exclusions(vec![], false).unwrap();
    HeldTree::now(dir, &commit, &exclusions).unwrap()
}

/// What a slice was asked, and the two trees its answer is about.
pub struct Work<'a> {
    pub id: &'a str,
    pub slice: &'a str,
    pub predictions: &'a [Prediction],
    pub touched: &'a [(&'a str, &'a str)],
    /// The nodes of an earlier run.
    pub earlier: &'a [String],
    pub base: &'a Path,
    pub after: &'a Path,
}

impl Work<'_> {
    /// The contract as issued, and as it stands over what was changed.
    pub fn contracts(&self) -> (Contract, Contract) {
        let (base, after) = (tree(self.base), tree(self.after));
        let touched = self.touched.iter();
        let touched = touched
            .map(|(p, n)| (p.to_string(), n.to_string()))
            .collect();
        let earlier = self.earlier.to_vec();
        let ask = ask_for(
            self.slice,
            self.id,
            COMMIT,
            touched,
            self.predictions,
            earlier,
        );
        let first = issue(base.code(), &ask).unwrap();
        let last = issue_over(base.code(), &ask, &moved(base.code(), after.code())).unwrap();
        (first, last)
    }

    /// An honest handback of `c`: every place opened and quoted, `Changed`
    /// nowhere, each reason its own.
    pub fn answers(&self, c: &Contract) -> Handback {
        let (base, after) = (tree(self.base), tree(self.after));
        let seen = differences(&base, &after);
        Handback {
            contract: c.digest(),
            places: c.places.iter().map(|p| holds(&base, p)).collect(),
            context: c
                .context
                .iter()
                .map(|r| (Taken::Uses, format!("the work was done with {r} in view")))
                .collect(),
            also: seen
                .also
                .iter()
                .map(|p| (p.clone(), "what the packet asks for".to_string()))
                .collect(),
            untouched: c
                .touched
                .iter()
                .filter(|t| !seen.moved.contains(t) && !seen.reworded.contains(t))
                .map(|(p, n)| (p.clone(), n.clone(), "it needed no change here".to_string()))
                .collect(),
            bounds: vec![],
        }
    }
}

fn holds(base: &HeldTree, p: &Place) -> Answer {
    let text = String::from_utf8(base.read(&p.path).unwrap()).unwrap();
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let name = p.within.rsplit("::").next().unwrap();
    let quotes = match (p.side, p.sites.as_slice()) {
        (Side::Caller, []) => {
            let writes = |l: &&&str| p.writes.iter().any(|w| l.contains(w.as_str()));
            vec![lines.iter().find(writes).unwrap().to_string()]
        }
        (Side::Caller, sites) => sites
            .iter()
            .map(|s| lines[s.line as usize - 1].to_string())
            .collect(),
        (Side::Dependency, _) => {
            let s = p.sites[0];
            let own = text[s.start as usize..s.end as usize]
                .lines()
                .map(str::trim);
            let mut own = own.filter(|l| !l.contains(name) && !l.starts_with("//") && l.len() > 8);
            vec![own.next().unwrap().to_string()]
        }
    };
    Answer::Holds {
        quotes,
        // Long, as a careful answer is: a handback of a few places is some
        // thousands of bytes.
        because: format!(
            "{} in {} reads the value alone{}",
            p.within,
            p.path,
            ", and nothing else of it".repeat(60)
        ),
    }
}

/// The peer's line for a `finish` that hands back `text`.
pub fn finish(id: &str, text: &str) -> String {
    let args = serde_json::json!({ "summary": text });
    format!("call\t{id}\tfinish\t{args}")
}

/// `line`, served only when the request holds `bytes`: how a test sees what
/// the model was shown.
pub fn shown_first(bytes: &str, line: &str) -> String {
    format!("needs\t{bytes}\t{line}")
}
