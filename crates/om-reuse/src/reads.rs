//! The reads of a recorded session: PR-MEM-2 stage A's events (packet DAG-4).
//!
//! Provenance: written in this repository (packet DAG-4). Reads the relay's
//! recorded request bodies once (this crate is at the edge, §3.2) into typed
//! sessions; the lookup arms in [`crate::mem2`] see only these.
//!
//! A *read* is a tool result of `file_read` (`file P ...`), `symbol_read`
//! (`symbol P::S ...`) or `seam_walk` (`seams of P::S ...`); a refused result
//! is not one. Its node is the file path `P`. Request `i` carries `N_i`, the
//! messages new since request `i - 1`; the history must grow by appending
//! (checked: a session whose messages are rewritten is refused by name).

use crate::corpus::{bad, json, read, Edge, Split};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::path::Path;

/// One tool call of a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallNode {
    /// The file it read, if its result was a read.
    pub file: Option<u32>,
}

/// One read: a call's result that read a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadEv {
    pub call: u32,
    pub file: u32,
    /// Ids of the result text under the session's tokenizer.
    pub cost: u32,
    /// SHA-256 of the result text (same text, same item content).
    pub text_sha: [u8; 32],
    pub text: String,
}

/// One answered request's new messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Req {
    /// Calls whose results are in `N_i`, in order.
    pub calls: Vec<u32>,
    pub reads: Vec<ReadEv>,
    /// Calls known once `N_i` is read (every call of `N_1` to `N_i`).
    pub calls_known: u32,
    /// All new message text of `N_i`, joined by newlines.
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    pub name: String,
    pub split: Split,
    /// File paths, indexed by node id, in first-read order.
    pub files: Vec<String>,
    pub calls: Vec<CallNode>,
    pub reqs: Vec<Req>,
}

/// The path a read result names, or `None` if the result is not a read.
pub fn read_path(tool: &str, content: &str) -> Option<String> {
    let rest = match tool {
        "file_read" => content.strip_prefix("file ")?,
        "symbol_read" => content.strip_prefix("symbol ")?,
        "seam_walk" => content.strip_prefix("seams of ")?,
        _ => return None,
    };
    let word = rest.split([' ', '\n']).next()?;
    let path = match word.find("::") {
        Some(k) => &word[..k],
        None => word,
    };
    (!path.is_empty()).then(|| path.to_string())
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

/// The text of a message's `content`, as the relay recorded it.
fn content_text(m: &serde_json::Value) -> String {
    match &m["content"] {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Read one session folder (`record/exchanges/*.request.json`).
pub fn load_session(edge: &Edge, dir: &Path, name: &str, split: Split) -> Result<Session, OmError> {
    let ex = dir.join("record").join("exchanges");
    let mut seqs: Vec<String> = std::fs::read_dir(&ex)
        .map_err(|e| OmError::Refused(format!("om-reuse: {} ({e})", ex.display())))?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|f| f.strip_suffix(".request.json").map(str::to_string))
        .collect();
    seqs.sort();
    // The same filter as the corpus: an exchange the upstream refused has no
    // reply and is not a request the engine would serve.
    let mut bodies = Vec::new();
    for q in &seqs {
        let Ok(resp) = read(&ex.join(format!("{q}.response.body"))) else {
            continue;
        };
        let Ok(r) = serde_json::from_slice::<serde_json::Value>(&resp) else {
            continue;
        };
        if r["choices"][0]["message"].is_null() {
            continue;
        }
        let p = ex.join(format!("{q}.request.json"));
        bodies.push(json(&read(&p)?, &p)?);
    }
    if bodies.is_empty() {
        return Err(bad(format!("{} holds no answered exchange", ex.display())));
    }
    let mut files: Vec<String> = Vec::new();
    let mut file_ix: BTreeMap<String, u32> = BTreeMap::new();
    let mut calls: Vec<CallNode> = Vec::new();
    let mut call_ix: BTreeMap<String, (u32, String)> = BTreeMap::new();
    let mut reqs = Vec::new();
    let mut prev: Vec<serde_json::Value> = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        let msgs = body["messages"]
            .as_array()
            .ok_or_else(|| bad(format!("{name}: request {i} has no messages")))?;
        if msgs.len() < prev.len() || msgs[..prev.len()] != prev[..] {
            return Err(bad(format!(
                "{name}: request {i} rewrites earlier messages; reads need an appending history"
            )));
        }
        let mut req = Req {
            calls: Vec::new(),
            reads: Vec::new(),
            calls_known: 0,
            text: String::new(),
        };
        for m in &msgs[prev.len()..] {
            let text = content_text(m);
            if !req.text.is_empty() {
                req.text.push('\n');
            }
            req.text.push_str(&text);
            match m["role"].as_str() {
                Some("assistant") => {
                    for c in m["tool_calls"].as_array().map_or(&[][..], |v| v) {
                        let id = c["id"].as_str().unwrap_or("").to_string();
                        let tool = c["function"]["name"].as_str().unwrap_or("").to_string();
                        let n = u32::try_from(calls.len()).map_err(|_| bad("calls".into()))?;
                        calls.push(CallNode { file: None });
                        if call_ix.insert(id.clone(), (n, tool)).is_some() {
                            return Err(bad(format!("{name}: tool call id {id} repeats")));
                        }
                    }
                }
                Some("tool") => {
                    let id = m["tool_call_id"].as_str().unwrap_or("");
                    let (c, tool) = call_ix
                        .get(id)
                        .cloned()
                        .ok_or_else(|| bad(format!("{name}: result for unknown call {id}")))?;
                    req.calls.push(c);
                    if let Some(path) = read_path(&tool, &text) {
                        let f = match file_ix.get(&path) {
                            Some(&f) => f,
                            None => {
                                let f =
                                    u32::try_from(files.len()).map_err(|_| bad("files".into()))?;
                                files.push(path.clone());
                                file_ix.insert(path, f);
                                f
                            }
                        };
                        calls[c as usize].file = Some(f);
                        let cost = edge.program.ingress(text.as_bytes())?.ids.len();
                        req.reads.push(ReadEv {
                            call: c,
                            file: f,
                            cost: u32::try_from(cost).map_err(|_| bad("cost".into()))?,
                            text_sha: sha(text.as_bytes()),
                            text,
                        });
                    }
                }
                _ => {}
            }
        }
        req.calls_known = u32::try_from(calls.len()).map_err(|_| bad("calls".into()))?;
        prev = msgs.clone();
        reqs.push(req);
    }
    Ok(Session {
        name: name.to_string(),
        split,
        files,
        calls,
        reqs,
    })
}

#[cfg(test)]
mod tests {
    use super::read_path;

    #[test]
    fn a_read_names_its_file() {
        assert_eq!(
            read_path("file_read", "file a/b.rs lines 1..=3 of 3 (x)").as_deref(),
            Some("a/b.rs")
        );
        assert_eq!(
            read_path("symbol_read", "symbol a/b.rs::S bytes 1..2").as_deref(),
            Some("a/b.rs")
        );
        assert_eq!(
            read_path("seam_walk", "seams of a/b.rs::S (graph)").as_deref(),
            Some("a/b.rs")
        );
        assert_eq!(read_path("file_read", "refused: no such file"), None);
        assert_eq!(read_path("shell", "file a/b.rs"), None);
    }
}
