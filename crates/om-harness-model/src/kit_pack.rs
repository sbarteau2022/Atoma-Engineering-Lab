//! Packs of a kit (packet PACK-1, ONE_MIND.md §8.4.53): one category of
//! work, its skills, its tools, the MCP tools it needs and the tools it
//! calculates with, kept together so a run loads a whole silo in one call
//! instead of looking skills up one at a time.
//!
//! Provenance: written in this repository (packet PACK-1, 2026-12-25), on the
//! owner's decision of 2026-12-25 03:05Z to build a pack registry on top of
//! the kit. The shape follows the PLE thread's ask: discipline packs, a
//! per-task subset of the evaluator's MCP apps, calculation tools named per
//! pack, loading deterministic and cheap in tokens.
//!
//! A pack is `packs/NAME/PACK.md` in the kit's `live/` tree. Its front matter
//! is a skill's (`name:` equal to the folder, `description:`) and four
//! optional lists, comma separated: `skills:` and `tools:` (the kit's own,
//! which must exist), `mcp:` (tools of the run's MCP server) and `calc:`
//! (tools the pack calculates with, each one of its `tools` or `mcp`). The
//! body is the pack's practice. A pack is pinned with the rest of the kit by
//! the manifest digest and changes only as the kit does (propose, trial,
//! review, apply).
//!
//! The tool `load_pack` reads a rendering made when the run lays out its kit:
//! the pack's line and body, then each of its skills' bodies in the pack's
//! order, then its tools. The rendering is a pure function of the tree, so
//! the same kit gives the same bytes. `om-loop --pack NAME` (repeatable)
//! chooses the packs whose tools a run offers: their kit tools in place of
//! every kit tool, and their MCP tools beside the `--mcp-tool`s.

use crate::kit::{entry_of, Entry, Tree};
use std::fs;
use std::path::Path;

/// The most packs a kit holds.
pub const MAX_PACKS: usize = 64;
/// The most names one list of a pack holds.
pub const MAX_PACK_LIST: usize = 64;
/// The directory of a run's rendered packs, beside `OUT/kit`.
pub const RUN_PACKS: &str = "kit-packs";
/// The tool that loads a pack.
pub const LOAD_PACK: &str = "load_pack";

/// The keys of a pack's front matter.
const KEYS: [&str; 6] = ["name", "description", "skills", "tools", "mcp", "calc"];

/// A pack, as its `PACK.md` declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pack {
    pub entry: Entry,
    pub skills: Vec<String>,
    pub tools: Vec<String>,
    pub mcp: Vec<String>,
    pub calc: Vec<String>,
}

fn mcp_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Reads `packs/NAME/PACK.md`. The names of its lists are checked for their
/// form here; [`check_refs`] checks that the kit holds the ones it names.
pub fn pack_of(path: &str, folder: &str, bytes: &[u8]) -> Result<Pack, String> {
    let entry = entry_of(path, folder, bytes)?;
    let fault = |why: String| format!("the kit file {path}: {why}");
    // entry_of has checked the front matter's frame.
    let text = std::str::from_utf8(bytes).map_err(|_| fault("not UTF-8".to_string()))?;
    let rest = &text[4..];
    let front = match rest.find("\n---\n") {
        Some(end) => &rest[..end],
        None => rest.strip_suffix("\n---").unwrap_or(rest),
    };
    let mut lists: [(&str, Option<Vec<String>>); 4] = [
        ("skills", None),
        ("tools", None),
        ("mcp", None),
        ("calc", None),
    ];
    for line in front.lines() {
        // Fail loud: a misspelt key (`tool:`) would leave the pack without
        // its tools and say nothing.
        let key = line.split(':').next().unwrap_or("");
        if !line.contains(':') || !KEYS.contains(&key) {
            return Err(fault(format!(
                "its front matter has the line {line:?}; a pack's keys are {}",
                KEYS.join(", ")
            )));
        }
        for (key, slot) in lists.iter_mut() {
            let Some(v) = line.strip_prefix(&format!("{key}:")) else {
                continue;
            };
            if slot.is_some() {
                return Err(fault(format!("its front matter names `{key}` twice")));
            }
            let mut names: Vec<String> = Vec::new();
            for n in v.split(',').map(str::trim).filter(|n| !n.is_empty()) {
                if !mcp_name(n) {
                    return Err(fault(format!(
                        "`{key}` names {n:?}, which is not 1 to 64 bytes of [A-Za-z0-9._-]"
                    )));
                }
                if names.iter().any(|m| m == n) {
                    return Err(fault(format!("`{key}` names {n:?} twice")));
                }
                names.push(n.to_string());
            }
            if names.len() > MAX_PACK_LIST {
                return Err(fault(format!(
                    "`{key}` names {} tools or skills, more than {MAX_PACK_LIST}",
                    names.len()
                )));
            }
            *slot = Some(names);
        }
    }
    let [skills, tools, mcp, calc] = lists.map(|(_, v)| v.unwrap_or_default());
    if let Some(c) = calc.iter().find(|c| !tools.contains(c) && !mcp.contains(c)) {
        return Err(fault(format!(
            "`calc` names {c:?}, which is neither one of its `tools` nor one of its `mcp`"
        )));
    }
    if let Some(t) = tools.iter().find(|t| mcp.contains(t)) {
        return Err(fault(format!("{t:?} is in both `tools` and `mcp`")));
    }
    Ok(Pack {
        entry,
        skills,
        tools,
        mcp,
        calc,
    })
}

/// The packs of a tree, in name order.
pub fn packs(tree: &Tree) -> Vec<Pack> {
    tree.files
        .iter()
        .filter_map(
            |(path, bytes)| match path.split('/').collect::<Vec<_>>()[..] {
                ["packs", name, "PACK.md"] => Some(pack_of(path, name, bytes).expect("checked")),
                _ => None,
            },
        )
        .collect()
}

/// Every skill and kit tool a pack names is in the tree.
pub fn check_refs(files: &[(String, Vec<u8>)]) -> Result<(), String> {
    let has = |p: String| files.iter().any(|(f, _)| *f == p);
    for (path, bytes) in files {
        let ["packs", name, "PACK.md"] = path.split('/').collect::<Vec<_>>()[..] else {
            continue;
        };
        let pack = pack_of(path, name, bytes)?;
        if let Some(s) = pack
            .skills
            .iter()
            .find(|s| !has(format!("skills/{s}/SKILL.md")))
        {
            return Err(format!("{path}: the kit holds no skill {s:?}"));
        }
        if let Some(t) = pack
            .tools
            .iter()
            .find(|t| !has(format!("tools/{t}/TOOL.md")))
        {
            return Err(format!(
                "{path}: the kit holds no tool {t:?} (an MCP tool goes in `mcp`)"
            ));
        }
    }
    Ok(())
}

/// What `load_pack` answers for `pack`: its line and body, its skills'
/// bodies in its order, then its tools. A pure function of the tree.
pub fn render(pack: &Pack, skills: &[Entry]) -> String {
    let mut out = format!("pack {}: {}\n", pack.entry.name, pack.entry.description);
    if !pack.entry.body.is_empty() {
        out.push('\n');
        out.push_str(&pack.entry.body);
        out.push('\n');
    }
    for name in &pack.skills {
        let s = skills
            .iter()
            .find(|s| &s.name == name)
            .expect("check_refs holds");
        out.push_str(&format!("\n[skill {}] {}\n", s.name, s.description));
        if !s.body.is_empty() {
            out.push_str(&s.body);
            out.push('\n');
        }
    }
    let offered: Vec<&str> = pack
        .tools
        .iter()
        .chain(&pack.mcp)
        .map(String::as_str)
        .collect();
    if !offered.is_empty() {
        out.push_str(&format!("\nTools of this pack: {}.\n", offered.join(", ")));
    }
    if !pack.calc.is_empty() {
        out.push_str(&format!(
            "Calculate with {}: do no arithmetic in your head.\n",
            pack.calc.join(", ")
        ));
    }
    out
}

/// Writes `OUT/kit-packs/NAME.md` for every pack of the tree (the directory
/// is made even when there are none). Returns its absolute path.
pub fn lay_out(out: &Path, tree: &Tree, skills: &[Entry]) -> Result<std::path::PathBuf, String> {
    let dir = out.join(RUN_PACKS);
    if dir.exists() {
        return Err(format!(
            "{} already exists; use an empty directory",
            dir.display()
        ));
    }
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for p in packs(tree) {
        let path = dir.join(format!("{}.md", p.entry.name));
        fs::write(&path, render(&p, skills))
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    fs::canonicalize(&dir).map_err(|e| format!("cannot resolve {}: {e}", dir.display()))
}

/// The packs `--pack` names, each in the tree, none twice.
pub fn chosen(tree: &Tree, names: &[String]) -> Result<Vec<Pack>, String> {
    let all = packs(tree);
    let mut out: Vec<Pack> = Vec::new();
    for n in names {
        let Some(p) = all.iter().find(|p| &p.entry.name == n) else {
            let held: Vec<&str> = all.iter().map(|p| p.entry.name.as_str()).collect();
            return Err(format!(
                "--pack {n}: the kit holds no such pack (it holds {held:?})"
            ));
        };
        if out.iter().any(|q| q.entry.name == p.entry.name) {
            return Err(format!("--pack {n} is named twice"));
        }
        out.push(p.clone());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACK: &str = "---\nname: structural\ndescription: Beams and frames.\nskills: beams\ntools: span\nmcp: excel_v2, code_execution\ncalc: span, code_execution\n---\nCheck units first.\n";

    #[test]
    fn a_pack_reads_its_lists_and_refuses_a_calc_tool_it_does_not_offer() {
        let p = pack_of("packs/structural/PACK.md", "structural", PACK.as_bytes()).unwrap();
        assert_eq!(p.skills, ["beams"]);
        assert_eq!(p.tools, ["span"]);
        assert_eq!(p.mcp, ["excel_v2", "code_execution"]);
        assert_eq!(p.calc, ["span", "code_execution"]);
        assert_eq!(p.entry.body, "Check units first.");
        let bad = PACK.replace("calc: span", "calc: freecad_mcp");
        let e = pack_of("packs/structural/PACK.md", "structural", bad.as_bytes()).unwrap_err();
        assert!(e.contains("neither one of its `tools`"), "{e}");
        let typo = PACK.replace("tools: span", "tool: span");
        let e = pack_of("p", "structural", typo.as_bytes()).unwrap_err();
        assert!(
            e.contains("\"tool: span\"") && e.contains("a pack's keys are"),
            "{e}"
        );
        let twice = PACK.replace("mcp: excel_v2,", "mcp: excel_v2, excel_v2,");
        assert!(pack_of("p", "structural", twice.as_bytes())
            .unwrap_err()
            .contains("twice"));
    }

    #[test]
    fn the_rendering_is_the_pack_then_its_skills_then_its_tools() {
        let p = pack_of("p", "structural", PACK.as_bytes()).unwrap();
        let skill = Entry {
            name: "beams".to_string(),
            description: "Size a beam.".to_string(),
            body: "Use the span tool.".to_string(),
        };
        let text = render(&p, &[skill]);
        assert_eq!(
            text,
            "pack structural: Beams and frames.\n\nCheck units first.\n\n[skill beams] Size a beam.\nUse the span tool.\n\nTools of this pack: span, excel_v2, code_execution.\nCalculate with span, code_execution: do no arithmetic in your head.\n"
        );
    }
}
