//! Typed Python facts, linked only within the latest file inventory.
//! Provenance: written here for PLE, 2026-12-31.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Def,
    Class,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Access {
    Reads,
    Writes,
    Names,
}

#[derive(Deserialize)]
struct Definition(Kind, String, u32, u32);
#[derive(Deserialize)]
struct Import(String, Option<String>, String, u32);
#[derive(Deserialize)]
struct Call(String, String, u32);
#[derive(Deserialize)]
struct Touch(String, Access, String, u32);

#[derive(Deserialize)]
struct Facts {
    defs: BTreeMap<String, Definition>,
    imports: BTreeMap<String, Import>,
    calls: Vec<Call>,
    touches: Vec<Touch>,
    ambiguous: BTreeSet<String>,
}

#[derive(Deserialize)]
struct Revision(String, String, usize, Option<Facts>);
#[derive(Deserialize)]
struct Snapshot(Vec<String>, Vec<Revision>);

struct Source {
    digest: String,
    bytes: usize,
    facts: Facts,
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct Id(usize);
struct Symbol {
    path: String,
    name: String,
    calls: BTreeSet<Id>,
    guesses: BTreeSet<String>,
    callers: BTreeSet<(Id, u32)>,
}

#[derive(Default)]
pub(super) struct Index {
    root: String,
    files: BTreeMap<String, Arc<Source>>,
    symbols: Vec<Symbol>,
    readers: BTreeMap<String, BTreeSet<Id>>,
    writes: BTreeMap<Id, Vec<(String, u32)>>,
    ids: BTreeMap<String, BTreeMap<String, Id>>,
}

#[derive(Clone, Default)]
pub(crate) struct Cache(Arc<Mutex<Arc<Index>>>);

impl Cache {
    pub(super) fn current(&self) -> Arc<Index> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    // Never hold a lock across the container round trip. Each reply refers
    // only to its own snapshot, even with two overlapping requests.
    pub(super) fn accept(
        &self,
        old: &Arc<Index>,
        root: &str,
        wire: &str,
        query: &str,
    ) -> Result<(String, usize, usize), &'static str> {
        if wire.len() > 8 << 20 {
            return Err("oversized graph");
        }
        let data = STANDARD
            .decode(wire.trim())
            .map_err(|_| "invalid graph encoding")?;
        let bytes = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&data, 6 << 20)
            .map_err(|_| "invalid or oversized graph")?;
        let Snapshot(notices, rows) =
            serde_json::from_slice(&bytes).map_err(|_| "invalid graph facts")?;
        let mut files = BTreeMap::new();
        let mut parsed = 0;
        let mut remaining = 4usize << 20;
        for Revision(path, digest, size, facts) in rows {
            remaining = remaining.checked_sub(size).ok_or("oversized graph facts")?;
            if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err("invalid revision");
            }
            let source = if let Some(facts) = facts {
                parsed += 1;
                Arc::new(Source {
                    digest,
                    bytes: size,
                    facts,
                })
            } else {
                old.files
                    .get(&path)
                    .filter(|s| old.root == root && s.digest == digest && s.bytes == size)
                    .cloned()
                    .ok_or("unknown graph revision")?
            };
            if files.insert(path, source).is_some() {
                return Err("duplicate source");
            }
        }
        let count = files.len();
        let index = if parsed == 0 && root == old.root && count == old.files.len() {
            old.clone()
        } else {
            Arc::new(Index::link(root, files))
        };
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = index.clone();
        let mut text = if let Some(name) = query.strip_prefix("impact:") {
            index.impact(name.trim())
        } else {
            index.render(query)
        };
        if !notices.is_empty() {
            text = format!("{}\n{text}", notices.join("\n"));
        }
        Ok((super::clip(text.trim_end(), super::MOST), parsed, count))
    }
}

impl Index {
    pub(super) fn known(&self, root: &str) -> String {
        if self.root != root {
            return "{}".into();
        }
        let entries: BTreeMap<_, _> = self.files.values().map(|s| (&s.digest, s.bytes)).collect();
        serde_json::to_string(&entries).expect("hex keys and sizes")
    }

    fn module(&self, path: &str, module: &str) -> Option<&str> {
        let mut base = Path::new(path).parent()?;
        let name = module.trim_start_matches('.');
        for _ in 1..module.len() - name.len() {
            base = base.parent()?;
        }
        if name.is_empty() {
            return self
                .files
                .get_key_value(base.join("__init__.py").to_str()?)
                .map(|(k, _)| k.as_str());
        }
        let at = base.join(name.replace('.', "/"));
        let mut matches = [at.with_extension("py"), at.join("__init__.py")]
            .into_iter()
            .filter_map(|p| {
                self.files
                    .get_key_value(p.to_str()?)
                    .map(|(k, _)| k.as_str())
            });
        let only = matches.next()?;
        matches.next().is_none().then_some(only)
    }

    fn resolve(&self, path: &str, call: &Call) -> Option<Id> {
        let Call(owner, name, line) = call;
        let (head, rest) = name.split_once('.').unwrap_or((name, ""));
        let f = &self.files[path].facts;
        if head == "self" && !rest.is_empty() && !rest.contains('.') {
            let class = owner.rsplit_once('.')?.0;
            if !matches!(f.defs.get(class)?.0, Kind::Class) || f.ambiguous.contains(rest) {
                return None;
            }
            return self.ids[path].get(&format!("{class}.{rest}")).copied();
        }
        if f.ambiguous.contains(head) {
            return None;
        }
        if f.defs.contains_key(head) {
            return self.ids[path].get(name).copied();
        }
        let Import(module, item, scope, at) = f.imports.get(head)?;
        if !scope.is_empty() && (scope != owner || line < at) {
            return None;
        }
        let (file, target) = match item {
            None => (self.module(path, module)?, rest.to_owned()),
            Some(item) => {
                let inner = format!(
                    "{module}{}{item}",
                    if module.ends_with('.') { "" } else { "." }
                );
                if let Some(p) = self.module(path, &inner).filter(|_| !rest.is_empty()) {
                    (p, rest.to_owned())
                } else {
                    (
                        self.module(path, module)?,
                        if rest.is_empty() {
                            item.clone()
                        } else {
                            format!("{item}.{rest}")
                        },
                    )
                }
            }
        };
        if target.is_empty()
            || self.files[file]
                .facts
                .ambiguous
                .contains(target.split('.').next()?)
        {
            return None;
        }
        self.ids[file].get(&target).copied()
    }

    fn link(root: &str, files: BTreeMap<String, Arc<Source>>) -> Self {
        let mut graph = Self {
            root: root.into(),
            files,
            ..Self::default()
        };
        for (path, src) in &graph.files {
            let ids = graph.ids.entry(path.clone()).or_default();
            for name in std::iter::once("").chain(src.facts.defs.keys().map(String::as_str)) {
                ids.insert(name.into(), Id(graph.symbols.len()));
                graph.symbols.push(Symbol {
                    path: path.clone(),
                    name: name.into(),
                    calls: BTreeSet::new(),
                    guesses: BTreeSet::new(),
                    callers: BTreeSet::new(),
                });
            }
        }
        for (path, src) in &graph.files {
            for Touch(owner, access, file, line) in &src.facts.touches {
                let Some(&id) = graph.ids[path].get(owner) else {
                    continue;
                };
                match access {
                    Access::Reads => {
                        graph.readers.entry(file.clone()).or_default().insert(id);
                    }
                    Access::Writes => graph
                        .writes
                        .entry(id)
                        .or_default()
                        .push((file.clone(), *line)),
                    Access::Names => {}
                }
            }
            for call in &src.facts.calls {
                let Some(&id) = graph.ids[path].get(&call.0) else {
                    continue;
                };
                if let Some(target) = graph.resolve(path, call) {
                    graph.symbols[id.0].calls.insert(target);
                    graph.symbols[target.0].callers.insert((id, call.2));
                } else {
                    graph.symbols[id.0].guesses.insert(call.1.clone());
                }
            }
        }
        graph
    }

    fn place(&self, id: Id) -> String {
        let s = &self.symbols[id.0];
        if s.name.is_empty() {
            s.path.clone()
        } else {
            format!("{}:{}", s.path, s.name)
        }
    }

    fn render(&self, q: &str) -> String {
        let mut out = String::new();
        for (path, src) in &self.files {
            let f = &src.facts;
            let mut body = String::new();
            let mut defs: Vec<_> = f.defs.iter().filter(|(name, _)| name.contains(q)).collect();
            defs.sort_by_key(|(_, def)| def.2);
            for (name, Definition(kind, args, start, end)) in defs {
                let kind = match kind {
                    Kind::Class => "class",
                    Kind::Def => "def",
                };
                let _ = writeln!(body, "  {kind} {name}{args} lines {start}-{end}");
                let sym = &self.symbols[self.ids[path][name].0];
                listing(
                    &mut body,
                    "calls, static",
                    sym.calls.iter().map(|&id| self.place(id)),
                );
                listing(&mut body, "calls, by name", sym.guesses.iter().cloned());
                listing(
                    &mut body,
                    "called, static",
                    sym.callers
                        .iter()
                        .map(|&(id, line)| format!("{}@{line}", self.place(id))),
                );
                if body.len() > super::MOST {
                    break;
                }
            }
            for Touch(owner, access, what, line) in &f.touches {
                if body.len() > super::MOST {
                    break;
                }
                if owner.contains(q) || what.contains(q) {
                    let verb = match access {
                        Access::Reads => "reads",
                        Access::Writes => "writes",
                        Access::Names => "names",
                    };
                    let _ = write!(body, "  {verb} {what:?} at line {line}");
                    if !owner.is_empty() {
                        let _ = write!(body, " in {owner}");
                    }
                    body.push('\n');
                }
            }
            if q.is_empty() {
                let top = &self.symbols[self.ids[path][""].0];
                listing(
                    &mut body,
                    "when run, calls",
                    top.calls
                        .iter()
                        .map(|&id| self.place(id))
                        .chain(top.guesses.iter().cloned()),
                );
                let imports: BTreeSet<_> = f.imports.values().map(|i| &i.0).collect();
                listing(
                    &mut body,
                    "imports",
                    imports.into_iter().map(|m| {
                        self.module(path, m)
                            .map_or_else(|| m.clone(), |p| format!("{m} (={p})"))
                    }),
                );
            }
            if !body.is_empty() || q.is_empty() {
                let _ = write!(out, "file {path} [revision {}]\n{body}", &src.digest[..12]);
            }
            if out.len() > super::MOST {
                break;
            }
        }
        out
    }

    fn impact(&self, name: &str) -> String {
        let mut queue = VecDeque::new();
        let mut seen = BTreeSet::new();
        let mut enqueue = |queue: &mut VecDeque<_>, id, depth, via| {
            if seen.len() <= 64 && seen.insert(id) {
                queue.push_back((id, depth, via));
            }
        };
        if let Some(file) = name.strip_prefix("file:") {
            for &reader in self.readers.get(file).into_iter().flatten() {
                enqueue(&mut queue, reader, 0, Some(file));
            }
        } else if !name.is_empty() {
            for (i, s) in self.symbols.iter().enumerate() {
                if s.name == name || (name.contains(':') && self.place(Id(i)) == name) {
                    enqueue(&mut queue, Id(i), 0, None);
                }
            }
        }
        if queue.is_empty() {
            return String::new();
        }
        let mut out = String::from("Candidates to recheck. Static callers and exact literal path matches assume a shared working directory. Dynamic calls and paths may be missing.\n");
        let mut shown = 0;
        while let Some((id, depth, via)) = queue.pop_front() {
            if shown >= 64 || out.len() > super::MOST {
                out.push_str("[more dependents omitted]");
                break;
            }
            shown += 1;
            let s = &self.symbols[id.0];
            let src = &self.files[&s.path];
            let _ = writeln!(
                out,
                "hop {depth}: {} [revision {}]",
                self.place(id),
                &src.digest[..12]
            );
            if let Some(path) = via {
                let _ = writeln!(out, "  reads {path:?}");
            }
            for &(caller, _) in &s.callers {
                enqueue(&mut queue, caller, depth + 1, None);
            }
            for (path, line) in self.writes.get(&id).into_iter().flatten() {
                let _ = writeln!(out, "  writes {path:?} at line {line}");
                if out.len() > super::MOST {
                    break;
                }
                for &reader in self.readers.get(path).into_iter().flatten() {
                    enqueue(&mut queue, reader, depth + 1, Some(path.as_str()));
                }
            }
        }
        out
    }
}

fn listing(out: &mut String, label: &str, items: impl Iterator<Item = String>) {
    for (n, item) in items.enumerate() {
        if out.len() > super::MOST {
            break;
        }
        if n == 0 {
            let _ = write!(out, "    {label}: ");
        } else {
            out.push_str(", ");
        }
        out.push_str(&item);
    }
    if !out.ends_with('\n') && !out.is_empty() {
        out.push('\n');
    }
}
