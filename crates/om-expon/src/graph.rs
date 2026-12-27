//! Recurrent Typed-IR DAG Codebase Graph engine: deterministic Tarjan SCC
//! cycle/feedback tagging, minimal context slicing, blast-radius analysis,
//! and static determinism radar.
//!
//! Provenance: written in this repository (2026-12-27). Pure Rust (`syn`),
//! zero JSON, zero Python, deterministic `BTreeMap`/`BTreeSet` ordering.

use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use syn::visit::{self, Visit};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GraphNodeKind {
    Crate,
    Module,
    Function,
    Struct,
    Enum,
    Trait,
    Test,
    FfiBoundary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNode {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub line: u32,
    pub kind: GraphNodeKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GraphEdgeKind {
    Calls,
    DependsOn,
    Implements,
    CrossesBoundary,
    Tests,
    RecurrentBackEdge,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GraphEdge {
    pub from: u32,
    pub to: u32,
    pub kind: GraphEdgeKind,
    pub scc_id: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentCycle {
    pub scc_id: u32,
    pub node_ids: Vec<u32>,
    pub node_names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinimalSlice {
    pub root_id: u32,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlastRadiusReport {
    pub changed_paths: Vec<String>,
    pub affected_nodes: Vec<GraphNode>,
    pub boundary_crossings: usize,
    pub affected_tests: Vec<String>,
}

/// Content-addressed recurrent typed-IR codebase graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentGraph {
    pub digest: Digest32,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub cycles: Vec<RecurrentCycle>,
}

impl RecurrentGraph {
    /// Build a deterministic graph from `(path, source_bytes)` Rust units and
    /// run Tarjan SCC to tag every recurrent cycle and feedback edge.
    pub fn from_rust_units(units: &[(String, String)]) -> Result<Self, String> {
        let mut sorted: Vec<(&String, &String)> = units.iter().map(|(p, s)| (p, s)).collect();
        sorted.sort_by_key(|(p, _)| *p);

        let mut nodes: Vec<GraphNode> = Vec::new();
        let mut name_to_ids: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut raw_calls: Vec<(u32, String)> = Vec::new();
        let mut ffi_nodes: BTreeSet<u32> = BTreeSet::new();

        for (path, src) in sorted {
            let file =
                syn::parse_file(src).map_err(|e| format!("graph parse error in {path}: {e}"))?;
            let mut collector = SymbolCollector {
                path: path.clone(),
                nodes: &mut nodes,
                name_to_ids: &mut name_to_ids,
                raw_calls: &mut raw_calls,
                ffi_nodes: &mut ffi_nodes,
                current_fn: None,
            };
            collector.visit_file(&file);
        }

        let mut edge_set: BTreeSet<(u32, u32, GraphEdgeKind)> = BTreeSet::new();
        for (caller, callee_name) in raw_calls {
            if let Some(targets) = name_to_ids.get(&callee_name) {
                for &callee in targets {
                    let kind = if ffi_nodes.contains(&callee) {
                        GraphEdgeKind::CrossesBoundary
                    } else if nodes[caller as usize].kind == GraphNodeKind::Test {
                        GraphEdgeKind::Tests
                    } else {
                        GraphEdgeKind::Calls
                    };
                    edge_set.insert((caller, callee, kind));
                }
            }
        }

        let n = nodes.len();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &(u, v, _) in &edge_set {
            adj[u as usize].push(v);
        }

        let sccs = tarjan_scc(&adj);
        let mut node_scc: Vec<Option<u32>> = vec![None; n];
        let mut cycles = Vec::new();
        for (idx, comp) in sccs.into_iter().enumerate() {
            let is_cycle =
                comp.len() > 1 || (comp.len() == 1 && adj[comp[0] as usize].contains(&comp[0]));
            if is_cycle {
                let scc_id = idx as u32;
                let mut sorted_comp = comp;
                sorted_comp.sort();
                let node_names = sorted_comp
                    .iter()
                    .map(|&id| nodes[id as usize].name.clone())
                    .collect();
                for &id in &sorted_comp {
                    node_scc[id as usize] = Some(scc_id);
                }
                cycles.push(RecurrentCycle {
                    scc_id,
                    node_ids: sorted_comp,
                    node_names,
                });
            }
        }

        let mut edges: Vec<GraphEdge> = Vec::new();
        for (u, v, kind) in edge_set {
            let scc_id = match (node_scc[u as usize], node_scc[v as usize]) {
                (Some(a), Some(b)) if a == b => Some(a),
                _ => None,
            };
            edges.push(GraphEdge {
                from: u,
                to: v,
                kind: if scc_id.is_some() && kind == GraphEdgeKind::Calls {
                    GraphEdgeKind::RecurrentBackEdge
                } else {
                    kind
                },
                scc_id,
            });
        }
        edges.sort();

        let digest = Self::compute_digest(&nodes, &edges);
        Ok(RecurrentGraph {
            digest,
            nodes,
            edges,
            cycles,
        })
    }

    fn compute_digest(nodes: &[GraphNode], edges: &[GraphEdge]) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"om-expon-recurrent-graph-v1");
        for n in nodes {
            h.update(n.id.to_le_bytes());
            h.update(n.path.as_bytes());
            h.update(n.name.as_bytes());
            h.update(n.line.to_le_bytes());
            h.update([n.kind as u8]);
        }
        for e in edges {
            h.update(e.from.to_le_bytes());
            h.update(e.to.to_le_bytes());
            h.update([e.kind as u8]);
            h.update(e.scc_id.unwrap_or(u32::MAX).to_le_bytes());
        }
        Digest32(h.finalize().into())
    }

    /// Extract a minimal dependency slice within `depth` hops of `symbol_name`.
    pub fn slice_symbol(&self, symbol_name: &str, depth: usize) -> Option<MinimalSlice> {
        let root = self.nodes.iter().find(|n| n.name == symbol_name)?;
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut frontier: Vec<(u32, usize)> = vec![(root.id, 0)];
        seen.insert(root.id);

        while let Some((cur, d)) = frontier.pop() {
            if d >= depth {
                continue;
            }
            for e in &self.edges {
                let next = if e.from == cur {
                    Some(e.to)
                } else if e.to == cur {
                    Some(e.from)
                } else {
                    None
                };
                if let Some(nx) = next {
                    if seen.insert(nx) {
                        frontier.push((nx, d + 1));
                    }
                }
            }
        }

        let nodes: Vec<GraphNode> = seen
            .iter()
            .map(|&id| self.nodes[id as usize].clone())
            .collect();
        let edges: Vec<GraphEdge> = self
            .edges
            .iter()
            .filter(|e| seen.contains(&e.from) && seen.contains(&e.to))
            .cloned()
            .collect();
        Some(MinimalSlice {
            root_id: root.id,
            nodes,
            edges,
        })
    }

    /// Compute reverse blast radius for edits touching `changed_paths`.
    pub fn blast_radius(&self, changed_paths: &[String]) -> BlastRadiusReport {
        let path_set: BTreeSet<&str> = changed_paths.iter().map(String::as_str).collect();
        let mut affected: BTreeSet<u32> = self
            .nodes
            .iter()
            .filter(|n| path_set.contains(n.path.as_str()))
            .map(|n| n.id)
            .collect();

        let mut stack: Vec<u32> = affected.iter().copied().collect();
        let mut boundary_crossings = 0usize;
        while let Some(cur) = stack.pop() {
            for e in &self.edges {
                if e.to == cur {
                    if e.kind == GraphEdgeKind::CrossesBoundary {
                        boundary_crossings += 1;
                    }
                    if affected.insert(e.from) {
                        stack.push(e.from);
                    }
                }
            }
        }

        let affected_nodes: Vec<GraphNode> = affected
            .iter()
            .map(|&id| self.nodes[id as usize].clone())
            .collect();
        let mut affected_tests: Vec<String> = affected_nodes
            .iter()
            .filter(|n| n.kind == GraphNodeKind::Test)
            .map(|n| format!("{}::{}", n.path, n.name))
            .collect();
        affected_tests.sort();
        BlastRadiusReport {
            changed_paths: changed_paths.to_vec(),
            affected_nodes,
            boundary_crossings,
            affected_tests,
        }
    }
}

struct SymbolCollector<'a> {
    path: String,
    nodes: &'a mut Vec<GraphNode>,
    name_to_ids: &'a mut BTreeMap<String, Vec<u32>>,
    raw_calls: &'a mut Vec<(u32, String)>,
    ffi_nodes: &'a mut BTreeSet<u32>,
    current_fn: Option<u32>,
}

impl<'a> SymbolCollector<'a> {
    fn push_node(&mut self, name: String, line: u32, kind: GraphNodeKind) -> u32 {
        let id = self.nodes.len() as u32;
        self.name_to_ids.entry(name.clone()).or_default().push(id);
        self.nodes.push(GraphNode {
            id,
            name,
            path: self.path.clone(),
            line,
            kind,
        });
        id
    }
}

impl<'a, 'ast> Visit<'ast> for SymbolCollector<'a> {
    fn visit_item_fn(&mut self, i: &'ast syn::ItemFn) {
        let is_test = i.attrs.iter().any(|a| a.path().is_ident("test"));
        let kind = if is_test {
            GraphNodeKind::Test
        } else {
            GraphNodeKind::Function
        };
        let id = self.push_node(
            i.sig.ident.to_string(),
            i.sig.ident.span().start().line as u32,
            kind,
        );
        let prev = self.current_fn.replace(id);
        visit::visit_item_fn(self, i);
        self.current_fn = prev;
    }

    fn visit_foreign_item_fn(&mut self, i: &'ast syn::ForeignItemFn) {
        let id = self.push_node(
            i.sig.ident.to_string(),
            i.sig.ident.span().start().line as u32,
            GraphNodeKind::FfiBoundary,
        );
        self.ffi_nodes.insert(id);
    }

    fn visit_item_struct(&mut self, i: &'ast syn::ItemStruct) {
        self.push_node(
            i.ident.to_string(),
            i.ident.span().start().line as u32,
            GraphNodeKind::Struct,
        );
        visit::visit_item_struct(self, i);
    }

    fn visit_item_enum(&mut self, i: &'ast syn::ItemEnum) {
        self.push_node(
            i.ident.to_string(),
            i.ident.span().start().line as u32,
            GraphNodeKind::Enum,
        );
        visit::visit_item_enum(self, i);
    }

    fn visit_expr_call(&mut self, i: &'ast syn::ExprCall) {
        if let Some(caller) = self.current_fn {
            if let syn::Expr::Path(p) = &*i.func {
                if let Some(seg) = p.path.segments.last() {
                    self.raw_calls.push((caller, seg.ident.to_string()));
                }
            }
        }
        visit::visit_expr_call(self, i);
    }
}

fn tarjan_scc(adj: &[Vec<u32>]) -> Vec<Vec<u32>> {
    struct State<'a> {
        adj: &'a [Vec<u32>],
        index: u32,
        indices: Vec<Option<u32>>,
        lowlink: Vec<u32>,
        on_stack: Vec<bool>,
        stack: Vec<u32>,
        out: Vec<Vec<u32>>,
    }
    impl<'a> State<'a> {
        fn strongconnect(&mut self, v: u32) {
            let vi = v as usize;
            self.indices[vi] = Some(self.index);
            self.lowlink[vi] = self.index;
            self.index += 1;
            self.stack.push(v);
            self.on_stack[vi] = true;

            for &w in &self.adj[vi] {
                let wi = w as usize;
                if self.indices[wi].is_none() {
                    self.strongconnect(w);
                    self.lowlink[vi] = self.lowlink[vi].min(self.lowlink[wi]);
                } else if self.on_stack[wi] {
                    self.lowlink[vi] = self.lowlink[vi].min(self.indices[wi].unwrap_or(0));
                }
            }

            if self.lowlink[vi] == self.indices[vi].unwrap_or(0) {
                let mut comp = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack[w as usize] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                self.out.push(comp);
            }
        }
    }

    let n = adj.len();
    let mut st = State {
        adj,
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        out: Vec::new(),
    };
    for v in 0..n {
        if st.indices[v].is_none() {
            st.strongconnect(v as u32);
        }
    }
    st.out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeterminismKind {
    UnorderedMapType,
    UnstableSort,
    TieSensitiveKeyExtremum,
    LossyCast,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterminismFinding {
    pub path: String,
    pub line: u32,
    pub kind: DeterminismKind,
    pub detail: String,
}

/// Static determinism radar scanning Rust source for nondeterminism hazards.
pub fn scan_determinism(path: &str, src: &str) -> Vec<DeterminismFinding> {
    let mut out = Vec::new();
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let ln = (idx + 1) as u32;
        if trimmed.contains("HashMap") || trimmed.contains("HashSet") {
            out.push(DeterminismFinding {
                path: path.to_string(),
                line: ln,
                kind: DeterminismKind::UnorderedMapType,
                detail:
                    "unordered hash collection (use BTreeMap/BTreeSet for deterministic output)"
                        .to_string(),
            });
        }
        if trimmed.contains("sort_unstable") {
            out.push(DeterminismFinding {
                path: path.to_string(),
                line: ln,
                kind: DeterminismKind::UnstableSort,
                detail: "sort_unstable can reorder tied keys".to_string(),
            });
        }
        if trimmed.contains("max_by_key") || trimmed.contains("min_by_key") {
            out.push(DeterminismFinding {
                path: path.to_string(),
                line: ln,
                kind: DeterminismKind::TieSensitiveKeyExtremum,
                detail: "max_by_key keeps LAST tie, min_by_key keeps FIRST tie".to_string(),
            });
        }
    }
    out
}
