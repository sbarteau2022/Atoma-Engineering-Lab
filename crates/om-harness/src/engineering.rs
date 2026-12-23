//! The engineering-manifest checker (packet PH-2, ONE_MIND.md §8.4.8).
//!
//! Provenance: the rules, the numbers and the finding codes are
//! `engineering_verify.py` of `sbarteau2022/PLE-Harness` at `8dc2ff0`
//! (`/Users/alexbutkovich/dev/src-ple-harness/engineering_verify.py`, 187
//! lines). No Python is carried. This module is typed values only: the JSON
//! document is parsed in `om-harness-mcp`, which calls [`verify`] with the
//! canonical bytes it hashed.
//!
//! Every check the Python function raises or records is here, and none is
//! added. A finding is a code, an id and a detail. `passed` is
//! `findings.is_empty()` (the source's own word, line 159); it is not a
//! harness approval.
//!
//! # Stated limit
//!
//! `time_unit` and `flow_unit`, when states are present, must be nonempty
//! strings. Python treats any truthy value as present and stringifies it in
//! a finding. The PLE cases are strings. A non-string unit is refused.

use crate::digest::sha256;

/// `engineering_verify.py` line 18.
pub const UNITS: [&str; 4] = ["mm", "m", "in", "ft"];
/// `engineering_verify.py` line 19.
pub const MAX_ITEMS: usize = 200;
/// `engineering_verify.py` line 20. `1e9`, exactly 1_000_000_000.
pub const BOUND: f64 = 1e9;
/// `engineering_verify.py` line 21.
pub const TOL: f64 = 1e-8;
/// `engineering_verify.py` line 48. The message says `250000`.
pub const MAX_MANIFEST_BYTES: usize = 250_000;
/// `engineering_verify.py` line 162.
pub const SCOPE: &str =
    "declared manifest invariants only; not CAD, IFC, CFD, or field certification";

/// A manifest value, already decoded. Not JSON: the edge crate builds it.
#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

/// One finding. `engineering_verify.py` lines 54-55: code, id, detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub code: String,
    pub id: String,
    pub detail: String,
}

/// `engineering_verify.py` lines 159-160.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checks {
    pub components: usize,
    pub connections: usize,
    pub states: usize,
    pub junctions: usize,
}

/// The report `verify` returns when the manifest is well-formed enough to
/// check. Findings may still be nonempty; that is not an error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub passed: bool,
    pub checks: Checks,
    pub findings: Vec<Finding>,
    pub input_sha256: String,
    pub scope: &'static str,
}

/// Checks `manifest`. `canonical` is the canonical JSON of that manifest
/// (the bytes `json.dumps(..., sort_keys=True, separators=(",", ":"),
/// allow_nan=False)` would emit). The 250_000 byte cap and `input_sha256`
/// are of those bytes (`engineering_verify.py` lines 47-49 and 161).
///
/// `Err` is a `ValueError` message from the source, the first one it would
/// raise. Findings accumulated before a raise are dropped, as they are there.
pub fn verify(manifest: &Value, canonical: &[u8]) -> Result<Report, String> {
    let map = match manifest {
        Value::Map(entries) => entries.as_slice(),
        _ => return Err("manifest must be an object".to_string()),
    };
    if canonical.len() > MAX_MANIFEST_BYTES {
        return Err("manifest exceeds 250000 bytes".to_string());
    }
    let units = match field(map, "units") {
        Some(Value::Str(s)) if UNITS.contains(&s.as_str()) => s.clone(),
        _ => return Err("units must be mm, m, in, or ft".to_string()),
    };

    let mut findings = Vec::new();
    let component_items = items(map, "components", "components")?;
    if component_items.is_empty() {
        return Err("manifest requires at least one component".to_string());
    }

    let components = parse_components(&component_items, &mut findings)?;
    check_box_overlaps(&components, &mut findings);

    let connection_items = items(map, "connections", "connections")?;
    let (connections, graph) = parse_connections(&components, &connection_items, &mut findings)?;

    let routes = items(map, "required_routes", "required_routes")?;
    check_required_routes(&graph, &routes, &mut findings)?;

    let clearances = items(map, "clearances", "clearances")?;
    check_clearances(&components, &clearances, &units, &mut findings)?;

    let states = items(map, "states", "states")?;
    if !states.is_empty()
        && (unit_text(map, "time_unit").is_none() || unit_text(map, "flow_unit").is_none())
    {
        return Err("states require time_unit and flow_unit".to_string());
    }
    let flow_unit = unit_text(map, "flow_unit").unwrap_or_default();
    let junction_items = junction_list(map)?;
    let junctions = parse_junctions(&components, &junction_items, &mut findings)?;

    check_states(
        &components,
        &junctions,
        &states,
        &connections,
        &flow_unit,
        &mut findings,
    )?;

    Ok(Report {
        passed: findings.is_empty(),
        checks: Checks {
            components: components.len(),
            connections: connections.len(),
            states: states.len(),
            junctions: junctions.len(),
        },
        findings,
        input_sha256: sha256(canonical).to_string(),
        scope: SCOPE,
    })
}

fn parse_components(
    component_items: &[Value],
    findings: &mut Vec<Finding>,
) -> Result<Vec<(String, Box6)>, String> {
    let mut components: Vec<(String, Box6)> = Vec::new();
    for c in component_items {
        let cmap = object(c, "components")?;
        let cid = id_of(field(cmap, "id"), "component id")?;
        if components.iter().any(|(id, _)| id == &cid) {
            return Err(format!("duplicate component: {cid}"));
        }
        let box_map = match field(cmap, "box") {
            Some(Value::Map(entries)) => entries.as_slice(),
            _ => return Err(format!("component {cid} needs box")),
        };
        let mut pos = [0.0; 3];
        let mut dim = [0.0; 3];
        for (i, key) in ["x", "y", "z"].iter().enumerate() {
            pos[i] = number(field(box_map, key), &format!("{cid}.{key}"))?;
        }
        for (i, key) in ["dx", "dy", "dz"].iter().enumerate() {
            dim[i] = number(field(box_map, key), &format!("{cid}.{key}"))?;
        }
        // Line 69-70.
        if dim.iter().any(|d| *d <= 0.0) {
            findings.push(finding(
                "nonpositive_dimension",
                &cid,
                "box dimensions must be positive",
            ));
        }
        // Line 71-72. A missing source is the same as a blank one.
        let source_ok = match field(cmap, "source") {
            Some(Value::Str(s)) => !s.trim().is_empty(),
            _ => false,
        };
        if !source_ok {
            findings.push(finding(
                "missing_source",
                &cid,
                "drawing or specification reference required",
            ));
        }
        components.push((cid, Box6 { pos, dim }));
    }
    Ok(components)
}

fn check_box_overlaps(components: &[(String, Box6)], findings: &mut Vec<Finding>) {
    // Lines 75-85. A nonpositive box is not tested for overlap.
    for i in 0..components.len() {
        if components[i].1.dim.iter().any(|d| *d <= 0.0) {
            continue;
        }
        for j in (i + 1)..components.len() {
            if components[j].1.dim.iter().any(|d| *d <= 0.0) {
                continue;
            }
            if axis_overlap(&components[i].1, &components[j].1) {
                findings.push(finding(
                    "box_overlap",
                    &format!("{}|{}", components[i].0, components[j].0),
                    "axis-aligned boxes overlap; inspect whether this is intentional",
                ));
            }
        }
    }
}

fn parse_connections(
    components: &[(String, Box6)],
    connection_items: &[Value],
    findings: &mut Vec<Finding>,
) -> Result<(Connections, Graph), String> {
    let mut connections: Connections = Vec::new();
    let mut graph: Graph = components
        .iter()
        .map(|(id, _)| (id.clone(), Vec::new()))
        .collect();
    for e in connection_items {
        let emap = object(e, "connections")?;
        let eid = id_of(field(emap, "id"), "connection id")?;
        if connections.iter().any(|(id, _, _)| id == &eid) {
            return Err(format!("duplicate connection: {eid}"));
        }
        let src = id_of(field(emap, "from"), "connection from")?;
        let dst = id_of(field(emap, "to"), "connection to")?;
        let known = components.iter().any(|(id, _)| id == &src)
            && components.iter().any(|(id, _)| id == &dst);
        if !known {
            // Line 95.
            findings.push(finding(
                "unknown_endpoint",
                &eid,
                &format!("{src} -> {dst}"),
            ));
        } else if let Some((_, next)) = graph.iter_mut().find(|(id, _)| id == &src) {
            next.push(dst.clone());
        }
        connections.push((eid, src, dst));
    }
    Ok((connections, graph))
}

fn check_required_routes(
    graph: &[(String, Vec<String>)],
    route_items: &[Value],
    findings: &mut Vec<Finding>,
) -> Result<(), String> {
    for route in route_items {
        let rmap = object(route, "required_routes")?;
        let src = id_of(field(rmap, "from"), "route from")?;
        let dst = id_of(field(rmap, "to"), "route to")?;
        let known =
            graph.iter().any(|(id, _)| id == &src) && graph.iter().any(|(id, _)| id == &dst);
        if !known {
            // Line 102.
            findings.push(finding(
                "unknown_route_endpoint",
                &format!("{src}|{dst}"),
                "route endpoint is not a component",
            ));
            continue;
        }
        if !reaches(graph, &src, &dst) {
            // Line 111.
            findings.push(finding(
                "disconnected_route",
                &format!("{src}|{dst}"),
                "no directed path",
            ));
        }
    }
    Ok(())
}

fn check_clearances(
    components: &[(String, Box6)],
    clearance_items: &[Value],
    units: &str,
    findings: &mut Vec<Finding>,
) -> Result<(), String> {
    for gap in clearance_items {
        let gmap = object(gap, "clearances")?;
        let left = id_of(field(gmap, "a"), "clearance a")?;
        let right = id_of(field(gmap, "b"), "clearance b")?;
        let axis = match field(gmap, "axis") {
            Some(Value::Str(s)) if matches!(s.as_str(), "x" | "y" | "z") => s.clone(),
            _ => return Err("clearance axis must be x, y, or z".to_string()),
        };
        let minimum = number(field(gmap, "min"), "clearance min")?;
        if minimum < 0.0 {
            return Err("clearance min must be nonnegative".to_string());
        }
        let ai = components.iter().position(|(id, _)| id == &left);
        let bi = components.iter().position(|(id, _)| id == &right);
        let (Some(ai), Some(bi)) = (ai, bi) else {
            // Line 122.
            findings.push(finding(
                "unknown_clearance_component",
                &format!("{left}|{right}"),
                "component missing",
            ));
            continue;
        };
        let axis_i = match axis.as_str() {
            "x" => 0,
            "y" => 1,
            _ => 2,
        };
        let a = &components[ai].1;
        let b = &components[bi].1;
        let actual = (b.pos[axis_i] - (a.pos[axis_i] + a.dim[axis_i]))
            .max(a.pos[axis_i] - (b.pos[axis_i] + b.dim[axis_i]))
            .max(0.0);
        if actual + TOL < minimum {
            // Line 127. `{actual:g}` and `{minimum:g}`.
            findings.push(finding(
                "insufficient_clearance",
                &format!("{left}|{right}"),
                &format!(
                    "{axis} gap {} < {} {units}",
                    python_g(actual),
                    python_g(minimum)
                ),
            ));
        }
    }
    Ok(())
}

fn parse_junctions(
    components: &[(String, Box6)],
    junction_items: &[Value],
    findings: &mut Vec<Finding>,
) -> Result<Vec<String>, String> {
    let mut junctions = Vec::new();
    for node in junction_items {
        let name = id_of(Some(node), "junction")?;
        if !components.iter().any(|(id, _)| id == &name) {
            // Line 138.
            findings.push(finding(
                "unknown_junction",
                &name,
                "junction is not a component",
            ));
        }
        junctions.push(name);
    }
    Ok(junctions)
}

fn check_states(
    components: &[(String, Box6)],
    junctions: &[String],
    states: &[Value],
    connections: &[(String, String, String)],
    flow_unit: &str,
    findings: &mut Vec<Finding>,
) -> Result<(), String> {
    let connection_ids: Vec<&str> = connections.iter().map(|(id, _, _)| id.as_str()).collect();
    let mut previous: Option<f64> = None;
    for (index, state) in states.iter().enumerate() {
        let smap = object(state, "states")?;
        let t = number(field(smap, "time"), &format!("state {index} time"))?;
        if previous.is_some_and(|p| t <= p) {
            // Line 143.
            findings.push(finding(
                "nonmonotonic_time",
                &index.to_string(),
                "timestamps must strictly increase",
            ));
        }
        previous = Some(t);
        let flows = match field(smap, "flows") {
            Some(Value::Map(entries)) => entries.as_slice(),
            _ => return Err(format!("state {index} flows must be an object")),
        };
        let flow_ids: Vec<&str> = flows.iter().map(|(k, _)| k.as_str()).collect();
        let mismatch = !same_set(&flow_ids, &connection_ids);
        if mismatch {
            // Line 149.
            findings.push(finding(
                "flow_ids_mismatch",
                &index.to_string(),
                "flows must contain exactly the declared connection IDs",
            ));
        }
        let mut numeric = Vec::with_capacity(flows.len());
        for (eid, value) in flows {
            numeric.push((
                eid.clone(),
                number(Some(value), &format!("state {index} flow {eid}"))?,
            ));
        }
        if mismatch {
            continue;
        }
        for node in junctions {
            if !components.iter().any(|(id, _)| id == node) {
                continue;
            }
            let mut net = 0.0;
            let mut sum_abs = 0.0;
            for (eid, value) in &numeric {
                sum_abs += value.abs();
                let Some((_, src, dst)) = connections.iter().find(|(id, _, _)| id == eid) else {
                    continue;
                };
                let incoming = if dst == node { 1.0 } else { 0.0 };
                let outgoing = if src == node { 1.0 } else { 0.0 };
                net += value * (incoming - outgoing);
            }
            let scale = 1.0_f64.max(sum_abs);
            if net.abs() > TOL * scale {
                // Line 158. `{net:g}`.
                findings.push(finding(
                    "flow_imbalance",
                    &format!("{index}|{node}"),
                    &format!("net {} {flow_unit}", python_g(net)),
                ));
            }
        }
    }
    Ok(())
}

fn finding(code: &str, id: &str, detail: &str) -> Finding {
    Finding {
        code: code.to_string(),
        id: id.to_string(),
        detail: detail.to_string(),
    }
}

fn field<'a>(map: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    map.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn object<'a>(value: &'a Value, name: &str) -> Result<&'a [(String, Value)], String> {
    match value {
        Value::Map(entries) => Ok(entries.as_slice()),
        _ => Err(format!("{name} entries must be objects")),
    }
}

fn items(map: &[(String, Value)], key: &str, name: &str) -> Result<Vec<Value>, String> {
    let value = match field(map, key) {
        None => return Ok(Vec::new()),
        Some(v) => v,
    };
    match value {
        Value::List(xs) if xs.len() <= MAX_ITEMS => {
            if xs.iter().all(|x| matches!(x, Value::Map(_))) {
                Ok(xs.clone())
            } else {
                Err(format!("{name} entries must be objects"))
            }
        }
        _ => Err(format!("{name} must be a list of at most {MAX_ITEMS}")),
    }
}

fn junction_list(map: &[(String, Value)]) -> Result<Vec<Value>, String> {
    match field(map, "junctions") {
        None => Ok(Vec::new()),
        Some(Value::List(xs)) if xs.len() <= MAX_ITEMS => Ok(xs.clone()),
        _ => Err("junctions must be a bounded list".to_string()),
    }
}

/// A nonempty string of at most 80 characters. Line 38-41. `len` is
/// characters, as Python's `len` on a `str`.
fn id_of(value: Option<&Value>, name: &str) -> Result<String, String> {
    match value {
        Some(Value::Str(s)) if !s.is_empty() && s.chars().count() <= 80 => Ok(s.clone()),
        _ => Err(format!(
            "{name} must be a nonempty ID of at most 80 characters"
        )),
    }
}

/// Line 24-27. A bool is not a number. The absolute value may equal [`BOUND`]
/// and may not pass it.
fn number(value: Option<&Value>, name: &str) -> Result<f64, String> {
    let bad = || format!("{name} must be a finite bounded number");
    match value {
        Some(Value::Int(i)) => {
            if i.unsigned_abs() > 1_000_000_000 {
                Err(bad())
            } else {
                Ok(*i as f64)
            }
        }
        Some(Value::Float(f)) => {
            if !f.is_finite() || f.abs() > BOUND {
                Err(bad())
            } else {
                Ok(*f)
            }
        }
        _ => Err(bad()),
    }
}

type Connections = Vec<(String, String, String)>;
type Graph = Vec<(String, Vec<String>)>;

struct Box6 {
    pos: [f64; 3],
    dim: [f64; 3],
}

fn axis_overlap(a: &Box6, b: &Box6) -> bool {
    (0..3).all(|k| {
        let left = a.pos[k].max(b.pos[k]);
        let right = (a.pos[k] + a.dim[k]).min(b.pos[k] + b.dim[k]);
        left < right - TOL
    })
}

/// The source's depth-first walk (lines 104-109). Only reachability matters.
fn reaches(graph: &[(String, Vec<String>)], src: &str, dst: &str) -> bool {
    let mut seen = vec![src.to_string()];
    let mut pending = vec![src.to_string()];
    while let Some(cur) = pending.pop() {
        let Some((_, nexts)) = graph.iter().find(|(id, _)| id == &cur) else {
            continue;
        };
        for nxt in nexts {
            if !seen.iter().any(|s| s == nxt) {
                seen.push(nxt.clone());
                pending.push(nxt.clone());
            }
        }
    }
    seen.iter().any(|s| s == dst)
}

fn same_set(left: &[&str], right: &[&str]) -> bool {
    let mut a: Vec<&str> = left.to_vec();
    let mut b: Vec<&str> = right.to_vec();
    a.sort_unstable();
    b.sort_unstable();
    a.dedup();
    b.dedup();
    a == b
}

/// Nonempty string. Python would also accept any other truthy value; the
/// PLE cases are strings, and a non-string is not taken as a unit.
fn unit_text(map: &[(String, Value)], key: &str) -> Option<String> {
    match field(map, key) {
        Some(Value::Str(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Python `format(value, "g")` (default precision 6). Used for the gap and
/// the net (`engineering_verify.py` lines 127 and 158).
pub fn python_g(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    let neg = value.is_sign_negative();
    let x = value.abs();
    if x == 0.0 {
        return if neg {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let mut exp = floor_log10(x);
    let scale = 10f64.powi(5 - exp);
    let mut sig = (x * scale).round();
    if sig >= 1_000_000.0 {
        sig /= 10.0;
        exp += 1;
    }
    if sig <= 0.0 {
        return if neg {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let digits = format!("{:06}", sig as i64);
    let sign = if neg { "-" } else { "" };
    if !(-4..6).contains(&exp) {
        let chars: Vec<char> = digits.chars().collect();
        let mut frac: String = chars[1..].iter().collect();
        while frac.ends_with('0') {
            frac.pop();
        }
        let mant = if frac.is_empty() {
            chars[0].to_string()
        } else {
            format!("{}.{}", chars[0], frac)
        };
        let exp_sign = if exp >= 0 { '+' } else { '-' };
        format!("{sign}{mant}e{exp_sign}{:02}", exp.abs())
    } else if exp >= 0 {
        let chars: Vec<char> = digits.chars().collect();
        let int_len = (exp + 1) as usize;
        let int_part: String = chars[..int_len].iter().collect();
        let mut frac: String = chars[int_len..].iter().collect();
        while frac.ends_with('0') {
            frac.pop();
        }
        if frac.is_empty() {
            format!("{sign}{int_part}")
        } else {
            format!("{sign}{int_part}.{frac}")
        }
    } else {
        let mut frac = "0".repeat((-exp - 1) as usize);
        frac.push_str(&digits);
        while frac.ends_with('0') {
            frac.pop();
        }
        format!("{sign}0.{frac}")
    }
}

fn floor_log10(x: f64) -> i32 {
    let mut e = x.log10().floor() as i32;
    let pow = 10f64.powi(e);
    if x < pow {
        e -= 1;
    } else if x >= pow * 10.0 {
        e += 1;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_g_matches_the_ple_formats() {
        let cases = [
            (0.0, "0"),
            (1.0, "1"),
            (2.0, "2"),
            (0.5, "0.5"),
            (-1.0, "-1"),
            (1e-8, "1e-08"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (1_000_000.0, "1e+06"),
            (999_999.0, "999999"),
            (1.23456789, "1.23457"),
            (1.25e-7, "1.25e-07"),
            (10.0, "10"),
            (1e9, "1e+09"),
            (0.000123456, "0.000123456"),
            (1.5, "1.5"),
        ];
        for (value, want) in cases {
            assert_eq!(python_g(value), want, "{value}");
        }
        assert_eq!(python_g(-0.0), "-0");
    }
}
