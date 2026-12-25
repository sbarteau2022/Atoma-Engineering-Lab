//! The route table of ONE_MIND.md §3.4.2.1, as one constant (API5, API9).
//!
//! Each route has one class fixed here, and nowhere else; a test reads the
//! table in ONE_MIND.md and fails when the two differ, so the document and
//! the edge cannot drift apart. A route not in this table does not exist.
//!
//! Provenance: written in this repository (packet EDGE-6, 2026-12-24). No
//! source file is carried.

use crate::view::{Limits, Method, RouteRow};

/// Who may use a route (the gate's route class at the edge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(ts_rs::TS))]
#[cfg_attr(test, ts(rename_all = "snake_case"))]
pub enum RouteClass {
    /// No credential: liveness, and the page's own files.
    Public,
    /// Any principal (viewer, operator, owner).
    Read,
    /// An operator on its own runs, an owner on any.
    Act,
    /// The owner only. No route of [`ROUTES`] has it.
    Own,
}

/// Every route the edge serves: method, path pattern (`{run}` and `{digest}`
/// are 64 lowercase hex digits, `{file}` a name in the page's manifest), class.
pub const ROUTES: &[(Method, &str, RouteClass)] = &[
    (Method::Get, "/healthz", RouteClass::Public),
    (Method::Get, "/", RouteClass::Public),
    (Method::Get, "/app/{file}", RouteClass::Public),
    (Method::Get, "/v1/edge", RouteClass::Read),
    (Method::Get, "/v1/runs", RouteClass::Read),
    (Method::Post, "/v1/runs", RouteClass::Act),
    (Method::Get, "/v1/runs/{run}", RouteClass::Read),
    (Method::Get, "/v1/runs/{run}/events", RouteClass::Read),
    (Method::Post, "/v1/runs/{run}/seat", RouteClass::Act),
    (Method::Get, "/v1/receipts/{digest}", RouteClass::Read),
    (Method::Post, "/v1/runs/{run}/replay", RouteClass::Act),
    (Method::Get, "/v1/facts", RouteClass::Read),
];

/// The most runs one `GET /v1/runs` answers.
pub const MAX_RUNS_PAGE: u32 = 100;
/// The most bytes of task text `POST /v1/runs` takes.
pub const MAX_TASK_BYTES: u32 = 16 * 1024;

/// The table as `GET /v1/edge` shows it.
pub fn rows() -> Vec<RouteRow> {
    ROUTES
        .iter()
        .map(|&(method, path, class)| RouteRow {
            method,
            path: path.to_string(),
            class,
        })
        .collect()
}

/// The limits as `GET /v1/edge` shows them.
pub fn limits() -> Limits {
    Limits {
        runs_page: MAX_RUNS_PAGE,
        task_bytes: MAX_TASK_BYTES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G-EDGE-1, first clause: the edge serves only the routes of §3.4.2.1,
    /// each with the class written there. Reads the route table of that
    /// section of ONE_MIND.md.
    #[test]
    fn the_table_is_the_one_in_one_mind() {
        let doc =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../ONE_MIND.md"))
                .unwrap();
        let start = doc
            .find("#### 3.4.2.1 ")
            .expect("§3.4.2.1 is in ONE_MIND.md");
        let section = &doc[start..];
        let section = &section[..section.find("\n### ").unwrap()];
        let mut written = Vec::new();
        for line in section.lines() {
            let Some(rest) = line.strip_prefix("| `") else {
                continue;
            };
            let (route, rest) = rest.split_once('`').unwrap();
            let (method, path) = route.split_once(' ').unwrap();
            let path = path.split('?').next().unwrap();
            let class = rest.trim_start_matches(" | ").split(' ').next().unwrap();
            written.push((method.to_string(), path.to_string(), class.to_string()));
        }
        let ours: Vec<_> = ROUTES
            .iter()
            .map(|(m, p, c)| (m.word().to_uppercase(), p.to_string(), c.word().to_string()))
            .collect();
        assert_eq!(written, ours);
    }

    #[test]
    fn a_route_is_listed_once() {
        for (i, a) in ROUTES.iter().enumerate() {
            for b in &ROUTES[i + 1..] {
                assert!((a.0, a.1) != (b.0, b.1), "{} {} twice", a.0.word(), a.1);
            }
        }
    }
}
