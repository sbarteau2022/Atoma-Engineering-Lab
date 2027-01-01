//! Counterfactual plans for the operator. No benchmark or actuator.
//! Provenance: written here for AtomaIntelligence, 2026-12-31.
//!
//! Each point comes from the caller's actual planner. An automatic width
//! may change with context, so even adjacent verdicts are local evidence,
//! never a claim that every shorter context fits.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub context: u32,
    pub width: Option<u32>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Comparison {
    pub accepted: Request,
    pub running: u32,
    /// Adjacent trial on the same axis when the search met a refusal.
    pub refused: Option<Request>,
}

/// Walk one axis. Halve a refused request until a plan passes. From a
/// passing request try twice its size. Bisect a mixed pair until adjacent.
/// At most 65 planner calls, including on the full u32 domain.
fn probe(
    start: u32,
    floor: u32,
    point: impl Fn(u32) -> Request,
    plan: &impl Fn(Request) -> Option<u32>,
) -> Option<Comparison> {
    if start < floor || floor == 0 {
        return None;
    }
    let mut at = start;
    let mut upper = None;
    let mut running = loop {
        if let Some(n) = plan(point(at)) {
            break n;
        }
        if at == floor {
            return None;
        }
        upper = Some(at);
        at = (at / 2).max(floor);
    };
    if upper.is_none() {
        let next = at.saturating_mul(2);
        if next != at {
            if let Some(n) = plan(point(next)) {
                at = next;
                running = n;
            } else {
                upper = Some(next);
            }
        }
    }
    if let Some(mut high) = upper {
        while high - at > 1 {
            let mid = at + (high - at) / 2;
            if let Some(n) = plan(point(mid)) {
                at = mid;
                running = n;
            } else {
                high = mid;
            }
        }
        upper = Some(high);
    }
    Some(Comparison {
        accepted: point(at),
        running,
        refused: upper.map(point),
    })
}

/// Hold width constant when allowed. For automatic-only schedulers pass
/// no minimum. Never replace a refused explicit width with automatic mode.
pub fn compare(
    request: Request,
    resolved_width: Option<u32>,
    minimum_width: Option<u32>,
    plan: impl Fn(Request) -> Option<u32>,
) -> Vec<Comparison> {
    if request.context == 0 || request.width == Some(0) {
        return Vec::new();
    }
    let mut results = Vec::new();
    let width = request
        .width
        .or(resolved_width.filter(|_| minimum_width.is_some()));
    let context = |width| {
        probe(
            request.context,
            1,
            |context| Request { context, width },
            &plan,
        )
    };
    if let Some(row) = context(width) {
        results.push(row);
    }
    if let Some(min) = minimum_width {
        if let Some(row) = probe(
            width.unwrap_or(min),
            min,
            |n| Request {
                width: Some(n),
                ..request
            },
            &plan,
        ) {
            results.push(row);
        }
        if results.is_empty() && width != Some(min) {
            // Both constraints may need relaxing at once.
            if let Some(row) = context(Some(min)) {
                results.push(row);
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_axes_must_change_and_the_next_token_fails() {
        let request = Request {
            context: 4096,
            width: Some(128),
        };
        let rows = compare(request, None, Some(2), |r| {
            let w = r.width?;
            (w * r.context.div_ceil(64) <= 17).then_some(w)
        });
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].running, 2);
        assert_eq!(rows[0].accepted.context, 512);
        assert_eq!(rows[0].refused.unwrap().context, 513);
    }

    #[test]
    fn a_passing_request_tries_twice_its_size_then_bisects() {
        let request = Request {
            context: 100,
            width: None,
        };
        let rows = compare(request, None, None, |r| (r.context <= 250).then_some(1));
        assert_eq!(rows[0].accepted.context, 200);
        assert_eq!(rows[0].refused, None);
        let rows = compare(request, None, None, |r| (r.context <= 150).then_some(1));
        assert_eq!(rows[0].accepted.context, 150);
        assert_eq!(rows[0].refused.unwrap().context, 151);
    }

    #[test]
    fn bounded_even_with_disconnected_regions_and_auto_only() {
        let calls = std::cell::Cell::new(0);
        let request = Request {
            context: u32::MAX,
            width: None,
        };
        let rows = compare(request, None, None, |r| {
            assert!(r.width.is_none());
            calls.set(calls.get() + 1);
            (r.context <= 3 || r.context == 10).then_some(7)
        });
        assert!(calls.get() <= 65);
        assert_eq!(rows[0].accepted.context, 3);
        assert_eq!(rows[0].refused.unwrap().context, 4);
        assert!(compare(request, None, Some(2), |_| None).is_empty());
        let rows = compare(request, Some(u32::MAX), Some(1), |r| r.width);
        assert!(rows.iter().all(|r| r.refused.is_none()));
    }
}
