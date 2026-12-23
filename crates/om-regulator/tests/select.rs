//! Provenance: ours. Packet J-7 (ONE_MIND.md §3.7.7): the bounded selector
//! of `evidence/intake/owner-papers/ACTIVE-INFERENCE-RESOURCE-POLICY-DESIGN.md`
//! as the tie-break below least F. One test per counterexample the paper
//! names (cheapest below the floor, wrong unit with zero cost, equal cost
//! ordered by information gain then quality then id, no candidates, quality
//! outside [0, 1], duplicate ids), the stated refusals, and an independent
//! reference by exhaustive enumeration on bounded raw-integer grids. Every
//! value is a hand-written raw Q32.31 integer; nothing here is measured.

use om_ir::q32::Q32_31;
use om_ir::OmError;
use om_regulator::free_energy::{argmin, argmin_bounded};
use om_regulator::ir::regulator::{FreeEnergyTerms, OptionTerms};
use om_regulator::select::{
    admissible, key, select, validate, Candidate, CandidateId, KeyField, Request, ResourceUnit,
    SelectRefusal,
};

const ONE: i64 = Q32_31::ONE.0;
const HALF: i64 = Q32_31::HALF.0;

fn cand(id: u64, cost: i64, ig: i64, q: i64) -> Candidate {
    Candidate {
        id: CandidateId(id),
        unit: ResourceUnit::Tokens,
        cost: Q32_31(cost),
        information_gain: Q32_31(ig),
        quality_lower_bound: Q32_31(q),
        reversible: true,
    }
}

fn req(remaining: i64, floor: i64) -> Request {
    Request {
        unit: ResourceUnit::Tokens,
        remaining: Q32_31(remaining),
        quality_floor: Q32_31(floor),
        require_reversible: false,
    }
}

fn chosen_id(r: &Request, cs: &[Candidate]) -> Result<u64, SelectRefusal> {
    select(r, cs).map(|i| cs[i].id.0)
}

fn ft(total: i64, admissible: bool) -> OptionTerms {
    OptionTerms {
        admissible,
        terms: FreeEnergyTerms {
            surprise: total,
            tokens: 0,
            micros: 0,
            pages: 0,
            total,
            cost: 0,
            info_gain: 0,
            numer: 0,
            denom: 0,
        },
    }
}

// ------------------------------------------------ the six counterexamples

#[test]
fn counterexample_1_cheapest_below_the_floor_is_not_chosen() {
    let cs = [cand(1, 1, ONE, HALF - 1), cand(2, 5, 0, HALF)];
    assert_eq!(chosen_id(&req(10 * ONE, HALF), &cs), Ok(2));
    // At the floor exactly, the cheapest is admissible and wins.
    let cs = [cand(1, 1, ONE, HALF), cand(2, 5, 0, HALF)];
    assert_eq!(chosen_id(&req(10 * ONE, HALF), &cs), Ok(1));
}

#[test]
fn counterexample_2_wrong_unit_with_zero_cost_is_refused() {
    let mut zero = cand(7, 0, ONE, ONE);
    zero.unit = ResourceUnit::Micros;
    let cs = [cand(1, 3, 0, ONE), zero];
    assert_eq!(
        select(&req(ONE, 0), &cs),
        Err(SelectRefusal::WrongUnit {
            id: CandidateId(7),
            expected: ResourceUnit::Tokens,
            found: ResourceUnit::Micros,
        })
    );
}

#[test]
fn counterexample_3_equal_cost_orders_by_information_gain_then_quality_then_id() {
    let r = req(ONE, 0);
    // Information gain first: the higher gain wins at equal cost, whatever
    // the quality and id.
    let cs = [cand(1, 4, HALF, ONE), cand(9, 4, HALF + 1, 0)];
    assert_eq!(chosen_id(&r, &cs), Ok(9));
    // Equal gain: the higher quality lower bound wins.
    let cs = [cand(1, 4, HALF, HALF), cand(9, 4, HALF, HALF + 1)];
    assert_eq!(chosen_id(&r, &cs), Ok(9));
    // Equal on all three: the least id wins.
    let cs = [
        cand(9, 4, HALF, HALF),
        cand(3, 4, HALF, HALF),
        cand(5, 4, HALF, HALF),
    ];
    assert_eq!(chosen_id(&r, &cs), Ok(3));
    // Cost dominates every later key.
    let cs = [cand(1, 5, ONE, ONE), cand(9, 4, 0, 0)];
    assert_eq!(chosen_id(&r, &cs), Ok(9));
    // The slice order never matters: every rotation and the reverse agree.
    let base = [
        cand(4, 4, HALF, HALF),
        cand(2, 4, HALF, HALF),
        cand(8, 4, HALF, ONE),
        cand(6, 4, HALF + 1, 0),
        cand(1, 5, ONE, ONE),
    ];
    for k in 0..base.len() {
        let mut v = base.to_vec();
        v.rotate_left(k);
        assert_eq!(chosen_id(&r, &v), Ok(6));
        v.reverse();
        assert_eq!(chosen_id(&r, &v), Ok(6));
    }
}

#[test]
fn counterexample_4_no_candidates_is_the_empty_set_refusal() {
    assert_eq!(
        select(&req(ONE, 0), &[]),
        Err(SelectRefusal::EmptyAdmissible {
            candidates: 0,
            throttled: 0,
            below_floor: 0,
            over_budget: 0,
            irreversible: 0,
        })
    );
}

#[test]
fn counterexample_5_quality_outside_the_unit_interval_is_refused() {
    let r = req(ONE, 0);
    for raw in [-1, ONE + 1, i64::MIN, i64::MAX] {
        assert_eq!(
            select(&r, &[cand(1, 0, 0, HALF), cand(2, 0, 0, raw)]),
            Err(SelectRefusal::QualityOutOfRange {
                id: CandidateId(2),
                raw
            })
        );
    }
    // Both ends of [0, 1] are inside.
    assert_eq!(
        chosen_id(&r, &[cand(1, 0, 0, 0), cand(2, 0, 0, ONE)]),
        Ok(2)
    );
}

#[test]
fn counterexample_6_duplicate_ids_are_refused() {
    let cs = [cand(1, 0, 0, ONE), cand(2, 1, 0, ONE), cand(1, 2, 0, ONE)];
    assert_eq!(
        select(&req(ONE, 0), &cs),
        Err(SelectRefusal::DuplicateId { id: CandidateId(1) })
    );
}

// ------------------------------------------------------- other refusals

#[test]
fn the_floor_blocking_every_candidate_is_a_named_refusal() {
    let mut irrev = cand(3, 2 * ONE, 0, 0);
    irrev.reversible = false;
    let cs = [cand(1, 0, 0, HALF - 1), cand(2, 0, 0, 0), irrev];
    let mut r = req(ONE, HALF);
    r.require_reversible = true;
    assert_eq!(
        select(&r, &cs),
        Err(SelectRefusal::EmptyAdmissible {
            candidates: 3,
            throttled: 0,
            below_floor: 3,
            over_budget: 1,
            irreversible: 1,
        })
    );
}

#[test]
fn budget_and_reversibility_filter() {
    // Cost equal to the remaining allocation is within it; one more is not.
    let cs = [cand(1, ONE + 1, 0, ONE), cand(2, ONE, 0, 0)];
    assert_eq!(chosen_id(&req(ONE, 0), &cs), Ok(2));
    // Reversibility filters only when asked.
    let mut irrev = cand(1, 0, 0, ONE);
    irrev.reversible = false;
    let cs = [irrev, cand(2, 1, 0, ONE)];
    assert_eq!(chosen_id(&req(ONE, 0), &cs), Ok(1));
    let mut r = req(ONE, 0);
    r.require_reversible = true;
    assert_eq!(chosen_id(&r, &cs), Ok(2));
}

#[test]
fn range_refusals_name_the_cause() {
    assert_eq!(
        select(&req(-1, 0), &[cand(1, 0, 0, 0)]),
        Err(SelectRefusal::NegativeBudget { raw: -1 })
    );
    assert_eq!(
        select(&req(ONE, ONE + 1), &[cand(1, 0, 0, 0)]),
        Err(SelectRefusal::FloorOutOfRange { raw: ONE + 1 })
    );
    assert_eq!(
        select(&req(ONE, -1), &[cand(1, 0, 0, 0)]),
        Err(SelectRefusal::FloorOutOfRange { raw: -1 })
    );
    assert_eq!(
        select(&req(ONE, 0), &[cand(4, -1, 0, 0)]),
        Err(SelectRefusal::NegativeCost {
            id: CandidateId(4),
            raw: -1
        })
    );
    for raw in [-1, ONE + 1] {
        assert_eq!(
            select(&req(ONE, 0), &[cand(4, 0, raw, 0)]),
            Err(SelectRefusal::InformationGainOutOfRange {
                id: CandidateId(4),
                raw
            })
        );
    }
    // The refusal reaches the crate's error type with its cause in the text.
    let e: OmError = SelectRefusal::DuplicateId { id: CandidateId(5) }.into();
    match e {
        OmError::Refused(t) => {
            assert!(t.starts_with("regulator.select: two candidates share an id"));
            assert!(t.contains("id=5"));
        }
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn a_key_that_does_not_negate_is_an_overflow_refusal() {
    let c = cand(3, 0, i64::MIN, 0);
    assert_eq!(
        key(&c),
        Err(SelectRefusal::Overflow {
            id: CandidateId(3),
            field: KeyField::InformationGain
        })
    );
    let c = cand(3, 0, 0, i64::MIN);
    assert_eq!(
        key(&c),
        Err(SelectRefusal::Overflow {
            id: CandidateId(3),
            field: KeyField::QualityLowerBound
        })
    );
    // Through `select`, validation refuses the same value first, by range.
    assert_eq!(
        select(&req(ONE, 0), &[c]),
        Err(SelectRefusal::QualityOutOfRange {
            id: CandidateId(3),
            raw: i64::MIN
        })
    );
    // The largest cost fits; the key is exact at the ends of the ranges.
    let k = key(&cand(1, i64::MAX, ONE, ONE)).unwrap();
    assert_eq!(
        (k.cost, k.neg_information_gain, k.neg_quality_lower_bound),
        (i64::MAX, -ONE, -ONE)
    );
    assert_eq!(
        chosen_id(&req(i64::MAX, 0), &[cand(1, i64::MAX, 0, 0)]),
        Ok(1)
    );
}

// ------------------------------------------------ the tie-break below F

#[test]
fn least_f_comes_first_and_the_selector_breaks_its_ties() {
    let r = req(10 * ONE, 0);
    // Option 0 is cheaper by the selector's cost, but option 1 has less F.
    let terms = [ft(5, true), ft(3, true), ft(3, true)];
    let cs = [
        cand(10, 0, ONE, ONE),
        cand(11, 2, 0, 0),
        cand(12, 2, HALF, 0),
    ];
    // Among the two at F = 3, equal cost, the higher information gain.
    assert_eq!(argmin_bounded(&terms, &r, &cs), Ok(2));
    // The lowest-index rule the regulator still uses would say 1.
    assert_eq!(argmin(&terms), Some(1));
    // The throttle removes option 2; option 1 is then alone at least F.
    let terms = [ft(5, true), ft(3, true), ft(3, false)];
    assert_eq!(argmin_bounded(&terms, &r, &cs), Ok(1));
    // The selector's filters remove option 1 too: the least F left is 0.
    let mut r2 = r;
    r2.remaining = Q32_31(1);
    assert_eq!(argmin_bounded(&terms, &r2, &cs), Ok(0));
}

#[test]
fn four_options_of_equal_f_resolve_by_the_key_alone() {
    let r = req(ONE, 0);
    let terms = [ft(7, true); 4];
    let cs = [
        cand(40, 3, HALF, HALF),
        cand(30, 3, HALF, HALF),
        cand(20, 3, HALF, HALF),
        cand(10, 4, ONE, ONE),
    ];
    assert_eq!(argmin_bounded(&terms, &r, &cs), Ok(2));
}

#[test]
fn bounded_argmin_refusals() {
    let r = req(ONE, HALF);
    assert_eq!(
        argmin_bounded(&[ft(1, true)], &r, &[]),
        Err(SelectRefusal::CountMismatch {
            options: 1,
            candidates: 0
        })
    );
    let terms = [ft(1, false), ft(2, true)];
    let cs = [cand(1, 0, 0, ONE), cand(2, 0, 0, 0)];
    assert_eq!(
        argmin_bounded(&terms, &r, &cs),
        Err(SelectRefusal::EmptyAdmissible {
            candidates: 2,
            throttled: 1,
            below_floor: 1,
            over_budget: 0,
            irreversible: 0,
        })
    );
    let cs = [cand(1, 0, 0, ONE), cand(1, 0, 0, ONE)];
    assert_eq!(
        argmin_bounded(&terms, &r, &cs),
        Err(SelectRefusal::DuplicateId { id: CandidateId(1) })
    );
    assert_eq!(
        argmin_bounded(&[], &r, &[]),
        Err(SelectRefusal::EmptyAdmissible {
            candidates: 0,
            throttled: 0,
            below_floor: 0,
            over_budget: 0,
            irreversible: 0,
        })
    );
}

// ---------------------------------- the independent enumeration reference

/// Admissibility written again from the paper's sentence, not shared with
/// the crate.
fn ref_admissible(r: &Request, c: &Candidate) -> bool {
    c.quality_lower_bound.0 >= r.quality_floor.0
        && c.cost.0 <= r.remaining.0
        && (c.reversible || !r.require_reversible)
}

/// `a` precedes `b` in the rule's order, written as nested comparisons
/// rather than a tuple.
fn ref_precedes(a: &Candidate, b: &Candidate) -> bool {
    if a.cost.0 != b.cost.0 {
        return a.cost.0 < b.cost.0;
    }
    if a.information_gain.0 != b.information_gain.0 {
        return a.information_gain.0 > b.information_gain.0;
    }
    if a.quality_lower_bound.0 != b.quality_lower_bound.0 {
        return a.quality_lower_bound.0 > b.quality_lower_bound.0;
    }
    a.id.0 < b.id.0
}

/// The reference: the unique admissible candidate that precedes every other
/// admissible one, by checking all pairs; `None` when none is admissible.
fn ref_select(r: &Request, cs: &[Candidate]) -> Option<usize> {
    let adm: Vec<usize> = (0..cs.len())
        .filter(|&i| ref_admissible(r, &cs[i]))
        .collect();
    let winners: Vec<usize> = adm
        .iter()
        .copied()
        .filter(|&i| adm.iter().all(|&j| j == i || ref_precedes(&cs[i], &cs[j])))
        .collect();
    assert!(winners.len() <= 1, "the reference found two minima");
    if !adm.is_empty() {
        assert_eq!(winners.len(), 1, "the reference found no minimum");
    }
    winners.first().copied()
}

const COSTS: [i64; 3] = [0, 1, ONE];
const GAINS: [i64; 3] = [0, 1, ONE];
const QUALS: [i64; 3] = [0, HALF, ONE];
const REMAINING: [i64; 3] = [0, 1, ONE];
const FLOORS: [i64; 3] = [0, HALF, ONE];

fn grid_candidates() -> Vec<(i64, i64, i64, bool)> {
    let mut v = Vec::new();
    for c in COSTS {
        for g in GAINS {
            for q in QUALS {
                for rev in [false, true] {
                    v.push((c, g, q, rev));
                }
            }
        }
    }
    v
}

fn grid_requests() -> Vec<Request> {
    let mut v = Vec::new();
    for rem in REMAINING {
        for fl in FLOORS {
            for rr in [false, true] {
                let mut r = req(rem, fl);
                r.require_reversible = rr;
                v.push(r);
            }
        }
    }
    v
}

fn mk(id: u64, t: (i64, i64, i64, bool)) -> Candidate {
    let mut c = cand(id, t.0, t.1, t.2);
    c.reversible = t.3;
    c
}

/// Every ordered triple of grid candidates (54^3) under every grid request
/// (18): 2,834,352 selections. Ids are a permutation of {0, 1, 2} that
/// varies with the triple, so the id key is exercised in every position.
#[test]
fn enumeration_reference_agrees_on_every_triple_of_the_grid() {
    let grid = grid_candidates();
    let requests = grid_requests();
    let perms: [[u64; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut points = 0u64;
    let mut refused = 0u64;
    for (a, &ta) in grid.iter().enumerate() {
        for (b, &tb) in grid.iter().enumerate() {
            for (c, &tc) in grid.iter().enumerate() {
                let p = perms[(a + b + c) % 6];
                let cs = [mk(p[0], ta), mk(p[1], tb), mk(p[2], tc)];
                for r in &requests {
                    let want = ref_select(r, &cs);
                    match select(r, &cs) {
                        Ok(i) => assert_eq!(Some(i), want, "{r:?} {cs:?}"),
                        Err(SelectRefusal::EmptyAdmissible { .. }) => {
                            assert_eq!(want, None, "{r:?} {cs:?}");
                            refused += 1;
                        }
                        Err(e) => panic!("unexpected refusal {e:?} on {r:?} {cs:?}"),
                    }
                    points += 1;
                }
            }
        }
    }
    assert_eq!(points, 54 * 54 * 54 * 18);
    assert!(refused > 0 && refused < points);
}

/// Every ordered pair of grid candidates, each with an F total in {0, 1}
/// and a throttle verdict, under every grid request: 216^2 * 18 points.
/// The reference is least F over the doubly admissible set, then the
/// pairwise order above.
#[test]
fn enumeration_reference_agrees_for_the_tie_break_below_f() {
    let mut grid = Vec::new();
    for t in grid_candidates() {
        for f in [0i64, 1] {
            for thr in [false, true] {
                grid.push((t, f, thr));
            }
        }
    }
    assert_eq!(grid.len(), 216);
    let requests = grid_requests();
    let mut points = 0u64;
    for (a, &(ta, fa, xa)) in grid.iter().enumerate() {
        for (b, &(tb, fb, xb)) in grid.iter().enumerate() {
            let (ia, ib) = if (a + b) % 2 == 0 { (0, 1) } else { (1, 0) };
            let cs = [mk(ia, ta), mk(ib, tb)];
            let terms = [ft(fa, xa), ft(fb, xb)];
            for r in &requests {
                let ok: Vec<usize> = (0..2)
                    .filter(|&i| terms[i].admissible && ref_admissible(r, &cs[i]))
                    .collect();
                let want = match ok.as_slice() {
                    [] => None,
                    [i] => Some(*i),
                    _ => {
                        let (f0, f1) = (terms[0].terms.total, terms[1].terms.total);
                        if f0 != f1 {
                            Some(if f0 < f1 { 0 } else { 1 })
                        } else if ref_precedes(&cs[0], &cs[1]) {
                            Some(0)
                        } else {
                            Some(1)
                        }
                    }
                };
                match argmin_bounded(&terms, r, &cs) {
                    Ok(i) => assert_eq!(Some(i), want, "{r:?} {cs:?} {terms:?}"),
                    Err(SelectRefusal::EmptyAdmissible { .. }) => {
                        assert_eq!(want, None, "{r:?} {cs:?} {terms:?}")
                    }
                    Err(e) => panic!("unexpected refusal {e:?}"),
                }
                points += 1;
            }
        }
    }
    assert_eq!(points, 216 * 216 * 18);
}

#[test]
fn validate_and_admissible_agree_with_select() {
    let r = req(ONE, HALF);
    let cs = [cand(1, 0, 0, HALF), cand(2, ONE + 1, 0, ONE)];
    assert_eq!(validate(&r, &cs), Ok(()));
    assert!(admissible(&r, &cs[0]));
    assert!(!admissible(&r, &cs[1]));
    // Same input, same answer, every time: no state, no clock.
    for _ in 0..3 {
        assert_eq!(select(&r, &cs), Ok(0));
    }
}
