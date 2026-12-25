//! The scheduler of a work plan (packet KIT-3, ONE_MIND.md §8.4.43): which
//! steps may run now, and what came of the plan.
//!
//! [`WorkCore::start`] gives the steps that may start now;
//! [`WorkCore::done`] takes how one of them ended; [`WorkCore::outcome`]
//! reads what came of the plan once nothing runs. [`WorkCore`] runs
//! nothing, reads no clock and holds no thread: a step that ran out of time
//! reaches it as [`End::TimedOut`]. So the same ends give the same outcome in
//! whatever order they arrive, which the test below shows for every order of
//! small plans. `work_run.rs` is the driver that runs the steps.
//!
//! What it holds to:
//!
//! - A solution's steps run in order and stop at the first that does not
//!   pass. The others go on.
//! - Before a solution of a change plan starts, its last checks have run on
//!   the untouched workspace, once for all the solutions that share them. If
//!   they all pass there, they prove nothing and the solution does not run.
//!   If one runs out of time or over its output limit there, nothing says
//!   how it ends on that workspace, and the solution does not run either.
//! - One at a time, a solution starts when the one before it has ended, and
//!   none starts after one that passed. In parallel all start; when all have
//!   ended, the first that passed is kept. If more than one ran side by
//!   side, its last checks first run again, alone, and it is kept if they
//!   pass. If not, the next that passed is tried.
//! - In a plan that only looks every solution runs and none is kept.
//! - Every step started ends exactly once, and there is no outcome while one
//!   is running.
//!
//! Provenance: written in this repository (2026-12-24). The shape (a core that
//! decides, a driver that acts) is `om-sched`'s. No source file is carried.

use om_harness::ir::work_plan::{Class, Order, Step, WorkPlan};
use std::collections::BTreeSet;

/// One thing to run. The numbers are places in the plan, from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepId {
    /// A check of the list of last checks `list`, on the untouched workspace.
    Untouched { list: usize, check: usize },
    /// A step of a solution.
    Step { solution: usize, step: usize },
    /// A last check of a solution that passed beside others, run again alone.
    Again { solution: usize, check: usize },
}

/// How a step ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum End {
    Passed,
    Failed,
    TimedOut,
    /// Stopped at its output limit, so what it would have come to is not
    /// known.
    Cut,
}

/// What came of one solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fate {
    /// Every step passed. In a change plan another was kept before it.
    Passed,
    /// Every step passed, and this is the one to put in place.
    Kept,
    /// The step it stopped at. For one of its last checks on the untouched
    /// workspace that ran out of time or was cut, none of its own steps ran.
    Stopped(StepId, End),
    /// Its last checks pass on the untouched workspace.
    ProvesNothing,
    /// One before it was kept, so it did not start.
    NotNeeded,
}

/// Steps run one after another until one does not pass.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Seq {
    len: usize,
    at: usize,
    stopped: Option<End>,
}

impl Seq {
    fn of(len: usize) -> Seq {
        Seq {
            len,
            at: 0,
            stopped: None,
        }
    }

    fn ended(&self) -> bool {
        self.stopped.is_some() || self.at == self.len
    }

    fn passed(&self) -> bool {
        self.at == self.len
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Solution {
    /// Its list of last checks in `WorkCore::lists`; a look has none.
    list: Option<usize>,
    steps: Seq,
    again: Seq,
}

/// The state of one plan's run: what has ended and what is running. It runs
/// nothing itself.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WorkCore {
    /// Whether its solutions run side by side.
    parallel: bool,
    /// Whether one is kept: it is a change plan.
    change: bool,
    lists: Vec<Seq>,
    solutions: Vec<Solution>,
    running: BTreeSet<StepId>,
}

/// The first of a solution's last checks: those after its last edit or
/// change.
pub fn last_checks(solution: &[Step]) -> usize {
    solution
        .iter()
        .rposition(|s| !matches!(s, Step::Check { .. }))
        .map_or(0, |i| i + 1)
}

/// The distinct lists of last checks of a change plan, in the order they
/// first occur, and which one each solution has.
pub fn check_lists(plan: &WorkPlan) -> (Vec<&[Step]>, Vec<usize>) {
    let mut lists: Vec<&[Step]> = Vec::new();
    let of = plan.solutions.iter().map(|s| {
        let last = &s.steps[last_checks(&s.steps)..];
        lists.iter().position(|l| *l == last).unwrap_or_else(|| {
            lists.push(last);
            lists.len() - 1
        })
    });
    let of = of.collect();
    (lists, of)
}

impl WorkCore {
    /// `class` is the plan's ([`WorkPlan::check`]).
    pub fn new(plan: &WorkPlan, class: Class) -> WorkCore {
        let (lists, of) = match class {
            Class::Look => (Vec::new(), Vec::new()),
            Class::Change => check_lists(plan),
        };
        let solutions = plan.solutions.iter().enumerate();
        WorkCore {
            parallel: plan.order == Order::Parallel,
            change: class == Class::Change,
            solutions: solutions
                .map(|(i, s)| {
                    let list = of.get(i).copied();
                    Solution {
                        list,
                        steps: Seq::of(s.steps.len()),
                        again: Seq::of(list.map_or(0, |l| lists[l].len())),
                    }
                })
                .collect(),
            lists: lists.iter().map(|l| Seq::of(l.len())).collect(),
            running: BTreeSet::new(),
        }
    }

    /// The steps that may start now. Each is given once; the caller starts
    /// every one of them and reports its end to [`WorkCore::done`].
    pub fn start(&mut self) -> Vec<StepId> {
        let ready = self.ready();
        self.running.extend(&ready);
        ready
    }

    fn ready(&self) -> Vec<StepId> {
        let mut ready: Vec<StepId> = Vec::new();
        let mut open = false;
        for (solution, s) in self.solutions.iter().enumerate() {
            if self.undecided(s).is_some() {
                continue;
            }
            if s.steps.ended() {
                if self.change && !self.parallel && s.steps.passed() {
                    break;
                }
                continue;
            }
            open = true;
            let id = match s.list {
                Some(list) if !self.lists[list].ended() => StepId::Untouched {
                    list,
                    check: self.lists[list].at,
                },
                _ => StepId::Step {
                    solution,
                    step: s.steps.at,
                },
            };
            if !ready.contains(&id) {
                ready.push(id);
            }
            if !self.parallel {
                break;
            }
        }
        if !open && self.again() {
            let first = self.solutions.iter().enumerate().find(|(_, s)| {
                s.steps.passed() && self.undecided(s).is_none() && s.again.stopped.is_none()
            });
            if let Some((solution, s)) = first.filter(|(_, s)| !s.again.ended()) {
                let check = s.again.at;
                ready.push(StepId::Again { solution, check });
            }
        }
        ready.retain(|id| !self.running.contains(id));
        ready
    }

    /// Whether a solution that passed ran beside others, so that its last
    /// checks run again.
    fn again(&self) -> bool {
        self.change && self.parallel && self.solutions.len() > 1
    }

    /// What came of a solution whose last checks cannot tell it from the
    /// untouched workspace: they pass there too, or one was stopped there,
    /// by its time or its output limit, before it said anything.
    fn undecided(&self, s: &Solution) -> Option<Fate> {
        let list = s.list?;
        let on = &self.lists[list];
        if on.passed() {
            return Some(Fate::ProvesNothing);
        }
        let check = on.at;
        let end = on
            .stopped
            .filter(|end| matches!(end, End::TimedOut | End::Cut))?;
        Some(Fate::Stopped(StepId::Untouched { list, check }, end))
    }

    /// Takes the end of a step that [`WorkCore::start`] gave. Refuses any
    /// other.
    pub fn done(&mut self, id: StepId, end: End) -> Result<(), String> {
        if !self.running.remove(&id) {
            return Err(format!("work plan: {id:?} ended and was not running"));
        }
        let seq = match id {
            StepId::Untouched { list, .. } => &mut self.lists[list],
            StepId::Step { solution, .. } => &mut self.solutions[solution].steps,
            StepId::Again { solution, .. } => &mut self.solutions[solution].again,
        };
        match end {
            End::Passed => seq.at += 1,
            End::Failed | End::TimedOut | End::Cut => seq.stopped = Some(end),
        }
        Ok(())
    }

    /// What came of each solution, once nothing runs and nothing may start.
    pub fn outcome(&self) -> Option<Vec<Fate>> {
        if !self.running.is_empty() || !self.ready().is_empty() {
            return None;
        }
        // Whether one is kept already; a look keeps none.
        let mut kept = !self.change;
        let fates = self.solutions.iter().enumerate().map(|(solution, s)| {
            if let Some(fate) = self.undecided(s) {
                return fate;
            }
            if let Some(end) = s.steps.stopped {
                let step = s.steps.at;
                return Fate::Stopped(StepId::Step { solution, step }, end);
            }
            if let Some(end) = s.again.stopped {
                let check = s.again.at;
                return Fate::Stopped(StepId::Again { solution, check }, end);
            }
            if !s.steps.passed() {
                return Fate::NotNeeded;
            }
            match std::mem::replace(&mut kept, true) {
                true => Fate::Passed,
                false => Fate::Kept,
            }
        });
        Some(fates.collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashSet};

    fn check(run: &str) -> Step {
        Step::Check {
            run: run.into(),
            expect: Vec::new(),
        }
    }

    fn change(run: &str) -> Step {
        Step::Change { run: run.into() }
    }

    fn plan(order: Order, solutions: &[&[Step]]) -> WorkPlan {
        WorkPlan {
            order,
            scope: vec!["src".into()],
            solutions: solutions
                .iter()
                .map(|s| om_harness::ir::work_plan::Solution { steps: s.to_vec() })
                .collect(),
        }
    }

    /// Runs `core` to its outcome in every order the running steps can end
    /// in, each ending as `ends` says, and gives the one outcome there is.
    fn every_order(core: WorkCore, ends: &dyn Fn(StepId) -> End) -> (Vec<Fate>, BTreeSet<StepId>) {
        let mut seen = HashSet::new();
        let mut found: Option<(Vec<Fate>, BTreeSet<StepId>)> = None;
        let mut todo = vec![(core, BTreeSet::new())];
        while let Some((mut core, mut started)) = todo.pop() {
            for id in core.start() {
                assert!(started.insert(id), "{id:?} started twice");
            }
            if !seen.insert((core.clone(), started.clone())) {
                continue;
            }
            let most = if core.parallel {
                core.solutions.len()
            } else {
                1
            };
            assert!(core.running.len() <= most, "{core:?}");
            if core
                .running
                .iter()
                .any(|r| matches!(r, StepId::Again { .. }))
            {
                assert_eq!(core.running.len(), 1, "a check run again is alone");
            }
            match core.outcome() {
                Some(fates) => {
                    let end = (fates, started.clone());
                    assert_eq!(*found.get_or_insert(end.clone()), end);
                }
                None => assert!(!core.running.is_empty(), "stuck: {core:?}"),
            }
            for id in core.running.clone() {
                let mut then = core.clone();
                then.done(id, ends(id)).unwrap();
                todo.push((then, started.clone()));
            }
        }
        found.expect("every plan has an outcome")
    }

    /// Every way the steps of three solutions can end, in every order they
    /// can end in: one outcome each, the same one for both orders of the
    /// plan, and the rules of the module text hold in it.
    #[test]
    fn the_outcome_depends_on_the_ends_and_not_on_their_order() {
        let solutions: [&[Step]; 3] = [
            &[change("a"), check("x")],
            &[change("b"), check("m"), change("c"), check("x")],
            &[change("d"), check("y"), check("z")],
        ];
        // The steps by number: a bit each says which fail. The lists are
        // [x] and [y, z].
        let (untouched, steps, again) = ([1, 2], [2, 4, 3], [1, 1, 2]);
        let mut bit: BTreeMap<StepId, u32> = BTreeMap::new();
        for (list, n) in untouched.iter().enumerate() {
            for check in 0..*n {
                bit.insert(StepId::Untouched { list, check }, bit.len() as u32);
            }
        }
        for (solution, n) in steps.iter().enumerate() {
            for step in 0..*n {
                bit.insert(StepId::Step { solution, step }, bit.len() as u32);
            }
        }
        let first = bit.len() as u32;
        for (solution, n) in again.iter().enumerate() {
            for check in 0..*n {
                bit.insert(StepId::Again { solution, check }, bit.len() as u32);
            }
        }
        assert_eq!((first, bit.len()), (12, 16));
        for fails in 0u32..1 << first {
            let ends = |id: StepId| match fails >> bit[&id] & 1 {
                0 => End::Passed,
                _ => End::Failed,
            };
            let of = |order| {
                let plan = plan(order, &solutions);
                every_order(WorkCore::new(&plan, Class::Change), &ends)
            };
            let (turn, turn_ran) = of(Order::OneAtATime);
            let (beside, beside_ran) = of(Order::Parallel);
            let kept = |f: &[Fate]| f.iter().position(|f| *f == Fate::Kept);
            assert_eq!(kept(&turn), kept(&beside), "{fails:b}");
            for (a, b) in turn.iter().zip(&beside) {
                assert!(a == b || *a == Fate::NotNeeded, "{a:?} {b:?}");
            }
            assert!(turn_ran.is_subset(&beside_ran));
            let nothing = |l: usize| {
                (0..untouched[l])
                    .all(|check| ends(StepId::Untouched { list: l, check }) == End::Passed)
            };
            for (solution, list) in [(0, 0), (1, 0), (2, 1)] {
                let passes = (0..steps[solution])
                    .all(|step| ends(StepId::Step { solution, step }) == End::Passed);
                let ran = beside_ran.contains(&StepId::Step { solution, step: 0 });
                assert_eq!(ran, !nothing(list), "what proves nothing does not run");
                let kept_or_after = matches!(beside[solution], Fate::Kept | Fate::Passed);
                assert_eq!(kept_or_after, passes && !nothing(list));
            }
        }
    }

    /// In parallel a solution that passed is kept only when its last checks
    /// pass again alone; the next that passed is tried after it.
    #[test]
    fn a_check_that_passed_only_beside_others_is_not_believed() {
        let (a, b, c) = (
            [change("a"), check("x")],
            [change("b"), check("x")],
            [change("c"), check("x")],
        );
        let plan = plan(Order::Parallel, &[&a, &b, &c]);
        let again = StepId::Again {
            solution: 0,
            check: 0,
        };
        let ends = |id| match id {
            StepId::Untouched { .. } => End::Failed,
            id if id == again => End::TimedOut,
            _ => End::Passed,
        };
        let (fates, ran) = every_order(WorkCore::new(&plan, Class::Change), &ends);
        let stopped = Fate::Stopped(again, End::TimedOut);
        assert_eq!(fates, [stopped, Fate::Kept, Fate::Passed]);
        assert!(!ran.contains(&StepId::Again {
            solution: 2,
            check: 0
        }));
    }

    /// Last checks that ran out of time on the untouched workspace say
    /// nothing about it, so no solution that shares them runs. One with other
    /// checks does.
    #[test]
    fn checks_that_ran_out_of_time_on_the_untouched_workspace_decide_nothing() {
        let (a, b, c) = (
            [change("a"), check("slow")],
            [change("b"), check("slow")],
            [change("c"), check("x")],
        );
        let slow = StepId::Untouched { list: 0, check: 0 };
        for order in [Order::OneAtATime, Order::Parallel] {
            let ends = |id| match id {
                id if id == slow => End::TimedOut,
                StepId::Untouched { .. } => End::Failed,
                _ => End::Passed,
            };
            let core = WorkCore::new(&plan(order, &[&a, &b, &c]), Class::Change);
            let (fates, ran) = every_order(core, &ends);
            let stopped = Fate::Stopped(slow, End::TimedOut);
            assert_eq!(fates, [stopped, stopped, Fate::Kept]);
            let started = |solution| ran.contains(&StepId::Step { solution, step: 0 });
            assert!(!started(0) && !started(1) && started(2), "{ran:?}");
        }
    }

    /// Every solution of a look runs, whatever became of the one before.
    #[test]
    fn a_look_runs_every_solution() {
        let read = |run: &str| Step::Read { run: run.into() };
        let (a, b) = ([read("a"), read("b")], [read("c")]);
        for order in [Order::OneAtATime, Order::Parallel] {
            let core = WorkCore::new(&plan(order, &[&a, &b]), Class::Look);
            let first = StepId::Step {
                solution: 0,
                step: 0,
            };
            let ends = |id| {
                if id == first {
                    End::Failed
                } else {
                    End::Passed
                }
            };
            let (fates, ran) = every_order(core.clone(), &ends);
            assert_eq!(fates, [Fate::Stopped(first, End::Failed), Fate::Passed]);
            assert_eq!(ran.len(), 2);
            let (fates, _) = every_order(core, &|_| End::Passed);
            assert_eq!(fates, [Fate::Passed, Fate::Passed]);
        }
    }

    #[test]
    fn an_end_nothing_started_is_refused() {
        let plan = plan(Order::Parallel, &[&[change("a"), check("x")]]);
        let mut core = WorkCore::new(&plan, Class::Change);
        let id = StepId::Untouched { list: 0, check: 0 };
        assert!(core.done(id, End::Passed).is_err());
        assert_eq!(core.start(), [id]);
        assert_eq!(core.outcome(), None);
        core.done(id, End::Failed).unwrap();
        assert!(core.done(id, End::Failed).is_err());
    }
}
