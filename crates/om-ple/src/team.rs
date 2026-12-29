//! Agents at work while the principal engineer can be spoken to.
//!
//! Provenance: written in this repository (packet BRIGADE-PLE, 2026-12-28).
//! No source file is carried. The rule is the owner's of that day (ONE_MIND.md
//! section 8.4.78).
//!
//! `delegate` and `sign_off` start their agents on a thread of their own and
//! wait here. The wait ends when all are done, or as soon as a meter
//! ([`crate::meter`]) has something the principal must know. The agents go on
//! meanwhile. The principal then lets them go on, stops one package, or
//! starts it again with an instruction, through the `team` tool. An agent that was stopped over its
//! allocation holds its package until that order comes; one that gets none by
//! the next `wait` is left unfinished.
//!
//! While a team is at work the principal reads and calculates and changes
//! nothing: what changes in the real folder is then a fault of an agent.

use crate::board::RESULT;
use crate::meter::{Allocation, News};
use crate::plan::Desk;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How often one package may be started again in one call.
pub const MAX_RESTARTS: u32 = 2;
const LOOK_EVERY: Duration = Duration::from_millis(200);
/// How long the end of the task waits for agents it has stopped.
const END_WAIT: Duration = Duration::from_secs(20);
/// Why an agent was stopped by an order.
pub const ORDERED: &str = "was told to stop by the principal engineer";

/// What the principal orders for one package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    Stop,
    Restart {
        instruction: String,
        allocation: Allocation,
    },
}

/// Where the worker of one package gets its orders.
pub struct Post {
    orders: Receiver<Order>,
    next: RefCell<Option<Order>>,
}

impl Post {
    /// Whether an order has come and was not taken yet.
    pub fn waiting(&self) -> bool {
        let mut next = self.next.borrow_mut();
        if next.is_none() {
            *next = self.orders.try_recv().ok();
        }
        next.is_some()
    }

    pub fn take(&self) -> Option<Order> {
        self.waiting();
        self.next.borrow_mut().take()
    }

    /// Waits for the order over a stopped agent. None by `until` is a stop.
    pub fn hold(&self, until: Instant) -> Order {
        self.take().unwrap_or_else(|| {
            let left = until.saturating_duration_since(Instant::now());
            self.orders.recv_timeout(left).unwrap_or(Order::Stop)
        })
    }
}

/// What the agents of a call do on their thread.
type Said = Result<String, String>;

pub struct Team {
    /// What the agents read where no package is at work: the whole result or
    /// the givens.
    scope: &'static str,
    /// Each package at work, with the way to its worker and how often it was
    /// started again. The whole result has none.
    orders: BTreeMap<String, (Sender<Order>, u32)>,
    /// The packages that hold for an order.
    held: BTreeSet<String>,
    done: Receiver<Said>,
    /// Packages whose worker has ended.
    ended: Receiver<String>,
    runner: JoinHandle<()>,
}

/// What a worker says when it has ended, however it did.
pub struct Ending {
    scope: String,
    said: Sender<String>,
}

impl Drop for Ending {
    fn drop(&mut self) {
        let _ = self.said.send(self.scope.clone());
    }
}

/// Starts `work` for the packages `names`, or with none of them for `scope`,
/// on a thread of its own and waits.
pub fn start(
    desk: &Arc<Desk>,
    scope: &'static str,
    names: &[String],
    work: impl FnOnce(&Arc<Desk>, Vec<(Post, Ending)>) -> Said + Send + 'static,
) -> Said {
    let mut orders = BTreeMap::new();
    let mut posts = Vec::new();
    let (tell, ended) = mpsc::channel();
    for name in names {
        let (to, from) = mpsc::channel();
        orders.insert(name.clone(), (to, 0));
        posts.push((
            Post {
                orders: from,
                next: RefCell::new(None),
            },
            Ending {
                scope: name.clone(),
                said: tell.clone(),
            },
        ));
    }
    let (say, done) = mpsc::channel();
    let theirs = desk.clone();
    let runner = std::thread::spawn(move || {
        let said = work(&theirs, posts);
        drop(theirs);
        let _ = say.send(said);
    });
    wait(
        desk,
        Team {
            scope,
            orders,
            held: BTreeSet::new(),
            done,
            ended,
            runner,
        },
    )
}

/// Seats a team that does nothing on the desk, as one at work would sit.
#[cfg(test)]
pub(crate) fn busy(desk: &Desk, scope: &'static str) {
    let (_, done) = mpsc::channel();
    let (_, ended) = mpsc::channel();
    seat(
        desk,
        Some(Team {
            scope,
            orders: BTreeMap::new(),
            held: BTreeSet::new(),
            done,
            ended,
            runner: std::thread::spawn(|| {}),
        }),
    );
}

fn seat(desk: &Desk, team: Option<Team>) -> Option<Team> {
    let mut at = desk.team.lock().unwrap_or_else(PoisonError::into_inner);
    std::mem::replace(&mut *at, team)
}

/// The packages at work, if any are.
pub fn at_work(desk: &Desk) -> Option<Vec<String>> {
    let at = desk.team.lock().unwrap_or_else(PoisonError::into_inner);
    let team = at.as_ref()?;
    let names: Vec<String> = team.orders.keys().cloned().collect();
    Some(if names.is_empty() {
        vec![team.scope.to_string()]
    } else {
        names
    })
}

/// Waits for the end of the team or for something its principal must know. A
/// team that goes on is left on the desk.
fn wait(desk: &Desk, mut team: Team) -> Said {
    loop {
        match team.done.recv_timeout(LOOK_EVERY) {
            Ok(said) => {
                let _ = team.runner.join();
                return said;
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = team.runner.join();
                return Err("the agents broke off (a defect in the harness)".to_string());
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
        while let Ok(name) = team.ended.try_recv() {
            team.orders.remove(&name);
            team.held.remove(&name);
        }
        let mut told = Vec::new();
        for (meter, news) in desk.meters.news() {
            let (event, why) = match news {
                News::Stopped(why) => {
                    if team.orders.contains_key(&meter.scope) {
                        team.held.insert(meter.scope.clone());
                    }
                    ("halt", why)
                }
                News::Alarm(why) => ("alarm", why),
            };
            let noted = desk.board.note(
                event,
                &[
                    ("agent", &meter.agent),
                    ("why", &why),
                    ("reading", &meter.render()),
                ],
            );
            if let Err(e) = noted {
                // The agents still run, so the team stays within reach.
                seat(desk, Some(team));
                return Err(e);
            }
            told.push(why);
        }
        let all_hold = !team.orders.is_empty() && team.orders.keys().all(|n| team.held.contains(n));
        if told.is_empty() && !all_hold {
            if desk.session.over() {
                seat(desk, Some(team));
                return Err("the task is over".to_string());
            }
            continue;
        }
        let said = render(desk, &team, &told);
        seat(desk, Some(team));
        return Ok(said);
    }
}

fn render(desk: &Desk, team: &Team, told: &[String]) -> String {
    let mut out = String::from("THE TEAM IS STILL AT WORK, and you must decide.\n");
    for why in told {
        let _ = writeln!(out, "- {why}");
    }
    for name in &team.held {
        let _ = writeln!(
            out,
            "- {name} holds for your order: restart it, or it is left unfinished."
        );
    }
    out.push_str("\nWhere each agent stands:\n");
    let mut meters = desk.meters.running();
    meters.extend(team.held.iter().filter_map(|n| desk.meters.last_stopped(n)));
    for meter in meters {
        let _ = writeln!(out, "- {}", meter.render());
    }
    out.push_str("\nRead what it did in its workspace if the numbers do not say enough; you cannot change files now. Then call team. wait: all go on, and one that was stopped is left unfinished. stop: end one package. restart: end its agent and start it again in the same workspace with your instruction, which names another method and not only the goal. Time runs on while you decide.");
    out
}

/// What the principal asks of its team.
pub enum Ask<'a> {
    Wait,
    Stop(&'a str),
    Restart(&'a str, &'a str, Allocation),
}

/// Carries out an order of the principal and waits again.
pub fn order(desk: &Desk, ask: Ask) -> Said {
    let Some(mut team) = seat(desk, None) else {
        return Err("nobody is at work".to_string());
    };
    let refused = match &ask {
        Ask::Stop(name) | Ask::Restart(name, ..) => refuse(&team, name, &ask),
        Ask::Wait => None,
    };
    if let Some(why) = refused {
        seat(desk, Some(team));
        return Err(why);
    }
    let (action, scope, instruction, given) = match ask {
        Ask::Wait => {
            for name in std::mem::take(&mut team.held) {
                send(&team, &name, Order::Stop);
            }
            ("wait", "", "", String::new())
        }
        Ask::Stop(name) => {
            send(&team, name, Order::Stop);
            desk.meters.halt(name, ORDERED);
            ("stop", name, "", String::new())
        }
        Ask::Restart(name, instruction, allocation) => {
            send(
                &team,
                name,
                Order::Restart {
                    instruction: instruction.to_string(),
                    allocation,
                },
            );
            desk.meters.halt(name, ORDERED);
            if let Some((_, times)) = team.orders.get_mut(name) {
                *times += 1;
            }
            ("restart", name, instruction, allocation.words())
        }
    };
    team.held.remove(scope);
    let noted = desk.board.note(
        "order",
        &[
            ("action", action),
            ("package", scope),
            ("instruction", instruction),
            ("allocation", &given),
        ],
    );
    if let Err(e) = noted {
        seat(desk, Some(team));
        return Err(e);
    }
    wait(desk, team)
}

fn send(team: &Team, name: &str, order: Order) {
    if let Some((to, _)) = team.orders.get(name) {
        // A worker that has ended takes no order and needs none.
        let _ = to.send(order);
    }
}

/// Why an order for `name` cannot be carried out, if it cannot.
fn refuse(team: &Team, name: &str, ask: &Ask) -> Option<String> {
    let whole = team.orders.is_empty() && name == team.scope;
    let again = matches!(ask, Ask::Restart(..));
    match team.orders.get(name) {
        None if whole && again => Some(format!(
            "those who read {name} are not started again; stop it, put right what kept them, then call {}",
            if name == RESULT { "sign_off" } else { "certify_givens" }
        )),
        None if whole => None,
        None => {
            let names: Vec<&str> = team.orders.keys().map(String::as_str).collect();
            let names = if names.is_empty() { team.scope.to_string() } else { names.join(", ") };
            Some(format!("{name:?} is not at work; at work: {names}"))
        }
        Some((_, times)) if again && *times >= MAX_RESTARTS => Some(format!(
            "{name:?} was started again {times} times already; stop it, and give the work out another way"
        )),
        Some(_) => None,
    }
}

/// Stops what the principal left at work, when its own run has ended.
pub fn end(desk: &Desk) {
    let Some(team) = seat(desk, None) else { return };
    let until = Instant::now() + END_WAIT;
    while !team.runner.is_finished() && Instant::now() < until {
        // Again each time: a stopped agent may be followed by its signers.
        for name in team.orders.keys() {
            send(&team, name, Order::Stop);
        }
        for meter in desk.meters.running() {
            meter.halt(ORDERED, true);
        }
        std::thread::sleep(LOOK_EVERY);
    }
    let how = if team.runner.is_finished() {
        let _ = team.runner.join();
        "the agents left at work were stopped"
    } else {
        "agents left at work did not end in time"
    };
    desk.session.log(&format!("om-ple: {how}"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::Role;
    use crate::stand::{self, Stand};

    /// A team at work on `names`, each started again `times` times, with the
    /// ways its workers hear by.
    fn team(
        scope: &'static str,
        names: &[&str],
        times: u32,
        runner: JoinHandle<()>,
    ) -> (Team, Vec<Receiver<Order>>, Sender<Said>) {
        let (say, done) = mpsc::channel();
        let (_, ended) = mpsc::channel();
        let mut orders = BTreeMap::new();
        let mut hear = Vec::new();
        for name in names {
            let (to, from) = mpsc::channel();
            orders.insert(name.to_string(), (to, times));
            hear.push(from);
        }
        let team = Team {
            scope,
            orders,
            held: BTreeSet::new(),
            done,
            ended,
            runner,
        };
        (team, hear, say)
    }

    fn idle() -> JoinHandle<()> {
        std::thread::spawn(|| {})
    }

    #[test]
    fn an_order_and_the_end_of_a_worker_are_heard() {
        let (to, orders) = mpsc::channel();
        let post = Post {
            orders,
            next: RefCell::new(None),
        };
        assert!(!post.waiting());
        to.send(Order::Stop).unwrap();
        assert!(post.waiting());
        assert_eq!(post.take(), Some(Order::Stop));
        assert_eq!(post.take(), None);
        let (said, heard) = mpsc::channel();
        drop(Ending {
            scope: "a".to_string(),
            said,
        });
        assert_eq!(heard.try_recv().unwrap(), "a");
    }

    #[test]
    fn what_order_cannot_be_carried_out() {
        let stop = |name| Ask::Stop(name);
        let again = |name| Ask::Restart(name, "x", Allocation::default());
        let none: [&str; 0] = [];
        type Case<'a> = (&'a [&'a str], &'static str, Ask<'a>, u32, Option<&'a str>);
        let cases: [Case; 9] = [
            (&none, RESULT, stop(RESULT), 0, None),
            (&none, RESULT, again(RESULT), 0, Some("then call sign_off")),
            (&none, "givens", again("givens"), 0, Some("certify_givens")),
            (&none, RESULT, stop("x"), 0, Some("at work: result")),
            (&["a", "b"], RESULT, stop(RESULT), 0, Some("at work: a, b")),
            (&["a"], RESULT, stop("a"), MAX_RESTARTS, None),
            (&["a"], RESULT, again("a"), MAX_RESTARTS - 1, None),
            (
                &["a"],
                RESULT,
                again("a"),
                MAX_RESTARTS,
                Some("times already"),
            ),
            (&["a"], RESULT, again("b"), 0, Some("is not at work")),
        ];
        for (names, scope, ask, times, why) in cases {
            let (Ask::Stop(name) | Ask::Restart(name, ..)) = ask else {
                unreachable!()
            };
            let (team, _, _) = team(scope, names, times, idle());
            let said = refuse(&team, name, &ask);
            match why {
                None => assert_eq!(said, None, "{names:?} {name}"),
                Some(why) => assert!(said.clone().unwrap().contains(why), "{name}: {said:?}"),
            }
        }
    }

    /// Something to tell the principal, so that the wait for the team ends.
    fn news(stand: &Stand, scope: &str) {
        let packet = stand.packet(scope, Role::Engineer, &[], "true");
        let until = Instant::now() + Duration::from_secs(600);
        stand.desk.meters.open(&packet, until).halt("x", false);
    }

    #[test]
    fn a_restart_is_counted_and_sent() {
        let stand = stand::desk("x");
        let (team, hear, _say) = team(RESULT, &["a"], 0, idle());
        seat(&stand.desk, Some(team));
        for times in 1..=MAX_RESTARTS {
            news(&stand, "other");
            let ask = Ask::Restart("a", "another way", Allocation::default());
            order(&stand.desk, ask).unwrap();
            let team = seat(&stand.desk, None).unwrap();
            assert_eq!(team.orders["a"].1, times);
            seat(&stand.desk, Some(team));
            assert!(matches!(hear[0].try_recv(), Ok(Order::Restart { .. })));
        }
        let ask = Ask::Restart("a", "once more", Allocation::default());
        assert!(order(&stand.desk, ask).is_err());
        assert_eq!(stand.record("order").len(), MAX_RESTARTS as usize);
    }

    #[test]
    fn what_was_left_at_work_is_stopped_at_the_end() {
        let stand = stand::desk("x");
        let (team, mut hear, _say) = team(RESULT, &["a"], 0, idle());
        let worker = hear.remove(0);
        let (told, heard) = mpsc::channel();
        let runner = std::thread::spawn(move || {
            let order = worker.recv_timeout(Duration::from_secs(5));
            told.send(order.ok()).unwrap();
        });
        seat(&stand.desk, Some(Team { runner, ..team }));
        let started = Instant::now();
        end(&stand.desk);
        assert_eq!(heard.try_recv(), Ok(Some(Order::Stop)));
        assert!(started.elapsed() < END_WAIT / 2);
        assert!(at_work(&stand.desk).is_none());
    }
}
