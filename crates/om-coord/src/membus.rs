//! The in-process bus of the tests (card section 3.4, "an in-process bus").
//! Compiled for tests only: `om-loop` runs brigades over the spool bus.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt (section 3.4). No source file is carried.
//!
//! One [`MemBus`] holds, per agent, three queues: up (the agent's messages
//! to the coordinator), down (the coordinator's to the agent) and tap (the
//! agent's sealed chain entries, as tap frames). Each queue is first in,
//! first out, and a take empties what it returns: nothing is answered twice.
//! The bus also holds one seat queue (packet EDGE-4, [`MemBus::put_seat`]).
//!
//! - The subagent's side is a [`MemEndpoint`] per agent, which implements
//!   the loop's [`BusPort`]: the loop hands it each entry as it is minted
//!   ([`BusPort::sealed`], packet COORD-3), and a driver holding a log may
//!   publish it with [`MemEndpoint::publish`]; each entry goes on the tap
//!   once either way.
//! - The coordinator's side is the [`MemBus`] itself, which implements
//!   [`CoordinatorBus`].
//!
//! # Stated choice: single-threaded
//!
//! The queues are behind `Rc<RefCell<..>>`: a `MemBus` and its endpoints
//! are not `Send`, and a brigade on this bus runs in one thread, the driver
//! interleaving the subagents and the coordinator. Nothing blocks: in one
//! thread a wait for the other party would never end. So
//! [`BusPort::wait`] does not sleep for `millis`: when nothing is queued
//! down it first runs the pump the driver set with [`MemBus::set_pump`]
//! (typically the coordinator's `pump`), which is how an in-process
//! coordinator answers a proposal while the agent pauses, and then answers
//! what is queued, as `poll` does. With no pump set, `wait` answers what is
//! queued. A pump that fails is the wait's error.

use super::coordinator::{tap_frame, CoordinatorBus, Delivery, Fault};
use om_harness::agent::ports::BusPort;
use om_harness::agent::{LoopLog, LoopReceipt};
use om_harness::digest::sha256;
use om_harness::ir::harness_loop::bus::BusMessage;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord.membus: {what} ({detail})"))
}

fn name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

#[derive(Default)]
struct Queues {
    up: VecDeque<Vec<u8>>,
    down: VecDeque<Vec<u8>>,
    tap: VecDeque<Vec<u8>>,
    /// Every down message sent, at its place (from 1): a send of a place
    /// already held is a delivery done before.
    sent: Vec<Vec<u8>>,
    /// An endpoint was handed out for this agent.
    claimed: bool,
}

type Pump = Box<dyn FnMut() -> Result<(), OmError>>;

/// The in-process bus. Clones share the same queues.
#[derive(Clone)]
pub struct MemBus {
    queues: Rc<RefCell<BTreeMap<Vec<u8>, Queues>>>,
    pump: Rc<RefCell<Option<Pump>>>,
    /// Packet EDGE-4: the seat's acts not yet taken.
    seat: Rc<RefCell<VecDeque<Vec<u8>>>>,
}

impl MemBus {
    /// A bus for these agents. Refuses none, or a name twice.
    pub fn new(agents: &[Vec<u8>]) -> Result<MemBus, OmError> {
        let mut queues = BTreeMap::new();
        for a in agents {
            if queues.insert(a.clone(), Queues::default()).is_some() {
                return Err(refuse(
                    "a bus names an agent twice",
                    format!("agent={}", name(a)),
                ));
            }
        }
        if queues.is_empty() {
            return Err(refuse("a bus with no agent", "agents=0"));
        }
        Ok(MemBus {
            queues: Rc::new(RefCell::new(queues)),
            pump: Rc::new(RefCell::new(None)),
            seat: Rc::new(RefCell::new(VecDeque::new())),
        })
    }

    /// The endpoint of `agent`, once per agent.
    pub fn endpoint(&self, agent: &[u8]) -> Result<MemEndpoint, OmError> {
        let mut queues = self.queues.borrow_mut();
        let q = queues.get_mut(agent).ok_or_else(|| {
            refuse(
                "no such agent on this bus",
                format!("agent={}", name(agent)),
            )
        })?;
        if q.claimed {
            return Err(refuse(
                "the endpoint of this agent was already handed out",
                format!("agent={}", name(agent)),
            ));
        }
        q.claimed = true;
        let mut id = b"om-coord-membus-endpoint\0".to_vec();
        id.extend_from_slice(agent);
        Ok(MemEndpoint {
            bus: self.clone(),
            agent: agent.to_vec(),
            identity: sha256(&id),
            published: 0,
        })
    }

    /// Sets what [`BusPort::wait`] runs when nothing is queued down (module
    /// text).
    pub fn set_pump(&self, pump: impl FnMut() -> Result<(), OmError> + 'static) {
        *self.pump.borrow_mut() = Some(Box::new(pump));
    }

    /// Removes the pump, dropping what it holds.
    pub fn clear_pump(&self) {
        *self.pump.borrow_mut() = None;
    }

    fn with<T>(&self, agent: &[u8], f: impl FnOnce(&mut Queues) -> T) -> Result<T, OmError> {
        let mut queues = self.queues.borrow_mut();
        let q = queues.get_mut(agent).ok_or_else(|| {
            refuse(
                "no such agent on this bus",
                format!("agent={}", name(agent)),
            )
        })?;
        Ok(f(q))
    }

    fn run_pump(&self) -> Result<(), OmError> {
        // Taken out while it runs: the pump drives the coordinator, which
        // uses this bus, and may not reach itself.
        let taken = self.pump.borrow_mut().take();
        let Some(mut pump) = taken else {
            return Ok(());
        };
        let result = pump();
        *self.pump.borrow_mut() = Some(pump);
        result
    }
}

impl CoordinatorBus for MemBus {
    fn send_down(&mut self, agent: &[u8], seq: u32, message: &[u8]) -> Result<Delivery, OmError> {
        self.with(agent, |q| {
            let place = seq as usize;
            if place >= 1 && place <= q.sent.len() {
                if q.sent[place - 1] == message {
                    return Ok(Delivery::AlreadyThere);
                }
                return Err(refuse(
                    "another down message holds this place",
                    format!("agent={}, seq={seq}", name(agent)),
                ));
            }
            if place != q.sent.len() + 1 {
                return Err(refuse(
                    "a down message is not the next place of its queue",
                    format!(
                        "agent={}, seq={seq}, next={}",
                        name(agent),
                        q.sent.len() + 1
                    ),
                ));
            }
            q.sent.push(message.to_vec());
            q.down.push_back(message.to_vec());
            Ok(Delivery::Written)
        })?
    }

    fn take_up(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
        self.with(agent, |q| q.up.drain(..).collect())
            .map_err(Fault::from)
    }

    fn tap(&mut self, agent: &[u8]) -> Result<Vec<Vec<u8>>, Fault> {
        self.with(agent, |q| q.tap.drain(..).collect())
            .map_err(Fault::from)
    }

    fn take_seat(&mut self) -> Result<Vec<Vec<u8>>, Fault> {
        Ok(self.seat.borrow_mut().drain(..).collect())
    }
}

impl MemBus {
    /// Packet EDGE-4: puts one encoded seat act on the bus's seat queue, as
    /// the edge would.
    pub fn put_seat(&self, act: &[u8]) {
        self.seat.borrow_mut().push_back(act.to_vec());
    }
}

#[cfg(test)]
impl MemBus {
    /// Puts these bytes on an agent's tap, frames or not.
    pub(crate) fn put_tap(&self, agent: &[u8], frames: Vec<Vec<u8>>) {
        self.with(agent, |q| q.tap.extend(frames)).unwrap();
    }
}

/// One agent's end of a [`MemBus`].
pub struct MemEndpoint {
    bus: MemBus,
    agent: Vec<u8>,
    identity: Digest32,
    published: usize,
}

impl MemEndpoint {
    pub fn agent(&self) -> &[u8] {
        &self.agent
    }

    /// Puts the entries of `log` not yet published on the tap, in order.
    /// Returns how many. Refuses a log shorter than what was published.
    pub fn publish(&mut self, log: &LoopLog) -> Result<usize, OmError> {
        if log.len() < self.published {
            return Err(refuse(
                "a log shorter than what this endpoint already published",
                format!(
                    "agent={}, entries={}, published={}",
                    name(&self.agent),
                    log.len(),
                    self.published
                ),
            ));
        }
        let frames: Vec<Vec<u8>> = log.entries()[self.published..]
            .iter()
            .map(tap_frame)
            .collect();
        let n = frames.len();
        self.bus.with(&self.agent, |q| q.tap.extend(frames))?;
        self.published += n;
        Ok(n)
    }
}

impl BusPort for MemEndpoint {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn send(&mut self, message: &[u8]) -> Result<(), OmError> {
        self.bus
            .with(&self.agent, |q| q.up.push_back(message.to_vec()))
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        self.bus.with(&self.agent, |q| q.down.drain(..).collect())
    }

    fn wait(&mut self, _millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        let answered = self.bus.with(&self.agent, |q| {
            q.down.iter().any(|m| BusMessage::ends_wait(m))
        })?;
        if !answered {
            self.bus.run_pump()?;
        }
        self.poll()
    }

    /// Puts the entry's tap frame on the tap. It must be the next entry
    /// this endpoint publishes, the same count [`MemEndpoint::publish`]
    /// keeps.
    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError> {
        if entry.body().seq != self.published as u64 {
            return Err(refuse(
                "a sealed entry is not the next this endpoint publishes",
                format!(
                    "agent={}, seq={}, published={}",
                    name(&self.agent),
                    entry.body().seq,
                    self.published
                ),
            ));
        }
        let frame = tap_frame(entry);
        self.bus.with(&self.agent, |q| q.tap.push_back(frame))?;
        self.published += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bus() -> MemBus {
        MemBus::new(&[b"a".to_vec(), b"b".to_vec()]).unwrap()
    }

    #[test]
    fn each_queue_delivers_in_order_once_and_only_to_its_agent() {
        let mut bus = bus();
        let mut a = bus.endpoint(b"a").unwrap();
        let mut b = bus.endpoint(b"b").unwrap();
        bus.send_down(b"a", 1, b"one").unwrap();
        bus.send_down(b"a", 2, b"two").unwrap();
        bus.send_down(b"b", 1, b"three").unwrap();
        // The same place again with the same bytes was delivered before;
        // other bytes, or a gap, are refused.
        assert_eq!(
            bus.send_down(b"a", 2, b"two").unwrap(),
            Delivery::AlreadyThere
        );
        assert!(bus.send_down(b"a", 2, b"other").is_err());
        assert!(bus.send_down(b"a", 4, b"gap").is_err());
        assert_eq!(a.poll().unwrap(), vec![b"one".to_vec(), b"two".to_vec()]);
        assert!(a.poll().unwrap().is_empty());
        assert_eq!(b.poll().unwrap(), vec![b"three".to_vec()]);
        a.send(b"up-1").unwrap();
        a.send(b"up-2").unwrap();
        assert!(bus.take_up(b"b").unwrap().is_empty());
        assert_eq!(
            bus.take_up(b"a").unwrap(),
            vec![b"up-1".to_vec(), b"up-2".to_vec()]
        );
        assert!(bus.take_up(b"a").unwrap().is_empty());
    }

    #[test]
    fn endpoints_are_handed_out_once_and_names_are_checked() {
        let bus = bus();
        assert!(bus.endpoint(b"a").is_ok());
        assert!(bus.endpoint(b"a").is_err());
        assert!(bus.endpoint(b"c").is_err());
        assert!(MemBus::new(&[]).is_err());
        assert!(MemBus::new(&[b"a".to_vec(), b"a".to_vec()]).is_err());
        let mut bus = bus;
        assert!(bus.send_down(b"c", 1, b"x").is_err());
        let a2 = MemBus::new(&[b"a".to_vec()])
            .unwrap()
            .endpoint(b"a")
            .unwrap();
        let b2 = MemBus::new(&[b"b".to_vec()])
            .unwrap()
            .endpoint(b"b")
            .unwrap();
        assert_ne!(a2.identity(), b2.identity());
        assert_ne!(a2.identity(), Digest32::ZERO);
    }

    #[test]
    fn wait_runs_the_pump_only_when_nothing_is_queued() {
        let bus = bus();
        let mut a = bus.endpoint(b"a").unwrap();
        let runs = Rc::new(RefCell::new(0u32));
        let (r, mut inner) = (runs.clone(), bus.clone());
        bus.set_pump(move || {
            *r.borrow_mut() += 1;
            inner.send_down(b"a", 1, b"answer").map(|_| ())
        });
        assert_eq!(a.wait(1000).unwrap(), vec![b"answer".to_vec()]);
        assert_eq!(*runs.borrow(), 1);
        let mut c = bus.clone();
        c.send_down(b"a", 2, b"queued").unwrap();
        assert_eq!(a.wait(1000).unwrap(), vec![b"queued".to_vec()]);
        assert_eq!(*runs.borrow(), 1);
        // A failing pump is the wait's error, and the pump stays set.
        bus.set_pump(|| Err(OmError::Refused("the coordinator refused".into())));
        assert!(a.wait(10).is_err());
        assert!(a.wait(10).is_err());
    }
}
