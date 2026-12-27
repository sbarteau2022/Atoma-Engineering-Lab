//! Plane 1 always-on integrity warden and tamper-locked agent cage.
//!
//! Provenance: written in this repository (2026-12-27). Implements the
//! certified Plane 1 design (`evidence/review/two-plane-design/om-warden-design.md`).
//! Zero JSON, zero Python (`G-BND-1`), `#![forbid(unsafe_code)]`, and zero
//! agent-callable control surface: only the trusted supervisor constructs and
//! drives [`Warden`], and only the out-of-band operator binary (`om-warden-ctl`)
//! holding the offline Ed25519 private key can clear a [`CageState::Locked`] seal.

#![forbid(unsafe_code)]

pub mod ast_port;
pub mod cage;
pub mod log;
pub mod policy;
pub mod watchdog;

pub use ast_port::{AstFinding, AstGatePort, GateSeverity, RefusalClass, WardenPolicyAttestation};
pub use cage::{
    CageError, CageState, LockdownSeal, OperatorUnlockRequest, SessionKeys, UnlockReceipt, Warden,
};
pub use log::{
    AuditEvent, AuditFrame, FrameReadOutcome, LogError, WardenLog, WatchdogSummary,
    FRAME_END_SENTINEL, FRAME_MAGIC, FRAME_VERSION,
};
pub use policy::{
    EscalationOutcome, EscalationTracker, EscalationTrigger, PolicyError, TrustedRefKind,
    TrustedRefPolicy, TrustedRefRecord, TrustedRefVerification,
};
pub use watchdog::{WatchdogConfig, WatchdogHandle, WatchdogTarget};
