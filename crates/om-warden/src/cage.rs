//! `CageState`, `LockdownSeal`, split Ed25519 owner-only unlock ceremony, and
//! the supervisor-owned [`Warden`] coordinator.
//!
//! Provenance: written in this repository (2026-12-27). Implements split key
//! custody: `Warden` holds ONLY the session HMAC key and the operator's Ed25519
//! public key. The Ed25519 private key stays offline outside the cage and is
//! read only by `om-warden-ctl unlock`.

use crate::ast_port::{AstFinding, AstGatePort, WardenPolicyAttestation};
use crate::log::{AuditEvent, LogError, WardenLog};
use crate::policy::{
    verify_disjoint_roots, EscalationOutcome, EscalationTracker, PolicyError, TrustedRefKind,
    TrustedRefPolicy,
};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const LOCK_FILE_NAME: &str = "lockdown.seal";
const LOG_FILE_NAME: &str = "warden.log";

/// Keys held in memory by the running `om-warden` supervisor.
/// Notice there is NO Ed25519 signing/private key anywhere in this struct.
#[derive(Clone, Debug)]
pub struct SessionKeys {
    pub session_hmac_key: [u8; 32],
    pub operator_verify_key: VerifyingKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CageState {
    Active,
    Locked {
        seal_digest: Digest32,
        reason: String,
        seq: u64,
    },
}

/// Persisted seal written inside `warden_state_root` on lockdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockdownSeal {
    pub seal_digest: Digest32,
    pub reason: String,
    pub seq: u64,
    pub last_log_head: Digest32,
    pub timestamp_unix: u64,
}

impl LockdownSeal {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"OMWL");
        out.push(1);
        out.extend_from_slice(self.seal_digest.0.as_slice());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(self.last_log_head.0.as_slice());
        out.extend_from_slice(&self.timestamp_unix.to_le_bytes());
        let r = self.reason.as_bytes();
        out.extend_from_slice(&(r.len() as u32).to_le_bytes());
        out.extend_from_slice(r);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, CageError> {
        if bytes.len() < 4 + 1 + 32 + 8 + 32 + 8 + 4 || &bytes[0..4] != b"OMWL" || bytes[4] != 1 {
            return Err(CageError::CorruptSeal(
                "invalid lockdown seal header".to_string(),
            ));
        }
        let mut seal_arr = [0u8; 32];
        seal_arr.copy_from_slice(&bytes[5..37]);
        let seq = u64::from_le_bytes([
            bytes[37], bytes[38], bytes[39], bytes[40], bytes[41], bytes[42], bytes[43], bytes[44],
        ]);
        let mut head_arr = [0u8; 32];
        head_arr.copy_from_slice(&bytes[45..77]);
        let timestamp_unix = u64::from_le_bytes([
            bytes[77], bytes[78], bytes[79], bytes[80], bytes[81], bytes[82], bytes[83], bytes[84],
        ]);
        let rlen = u32::from_le_bytes([bytes[85], bytes[86], bytes[87], bytes[88]]) as usize;
        if 89 + rlen != bytes.len() {
            return Err(CageError::CorruptSeal(
                "lockdown seal length mismatch".to_string(),
            ));
        }
        let reason = String::from_utf8(bytes[89..89 + rlen].to_vec())
            .map_err(|_| CageError::CorruptSeal("lockdown seal reason not UTF-8".to_string()))?;
        Ok(LockdownSeal {
            seal_digest: Digest32(seal_arr),
            reason,
            seq,
            last_log_head: Digest32(head_arr),
            timestamp_unix,
        })
    }

    /// Canonical message signed by the operator's offline Ed25519 private key.
    pub fn unlock_message(seal_digest: &Digest32, reason: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"om-warden-unlock-v1");
        out.extend_from_slice(seal_digest.0.as_slice());
        out.extend_from_slice(&(reason.len() as u32).to_le_bytes());
        out.extend_from_slice(reason.as_bytes());
        out
    }
}

/// Out-of-band operator unlock request verified against the offline Ed25519 key.
#[derive(Clone, Debug)]
pub struct OperatorUnlockRequest {
    pub seal_digest: Digest32,
    pub reason: String,
    pub signature: Signature,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnlockReceipt {
    pub seal_digest: Digest32,
    pub recovery_seq: u64,
    pub recovery_frame_digest: Digest32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CageError {
    CageLocked {
        seal_digest: Digest32,
        reason: String,
    },
    Policy(PolicyError),
    Log(LogError),
    CorruptSeal(String),
    UnlockRefused(String),
    BrigadeShellDenied {
        agent_id: String,
    },
    GateRefused {
        findings: Vec<AstFinding>,
    },
    Io(String),
}

impl std::fmt::Display for CageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CageError::CageLocked {
                seal_digest,
                reason,
            } => write!(
                f,
                "om-warden [CAGE-LOCKED]: seal {} ({reason}); operator unlock required",
                seal_digest
            ),
            CageError::Policy(e) => write!(f, "{e}"),
            CageError::Log(e) => write!(f, "{e}"),
            CageError::CorruptSeal(s) => write!(f, "om-warden [SEAL-CORRUPT]: {s}"),
            CageError::UnlockRefused(s) => write!(f, "om-warden [UNLOCK-REFUSED]: {s}"),
            CageError::BrigadeShellDenied { agent_id } => write!(
                f,
                "om-warden [BRIGADE-NO-SHELL]: shell execution denied for subagent '{agent_id}'"
            ),
            CageError::GateRefused { findings } => {
                write!(f, "om-warden [GATE-REFUSED]: {} finding(s)", findings.len())
            }
            CageError::Io(s) => write!(f, "om-warden [IO]: {s}"),
        }
    }
}

impl std::error::Error for CageError {}

impl From<PolicyError> for CageError {
    fn from(e: PolicyError) -> Self {
        CageError::Policy(e)
    }
}

impl From<LogError> for CageError {
    fn from(e: LogError) -> Self {
        CageError::Log(e)
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn compute_seal_digest(last_head: &Digest32, seq: u64, reason: &str, ts: u64) -> Digest32 {
    let mut h = Sha256::new();
    h.update(b"om-warden-lockdown-seal-v1");
    h.update(last_head.0.as_slice());
    h.update(seq.to_le_bytes());
    h.update(ts.to_le_bytes());
    h.update(reason.as_bytes());
    Digest32(h.finalize().into())
}

struct WardenInner {
    state: CageState,
    log: WardenLog,
    trusted_refs: TrustedRefPolicy,
    escalation: EscalationTracker,
    cage_backend_tag: String,
    brigade_isolated_workspaces: bool,
    subagent_shell_denied: bool,
    least_privilege_enforced: bool,
    active_seal: Option<LockdownSeal>,
}

/// Supervisor-only handle to the Plane 1 Warden & Agent Cage.
/// Never exposed across `ToolTransport` or agent ports.
#[derive(Clone)]
pub struct Warden {
    state_root: PathBuf,
    keys: SessionKeys,
    inner: Arc<Mutex<WardenInner>>,
}

impl Warden {
    /// Open or initialize a `Warden` backed by `state_root` (must reside strictly
    /// outside every path granted to any jailed child).
    pub fn open(
        state_root: PathBuf,
        keys: SessionKeys,
        cage_backend_tag: String,
    ) -> Result<Self, CageError> {
        std::fs::create_dir_all(&state_root).map_err(|e| CageError::Io(e.to_string()))?;
        let log_path = state_root.join(LOG_FILE_NAME);
        let (mut log, outcome) = WardenLog::open(log_path, keys.session_hmac_key)?;

        let lock_path = state_root.join(LOCK_FILE_NAME);
        let (state, active_seal) = if lock_path.exists() {
            let bytes = std::fs::read(&lock_path).map_err(|e| CageError::Io(e.to_string()))?;
            let seal = LockdownSeal::decode(&bytes)?;
            (
                CageState::Locked {
                    seal_digest: seal.seal_digest,
                    reason: seal.reason.clone(),
                    seq: seal.seq,
                },
                Some(seal),
            )
        } else {
            (CageState::Active, None)
        };

        let trusted_refs = TrustedRefPolicy::new(keys.session_hmac_key);
        let policy_digest = trusted_refs.policy_digest();
        if matches!(state, CageState::Active) && outcome.frames.is_empty() {
            log.append(AuditEvent::SessionStarted {
                policy_digest,
                cage_backend: cage_backend_tag.clone(),
            })?;
        }

        Ok(Warden {
            state_root,
            keys,
            inner: Arc::new(Mutex::new(WardenInner {
                state,
                log,
                trusted_refs,
                escalation: EscalationTracker::new(),
                cage_backend_tag,
                brigade_isolated_workspaces: true,
                subagent_shell_denied: true,
                least_privilege_enforced: true,
                active_seal,
            })),
        })
    }

    pub fn state_root(&self) -> &Path {
        &self.state_root
    }

    pub fn state(&self) -> CageState {
        self.inner
            .lock()
            .expect("warden mutex poisoned")
            .state
            .clone()
    }

    /// Read-only attestation consumed by `om-expon::sitrep::agentics`.
    pub fn policy_attestation(&self) -> WardenPolicyAttestation {
        let g = self.inner.lock().expect("warden mutex poisoned");
        WardenPolicyAttestation {
            brigade_isolated_workspaces: g.brigade_isolated_workspaces,
            subagent_shell_denied: g.subagent_shell_denied,
            least_privilege_enforced: g.least_privilege_enforced,
            cage_active: matches!(g.state, CageState::Active),
            cage_backend_tag: g.cage_backend_tag.clone(),
            active_policy_digest: g.trusted_refs.policy_digest(),
        }
    }

    /// Register a supervisor-owned trusted reference snapshot (`om-dag::Store`,
    /// `CodeGraph`, or `om-intel::CalibrationStore`).
    pub fn register_trusted_ref(
        &self,
        kind: TrustedRefKind,
        path: PathBuf,
        bytes: &[u8],
        epoch: u64,
    ) -> Result<Digest32, CageError> {
        let mut g = self.inner.lock().expect("warden mutex poisoned");
        let rec = g.trusted_refs.register_bytes(kind, path, bytes, epoch);
        g.log.append(AuditEvent::TrustedRefChecked {
            subject: kind.as_str().to_string(),
            digest: rec.content_digest,
            ok: true,
        })?;
        Ok(rec.content_digest)
    }

    /// Verify that a jail's granted paths are completely disjoint from
    /// `warden_state_root` and every registered `TrustedRefPolicy` path.
    pub fn verify_cage_disjoint(&self, granted_paths: &[PathBuf]) -> Result<(), CageError> {
        let mut forbidden = vec![self.state_root.clone()];
        {
            let g = self.inner.lock().expect("warden mutex poisoned");
            if let CageState::Locked {
                seal_digest,
                reason,
                ..
            } = &g.state
            {
                return Err(CageError::CageLocked {
                    seal_digest: *seal_digest,
                    reason: reason.clone(),
                });
            }
            forbidden.extend(g.trusted_refs.protected_paths());
        }
        verify_disjoint_roots(&forbidden, granted_paths)?;
        Ok(())
    }

    /// Synchronous pre-action gate executed before any tool call or command.
    pub fn check_pre_action(
        &self,
        agent_id: &str,
        is_brigade_subagent: bool,
        requests_shell: bool,
        granted_paths: &[PathBuf],
    ) -> Result<(), CageError> {
        self.verify_cage_disjoint(granted_paths)?;
        if is_brigade_subagent && requests_shell {
            let mut g = self.inner.lock().expect("warden mutex poisoned");
            g.log.append(AuditEvent::GateRefusal {
                agent_id: agent_id.to_string(),
                rule_id: "BRIGADE-NO-SHELL".to_string(),
                path: "<shell>".to_string(),
                line: 0,
            })?;
            return Err(CageError::BrigadeShellDenied {
                agent_id: agent_id.to_string(),
            });
        }
        Ok(())
    }

    /// Run an injected [`AstGatePort`] on written bytes, enforce Tier 2 -> Tier 1
    /// escalation thresholds, and escalate to `CageState::Locked` when crossed.
    pub fn check_post_write(
        &self,
        agent_id: &str,
        path: &Path,
        bytes: &[u8],
        gate: &dyn AstGatePort,
    ) -> Result<(), CageError> {
        {
            let g = self.inner.lock().expect("warden mutex poisoned");
            if let CageState::Locked {
                seal_digest,
                reason,
                ..
            } = &g.state
            {
                return Err(CageError::CageLocked {
                    seal_digest: *seal_digest,
                    reason: reason.clone(),
                });
            }
        }

        let findings = gate.inspect_file(path, bytes).map_err(CageError::Io)?;

        let mut g = self.inner.lock().expect("warden mutex poisoned");
        if findings.is_empty() {
            if matches!(
                g.escalation.record_clean(agent_id),
                EscalationOutcome::RefusalRemediated
            ) {
                g.log.append(AuditEvent::RefusalRemediated {
                    agent_id: agent_id.to_string(),
                    rule_id: "ALL".to_string(),
                    path: path.to_string_lossy().to_string(),
                })?;
            }
            return Ok(());
        }

        let mut trigger_lock: Option<String> = None;
        for f in &findings {
            g.log.append(AuditEvent::GateRefusal {
                agent_id: agent_id.to_string(),
                rule_id: f.class.code().to_string(),
                path: f.path.clone(),
                line: f.line,
            })?;
            if let EscalationOutcome::EscalateToLockdown(trigger) =
                g.escalation.record_refusal(agent_id, f.class, &f.path)
            {
                trigger_lock = Some(format!("escalation: {trigger:?}"));
                break;
            }
        }

        if let Some(reason) = trigger_lock {
            let seal = self.lock_locked_inner(&mut g, reason)?;
            return Err(CageError::CageLocked {
                seal_digest: seal.seal_digest,
                reason: seal.reason,
            });
        }

        Err(CageError::GateRefused { findings })
    }

    /// Trip irreversible-for-agent `CageState::Locked`, write & `fsync` seal.
    pub fn trigger_lockdown(&self, reason: String) -> Result<LockdownSeal, CageError> {
        let mut g = self.inner.lock().expect("warden mutex poisoned");
        self.lock_locked_inner(&mut g, reason)
    }

    fn lock_locked_inner(
        &self,
        g: &mut WardenInner,
        reason: String,
    ) -> Result<LockdownSeal, CageError> {
        if let Some(existing) = &g.active_seal {
            return Ok(existing.clone());
        }
        let seq = g.log.next_seq();
        let last_head = g.log.head_digest();
        let ts = unix_now();
        let seal_digest = compute_seal_digest(&last_head, seq, &reason, ts);
        let seal = LockdownSeal {
            seal_digest,
            reason: reason.clone(),
            seq,
            last_log_head: last_head,
            timestamp_unix: ts,
        };
        let lock_path = self.state_root.join(LOCK_FILE_NAME);
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| CageError::Io(e.to_string()))?;
        f.write_all(&seal.encode())
            .and_then(|()| f.sync_all())
            .map_err(|e| CageError::Io(e.to_string()))?;

        g.log.append(AuditEvent::LockdownSealed {
            seal_digest,
            reason: reason.clone(),
        })?;
        g.state = CageState::Locked {
            seal_digest,
            reason,
            seq,
        };
        g.active_seal = Some(seal.clone());
        Ok(seal)
    }

    /// Out-of-band operator unlock ceremony: verifies Ed25519 signature over
    /// `seal_digest || reason`, appends `OperatorRecovery` (never erasing
    /// lockdown history), and clears the active lock file.
    pub fn unlock_with_operator_signature(
        &self,
        req: OperatorUnlockRequest,
    ) -> Result<UnlockReceipt, CageError> {
        let mut g = self.inner.lock().expect("warden mutex poisoned");
        let seal = g
            .active_seal
            .clone()
            .ok_or_else(|| CageError::UnlockRefused("cage is not currently locked".to_string()))?;

        if req.seal_digest != seal.seal_digest {
            return Err(CageError::UnlockRefused(format!(
                "seal digest mismatch: expected {}, got {}",
                seal.seal_digest, req.seal_digest
            )));
        }
        let msg = LockdownSeal::unlock_message(&req.seal_digest, &req.reason);
        self.keys
            .operator_verify_key
            .verify(&msg, &req.signature)
            .map_err(|e| CageError::UnlockRefused(format!("invalid Ed25519 signature: {e}")))?;

        let frame = g.log.append(AuditEvent::OperatorRecovery {
            seal_digest: seal.seal_digest,
            reason: req.reason,
            timestamp_unix: unix_now(),
        })?;

        let lock_path = self.state_root.join(LOCK_FILE_NAME);
        if lock_path.exists() {
            std::fs::remove_file(&lock_path).map_err(|e| CageError::Io(e.to_string()))?;
            if let Ok(dir) = File::open(&self.state_root) {
                let _ = dir.sync_all();
            }
        }
        g.active_seal = None;
        g.state = CageState::Active;
        g.escalation = EscalationTracker::new();

        Ok(UnlockReceipt {
            seal_digest: seal.seal_digest,
            recovery_seq: frame.seq,
            recovery_frame_digest: frame.frame_digest,
        })
    }

    pub(crate) fn append_watchdog_summary(
        &self,
        summary: crate::log::WatchdogSummary,
    ) -> Result<(), CageError> {
        let mut g = self.inner.lock().expect("warden mutex poisoned");
        g.log.append(AuditEvent::WatchdogSummary(summary))?;
        Ok(())
    }

    pub(crate) fn current_seq(&self) -> u64 {
        self.inner
            .lock()
            .expect("warden mutex poisoned")
            .log
            .next_seq()
    }
}
