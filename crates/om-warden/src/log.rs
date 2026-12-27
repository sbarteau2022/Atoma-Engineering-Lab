//! Framed, HMAC-SHA256-authenticated append-only audit log with explicit
//! torn-tail recovery and bounded watchdog tick aggregation.
//!
//! Provenance: written in this repository (2026-12-27). Wire format:
//! `[FRAME_MAGIC (4) | VERSION (1) | LEN (4 LE) | SEQ (8 LE) | PREV_DIGEST (32)
//!  | PAYLOAD (LEN) | HMAC_SHA256 (32) | FRAME_END_SENTINEL (4)]`.
//!
//! Torn-tail rule: ONLY an incomplete final frame at EOF (while every preceding
//! committed frame `0..N-1` verifies cleanly) is recoverable crash truncation.
//! Any bad MAC, sequence gap, hash-chain break, or corruption inside a committed
//! frame is tamper and fails closed with [`LogError::Tamper`].

use hmac::{Hmac, Mac};
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use subtle::ConstantTimeEq;

type HmacSha256 = Hmac<Sha256>;

pub const FRAME_MAGIC: [u8; 4] = *b"OMWD";
pub const FRAME_VERSION: u8 = 1;
pub const FRAME_END_SENTINEL: [u8; 4] = *b"WDEN";
const HEADER_LEN: usize = 4 + 1 + 4 + 8 + 32; // 49 bytes
const TRAILER_LEN: usize = 32 + 4; // 36 bytes
const MAX_PAYLOAD_BYTES: usize = 1 << 20; // 1 MiB safety bound

/// Periodic aggregated watchdog summary (prevents heartbeat firehose in `om-telemetry`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WatchdogSummary {
    pub window_start_seq: u64,
    pub window_end_seq: u64,
    pub ticks_total: u64,
    pub ticks_clean: u64,
    pub drift_count: u64,
    pub max_tick_ms: u64,
}

/// Typed audit events persisted in `warden.log` (zero secrets, zero raw PII).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditEvent {
    SessionStarted {
        policy_digest: Digest32,
        cage_backend: String,
    },
    GateRefusal {
        agent_id: String,
        rule_id: String,
        path: String,
        line: u32,
    },
    RefusalRemediated {
        agent_id: String,
        rule_id: String,
        path: String,
    },
    TrustedRefChecked {
        subject: String,
        digest: Digest32,
        ok: bool,
    },
    TornTailTruncated {
        seq: u64,
        bytes_discarded: u64,
    },
    WatchdogSummary(WatchdogSummary),
    LockdownSealed {
        seal_digest: Digest32,
        reason: String,
    },
    OperatorRecovery {
        seal_digest: Digest32,
        reason: String,
        timestamp_unix: u64,
    },
}

impl AuditEvent {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let put_str = |buf: &mut Vec<u8>, s: &str| {
            let b = s.as_bytes();
            buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
            buf.extend_from_slice(b);
        };
        match self {
            AuditEvent::SessionStarted {
                policy_digest,
                cage_backend,
            } => {
                out.push(1);
                out.extend_from_slice(policy_digest.0.as_slice());
                put_str(&mut out, cage_backend);
            }
            AuditEvent::GateRefusal {
                agent_id,
                rule_id,
                path,
                line,
            } => {
                out.push(2);
                put_str(&mut out, agent_id);
                put_str(&mut out, rule_id);
                put_str(&mut out, path);
                out.extend_from_slice(&line.to_le_bytes());
            }
            AuditEvent::RefusalRemediated {
                agent_id,
                rule_id,
                path,
            } => {
                out.push(3);
                put_str(&mut out, agent_id);
                put_str(&mut out, rule_id);
                put_str(&mut out, path);
            }
            AuditEvent::TrustedRefChecked {
                subject,
                digest,
                ok,
            } => {
                out.push(4);
                put_str(&mut out, subject);
                out.extend_from_slice(digest.0.as_slice());
                out.push(u8::from(*ok));
            }
            AuditEvent::TornTailTruncated {
                seq,
                bytes_discarded,
            } => {
                out.push(5);
                out.extend_from_slice(&seq.to_le_bytes());
                out.extend_from_slice(&bytes_discarded.to_le_bytes());
            }
            AuditEvent::WatchdogSummary(s) => {
                out.push(6);
                out.extend_from_slice(&s.window_start_seq.to_le_bytes());
                out.extend_from_slice(&s.window_end_seq.to_le_bytes());
                out.extend_from_slice(&s.ticks_total.to_le_bytes());
                out.extend_from_slice(&s.ticks_clean.to_le_bytes());
                out.extend_from_slice(&s.drift_count.to_le_bytes());
                out.extend_from_slice(&s.max_tick_ms.to_le_bytes());
            }
            AuditEvent::LockdownSealed {
                seal_digest,
                reason,
            } => {
                out.push(7);
                out.extend_from_slice(seal_digest.0.as_slice());
                put_str(&mut out, reason);
            }
            AuditEvent::OperatorRecovery {
                seal_digest,
                reason,
                timestamp_unix,
            } => {
                out.push(8);
                out.extend_from_slice(seal_digest.0.as_slice());
                put_str(&mut out, reason);
                out.extend_from_slice(&timestamp_unix.to_le_bytes());
            }
        }
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, LogError> {
        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8], LogError> {
            let end = cur.checked_add(n).ok_or_else(|| LogError::Tamper {
                seq: 0,
                detail: "payload offset overflow".to_string(),
            })?;
            if end > bytes.len() {
                return Err(LogError::Tamper {
                    seq: 0,
                    detail: format!("truncated event payload at offset {cur}"),
                });
            }
            let slice = &bytes[*cur..end];
            *cur = end;
            Ok(slice)
        };
        let take_u32 = |cur: &mut usize| -> Result<u32, LogError> {
            let b = take(cur, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let take_u64 = |cur: &mut usize| -> Result<u64, LogError> {
            let b = take(cur, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };
        let take_digest = |cur: &mut usize| -> Result<Digest32, LogError> {
            let b = take(cur, 32)?;
            let mut arr = [0u8; 32];
            arr.copy_from_slice(b);
            Ok(Digest32(arr))
        };
        let take_str = |cur: &mut usize| -> Result<String, LogError> {
            let len = take_u32(cur)? as usize;
            let b = take(cur, len)?;
            String::from_utf8(b.to_vec()).map_err(|_| LogError::Tamper {
                seq: 0,
                detail: "invalid UTF-8 string in audit event".to_string(),
            })
        };

        let tag = take(&mut cur, 1)?[0];
        let event = match tag {
            1 => AuditEvent::SessionStarted {
                policy_digest: take_digest(&mut cur)?,
                cage_backend: take_str(&mut cur)?,
            },
            2 => AuditEvent::GateRefusal {
                agent_id: take_str(&mut cur)?,
                rule_id: take_str(&mut cur)?,
                path: take_str(&mut cur)?,
                line: take_u32(&mut cur)?,
            },
            3 => AuditEvent::RefusalRemediated {
                agent_id: take_str(&mut cur)?,
                rule_id: take_str(&mut cur)?,
                path: take_str(&mut cur)?,
            },
            4 => AuditEvent::TrustedRefChecked {
                subject: take_str(&mut cur)?,
                digest: take_digest(&mut cur)?,
                ok: take(&mut cur, 1)?[0] != 0,
            },
            5 => AuditEvent::TornTailTruncated {
                seq: take_u64(&mut cur)?,
                bytes_discarded: take_u64(&mut cur)?,
            },
            6 => AuditEvent::WatchdogSummary(WatchdogSummary {
                window_start_seq: take_u64(&mut cur)?,
                window_end_seq: take_u64(&mut cur)?,
                ticks_total: take_u64(&mut cur)?,
                ticks_clean: take_u64(&mut cur)?,
                drift_count: take_u64(&mut cur)?,
                max_tick_ms: take_u64(&mut cur)?,
            }),
            7 => AuditEvent::LockdownSealed {
                seal_digest: take_digest(&mut cur)?,
                reason: take_str(&mut cur)?,
            },
            8 => AuditEvent::OperatorRecovery {
                seal_digest: take_digest(&mut cur)?,
                reason: take_str(&mut cur)?,
                timestamp_unix: take_u64(&mut cur)?,
            },
            other => {
                return Err(LogError::Tamper {
                    seq: 0,
                    detail: format!("unknown audit event tag {other}"),
                });
            }
        };
        if cur != bytes.len() {
            return Err(LogError::Tamper {
                seq: 0,
                detail: format!(
                    "trailing bytes in audit event ({} extra)",
                    bytes.len() - cur
                ),
            });
        }
        Ok(event)
    }
}

/// Verified audit frame returned when reading `warden.log`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditFrame {
    pub seq: u64,
    pub prev_digest: Digest32,
    pub frame_digest: Digest32,
    pub event: AuditEvent,
}

/// Result of opening and verifying `warden.log`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameReadOutcome {
    pub frames: Vec<AuditFrame>,
    pub head_digest: Digest32,
    pub torn_bytes_discarded: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogError {
    Io(String),
    Tamper { seq: u64, detail: String },
}

impl std::fmt::Display for LogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LogError::Io(msg) => write!(f, "warden.log io error: {msg}"),
            LogError::Tamper { seq, detail } => {
                write!(f, "warden.log TAMPER at seq {seq}: {detail}")
            }
        }
    }
}

impl std::error::Error for LogError {}

fn compute_mac(key: &[u8; 32], header_and_payload: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts 32-byte key");
    mac.update(header_and_payload);
    mac.finalize().into_bytes().into()
}

fn frame_digest_of(full_frame: &[u8]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(b"om-warden-frame-v1");
    h.update(full_frame);
    Digest32(h.finalize().into())
}

/// Append-only, MAC-authenticated `warden.log` with torn-tail recovery.
pub struct WardenLog {
    path: PathBuf,
    mac_key: [u8; 32],
    next_seq: u64,
    head_digest: Digest32,
}

impl WardenLog {
    /// Open (or create) `path`, verify every committed frame, and recover only
    /// an incomplete final frame at EOF as [`AuditEvent::TornTailTruncated`].
    pub fn open(path: PathBuf, mac_key: [u8; 32]) -> Result<(Self, FrameReadOutcome), LogError> {
        let mut raw = Vec::new();
        if path.exists() {
            let mut f = File::open(&path).map_err(|e| LogError::Io(e.to_string()))?;
            f.read_to_end(&mut raw)
                .map_err(|e| LogError::Io(e.to_string()))?;
        } else if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| LogError::Io(e.to_string()))?;
            File::create(&path)
                .and_then(|f| f.sync_all())
                .map_err(|e| LogError::Io(e.to_string()))?;
        }

        let mut offset = 0usize;
        let mut expected_seq = 0u64;
        let mut prev_digest = Digest32([0u8; 32]);
        let mut frames = Vec::new();
        let mut torn_bytes_discarded = 0u64;

        while offset < raw.len() {
            let remaining = raw.len() - offset;
            // Incomplete header at EOF is a torn tail.
            if remaining < HEADER_LEN {
                torn_bytes_discarded = remaining as u64;
                break;
            }
            let hdr = &raw[offset..offset + HEADER_LEN];
            if hdr[0..4] != FRAME_MAGIC {
                // Only EOF-partial magic would match prefix; any mismatched magic is tamper.
                return Err(LogError::Tamper {
                    seq: expected_seq,
                    detail: format!("bad frame magic at byte offset {offset}"),
                });
            }
            if hdr[4] != FRAME_VERSION {
                return Err(LogError::Tamper {
                    seq: expected_seq,
                    detail: format!("unsupported frame version {}", hdr[4]),
                });
            }
            let payload_len = u32::from_le_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]) as usize;
            if payload_len > MAX_PAYLOAD_BYTES {
                return Err(LogError::Tamper {
                    seq: expected_seq,
                    detail: format!("payload length {payload_len} exceeds bound"),
                });
            }
            let total_len = HEADER_LEN + payload_len + TRAILER_LEN;
            if remaining < total_len {
                // Crash mid-write at the very last frame -> recoverable torn tail.
                torn_bytes_discarded = remaining as u64;
                break;
            }

            let seq = u64::from_le_bytes([
                hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15], hdr[16],
            ]);
            if seq != expected_seq {
                return Err(LogError::Tamper {
                    seq,
                    detail: format!("sequence gap/reorder: expected {expected_seq}, got {seq}"),
                });
            }
            let mut stored_prev = [0u8; 32];
            stored_prev.copy_from_slice(&hdr[17..49]);
            if stored_prev != prev_digest.0 {
                return Err(LogError::Tamper {
                    seq,
                    detail: "prev_digest chain break".to_string(),
                });
            }

            let full = &raw[offset..offset + total_len];
            let end_sentinel = &full[total_len - 4..total_len];
            if end_sentinel != FRAME_END_SENTINEL {
                if offset + total_len == raw.len() {
                    torn_bytes_discarded = remaining as u64;
                    break;
                }
                return Err(LogError::Tamper {
                    seq,
                    detail: "missing end sentinel in committed frame".to_string(),
                });
            }

            let mac_start = HEADER_LEN + payload_len;
            let expected_mac = compute_mac(&mac_key, &full[..mac_start]);
            let stored_mac = &full[mac_start..mac_start + 32];
            if expected_mac.ct_eq(stored_mac).unwrap_u8() != 1 {
                return Err(LogError::Tamper {
                    seq,
                    detail: "HMAC verification failed on committed frame".to_string(),
                });
            }

            let event = AuditEvent::decode(&full[HEADER_LEN..mac_start])?;
            let frame_digest = frame_digest_of(full);
            frames.push(AuditFrame {
                seq,
                prev_digest,
                frame_digest,
                event,
            });
            prev_digest = frame_digest;
            expected_seq += 1;
            offset += total_len;
        }

        let mut log = WardenLog {
            path: path.clone(),
            mac_key,
            next_seq: expected_seq,
            head_digest: prev_digest,
        };

        if torn_bytes_discarded > 0 {
            let valid_len = (raw.len() as u64) - torn_bytes_discarded;
            let f = OpenOptions::new()
                .write(true)
                .open(&path)
                .map_err(|e| LogError::Io(e.to_string()))?;
            f.set_len(valid_len)
                .and_then(|()| f.sync_all())
                .map_err(|e| LogError::Io(e.to_string()))?;
            let rec = log.append(AuditEvent::TornTailTruncated {
                seq: expected_seq,
                bytes_discarded: torn_bytes_discarded,
            })?;
            frames.push(rec);
        }

        let outcome = FrameReadOutcome {
            frames,
            head_digest: log.head_digest,
            torn_bytes_discarded,
        };
        Ok((log, outcome))
    }

    pub fn head_digest(&self) -> Digest32 {
        self.head_digest
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one authenticated frame and `fsync` before returning.
    pub fn append(&mut self, event: AuditEvent) -> Result<AuditFrame, LogError> {
        let payload = event.encode();
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(LogError::Io(format!(
                "audit event payload {} exceeds max {}",
                payload.len(),
                MAX_PAYLOAD_BYTES
            )));
        }

        let seq = self.next_seq;
        let prev_digest = self.head_digest;
        let mut buf = Vec::with_capacity(HEADER_LEN + payload.len() + TRAILER_LEN);
        buf.extend_from_slice(&FRAME_MAGIC);
        buf.push(FRAME_VERSION);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&seq.to_le_bytes());
        buf.extend_from_slice(prev_digest.0.as_slice());
        buf.extend_from_slice(&payload);
        let mac = compute_mac(&self.mac_key, &buf);
        buf.extend_from_slice(&mac);
        buf.extend_from_slice(&FRAME_END_SENTINEL);

        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| LogError::Io(e.to_string()))?;
        f.seek(SeekFrom::End(0))
            .and_then(|_| f.write_all(&buf))
            .and_then(|()| f.sync_all())
            .map_err(|e| LogError::Io(e.to_string()))?;

        let frame_digest = frame_digest_of(&buf);
        self.next_seq += 1;
        self.head_digest = frame_digest;

        Ok(AuditFrame {
            seq,
            prev_digest,
            frame_digest,
            event,
        })
    }
}
