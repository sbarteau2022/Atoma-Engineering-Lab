# `crates/om-jail` — Design Document

**Status:** Proposed design. Its author's own audit is dated 2026-12-26; the owner has not certified it. Changes it must take before code: `INDEX.md`, "Review of 2026-12-28"  
**Plane:** Plane 1 Substrate (OS Confinement & Cage Backend Identity)  
**Target Crate:** `crates/om-jail` (existing workspace crate in `Atoma-Engineering-Lab`)

---

## 1. Intent & Why

`om-jail` currently provides fail-closed Linux Landlock confinement (`Jail`, `SYSTEM_READ`, `handled_for`) for `om-harness::ProcessExecutor`, born directly from Finding F-C1 (Dec 23, 2026: 12 of 20 runs named host or start-state paths).

To support Plane 1 (`om-warden`) across both Linux production/CI hosts and macOS local development machines without ever making dishonest isolation claims, `om-jail` needs:
1. Explicit **`CageBackend` identity** bound into every executor and receipt digest.
2. A fail-closed **macOS Seatbelt (`sandbox-exec`) + process-group kill** backend for real, non-synthetic tamper testing on macOS, explicitly distinguished from Linux Landlock.
3. **Disjoint-path verification** primitives so `om-warden` can prove that `warden_state_root` is unreachable from any granted `Jail::read` or `Jail::write` path before `exec`.

---

## 2. Explicit OS Isolation Guarantees (Non-Negotiable Honesty)

| Backend | Mechanism | Enforces | Explicit Stated Limits |
|---|---|---|---|
| `CageBackend::LinuxLandlock { abi, cgroup_confined }` | Linux Landlock (5.13+) + optional cgroups v2 / `PR_SET_PDEATHSIG` | Kernel-enforced FS allowlist, symlink-safe path confinement, process containment | Network/Unix-socket rules depend on kernel ABI; preserved in `handled_for(abi)` |
| `CageBackend::MacOsSeatbelt { profile_digest }` | `sandbox-exec -f <profile>` + `setpgid` / `killpg` | Default-deny FS & network with explicit allowlist; explicit deny on `warden_state_root` | **Apple-deprecated.** Enforces access denial, NOT resource limits. A child calling `setsid()` can leave its process group (no macOS cgroup equivalent). Scoped for **local real tamper testing**, never Linux-grade escape-proofing. |

**Hard Rule:** `MacOsSeatbelt` receipts and test results can **never** satisfy a gate requiring `LinuxLandlock`, and vice versa.

---

## 3. Core API & Data Types

### 3.1 `CageBackend` & Identity Preservation (Builder Call — Backward Compatible)
- **Linux Landlock (`cgroup_confined == false`):** Preserves the exact existing `om-harness-process-executor-jail-v1` preimage in `om-harness/src/executor.rs` so zero existing Linux receipt chains or replay tests break.
- **Linux Landlock + cgroup (`cgroup_confined == true`):** Hashes under `om-harness-process-executor-jail-linux-cgroup-v1`.
- **macOS Seatbelt:** Hashes under `om-harness-process-executor-cage-macos-seatbelt-v1` binding the canonical `profile_digest` (SHA-256 of the generated Seatbelt `.sb` profile bytes), `read` paths, `write` paths, and `TMPDIR`.

### 3.2 Warden-Owned Cage Spec, Disjointness & TOCTOU / SBPL Precedence (`F-AUD-7`)
- `JailSpec::verify_disjoint(&self, forbidden_roots: &[PathBuf]) -> Result<(), JailError>`:
  - Canonicalizes every `forbidden_root` (`warden_state_root`, `TrustedRefPolicy` stores — `om-dag::Store`, `CodeGraph`, `om-intel::CalibrationStore` — and protected harness/evidence dirs) and every granted `read`/`write` path (resolving symlinks and parent components).
  - Fails closed **and fails loud** if any granted path equals, is an **ancestor** of, or is a **descendant** of any `forbidden_root`.
  - Refuses dangling symlinks or uncanonicalizable paths under granted roots.
- **SBPL Rule Precedence (macOS Seatbelt):** In Apple Seatbelt SBPL, **later matching rules override earlier ones**. Generated `.sb` profiles MUST emit `(version 1) (deny default)`, then explicit `(allow ...)` rules, and finally `(deny file-read* file-write* (subpath "<forbidden_root>"))` **last** so explicit denies always win.
- **Pre-`exec` TOCTOU Guard (Linux Landlock):** Directory handles for Landlock rulesets are opened with `O_PATH | O_NOFOLLOW | O_CLOEXEC` and verified post-open via `/proc/self/fd/<n>` against `forbidden_roots` before `landlock_add_rule`.

### 3.3 Process-Group Containment (`ProcessGroupGuard`)
- Spawns jailed children in their own process group (`setpgid(0, 0)` in `pre_exec` on Unix).
- Exposes `kill_group()` (`killpg(SIGKILL)`) invoked by `om-warden` on `CageState::Locked` or wall-budget expiry.
- On Linux, optionally binds to a cgroup v2 leaf if configured and reports `cgroup_confined: true` only when kernel attachment succeeds (never silently downgrading).

---

## 4. Constraints & Testing

- **Constraints:** `unsafe_code = "deny"` at crate root with `#[allow(unsafe_code)]` confined strictly to minimal OS syscall modules (`sys` / `confine` / `setpgid` / `killpg`); plain `[dependencies]` only in `Cargo.toml` (never `[target.*.dependencies]`, so `om-code::manifest` parses cleanly — `F-AUD-4`); zero `serde_json` (`G-BND-1`); `Provenance` headers on all files (`G-PROV`); zero `G-SYN` forbidden words in identifiers/tokens (`F-AUD-3`).
- **Real Hardware Tests (No Mocks):**
  - On macOS: real `sandbox-exec` child attempts to `cat` / write a file inside a forbidden `warden_state_root` → must fail with `EPERM` / non-zero exit; `verify_disjoint` rejects symlink traversal into `warden_state_root`.
  - On Linux: existing Landlock tests remain green and identity-compatible (`v1`), plus disjoint-path and `killpg` tests.
  - Cross-backend identity test: verifies `LinuxLandlock` and `MacOsSeatbelt` never produce colliding identity digests.
