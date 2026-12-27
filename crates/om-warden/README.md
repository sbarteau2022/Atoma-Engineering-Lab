# `om-warden`

Plane 1 always-on integrity warden and tamper-locked agent cage for `Atoma-Engineering-Lab`.

- **Execution Context:** Harness-only supervisor / subprocess. Zero agent control.
- **Unlock:** Out-of-band operator CLI (`om-warden-ctl unlock`) using an offline Ed25519 private key unreachable to the running harness.
- **Trusted References:** Unified `TrustedRefPolicy` governing `om-dag::Store` (`SV-7b`), `CodeGraph`, and `om-intel::CalibrationStore`.
