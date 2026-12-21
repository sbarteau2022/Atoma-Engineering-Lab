#!/usr/bin/env bash
# The live proof of om-hosted: the library client against a real Qdrant and
# the OTLP export against a real OpenTelemetry Collector, both started on
# loopback by the tests (crates/om-hosted/tests/live.rs, all #[ignore]d).
#
# Usage: scripts/hosted/live.sh [BIN_DIR]
#   BIN_DIR defaults to target/hosted-bins. The binaries are fetched there by
#   scripts/hosted/fetch_servers.py and checked against pinned SHA-256 digests
#   (Qdrant 1.20.4, OpenTelemetry Collector 0.167.0). Needs openssl (the TLS
#   tests make a throwaway authority) and network access to the Docker Hub
#   registry on the first run only.
#
# Provenance: written in this repository (2026-12-20, packets LIB-H and OBS-3).
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
bins="${1:-$root/target/hosted-bins}"
python3 -I -B "$root/scripts/hosted/fetch_servers.py" "$bins"
export OM_HOSTED_QDRANT_BIN="$bins/qdrant-v1.20.4/qdrant"
export OM_HOSTED_OTELCOL_BIN="$bins/otelcol-v0.167.0/otelcol"
cd "$root"
cargo test -p om-hosted --features tls,edge --test live -- --ignored --test-threads=1 --nocapture
