#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-15, packet B-1 test fixture.
# A canned sitting that prints one line on stdout and exits 0. Used by
# scripts/bench/tests/test_run.sh so the harness can be exercised end to
# end without an actual measurement.
printf 'canned sitting ran: $*=%s\n' "$*"
exit 0
