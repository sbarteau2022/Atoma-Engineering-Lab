#!/usr/bin/env bash
# When a streamed token is in the client's hands, on the four ways in, beside
# Go's net/http (packet XPORT-3, ONE_MIND.md section 8.4.56). About 80 s.
#
#   evidence/xport/tls/run.sh OUT.tsv
#
# Needs `cargo build --release -p om-server --example stream_clock` and go
# 1.24 or later.
# Provenance: written in this repository (2026-12-25, packet XPORT-3).
set -euo pipefail
out=$(realpath -m "${1:?usage: run.sh OUT.tsv}")
root=$(cd "$(dirname "$0")/../../.." && pwd)
here=$root/evidence/xport/tls
ours=${CARGO_TARGET_DIR:-$root/target}/release/examples/stream_clock
tmp=$(mktemp -d)
pids=()
trap 'kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null; rm -f "$tmp"/{go,key.pem,*.log}; rmdir "$tmp"' EXIT
(cd "$here/peer" && go build -o "$tmp/go" main.go)
fix=$root/crates/om-server/tests/fixtures/tls
install -m 600 "$fix/one.key" "$tmp/key.pem"

declare -A addr
up() { # name command...
    local name=$1; shift
    "$@" >"$tmp/$name.log" 2>&1 &
    pids+=($!)
    for _ in $(seq 100); do
        addr[$name]=$(sed -n 's/^listening //p' "$tmp/$name.log")
        [ -n "${addr[$name]}" ] && return
        sleep 0.05
    done
    cat "$tmp/$name.log" >&2
    exit 1
}
for every in 10000 0; do
    up "om-http-$every" "$ours" serve --listen 127.0.0.1:0 --every-us $every
    up "om-https-$every" "$ours" serve --listen 127.0.0.1:0 --every-us $every \
        --tls-cert "$fix/one.pem" --tls-key "$tmp/key.pem"
    up "go-http-$every" "$tmp/go" -listen 127.0.0.1:0 -every-us $every
    up "go-https-$every" "$tmp/go" -listen 127.0.0.1:0 -every-us $every \
        -tls-cert "$fix/one.pem" -tls-key "$tmp/key.pem"
done

printf 'server\tevery_us\trun\tscheme\thttp\tstreams\topen_us\thead_us\tdelay_p50_us\tdelay_p99_us\tdelay_max_us\ttokens_per_event\ttokens_per_s\n' >"$out"
one() { # server every run scheme http streams tokens
    local ca=()
    [ "$4" = https ] && ca=(--ca "$fix/root.pem")
    printf '%s\t%s\t%s\t' "$1" "$2" "$3" >>"$out"
    "$ours" measure --addr "${addr[$1-$4-$2]}" --http "$5" --streams "$6" --tokens "$7" "${ca[@]}" >>"$out"
}
for run in 1 2 3; do
    for streams in 1 8 32; do
        for scheme in http https; do
            for http in 1 2; do
                for server in om go; do
                    one $server 10000 $run $scheme $http $streams 80
                done
            done
        done
    done
    # As fast as one stream goes. Not the same bytes: ours gathers the tokens
    # that are ready into one event and the peer does not.
    for scheme in http https; do
        for http in 1 2; do
            for server in om go; do
                one $server 0 $run $scheme $http 1 100000
            done
        done
    done
done
