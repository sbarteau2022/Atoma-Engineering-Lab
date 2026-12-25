#!/usr/bin/env bash
# Makes the certificates of tests/tls.rs with openssl, into the folder this
# script stands in. Not run by any test: what it made is committed, so that
# the tests need no openssl. The keys here protect nothing and are public.
#
#   root.pem             the test authority (its key is thrown away)
#   one.pem, one.key     localhost and om.example, P-256; one.pem carries the
#                        intermediate that signed it after it
#   two.pem, two.key     localhost, P-384, signed by the authority itself
#   one-locked.key       one.key, encrypted (password: test)
# Provenance: written in this repository (2026-12-25, packet XPORT-3).
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
cd "$work"
days=36500
key() { openssl genpkey -algorithm EC -pkeyopt "ec_paramgen_curve:$1" -out "$2"; }
sign() { # name, issuer, extensions
  openssl req -new -key "$1.key" -subj "/CN=om-server test $1" -out "$1.csr"
  openssl x509 -req -in "$1.csr" -CA "$2.crt" -CAkey "$2.key" -CAcreateserial \
    -days "$days" -sha256 -extfile <(printf '%b' "$3") -out "$1.crt"
}
key P-256 root.key
openssl req -x509 -new -key root.key -subj "/CN=om-server test root" -days "$days" -sha256 \
  -addext basicConstraints=critical,CA:TRUE -addext keyUsage=critical,keyCertSign -out root.crt
key P-256 middle.key
sign middle root 'basicConstraints=critical,CA:TRUE,pathlen:0\nkeyUsage=critical,keyCertSign\n'
leaf='basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\n'
key P-256 one.key
sign one middle "${leaf}subjectAltName=DNS:localhost,DNS:om.example,IP:127.0.0.1,IP:::1\n"
key P-384 two.key
sign two root "${leaf}subjectAltName=DNS:localhost,IP:127.0.0.1\n"
openssl pkcs8 -topk8 -in one.key -passout pass:test -out one-locked.key
cp root.crt "$out/root.pem"
cat one.crt middle.crt > "$out/one.pem"
cp two.crt "$out/two.pem"
cp one.key two.key one-locked.key "$out/"
chmod 644 "$out"/*.pem "$out"/*.key
echo "made in $out; the authority's key stays in $work, which can be removed"
