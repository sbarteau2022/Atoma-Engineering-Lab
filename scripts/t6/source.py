#!/usr/bin/env python3
"""Write the source text of PR-DECOUPLE-1 stage (a) (ONE_MIND.md section 6, packet T-6).

Provenance: written in this repository (2026-12-29, packet T-6); no source counterpart.

Usage: source.py OUT.txt

The text is the test split of WikiText-2 raw (Salesforce/wikitext, CC BY-SA 3.0 and GFDL), its rows joined in order.
It is fetched at a pinned revision and refused unless both the file fetched and the text written are the ones named
here. The text is not kept in this repository; this script gives the same bytes. Needs pyarrow.
"""
import hashlib
import io
import pathlib
import sys
import urllib.request

import pyarrow.parquet

URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/"
       "wikitext-2-raw-v1/test-00000-of-00001.parquet")
FILE_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TEXT_SHA256 = "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"


def held(what, data, expected):
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        sys.exit(f"source.py: {what} is not the one named (found={found}, expected={expected})")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with urllib.request.urlopen(URL, timeout=120) as reply:
        parquet = reply.read()
    held("the fetched file", parquet, FILE_SHA256)
    rows = pyarrow.parquet.read_table(io.BytesIO(parquet)).column("text").to_pylist()
    text = "".join(rows).encode()
    held("the text", text, TEXT_SHA256)
    pathlib.Path(sys.argv[1]).write_bytes(text)


if __name__ == "__main__":
    main()
