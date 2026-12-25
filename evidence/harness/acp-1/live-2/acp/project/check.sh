#!/bin/sh
got=$(sh stats.sh numbers.txt)
if [ "$got" = "2.33" ]; then echo PASS; else echo "FAIL: expected 2.33, got $got"; exit 1; fi
