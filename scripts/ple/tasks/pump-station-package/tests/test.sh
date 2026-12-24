#!/bin/bash
# Runs the grader of the made-up pump-station task.
# Provenance: written in this repository (packet PLE-2, 2026-12-23).
python /tests/grade.py || touch /logs/verifier/GRADER_FAILED.txt
