#!/bin/bash
python /tests/grade.py || touch /logs/verifier/GRADER_FAILED.txt
