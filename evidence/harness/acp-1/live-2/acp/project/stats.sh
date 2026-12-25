#!/bin/sh
# Prints the mean of the numbers in the file named by $1, one per line.
awk '{ s += $1; n += 1 } END { printf "%.2f\n", s / n }' "$1"
