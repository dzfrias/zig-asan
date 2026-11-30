#!/usr/bin/env bash

# Helper script for testing that we trigger a double free error when
# testing racy_free.c (it just repeatedly runs the program given by
# the first argument).

set -euo pipefail

ITERATIONS=10000

for ((i=1; i<=ITERATIONS; i++)); do
    output=$($1 2>&1 || true)

    if ! grep -qi "double free" <<<"$output"; then
        echo "FAILED on iteration $i"
        echo
        echo "$output"
        exit 1
    fi

    if (( i % 100 == 0 )); then
        echo "Passed $i iterations"
    fi
done

echo "All $ITERATIONS iterations reported a double free"
