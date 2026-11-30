#!/usr/bin/env bash
# B7b sweep (plan step 2b): real decode kernels from NVBit captures. Waits for amcas-b7c.
set -u
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet amcas-b7c; do sleep 60; done
for c in b7b_base1 b7b_base16 b7b_cand; do
  echo "=== $c start $(date)"
  python sim/sweep.py configs/$c.yaml --jobs 20
  echo "=== $c done $(date)"
done
