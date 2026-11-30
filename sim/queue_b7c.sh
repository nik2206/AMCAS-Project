#!/usr/bin/env bash
# B7c sweep (plan step 2c): real vLLM inputs vs synthetic twins, 1 then 16 channels.
set -u
cd "$(dirname "$0")/.."
for c in b7c_base1 b7c_cand1 b7c_ra1 b7c_base16 b7c_cand16 b7c_ra16; do
  echo "=== $c start $(date)"
  python sim/sweep.py configs/$c.yaml --jobs 20
  echo "=== $c done $(date)"
done
