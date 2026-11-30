#!/usr/bin/env bash
# B4h confirmation: KVX512 on fresh seeds 27-29 (16 ch), then on the B7 real traces (16 ch).
set -u
cd "$(dirname "$0")/.."
run() { local log=$1; shift; for c in "$@"; do python sim/sweep.py configs/$c.yaml --jobs 20 >> "$log" 2>&1 || echo "sweep $c rc=$?"; done; }
mkdir -p results/b4h
cp results/b7b/results.csv results/b7b/results.pre_b4h.csv; cp results/b7c/results.csv results/b7c/results.pre_b4h.csv
echo "=== B4h start $(date)"; run results/b4h/sweep.log b4h_kv b4h_pa b4h_base16; echo "=== B4h done $(date)"
echo "=== B7 k512 start $(date)"; run results/b7b/sweep_k512.log b7b_k512; run results/b7c/sweep_k512.log b7c_k512; echo "=== B7 k512 done $(date)"
