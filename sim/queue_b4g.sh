#!/usr/bin/env bash
# B4g: non-linear row hash v5, fresh seeds 24-26 (1 and 16 HBM3 channels), then
# v5 on the real B7 traces (seeds 21-23, baselines / v1 reused from B7).
set -u
cd "$(dirname "$0")/.."
run() {  # run <log> <config>...
  local log=$1; shift
  for c in "$@"; do
    python sim/sweep.py configs/$c.yaml --jobs 20 >> "$log" 2>&1 || echo "sweep $c rc=$?"
  done
}
mkdir -p results/b4g
echo "=== B4g start $(date)";     run results/b4g/sweep.log b4g_kv b4g_pa b4g_base1 b4g_base16; echo "=== B4g done $(date)"
echo "=== B7 v5 start $(date)";   run results/b7b/sweep_n.log b7b_n; run results/b7c/sweep_n.log b7c_n1 b7c_n16; echo "=== B7 v5 done $(date)"
