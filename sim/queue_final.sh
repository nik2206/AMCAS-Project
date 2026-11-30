#!/usr/bin/env bash
# After the B4d -> B5 queue: B4e (1 channel, seeds 15-17), the B4d addendum
# (16 channels, seeds 12-14), then B4f (16 channels, fresh seeds 18-20).
set -u
while systemctl --user is-active --quiet amcas-queue; do sleep 60; done
run() {  # run <log> <config>...
  local log=$1; shift
  for c in "$@"; do
    python sim/sweep.py configs/$c.yaml --jobs 20 >> "$log" 2>&1 || echo "sweep $c rc=$?"
  done
}
mkdir -p results/b4e results/b4f
echo "=== B4e start $(date)";          run results/b4e/sweep.log b4e b4e_cand b4e_cand2 b4e_ra; echo "=== B4e done $(date)"
echo "=== B4d addendum start $(date)"; run results/b4d/sweep.log b4d_v3 b4d_rp;                echo "=== B4d addendum done $(date)"
echo "=== B4f start $(date)";          run results/b4f/sweep.log b4f b4f_pa b4f_kv b4f_ra;    echo "=== B4f done $(date)"
