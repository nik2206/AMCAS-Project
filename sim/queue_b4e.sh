#!/usr/bin/env bash
# Run B4e (region-aware policy, 1 channel) and the 16-channel addendum to B4d
# after the B4d -> B5 queue has finished (launched via sim/detached.sh).
set -u
while systemctl --user is-active --quiet amcas-queue; do sleep 60; done
mkdir -p results/b4e
echo "=== B4e start $(date)"
for c in b4e b4e_cand b4e_cand2 b4e_ra; do
  python sim/sweep.py configs/$c.yaml --jobs 18 >> results/b4e/sweep.log 2>&1 || echo "sweep $c rc=$?"
done
echo "=== B4e done $(date)"
echo "=== B4d addendum start $(date)"
python sim/sweep.py configs/b4d_rp.yaml --jobs 18 >> results/b4d/sweep.log 2>&1 || echo "sweep b4d_rp rc=$?"
echo "=== B4d addendum done $(date)"
