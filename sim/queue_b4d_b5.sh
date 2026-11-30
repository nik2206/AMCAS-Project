#!/usr/bin/env bash
# Run B4d then B5 once the B4c sweep has finished (launched via sim/detached.sh).
set -u
while systemctl --user is-active --quiet amcas-b4c; do sleep 60; done
echo "=== B4d start $(date)"
python sim/sweep.py configs/b4d.yaml --jobs 18 > results/b4d/sweep.log 2>&1 && \
python sim/sweep.py configs/b4d_cand.yaml --jobs 18 >> results/b4d/sweep.log 2>&1
echo "=== B4d done rc=$? $(date)"
echo "=== B5 start $(date)"
python sim/sweep.py configs/b5.yaml --jobs 18 > results/b5/sweep.log 2>&1 && \
python sim/sweep.py configs/b5_cand.yaml --jobs 18 >> results/b5/sweep.log 2>&1 && \
python sim/sweep.py configs/b5_ra.yaml --jobs 18 >> results/b5/sweep.log 2>&1
echo "=== B5 done rc=$? $(date)"
