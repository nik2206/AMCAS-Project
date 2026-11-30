#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
cp results/b4g/results.csv results/b4g/results.pre_b4i.csv
echo "=== B4i dev start $(date)"
python sim/sweep.py configs/b4i_dev.yaml --jobs 20 >> results/b4g/sweep_b4i.log 2>&1; rc=$?
echo "amcas-b4i-dev DONE rc=$rc $(date)"
