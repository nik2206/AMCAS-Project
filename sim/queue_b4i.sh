#!/usr/bin/env bash
# B4i confirmation: KVP128 on seeds 27-29 (16 ch, not used for this choice) and the B7 traces (16 ch).
set -u
cd "$(dirname "$0")/.."
for e in b4h b7b b7c; do cp results/$e/results.csv results/$e/results.pre_b4i.csv; done
python sim/sweep.py configs/b4i_conf.yaml --jobs 20 >> results/b4h/sweep_b4i.log 2>&1 || echo "b4i_conf rc=$?"
python sim/sweep.py configs/b7b_kvp.yaml --jobs 20 >> results/b7b/sweep_kvp.log 2>&1 || echo "b7b rc=$?"
python sim/sweep.py configs/b7c_kvp.yaml --jobs 20 >> results/b7c/sweep_kvp.log 2>&1 || echo "b7c rc=$?"
echo "amcas-b4i DONE $(date)"
