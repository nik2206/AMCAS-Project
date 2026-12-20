#!/usr/bin/env bash
# B7a: run the aliasing microbenchmark on an otherwise idle GB10.
#   bench/run_b7a.sh [extra args for bench/aliasing]
# CPU and GPU share LPDDR5X on the GB10, so any Ramulator sweep running at the
# same time would steal memory bandwidth: refuse to start in that case.
# Survives logout if launched with sim/detached.sh:
#   sim/detached.sh amcas-b7a results/partB_proposal/b7a_gb10_lockstep_bench/run.log bench/run_b7a.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if pgrep -f 'sim/(sweep|run_one)\.py' >/dev/null; then
  echo "a Ramulator sweep is running; wait for it (systemctl --user list-units 'amcas-*')" >&2; exit 1
fi
make -C "$root/bench" -s aliasing
out="$root/results/partB_proposal/b7a_gb10_lockstep_bench"; mkdir -p "$out"
csv="$out/results_$(date +%Y%m%d_%H%M%S).csv"
{ nvidia-smi --query-gpu=name,driver_version,clocks.mem,clocks.sm --format=csv,noheader; uptime; } > "${csv%.csv}.env"
"$root/bench/aliasing" --streams 48,96,192,384,576 --buf 256K,1M,4M --unroll 1,4 --reps 7 "$@" > "$csv"
ln -sf "$(basename "$csv")" "$out/results.csv"
echo "wrote $csv" >&2
