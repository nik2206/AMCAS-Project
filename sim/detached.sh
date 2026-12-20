#!/usr/bin/env bash
# Run a long job as a transient systemd *user* service, so it survives closing
# the terminal / VS Code / Claude session and logging out (needs lingering:
# `loginctl show-user $USER -p Linger` must say yes). Not a reboot.
#
#   sim/detached.sh <unit-name> <log-file> <command...>
#   sim/detached.sh amcas-b4b results/partB_proposal/b4b_row_hash_v2/sweep.log python sim/sweep.py configs/b4b.yaml --jobs 18
#
# Runs in the project root with the Ramulator venv active; stdout+stderr are
# appended to <log-file>, followed by a "<UNIT> DONE <date>" line.
# Watch:  systemctl --user status <unit-name>;  tail -f <log-file>
# Stop:   systemctl --user stop <unit-name>   (sweeps are restartable)
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,13p' "$0"; exit 1; }
unit=$1; log=$2; shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$(dirname "$root/$log")"
cmd=$(printf '%q ' "$@")
# Optional memory cap (e.g. MEMMAX=60G): the kernel kills only this unit if it goes over.
props=()
[ -n "${MEMMAX:-}" ] && props+=(-p "MemoryMax=$MEMMAX" -p MemorySwapMax=0)
systemd-run --user --unit="$unit" --collect --working-directory="$root" "${props[@]}" \
  bash -c "source \$HOME/ramulator2/ramulator2-venv/bin/activate && { $cmd; echo \"$unit DONE rc=\$? \$(date)\"; } >> $(printf '%q' "$root/$log") 2>&1"
echo "started $unit; log: $root/$log"
