#!/usr/bin/env bash
# B9: run size per region at 16 ch (configs/b9_*.yaml). Half the machine: 10 jobs,
# launched with MEMMAX=60G. Pushes to GitHub after each stage.
# Launch: MEMMAX=60G sim/detached.sh amcas-b9 results/b9/queue.log bash sim/queue_b9.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p results/b9
RPY=$HOME/ramulator2/ramulator2-venv/bin/python
say() { echo "=== $* $(date '+%F %T')"; }
push() {
    local msg=$1; shift
    git add -- "$@" && git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
        && { git push -q origin main && say "pushed: $msg" || say "PUSH FAILED: $msg"; } || say "nothing to commit: $msg"
}
for c in b9_dev b9_conf b9_b7c; do
    exp=$(grep '^exp:' configs/$c.yaml | awk '{print $2}')
    free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9); [ "$free" -lt 50 ] && { say "STOP: ${free} GB free"; break; }
    say "sweep $c (exp $exp)"
    $RPY sim/sweep.py configs/$c.yaml --jobs 10 >> results/b9/sweep.log 2>&1 || say "$c rc=$?"
    push "B9: $c (run size per region, 16 ch)" configs/$c.yaml results/$exp/results.csv results/b9
done
say "B9 DONE"
