#!/usr/bin/env bash
# B8: final runs before the final evaluation (Dec 3).
#   B8a  NVBit timing capture of real vLLM decode kernels on an idle GPU, 3 repeats
#        (same settings as B7 2b: decode step 20, FlashAttention launches 432-447,
#        fused-MoE launches 864-895, AMCAS_MODE=0) -> results/b8/nvbit_drift.csv
#   B8b  final-design confirmation on fresh seeds 30-32 (configs/b8_*.yaml)
# Each stage commits and pushes its results to GitHub when it finishes.
# Launch: MEMMAX=60G sim/detached.sh amcas-b8 results/b8/queue.log bash sim/queue_b8.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p results/b8 data/nvbit
VPY=$HOME/vllm-env/bin/python
RPY=$HOME/ramulator2/ramulator2-venv/bin/python
MIN_FREE_GB=50
export PATH=/usr/local/cuda/bin:$PATH   # NVBit needs nvdisasm; systemd units do not get the login PATH

say() { echo "=== $* $(date '+%F %T')"; }
disk_ok() {
    local free; free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then say "STOP: only ${free} GB free (< ${MIN_FREE_GB})"; return 1; fi
}
push() {  # push <message> <paths...>
    local msg=$1; shift
    git add -- "$@" && git commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
        && { git push -q origin main && say "pushed: $msg" || say "PUSH FAILED: $msg"; } \
        || say "nothing to commit: $msg"
}

# ---------- B8a: NVBit timing on an idle GPU ----------
if [ "${SKIP_NVBIT:-0}" != 1 ]; then
    say "B8a start"
    caps=()
    for r in 1 2 3; do
        for k in attn moe; do
            if [ $k = attn ]; then flt=flash_fwd_splitkv; skip=432; cnt=16; else flt=fused_moe_kernel; skip=864; cnt=32; fi
            out=data/nvbit/b8_r${r}_${k}.bin
            say "capture r$r $k; GPU util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader); other GPU processes: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
            CUDA_INJECTION64_PATH=bench/nvbit_amcas/nvbit_amcas.so AMCAS_FILTER=$flt AMCAS_SKIP=$skip \
                AMCAS_COUNT=$cnt AMCAS_MODE=0 AMCAS_OUT=$out \
                timeout 1200 $VPY real/nvbit_vllm.py --batch 16 --ctx 600 --gen 32 > ${out%.bin}.log 2>&1
            say "capture r$r $k rc=$? ($(stat -c %s $out 2>/dev/null || echo 0) bytes)"
            [ -s $out ] && caps+=("r${r}=$out")
        done
    done
    if [ ${#caps[@]} -eq 0 ]; then say "B8a: no capture succeeded"; else
    $RPY real/drift_clean.py "${caps[@]}" old=data/nvbit/time_attn.bin old=data/nvbit/time_moe.bin \
        --out results/b8/nvbit_drift.csv
    push "B8a: NVBit drift of real vLLM kernels on an idle GPU (3 repeats)" \
        real/drift_clean.py results/b8/nvbit_drift.csv results/b8/queue.log
    fi
fi

# ---------- B8b: fresh seeds 30-32 ----------
say "B8b start"
for c in b8_kv b8_pa b8_kvp b8_base1 b8_base16; do
    disk_ok || break
    say "sweep $c"
    $RPY sim/sweep.py configs/$c.yaml --jobs 14 >> results/b8/sweep.log 2>&1 || say "$c rc=$?"
    push "B8b: $c on fresh seeds 30-32" results/b8 configs/$c.yaml
done
say "B8 DONE"
