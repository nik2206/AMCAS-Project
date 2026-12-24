"""Check the rebuilt Ramulator and the PredCAP policy before Part C runs.

  python sim/verify_predcap.py [--jobs 14]

1. Old results reproduce: KVX128 + Adaptive (AdaptiveCAP) on B8 traces (seed 30), 1 and
   16 channels, must match results/partB_proposal/b8_*/results.csv exactly.
2. PA0 (PredCAP mode a0) must match AdaptiveCAP exactly on the same jobs.
3. PA1_4_4, PA2_4_4 and PA2R_4_4 must match ClosedCAP4 from C0 (seed 33) exactly.
"Exactly" = same row hits, misses, conflicts and cycles. Writes nothing in results/.
Missing traces (e.g. after data/traces cleanup) are regenerated from the configs first;
generation is deterministic, so they are the same files.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import sweep  # noqa: E402

TRACES = ["a0_seq", "a0_rand", "a3_B4_whole", "a3_B64_per_head", "a4_e8k2_t16_uniform_dr02",
          "a5_serial_B1_ctx1K", "a5_serial_B16_ctx1K_dr02", "a2_b16_scattered_per_head"]
FIELDS = ["row_hits", "row_misses", "row_conflicts", "cycles"]


def ensure_inputs(jobs):
    """Regenerate any missing trace / remap the checks use (from configs/b8_kv.yaml and
    configs/c0_cap4_check.yaml, which list the same trace specs)."""
    specs = {}
    for exp, cfg in (("b8", "b8_kv.yaml"), ("c0", "c0_cap4_check.yaml")):
        with open(os.path.join(ROOT, "configs", cfg)) as f:
            specs[exp] = {t["name"]: t for t in yaml.safe_load(f)["traces"]}
    for exp, name, seed, mapper, _, ch in sorted(set(jobs)):
        base = sweep.ensure_trace(exp, specs[exp][name], seed, 32)
        sweep.make_remap(base, mapper, ch)


def run(args):
    exp, name, seed, mapper, policy, ch = args
    base = sweep.trace_path(exp, name, seed, 32)
    res = sweep.run_sim(sweep.remapped(base, mapper, ch), "hbm3", mapper, policy, ch)
    return args, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    b8 = pd.read_csv(os.path.join(sweep.find_res_dir("b8"), "results.csv"))
    c0 = pd.read_csv(os.path.join(sweep.find_res_dir("c0"), "results.csv"))
    jobs = []
    for t in TRACES:
        for ch in (1, 16):
            jobs += [("b8", t, 30, "KVX128", "Adaptive", ch), ("b8", t, 30, "KVX128", "PA0", ch)]
            jobs += [("c0", t, 33, "KVX128", pol, ch) for pol in ("PA1_4_4", "PA2_4_4", "PA2R_4_4")]
    ensure_inputs(jobs)
    with ProcessPoolExecutor(a.jobs) as pool:
        out = list(pool.map(run, jobs))
    got = {k: r for k, r in out}

    def ref(df, t, seed, policy, ch):
        r = df[(df.trace_name == t) & (df.seed == seed) & (df.mapper == "KVX128") & (df.policy == policy)
               & (df.channels == ch)]
        assert len(r) == 1, (t, seed, policy, ch, len(r))
        return r.iloc[0]

    fails = 0
    for t in TRACES:
        for ch in (1, 16):
            checks = [
                ("rebuilt AdaptiveCAP == B8", got[("b8", t, 30, "KVX128", "Adaptive", ch)], ref(b8, t, 30, "Adaptive", ch)),
                ("PA0 == AdaptiveCAP", got[("b8", t, 30, "KVX128", "PA0", ch)], got[("b8", t, 30, "KVX128", "Adaptive", ch)]),
                ("PA1_4_4 == CAP4 (C0)", got[("c0", t, 33, "KVX128", "PA1_4_4", ch)], ref(c0, t, 33, "ClosedCAP4", ch)),
                ("PA2_4_4 == CAP4 (C0)", got[("c0", t, 33, "KVX128", "PA2_4_4", ch)], ref(c0, t, 33, "ClosedCAP4", ch)),
                ("PA2R_4_4 == CAP4 (C0)", got[("c0", t, 33, "KVX128", "PA2R_4_4", ch)], ref(c0, t, 33, "ClosedCAP4", ch)),
            ]
            for label, x, y in checks:
                diff = {f: (int(x[f]), int(y[f])) for f in FIELDS if int(x[f]) != int(y[f])}
                if diff:
                    fails += 1
                    print(f"DIFF {label} {t} {ch}ch: {diff}")
    n = len(TRACES) * 2 * 5
    print(f"{n - fails}/{n} checks identical")
    print("VERIFY", "PASS" if fails == 0 else "FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
