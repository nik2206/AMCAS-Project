"""Stage B (C4b) set-up: pick the two best new policies from Stage A and write the Stage B configs.

  python sim/c4b_queue.py
    reads  results/partC_row_predictors/c4a_stageA_policies/results.csv
    writes results/partC_row_predictors/c4b_stageB_mappings/c4b_choice.csv
           configs/c4b_1ch.yaml, configs/c4b_16ch.yaml

Rule, fixed before Stage A finished (2026-12-24): among the new policies of the Stage A core set,
the two with the highest geometric mean of bandwidth / A0 over every Stage A job (all traces,
seeds 33-35, 1 and 16 channels, equal weight). Stage B runs them with CAP4, A0, Oracle and
OraclePRE on RoBaRaCoCh, MOP4CLXOR and the prior-art hash MOP4CLXORX, at 1 and 16 channels.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import sweep  # noqa: E402

NEW = ["PA1_4_32", "PA1P_4_32", "PA6_4_32", "PA7_4_32", "PA7N_4_32"]
KEY = ["trace_name", "seed", "channels"]


def main():
    a = pd.read_csv(os.path.join(sweep.find_res_dir("c4a"), "results.csv"))
    base = a[a.policy == "PA0"].set_index(KEY).bw_MBps
    rows = []
    for pol in NEW:
        x = a[a.policy == pol].set_index(KEY).bw_MBps
        r = (x / base.reindex(x.index)).dropna()
        rows.append({"policy": pol, "jobs": len(r), "geomean_vs_A0": float(np.exp(np.log(r).mean())),
                     "min_vs_A0": float(r.min()), "max_vs_A0": float(r.max())})
    ch = pd.DataFrame(rows).sort_values("geomean_vs_A0", ascending=False)
    assert (ch.jobs == len(base)).all(), "Stage A incomplete"
    best = ch.policy.head(2).tolist()
    out = os.path.join(ROOT, "results", "partC_row_predictors", "c4b_stageB_mappings")
    os.makedirs(out, exist_ok=True)
    ch.assign(chosen=ch.policy.isin(best)).to_csv(os.path.join(out, "c4b_choice.csv"), index=False,
                                                  float_format="%.4f")
    print(ch.to_string(index=False), "\nchosen:", best)

    traces = [l for l in open(os.path.join(ROOT, "configs", "c4a_1ch.yaml")).read().splitlines()
              if l.startswith("  - {name:")]
    pols = ["ClosedCAP4", "PA0"] + best + ["Oracle", "OraclePRE"]
    for ch_n in (1, 16):
        with open(os.path.join(ROOT, "configs", f"c4b_{ch_n}ch.yaml"), "w") as f:
            f.write(
                "# C4b / Stage B: do the policy gains hold on other mappings? (run plan v3 section 6)\n"
                "# Written by sim/c4b_queue.py from Stage A: the 2 new policies with the best geometric\n"
                f"# mean vs A0 ({', '.join(best)}), with CAP4, A0, Oracle, OraclePRE.\n"
                "# Mappings: RoBaRaCoCh, MOP4CLXOR, prior-art hash MOP4CLXORX. Seeds 33-35.\n"
                f"# 6 policies x 3 mappings x 41 traces x 3 seeds = 2,214 jobs per channel count ({ch_n} ch here).\n"
                "exp: c4b\nresults_dir: partC_row_predictors/c4b_stageB_mappings\n\ntraces:\n"
                + "\n".join(traces)
                + f"\n\nseeds: [33, 34, 35]\ndrams: [hbm3]\nchannels: [{ch_n}]\n"
                "mappers: [RoBaRaCoCh, MOP4CLXOR, MOP4CLXORX]\n"
                f"policies: [{', '.join(pols)}]\n")


if __name__ == "__main__":
    main()
