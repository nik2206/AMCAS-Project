#!/usr/bin/env python3
"""B8a: CTA speed spread (drift d) of real vLLM decode kernels, robust to GPU time-slicing.

  python real/drift_clean.py <tag>=<capture.bin> [...] [--out results/partB_proposal/b8_fresh_seed_confirmation/nvbit_drift.csv]

Timing-mode NVBit captures (bench/nvbit_amcas, AMCAS_MODE=0). Per captured launch:
  CTA duration = last warp exit - first warp entry.
  context-switched CTA: duration > median + GAP_US (a time slice to another
    process adds a ~2 ms hole; real CTAs here take 0.2-0.4 ms).
  d (clean)     = sqrt(3) * cv of 1/duration over clean CTAs (the B7a d).
  d (IQR-based) = same with cv -> (IQR / 1.349) / median, insensitive to outliers.
  d first wave  = sqrt(3) * cv of 1/duration over first-wave CTAs (all of them).
A capture is "clean" when no CTA is context-switched.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvbit_rec as nr  # noqa: E402
from analyze_nvbit import cta_key  # noqa: E402

GAP_US = 1000.0
S3 = np.sqrt(3)


def per_launch(r):
    ent, ext = r[r["kind"] == 1], r[r["kind"] == 2]
    s = pd.Series(ent["t"].astype(np.int64)).groupby(cta_key(ent)).min()
    e = pd.Series(ext["t"].astype(np.int64)).groupby(cta_key(ext)).max()
    d = pd.DataFrame({"start": s, "end": e}).dropna()
    d["dur"] = (d.end - d.start) / 1e3  # us
    d = d[d.dur > 0]
    med = d.dur.median()
    sw = d.dur > med + GAP_US
    clean = d[~sw]
    inv = 1.0 / clean.dur
    q1, q3 = np.percentile(inv, [25, 75])
    first = d[d.start < d.end.min()]
    finv = 1.0 / first.dur
    return {"working ctas": len(d), "clean": len(clean), "dur p50 us": med,
            "d (clean, sqrt3*cv)": S3 * inv.std() / inv.mean(),
            "d (IQR-based)": S3 * (q3 - q1) / 1.349 / np.median(inv),
            "first wave n": len(first),
            "d first wave": S3 * finv.std() / finv.mean() if len(first) > 1 else np.nan,
            "context-switched ctas %": 100.0 * sw.mean()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("captures", nargs="+", help="tag=path.bin")
    p.add_argument("--out", default="results/partB_proposal/b8_fresh_seed_confirmation/nvbit_drift.csv")
    a = p.parse_args()
    rows = []
    for c in a.captures:
        tag, path = c.split("=", 1)
        r = nr.read(path)
        names = {L["launch"]: L["name"] for L in nr.launches(path + ".launches") if L["captured"]}
        for lid in np.unique(r["launch"]):
            row = {"capture": tag, "kernel": "attn" if "flash" in names.get(int(lid), "") else "moe",
                   "launch": int(lid)}
            row.update(per_launch(r[r["launch"] == lid]))
            rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.4f")
    g = df.groupby(["capture", "kernel"]).agg(
        launches=("launch", "size"), switched_pct=("context-switched ctas %", "mean"),
        d_clean_med=("d (clean, sqrt3*cv)", "median"), d_iqr_med=("d (IQR-based)", "median"),
        d_first_med=("d first wave", "median"))
    pd.set_option("display.width", 200)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
