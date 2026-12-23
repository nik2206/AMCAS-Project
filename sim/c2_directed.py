"""C2: directed tests for the row-closure policies (Part C, Phase 2 of run plan v2).

  python sim/c2_directed.py [--jobs 14]
    -> data/traces/c2/*.trace
    -> results/partC_row_predictors/c2_directed_tests/{results.csv, c2_runs.csv, c2_summary.csv,
                                                       c2_phase.csv, c2_disturbance.csv, c2_reps.csv}

Single-bank tests: a motif of run lengths, e.g. (4, 16) = 4 reads to a fresh row, then 16 reads
to another fresh row, repeated 64 times. All reads go to bank 0 of one HBM3 channel
(RoBaRaCoCh: a 1 KB row = 32 columns sits in one bank), distinct columns within a run, a
new row for every run. Addresses are decoded back to check bank, row and column.
Multi-bank tests (across_banks, mixed; added with A3-A7): one motif per bank (bank b = ba b),
interleaved by whole runs ("run") or request by request ("req"); rows stay unique per run.

Every run is classified from the policy's close log (PredCAP log_path):
  exact  one activation, closed by the policy right at its end (ideal)
  late   one activation, but left open until the next row's request forced a close
  split  closed too early: the row had to be reopened (2+ activations)
Fixed caps run as PredCAP with cap_lo = cap_hi (PA0_4_4 = ClosedCAP4, checked again here).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import dram_model  # noqa: E402
import sweep  # noqa: E402

REPS = 64
PAD = 16
SEED = 33
N_ROWS = 1 << dram_model.BITS["row"]
TRACE_DIR = os.path.join(ROOT, "data", "traces", "c2")
OUT = sweep.find_res_dir("c2", "partC_row_predictors/c2_directed_tests")

TESTS = {  # name -> (motif, what it checks)
    "stable4": ([4], "settles on cap 4"),
    "stable8": ([8], "settles on cap 8"),
    "stable16": ([16], "settles on cap 16"),
    "disturbance": ([16, 16, 16, 4, 16, 16, 16], "one short run must not break the next 16-run"),
    "alternating": ([4, 16], "opposite outcomes after short and long runs (needs history)"),
    "phase_shift": ([4] * 32 + [16] * 32 + [4] * 32, "how fast it adapts each way"),
    "loop12": ([12], "a length between the caps"),
    "random": (None, "uniform over 4, 8, 16: no fake gains"),
    # Added with A3-A7 (C3 gate passed; run plan v3 Section 6).
    "periodic": ([4, 4, 4, 16], "period 4: needs 3 outcomes of history"),
    "gradual": ([n for n in range(4, 17, 2) for _ in range(4)] + [n for n in range(16, 3, -2) for _ in range(4)],
                "run length drifts 4 -> 16 -> 4 in steps of 2"),
    "across_banks": ({"banks": [[4], [16]], "interleave": "run"}, "two banks, different stable lengths"),
    "mixed": ({"banks": [[4], [16], [4, 16], [12]], "interleave": "req"},
              "4 banks, request-interleaved: scrambles the channel history"),
}
SINGLE_BANK = [t for t, (m, _) in TESTS.items() if not isinstance(m, dict)]
# Logged policies (PredCAP). Fixed caps as PA0_k_k; the A* names are the plan's policies.
POLICIES = {
    "CAP4": "PA0_4_4", "CAP8": "PA0_8_8", "CAP16": "PA0_16_16",
    "A0": "PA0", "A0-2": "PA0_2_16", "A1": "PA1", "A1-2": "PA1_2_16", "A2": "PA2",
    "A2r": "PA2R", "A1P": "PA1P", "A1N": "PA1N",
    "A3": "PA3", "A4": "PA4", "A5": "PA5", "A6": "PA6", "A7": "PA7",
    "A3N": "PA3N", "A4N": "PA4N", "A5N": "PA5N", "A6N": "PA6N", "A7N": "PA7N",
    "Oracle": "Oracle", "OraclePRE": "OraclePRE",
}
CHECK_FIXED = {"ClosedCAP4": "CAP4", "ClosedCAP8": "CAP8", "ClosedCAP16": "CAP16"}  # must equal


def motif_runs(test):
    """Run lengths in run (= row) order, the bank of each run, request order, runs per repetition."""
    motif, _ = TESTS[test]
    if isinstance(motif, dict):
        per_bank = [m * REPS for m in motif["banks"]]
        runs, banks, order = [], [], []
        if motif["interleave"] == "run":  # whole runs, round robin over banks
            for i in range(max(len(x) for x in per_bank)):
                for b, x in enumerate(per_bank):
                    if i < len(x):
                        runs.append(x[i]); banks.append(b)
            for j, n in enumerate(runs):
                order += [(j, c) for c in range(n)]
        else:  # request by request, round robin over banks; each bank walks its own runs
            ids = {}
            for b, x in enumerate(per_bank):
                for i, n in enumerate(x):
                    ids[(b, i)] = len(runs); runs.append(n); banks.append(b)
            streams = [[(ids[(b, i)], c) for i, n in enumerate(x) for c in range(n)] for b, x in enumerate(per_bank)]
            for i in range(max(len(x) for x in streams)):
                for st in streams:
                    if i < len(st):
                        order.append(st[i])
        return runs, banks, order, max(1, len(runs) // REPS)
    if motif is None:
        rng = np.random.default_rng(SEED)
        runs = rng.choice([4, 8, 16], size=7 * REPS).tolist()
        period = 7
    else:
        runs, period = motif * REPS, len(motif)
    order = [(j, c) for j, n in enumerate(runs) for c in range(n)]
    return runs, [0] * len(runs), order, period


def make_trace(test):
    runs, banks, order, period = motif_runs(test)
    # PAD short runs to fresh rows follow the test (on every bank used) so its last runs get
    # closed (and logged) before the trace ends; they are not analysed.
    nb = max(banks) + 1
    pad = [(len(runs) + i, c) for i in range(PAD * nb) for c in range(4)]
    allbanks = banks + [i % nb for i in range(PAD * nb)]
    assert len(allbanks) <= N_ROWS and max(runs) <= (1 << dram_model.BITS["col"])
    seq = order + pad
    rows = np.array([j for j, _ in seq], dtype=np.int64)
    cols = np.array([c for _, c in seq], dtype=np.int64)
    ba = np.array([allbanks[j] for j in rows], dtype=np.int64)
    z = np.zeros_like(rows)
    addrs = dram_model.encode_robaracoch({"col": cols, "pc": z, "sid": z, "bg": z, "ba": ba, "row": rows})
    d = dram_model.decode(addrs, "RoBaRaCoCh")
    assert (d["bank"] == ba).all() and (d["row"] == rows).all() and (d["col"] == cols).all(), "decode mismatch"
    path = os.path.join(TRACE_DIR, f"{test}.trace")
    os.makedirs(TRACE_DIR, exist_ok=True)
    with open(path, "w") as f:
        f.write("".join(f"LD {int(a)}\n" for a in addrs))
    with open(path + ".meta.json", "w") as f:
        json.dump({"pattern": "directed", "test": test, "runs": runs, "banks": banks, "pad_runs": PAD * nb,
                   "period": period, "req_bytes": 32, "mapper_for_addresses": "RoBaRaCoCh"}, f)
    return path, runs, period, banks


def run(job):
    test, label, policy, path = job
    log = f"{path}.{label}.close_log.csv" if policy.startswith("PA") or policy.startswith("Oracle") else ""
    cmd_res = sweep.run_sim(path, "hbm3", "RoBaRaCoCh", policy, 1) if not log else None
    if log:
        import subprocess
        r = subprocess.run([sys.executable, sweep.RUN, "--trace", path, "--dram", "hbm3", "--mapper", "RoBaRaCoCh",
                            "--policy", policy, "--channels", "1", "--policy-log", log],
                           capture_output=True, text=True)
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            raise RuntimeError(r.stderr[-2000:])
        cmd_res = json.loads(line[0][len("RESULT "):])
    return job, cmd_res, log


def classify(runs, log):
    """Per run: activations, closing reason of its last activation, class."""
    lg = pd.read_csv(log)
    g = lg.groupby("row")  # rows are unique per run, across banks
    acts = g.size()
    last_reason = g.reason.last()
    last_cap = g.cap.last()
    order_ok = bool(lg.groupby("bank").row.apply(lambda x: (x.diff().fillna(0) >= 0).all()).all())  # per bank
    out = []
    for i, n in enumerate(runs):
        a = int(acts.get(i, 0))
        if a == 0:
            cls = "missing"
        elif a > 1:
            cls = "split"
        elif last_reason[i] == "cap":
            cls = "exact"
        else:
            cls = "late"
        out.append({"run": i, "length": n, "acts": a, "class": cls,
                    "cap_at_close": int(last_cap.get(i, -1)) if a else -1})
    return pd.DataFrame(out), order_ok


def lag_after_switch(df, period_len=32):
    """Phase shift: runs after each switch until 3 runs in a row are exact; mean per direction."""
    lags = {"4->16": [], "16->4": []}
    cls = df["class"].tolist()
    lens = df["length"].tolist()
    for i in range(1, len(lens)):
        if lens[i] != lens[i - 1]:
            key = f"{lens[i - 1]}->{lens[i]}"
            lag = None
            for j in range(i, min(i + period_len, len(cls) - 2)):
                if cls[j] == cls[j + 1] == cls[j + 2] == "exact":
                    lag = j - i
                    break
            lags[key].append(lag if lag is not None else period_len)
    return {k: (float(np.mean(v)) if v else np.nan) for k, v in lags.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    traces = {t: make_trace(t) for t in TESTS}
    jobs = [(t, lab, pol, traces[t][0]) for t in TESTS for lab, pol in POLICIES.items()]
    jobs += [(t, lab, lab, traces[t][0]) for t in SINGLE_BANK for lab in CHECK_FIXED]
    jobs += [(t, "Open", "Open", traces[t][0]) for t in TESTS]
    with ProcessPoolExecutor(a.jobs) as pool:
        done = list(pool.map(run, jobs))

    raw, runs_all, summary, phase, disturb, reps = [], [], [], [], [], []
    res = {}
    for (test, label, policy, path), r, log in done:
        runs, period = traces[test][1], traces[test][2]
        res[(test, label)] = r
        npad = PAD * (max(traces[test][3]) + 1)
        row = {"test": test, "policy": label, "ramulator_policy": policy, "runs": len(runs) + npad,
               "reads": sum(runs) + 4 * npad,
               **{k: r[k] for k in ["row_hits", "row_misses", "row_conflicts", "cycles", "bw_MBps",
                                    "avg_read_lat_cyc"]},
               **{k: r.get(k, "") for k in r if k.startswith("pol_")}}
        row["acts_per_run"] = (r["row_misses"] + r["row_conflicts"]) / (len(runs) + npad)
        raw.append(row)
        if not log:
            continue
        df, order_ok = classify(runs, log)
        os.remove(log)
        df.insert(0, "policy", label)
        df.insert(0, "test", test)
        df["rep"] = df.run // period
        df["pos"] = df.run % period
        runs_all.append(df)
        first, last = df[df.rep == 0], df[df.rep >= REPS - 8]  # first repetition vs last 8
        s = {"test": test, "policy": label, "order_ok": order_ok, "cycles": r["cycles"],
             "acts_per_run": row["acts_per_run"]}
        for nm, part in (("first", first), ("last", last), ("all", df)):
            for c in ("exact", "late", "split"):
                s[f"{c}_{nm}"] = float((part["class"] == c).mean())
        s["missing"] = int((df["class"] == "missing").sum())
        summary.append(s)
        if test == "phase_shift":
            phase.append({"policy": label, **lag_after_switch(df)})
        if test == "disturbance":
            after = df[(df.pos == 4) & (df.rep >= 8)]  # the 16-run right after the short run
            before = df[(df.pos == 2) & (df.rep >= 8)]  # the 16-run before it
            disturb.append({"policy": label, "split_after_short": float((after["class"] == "split").mean()),
                            "split_before_short": float((before["class"] == "split").mean()),
                            "short_run_late": float((df[(df.pos == 3) & (df.rep >= 8)]["class"] == "late").mean())})
        # how classes evolve over repetitions (convergence), for the motif tests
        if TESTS[test][0] is not None and not isinstance(TESTS[test][0], dict):
            for rp, part in df.groupby("rep"):
                reps.append({"test": test, "policy": label, "rep": rp,
                             "exact": float((part["class"] == "exact").mean()),
                             "split": float((part["class"] == "split").mean())})

    raw = pd.DataFrame(raw)
    raw.to_csv(os.path.join(OUT, "results.csv"), index=False)
    sm = pd.DataFrame(summary)
    best = sm.groupby("test").cycles.transform("min")
    sm.insert(3, "cycles_vs_best", sm.cycles / best)
    sm.to_csv(os.path.join(OUT, "c2_summary.csv"), index=False, float_format="%.4f")
    pd.concat(runs_all).to_csv(os.path.join(OUT, "c2_runs.csv"), index=False)
    pd.DataFrame(phase).to_csv(os.path.join(OUT, "c2_phase.csv"), index=False, float_format="%.2f")
    pd.DataFrame(disturb).to_csv(os.path.join(OUT, "c2_disturbance.csv"), index=False, float_format="%.3f")
    pd.DataFrame(reps).to_csv(os.path.join(OUT, "c2_reps.csv"), index=False, float_format="%.3f")

    # Fixed caps under PredCAP must equal Ramulator's ClosedCAP.
    bad = [(t, c) for t in SINGLE_BANK for c, lab in CHECK_FIXED.items()
           if any(int(res[(t, c)][k]) != int(res[(t, lab)][k]) for k in ("row_hits", "row_misses", "row_conflicts", "cycles"))]
    print(f"fixed-cap check: {len(SINGLE_BANK) * len(CHECK_FIXED) - len(bad)}/{len(SINGLE_BANK) * len(CHECK_FIXED)} identical {bad or ''}")
    print(f"rows closed in trace order: {bool(sm.order_ok.all())}; unclassified runs: {int(sm.missing.sum())}")
    pd.set_option("display.width", 220)
    cols = ["test", "policy", "cycles_vs_best", "acts_per_run", "exact_first", "exact_last", "late_last", "split_last"]
    print(sm[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nphase shift: runs until 3 exact in a row after each switch (32 = never)")
    print(pd.DataFrame(phase).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\ndisturbance (reps 8+):")
    print(pd.DataFrame(disturb).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
