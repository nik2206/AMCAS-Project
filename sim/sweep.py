#!/usr/bin/env python3
"""Run an experiment defined in a YAML config and collect results into a CSV.

  python sweep.py ../configs/a0.yaml [--jobs 16]

The config lists trace specs (generator arguments) and the simulation axes.
Every combination of trace x seed x dram x mapper x policy x channels is one
run. Traces are generated once and reused. Runs that already have a row in
results.csv are skipped, so an interrupted sweep can simply be restarted.
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dram_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "traces", "gen_trace.py")
RUN = os.path.join(ROOT, "sim", "run_one.py")
# DRAM request size per DRAM; must match run_one.DRAMS (run_one checks it).
REQ_BYTES = {"hbm3": 32, "lpddr5": 32, "ddr5": 64, "ddr4": 64}

KEY_COLS = ["exp", "trace_name", "seed", "dram", "mapper", "policy", "channels"]


def trace_path(exp, name, seed, req_bytes):
    return os.path.join(ROOT, "data", "traces", exp, f"{name}_s{seed}_r{req_bytes}.trace")


def remapped(path, mapper, channels=1, dram="hbm3"):
    """Trace to simulate for `mapper`: the trace itself for a Ramulator mapper,
    otherwise a copy remapped for the candidate (made by prepare(), then reused)."""
    if mapper in dram_model.BASELINES:
        return path
    d, base = os.path.split(path)
    tag = f".{mapper}" + (f".c{channels}" if channels > 1 else "") + (f".{dram}" if dram != "hbm3" else "")
    return os.path.join(d, "remap", base.replace(".trace", f"{tag}.trace"))


def make_remap(path, mapper, channels=1, dram="hbm3"):
    out = remapped(path, mapper, channels, dram)
    if out != path and not os.path.exists(out + ".meta.json"):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if dram == "hbm3":
            dram_model.remap_trace(path, out, mapper, channels)
        else:
            import dram_geom
            dram_geom.remap_trace(path, out, mapper, dram)


def gen_args(spec):
    """Turn a trace spec's params dict into gen_trace.py flags."""
    out = ["--pattern", spec["pattern"]]
    for k, v in spec.get("params", {}).items():
        out += [f"--{k.replace('_', '-')}", str(v)]
    return out


def ensure_trace(exp, spec, seed, req_bytes):
    path = trace_path(exp, spec["name"], seed, req_bytes)
    if not os.path.exists(path + ".meta.json"):
        cmd = [sys.executable, GEN, *gen_args(spec), "--seed", str(seed),
               "--req-bytes", str(req_bytes), "--out", path]
        subprocess.run(cmd, check=True)
    return path


def run_sim(path, dram, mapper, policy, channels):
    cmd = [sys.executable, RUN, "--trace", path, "--dram", dram,
           "--mapper", mapper, "--policy", policy, "--channels", str(channels)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(f"run failed: {' '.join(cmd)}\n{r.stderr[-2000:]}")


def find_res_dir(exp, results_dir=None):
    """results/<part>/<exp>_<description>/ (see analysis/common.res_dir).

    A config may set results_dir (relative to results/) for a new experiment,
    e.g. "partC_row_predictors/c3_pilot_gate"; otherwise an existing folder
    whose name is exp or starts with exp + "_" is used, else results/<exp>.
    """
    base = os.path.join(ROOT, "results")
    if results_dir:
        return os.path.join(base, results_dir)
    for part in sorted(os.listdir(base)):
        d = os.path.join(base, part)
        if os.path.isdir(d):
            for name in os.listdir(d):
                if name == exp or name.startswith(exp + "_"):
                    return os.path.join(d, name)
    return os.path.join(base, exp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = p.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    exp = cfg["exp"]
    # Every job key must be unique: reject repeated entries on any axis.
    axes_lists = {"traces": [t["name"] for t in cfg["traces"]], "seeds": cfg.get("seeds", [0]),
                  "drams": cfg["drams"], "mappers": cfg["mappers"], "policies": cfg["policies"],
                  "channels": cfg.get("channels", [1])}
    for axis, vals in axes_lists.items():
        dup = sorted({str(v) for v in vals if vals.count(v) > 1})
        if dup:
            raise SystemExit(f"[{exp}] duplicate {axis} in {args.config}: {', '.join(dup)}")
    out_dir = find_res_dir(exp, cfg.get("results_dir"))
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "results.csv")

    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            for row in csv.DictReader(f):
                done.add(tuple(row[k] for k in KEY_COLS))

    # Generate every trace, then every candidate-mapper remap, before any
    # simulation. Each step writes distinct files, so both run in parallel.
    gen = [(spec, seed, rb) for spec in cfg["traces"] for seed in cfg.get("seeds", [0])
           for rb in sorted({REQ_BYTES[d] for d in cfg["drams"]})]
    with ThreadPoolExecutor(args.jobs) as pool:
        paths = list(pool.map(lambda g: ensure_trace(exp, *g), gen))
    chans = cfg.get("channels", [1])
    traces = {}
    todo = []
    for (spec, seed, rb), path in zip(gen, paths):
        for dram in [d for d in cfg["drams"] if REQ_BYTES[d] == rb]:
            for m in cfg["mappers"]:
                for ch in chans:
                    traces[(spec["name"], seed, dram, m, ch)] = remapped(path, m, ch, dram)
                    if m not in dram_model.BASELINES and not os.path.exists(remapped(path, m, ch, dram) + ".meta.json"):
                        todo.append((path, m, ch, dram))
    if todo:
        print(f"[{exp}] remapping {len(todo)} traces for candidate mappers", file=sys.stderr)
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(make_remap, *zip(*todo)))

    jobs = []
    axes = itertools.product(cfg["traces"], cfg.get("seeds", [0]), cfg["drams"],
                             cfg["mappers"], cfg["policies"], cfg.get("channels", [1]))
    for spec, seed, dram, mapper, policy, ch in axes:
        key = (exp, spec["name"], str(seed), dram, mapper, policy, str(ch))
        if key not in done:
            jobs.append((key, spec, traces[(spec["name"], seed, dram, mapper, ch)]))

    print(f"[{exp}] {len(jobs)} runs to do, {len(done)} already done, {args.jobs} parallel", file=sys.stderr)
    write_header = not os.path.exists(out_csv)
    fieldnames = None
    if not write_header:  # keep the existing columns; extra result keys are dropped
        with open(out_csv) as f:
            fieldnames = next(csv.reader(f))
    w = None
    with open(out_csv, "a", newline="") as f, ThreadPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(run_sim, path, k[3], k[4], k[5], int(k[6])): (k, spec) for k, spec, path in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            (key, spec) = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # keep going; report at the end
                print(f"  FAILED {key}: {e}", file=sys.stderr)
                continue
            row = dict(zip(KEY_COLS, key))
            row["pattern"] = spec["pattern"]
            row["params"] = json.dumps(spec.get("params", {}), sort_keys=True)
            row.update({k: v for k, v in res.items() if k not in row})
            if fieldnames is None:
                fieldnames = list(row)
            if w is None:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                if write_header:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            print(f"  [{i}/{len(jobs)}] {key[1]} s{key[2]} {key[4]:11s} {key[5]:10s} "
                  f"hit={res['hit_rate']:.3f} conf={res['conflict_rate']:.3f} bw={res['bw_MBps']:.0f}",
                  file=sys.stderr)
    print(f"[{exp}] results in {out_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
