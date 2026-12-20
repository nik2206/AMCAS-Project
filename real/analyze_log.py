#!/usr/bin/env python3
"""B7c: what do real vLLM block tables and MoE routing look like?

  python real/analyze_log.py data/real/olmoe_b16.npz [data/real/olmoe_b64.npz ...]
      -> results/partB_proposal/b7c_real_vllm_inputs/log_stats.csv (+ printed summary)

Compares the real logs to the synthetic assumptions of the trace generator:
  KV:  alloc=scattered (random block ids) vs what vLLM's free list really does.
  MoE: routing=uniform / zipf vs real top-8 routing of OLMoE.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "traces"))
import real_log  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "partB_proposal", "b7c_real_vllm_inputs")


def block_stats(log):
    ctx, contig, runs, shared, batch, gaps = [], [], [], [], [], []
    for tables, _ in log.steps:
        batch.append(len(tables))
        seen = {}
        for t in tables:
            ctx.append(len(t) * log.bs)
            for b in t:
                seen[b] = seen.get(b, 0) + 1
            if len(t) > 1:
                d = np.diff(t)
                contig.append(np.mean(d == 1))
                runs.append(len(t) / (np.count_nonzero(d != 1) + 1))
                gaps.extend(np.abs(d[d != 1]).tolist())
        shared.append(np.mean([c > 1 for c in seen.values()]))
    return {"decode steps": len(log.steps), "batch mean": np.mean(batch), "context tokens median": np.median(ctx),
            "context tokens p90": np.percentile(ctx, 90), "block pairs consecutive": np.mean(contig),
            "mean run (blocks)": np.mean(runs), "median gap (blocks)": np.median(gaps) if gaps else np.nan,
            "blocks shared by >1 seq": np.mean(shared), "max block id": log.max_block}


def routing_stats(log, ks=(1, 4, 16, 64)):
    topk = np.concatenate([t for _, t in log.steps])  # [tokens, L, k]
    E, L, k = log.meta["experts"], topk.shape[1], topk.shape[2]
    r = {}
    cnt = np.stack([np.bincount(topk[:, l, :].ravel(), minlength=E) for l in range(L)])
    p = cnt / cnt.sum(axis=1, keepdims=True)
    ent = -(p * np.log(np.where(p > 0, p, 1))).sum(axis=1) / np.log(E)
    r["routing entropy (1 = uniform)"] = ent.mean()
    r["share of top-8 experts"] = np.mean(np.sort(p, axis=1)[:, -k:].sum(axis=1))
    r["max/mean expert load"] = np.mean(p.max(axis=1) * E)
    for T in ks:
        dist, ov = [], []
        for _, t in log.steps:
            if t.shape[0] < T:
                continue
            for l in range(L):
                dist.append(len(np.unique(t[:T, l, :])))
        if dist:
            r[f"distinct experts T={T}"] = np.mean(dist)
            r[f"distinct experts T={T}, uniform"] = E * (1 - (1 - k / E) ** T)
    # step-to-step reuse of a layer's active set (one token, T=1: the same sequence?)
    jac = []
    prev = None
    for _, t in log.steps:
        cur = [set(t[:, l, :].ravel().tolist()) for l in range(L)]
        if prev is not None:
            jac.append(np.mean([len(a & b) / len(a | b) for a, b in zip(cur, prev)]))
        prev = cur
    r["active-set overlap, consecutive steps (Jaccard)"] = np.mean(jac) if jac else np.nan
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for path in sys.argv[1:]:
        log = real_log.load(path)
        r = {"log": os.path.basename(path), "max_num_seqs": log.meta["max_num_seqs"],
             "gen tokens": log.meta["gen_tokens"], "seconds": round(log.meta["seconds"], 1)}
        r.update(block_stats(log))
        r.update(routing_stats(log))
        rows.append(r)
        print(json.dumps(log.meta.get("kv_cache")))
    df = pd.DataFrame(rows).set_index("log").T
    df.to_csv(os.path.join(OUT, "log_stats.csv"), float_format="%.3f")
    pd.set_option("display.width", 200)
    print(df.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
