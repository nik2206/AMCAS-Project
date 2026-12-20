#!/usr/bin/env python3
"""B7c (plan step 2c): log real KV block tables and MoE routing from vLLM.

  ~/vllm-env/bin/python real/log_vllm.py --max-num-seqs 16 --out results/partB_proposal/b7c_real_vllm_inputs/log_b16.npz

Runs OLMoE-1B-7B (64 experts, top-8, 16 layers) offline in vLLM with continuous
batching on Alpaca prompts, in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and
eager, so two monkeypatches see everything:
  * Scheduler.schedule: after each step, every running request's block ids
    (KV group 0), its computed tokens and its scheduled tokens.
  * OlmoeMoE.forward: top-8 expert ids of every token in every layer.
Routing rows of a forward pass are attributed to the step scheduled just before
it; steps whose row count differs from the scheduled token count are dropped.
Output (npz): per step `steps` (json), routing `topk` [n_tok_total, 16, 8]
int8 with `step_tok_off`, and run metadata (pool, block size, KV cache shape).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

MODEL = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
ALPACA = os.path.expanduser("~/datasets/alpaca/prompts.json")  # instruction (+ input) per example

_route = []        # per layer call within the current forward: int8 [T, k]
_steps = []        # per scheduled step: dict
_topk = []         # per kept step: int8 [T, L, k]
_kept = []


def patch():
    from vllm.model_executor.models import olmoe
    from vllm.v1.core.sched import scheduler as sched_mod

    orig_fwd = olmoe.OlmoeMoE.forward

    def fwd(self, hidden_states):
        h = hidden_states.view(-1, hidden_states.shape[-1])
        logits, _ = self.gate(h)
        # kept on the GPU; copied once per step in flush() (one sync per step, not per layer)
        _route.append(logits.topk(self.experts.top_k if hasattr(self.experts, "top_k") else 8, dim=-1)
                      .indices.to(torch.int8))
        return orig_fwd(self, hidden_states)

    olmoe.OlmoeMoE.forward = fwd

    orig_sched = sched_mod.Scheduler.schedule

    def schedule(self, *a, **kw):
        flush()
        out = orig_sched(self, *a, **kw)
        n = out.num_scheduled_tokens
        reqs = []
        for r in self.running:
            if r.request_id not in n:
                continue
            ids = self.kv_cache_manager.get_block_ids(r.request_id)[0]
            reqs.append({"id": r.request_id, "computed": int(r.num_computed_tokens), "sched": int(n[r.request_id]),
                         "blocks": [int(b) for b in ids]})
        _steps.append({"t": time.time(), "total": int(out.total_num_scheduled_tokens), "reqs": reqs})
        return out

    sched_mod.Scheduler.schedule = schedule


def flush():
    """Attribute the routing collected since the last schedule() to the last step."""
    global _route
    if not _route or not _steps:
        _route = []
        return
    st = _steps[-1]
    t = _route[0].shape[0]
    if "routed" not in st and all(x.shape[0] == t for x in _route) and t == st["total"]:
        st["routed"] = len(_topk)
        _topk.append(torch.stack(_route, dim=1).cpu().numpy())  # [T, L, k]
    _route = []


def prompts(n, seed):
    with open(ALPACA) as f:
        t = json.load(f)
    return [t[i] for i in np.random.default_rng(seed).choice(len(t), n, replace=False)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=400)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--num-blocks", type=int, default=4096, help="KV pool (num_gpu_blocks_override)")
    p.add_argument("--gpu-mem", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    patch()
    from vllm import LLM, SamplingParams

    llm = LLM(MODEL, enforce_eager=True, gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs,
              num_gpu_blocks_override=a.num_blocks, block_size=16, max_model_len=4096, seed=a.seed,
              moe_backend="triton")  # FlashInfer CUTLASS MoE JIT-compiles for >15 min on sm_121
    kv_shape = None
    try:
        runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
        kv = runner.kv_caches[0]
        kv_shape = {"shape": list(kv.shape), "stride": list(kv.stride()), "dtype": str(kv.dtype)}
    except Exception as e:  # layout only informs the replay; not fatal
        kv_shape = {"error": repr(e)}
    print("kv cache:", kv_shape, flush=True)
    del _steps[:], _topk[:]  # drop warm-up / profiling

    tok = llm.get_tokenizer()
    msgs = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            for q in prompts(a.n_prompts, a.seed)]
    sp = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=a.max_tokens, seed=a.seed)
    t0 = time.time()
    outs = llm.generate(msgs, sp)
    flush()
    dt = time.time() - t0
    out_lens = [len(o.outputs[0].token_ids) for o in outs]
    topk = np.concatenate(_topk) if _topk else np.zeros((0, 16, 8), np.int8)
    off = np.cumsum([0] + [x.shape[0] for x in _topk])
    meta = {"model": os.path.basename(MODEL), "max_num_seqs": a.max_num_seqs, "num_blocks": a.num_blocks,
            "block_size": 16, "kv_heads": 16, "head_dim": 128, "layers": 16, "experts": 64, "top_k": 8,
            "expert_bytes": 3 * 2048 * 1024 * 2, "n_prompts": a.n_prompts, "seconds": dt,
            "gen_tokens": int(sum(out_lens)), "kv_cache": kv_shape, "n_steps": len(_steps),
            "n_routed_steps": len(_topk)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, topk=topk, step_tok_off=off, steps=json.dumps(_steps), meta=json.dumps(meta))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    sys.exit(main())
