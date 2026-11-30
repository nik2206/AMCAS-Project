#!/usr/bin/env python3
"""B7b (plan step 2b): a deterministic vLLM decode workload to run under NVBit.

  CUDA_INJECTION64_PATH=bench/nvbit_amcas/nvbit_amcas.so AMCAS_FILTER=... AMCAS_SKIP=... \\
      ~/vllm-env/bin/python real/nvbit_vllm.py --batch 16 --ctx 600 --gen 32

OLMoE-1B-7B, eager, in-process, greedy, ignore_eos: `batch` sequences whose
prompts are ~ctx tokens (Alpaca instructions concatenated), each decoding
exactly `gen` tokens, all admitted together. Kernel launch order is then the same
from run to run, so a listing run (AMCAS_COUNT=0) gives the launch indices
that capture runs select with AMCAS_SKIP / AMCAS_COUNT.
"""
import argparse
import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL = os.path.expanduser("~/models/OLMoE-1B-7B-0125-Instruct")
PROMPTS = os.path.expanduser("~/datasets/alpaca/prompts.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--ctx", type=int, default=600, help="approximate prompt tokens per sequence")
    p.add_argument("--gen", type=int, default=32)
    a = p.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(MODEL, enforce_eager=True, gpu_memory_utilization=0.3, max_num_seqs=a.batch,
              num_gpu_blocks_override=4096, block_size=16, max_model_len=4096, seed=0, moe_backend="triton",
              enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    with open(PROMPTS) as f:
        pool = json.load(f)
    prompts, i = [], 0
    for _ in range(a.batch):
        parts = []
        while len(tok.encode("\n".join(parts))) < a.ctx:
            parts.append(pool[i])
            i += 1
        q = "Answer each of the following briefly:\n" + "\n".join(parts)
        prompts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                               add_generation_prompt=True))
    print("AMCAS prompt tokens:", [len(tok.encode(x)) for x in prompts], flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=a.gen, ignore_eos=True)
    print("AMCAS generate start", flush=True)
    out = llm.generate(prompts, sp)
    print("AMCAS generate done", [len(o.outputs[0].token_ids) for o in out], flush=True)


if __name__ == "__main__":
    main()
