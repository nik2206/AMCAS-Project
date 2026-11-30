"""Replay real vLLM logs (real/log_vllm.py) in the trace generator (B7c, step 2c).

A log holds, per scheduler step, every running request's KV block ids and
computed tokens, and for pure-decode steps the top-k experts of every token in
every layer. `RealLog.cursor(rng)` walks the pure-decode steps in time order from
a seed-dependent start; each call gives the next step's

  tables  list of np.int64 arrays, the blocks each decoding sequence reads
          (ceil((computed + 1) / block_size) blocks, in logical order)
  topk    int array [tokens, layers, k] of that step's routing

so placement (which physical blocks, which experts) is real and only the timing
(lock step / drift, interleave granule) is modelled.
"""
import json
from functools import lru_cache

import numpy as np


class RealLog:
    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        steps = json.loads(str(z["steps"]))
        topk, off = z["topk"], z["step_tok_off"]
        self.bs = self.meta["block_size"]
        self.steps = []
        for st in steps:
            reqs = st["reqs"]
            if "routed" not in st or not reqs or any(r["sched"] != 1 for r in reqs):
                continue  # keep pure decode steps with routing
            i = st["routed"]
            tables = [np.asarray(r["blocks"][:-(-(r["computed"] + 1) // self.bs)], dtype=np.int64) for r in reqs]
            self.steps.append((tables, topk[off[i]:off[i + 1]]))
        if not self.steps:
            raise SystemExit(f"{path}: no pure decode steps with routing")
        self.max_block = max(int(t.max()) for tabs, _ in self.steps for t in tabs if len(t))

    def cursor(self, rng):
        """Endless iterator over consecutive decode steps from a random start."""
        i = int(rng.integers(len(self.steps)))
        while True:
            yield self.steps[i]
            i = (i + 1) % len(self.steps)


@lru_cache(maxsize=None)
def load(path):
    return RealLog(path)
