#!/usr/bin/env python3
"""Remap one trace for an AMCAS candidate mapping (KVX128, KVP128, MOP4CLXORX, ...), by hand.

  python sim/remap_one.py <trace> <mapper> [--channels 1] [--dram hbm3]
    -> prints the path of the remapped copy (made once, then reused)

Ramulator's own mappers (RoBaRaCoCh, MOP4CLXOR, ...) need no remap: run the trace as it is.
A candidate runs as RoBaRaCoCh on a copy whose addresses were rewritten for it
(dram_model.remap_trace), which is what sweep.py does before every sweep.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dram_model  # noqa: E402
import sweep  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace")
    p.add_argument("mapper", choices=dram_model.all_mappers())
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--dram", default="hbm3")
    a = p.parse_args()
    sweep.make_remap(a.trace, a.mapper, a.channels, a.dram)
    print(sweep.remapped(a.trace, a.mapper, a.channels, a.dram))


if __name__ == "__main__":
    main()
