#!/usr/bin/env python3
"""Run one Ramulator2 simulation and print the result as one JSON line.

The DRAM systems, mappers and row policies used in the study are all named
here, so a run is fully described by (trace, dram, mapper, policy, channels).

  python run_one.py --trace t.trace --dram hbm3 --mapper RoBaRaCoCh --policy Open

Row policies:
  Open        keep the row open until a conflicting request arrives
  Closed      precharge right after every access (ClosedCAP with cap=1)
  ClosedCAP4  precharge after 4 accesses to the bank (Ramulator default cap)
  ClosedCAP<n> precharge after n accesses to the bank (any n >= 1)
  Adaptive    AdaptiveCAP (AMCAS, src/ramulator/controller/rowpolicy/impl/
              adaptive_cap.cpp in ~/ramulator2): per-bank cap on the ladder
              4 / 8 / 16, trained on premature and early closes
  Adaptive<lo>_<hi>  the same with caps lo and hi
  PA0 .. PA7, PA2R[_<lo>_<hi>]  Part C PredCAP (pred_cap.cpp in ~/ramulator2): PA0 = A0
              re-implemented (identical to Adaptive), PA1 = A1 (two 2-bit counters per bank,
              trained on the next request in arrival order), PA2 = A2 (A0 with two rule
              changes), PA2R = A2r (A2 without the down-vote for an early close of a
              reopened fragment). PA3..PA7 = history predictors A3 local history, A4 GShare,
              A5 tournament, A6 loop count, A7 TAGE-style (A1's framework, pred_cap.cpp).
              Suffix P / N / L after the digit (PA1P, PA7N_4_32): decide = peek / pure /
              legacy (default: legacy for PA1, peek for PA3..PA7; see pred_cap.cpp).
              Suffix -RA / -SEP (PA0-RA, PA6_4_32-SEP): region training mode radaptive /
              separate, with the trace's weight regions (C4c; default shared).
              --policy-log writes one line per row close.
  Oracle      look-ahead policy oracle (upper bound, PredCAP mode oracle): two passes. Pass 1
              runs CAP4 and records every controller's arrival sequence (bank, row); pass 2
              closes a row after an access unless that bank's next request is the same row.
              Reported numbers are pass 2's; wall_s covers both. Oracle closes with RDA/WRA
              (as CAP and the predictors do); OraclePRE closes with PREpb only (Ramulator's
              RDA and PRE timings differ by up to ~0.5% on C2, so both bound the headroom).
  RAdaptive[<lo>_<hi>]  region-aware AdaptiveCAP (B4e): rows in the trace's weight
              regions close after 4 accesses and do not train; the rest as Adaptive

Mappers: Ramulator's RoBaRaCoCh / ChRaBaRoCo / MOP4CLXOR, or any candidate in
sim/dram_model.py (KV256, KVX256, ...). A candidate runs as RoBaRaCoCh on a
trace remapped for it (dram_model.remap_trace; sweep.py does this), which
reproduces the candidate mapping exactly on one channel.
"""
import argparse
import json
import os
import sys
import time

# Region-aware AdaptiveCAP (B4e, policy "RAdaptive...") lives in a separate build
# of Ramulator (~/ramulator2-rp: c6c7a5d + AdaptiveCAP + its weight_rows / weight_cap
# parameters), so it could be built while other sweeps ran on ~/ramulator2. Only runs
# with that policy import it; with weight_rows empty it is the same AdaptiveCAP.
RP_PATH = os.path.expanduser("~/ramulator2-rp/python")
if any(a.startswith("RAdaptive") for a in sys.argv[1:]):
    if not os.path.isdir(RP_PATH):
        raise SystemExit(f"RAdaptive needs the region-aware Ramulator build in {RP_PATH}")
    sys.path.insert(0, RP_PATH)
import ramulator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dram_model  # noqa: E402

# Named DRAM setups. HBM3 is the main target, DDR4 is for debugging.
DRAMS = {
    "hbm3": dict(
        req_bytes=32,  # BL8 on a 32-bit pseudo-channel
        make_dram=lambda: ramulator.dram.HBM3(org_preset="HBM3_16Gb_8hi", timing_preset="HBM3_6400Mbps"),
        controller=lambda **kw: ramulator.controller.HBM34(**kw),
        refresh=lambda: ramulator.refresh_manager.HBM34PerBankRefresh(),
    ),
    # B5: other DRAM types (one channel, one rank). Candidates run via
    # sim/dram_geom.py remapped traces.
    "lpddr5": dict(
        req_bytes=32,  # x16 channel, BL16
        make_dram=lambda: ramulator.dram.LPDDR5(org_preset="LPDDR5_16Gb_x16", timing_preset="LPDDR5_6400"),
        controller=lambda **kw: ramulator.controller.LPDDR5(**kw),
        refresh=lambda: ramulator.refresh_manager.AllBank(),
    ),
    "ddr5": dict(
        req_bytes=64,  # 32-bit sub-channel, BL16
        make_dram=lambda: ramulator.dram.DDR5(org_preset="DDR5_16Gb_x8", timing_preset="DDR5_4800AN"),
        controller=lambda **kw: ramulator.controller.GenericDDR(**kw),
        refresh=lambda: ramulator.refresh_manager.AllBank(),
    ),
    "ddr4": dict(
        req_bytes=64,
        make_dram=lambda: ramulator.dram.DDR4(org_preset="DDR4_8Gb_x8", timing_preset="DDR4_2400R", rank=1),
        controller=lambda **kw: ramulator.controller.GenericDDR(**kw),
        refresh=lambda: ramulator.refresh_manager.AllBank(),
    ),
}

POLICIES = {
    "Open": lambda: ramulator.row_policy.Open(),
    "Closed": lambda: ramulator.row_policy.ClosedCAP(cap=1),
    "ClosedCAP4": lambda: ramulator.row_policy.ClosedCAP(cap=4),
}

MAPPERS = dram_model.all_mappers()  # baselines first, then the candidates


def weight_rows(trace, dram, channels):
    """Weight regions of the trace (from its meta) as Ramulator row ranges "lo:hi,...".
    Every AMCAS mapping keeps row = the address's row-set (x channels) index."""
    meta = {}
    if os.path.exists(trace + ".meta.json"):
        with open(trace + ".meta.json") as f:
            meta = json.load(f)
    if dram == "hbm3":
        unit = dram_model.ROWSET_BYTES * channels
    else:
        import dram_geom
        unit = dram_geom.Geometry(dram).rowset_bytes * channels
    out = []
    for lo, hi in dram_model.regions_from_meta(meta):
        if lo % unit or hi % unit:
            raise SystemExit(f"weight region {lo:#x}-{hi:#x} not aligned to {unit} B rows")
        out.append(f"{lo // unit}:{hi // unit}")
    return ",".join(out)


ORACLES = ("Oracle", "OraclePRE")
DECIDE = {"P": "peek", "N": "pure", "L": "legacy"}
REGION_SUFFIX = {"-RA": "radaptive", "-SEP": "separate"}  # C4c: region training modes for PA*


def make_policy(name, stats_path="", wrows="", log_path="", arr_out="", arr_in=""):
    if name in ORACLES:
        return ramulator.row_policy.PredCAP(mode="oracle", stats_path=stats_path, log_path=log_path,
                                            arrivals_in=arr_in, oracle_ap=0 if name == "OraclePRE" else 1)
    if arr_out:  # oracle record pass
        assert name == "PA0_4_4", name
        return ramulator.row_policy.PredCAP(mode="a0", cap_lo=4, cap_hi=4, arrivals_out=arr_out)
    if name in POLICIES:
        return POLICIES[name]()
    if name.startswith("RAdaptive"):
        caps = name[len("RAdaptive"):]
        lo, hi = (4, 16) if not caps else map(int, caps.split("_"))
        return ramulator.row_policy.AdaptiveCAP(cap_lo=lo, cap_hi=hi, stats_path=stats_path,
                                                weight_rows=wrows, weight_cap=4)
    if name.startswith("ClosedCAP") and name[len("ClosedCAP"):].isdigit():
        return ramulator.row_policy.ClosedCAP(cap=int(name[len("ClosedCAP"):]))
    if name.startswith("Adaptive"):
        caps = name[len("Adaptive"):]
        lo, hi = (4, 16) if not caps else map(int, caps.split("_"))
        return ramulator.row_policy.AdaptiveCAP(cap_lo=lo, cap_hi=hi, stats_path=stats_path)
    if name[:3] in ("PA0", "PA1", "PA2", "PA3", "PA4", "PA5", "PA6", "PA7"):  # Part C PredCAP (pred_cap.cpp): PA1, PA1_2_16, PA2R, ...
        region = "shared"
        for suf, rm in REGION_SUFFIX.items():
            if name.endswith(suf):
                name, region = name[:-len(suf)], rm
        mode = "a2r" if name.startswith("PA2R") else "a" + name[2]
        rest = name[len(mode) + 1:]
        decide = ""
        if rest[:1] in DECIDE:  # PA1P / PA3N ...: how a prediction sets the open row's cap
            decide, rest = DECIDE[rest[0]], rest[1:]
        caps = rest.lstrip("_")
        lo, hi = (4, 16) if not caps else map(int, caps.split("_"))
        if region != "shared" and not wrows:
            raise SystemExit("region training modes need a trace with weight regions in its meta")
        return ramulator.row_policy.PredCAP(mode=mode, cap_lo=lo, cap_hi=hi, decide=decide,
                                            region_mode=region, weight_rows=wrows if region != "shared" else "",
                                            stats_path=stats_path, log_path=log_path)
    raise SystemExit(f"unknown policy {name}")

# Counters reported by AdaptiveCAP (see adaptive_cap.cpp finalize()).
POLICY_STATS = ["policy_close_by_level", "premature", "confirmed", "early_close", "banks_by_level_at_end"]
# Extra counters reported by PredCAP (pred_cap.cpp finalize()); per boundary values joined by "|".
PRED_STATS = ["pred_n", "pred_correct", "pred_cont", "pred_discarded", "fifo_left", "fragment_close",
              "oracle_mismatch", "loop_cap"]


def is_stateful(policy):
    return "Adaptive" in policy or policy[:3] in ("PA0", "PA1", "PA2", "PA3", "PA4", "PA5", "PA6", "PA7") or policy in ORACLES

# Per-controller counters that are summed across channels.
SUM_KEYS = [
    "row_hits", "row_misses", "row_conflicts",
    "num_read_reqs_served", "num_write_reqs_served", "read_latency",
    "total_throughput_MBps", "read_throughput_MBps", "write_throughput_MBps",
]


def check_trace(trace, dram, mapper, channels=1):
    """Refuse traces generated for a different DRAM request size, or remapped for another
    mapper or channel count."""
    meta = {}
    if os.path.exists(trace + ".meta.json"):
        with open(trace + ".meta.json") as f:
            meta = json.load(f)
    rb = meta.get("req_bytes")
    if rb is not None and rb != DRAMS[dram]["req_bytes"]:
        raise SystemExit(f"{trace} was generated with req_bytes={rb}, but {dram} uses {DRAMS[dram]['req_bytes']}")
    want = None if mapper in dram_model.BASELINES else mapper
    if meta.get("remap") != want:
        raise SystemExit(f"{trace} is remapped for {meta.get('remap')}, but the run asks for mapper {mapper}")
    if want is not None and meta.get("remap_dram", "hbm3") != dram:
        raise SystemExit(f"{trace} is remapped for {meta.get('remap_dram', 'hbm3')}, run asks for {dram}")
    if want is not None and meta.get("remap_channels", 1) != channels:
        raise SystemExit(f"{trace} is remapped for {meta.get('remap_channels', 1)} channel(s), run asks for {channels}")


def simulate(trace, dram="hbm3", mapper="RoBaRaCoCh", policy="Open", channels=1, policy_log=""):
    if policy not in ORACLES:
        return _simulate(trace, dram, mapper, policy, channels, policy_log)
    # Two passes; the arrival files are per run (pid) and per channel, deleted afterwards.
    arr = f"{trace}.{mapper}.{channels}ch.{os.getpid()}.arrivals"
    paths = [f"{arr}.ch{i}" for i in range(channels)]
    try:
        rec = _simulate(trace, dram, mapper, "PA0_4_4", channels, arr_out=arr)
        out = _simulate(trace, dram, mapper, policy, channels, policy_log, arr_in=arr)
    finally:
        for path in paths:
            if os.path.exists(path):
                os.remove(path)
    out["wall_s"] = round(out["wall_s"] + rec["wall_s"], 2)
    return out


def _simulate(trace, dram, mapper, policy, channels, policy_log="", arr_out="", arr_in=""):
    check_trace(trace, dram, mapper, channels)
    if mapper not in dram_model.BASELINES and dram not in ("hbm3", "lpddr5", "ddr5"):
        raise SystemExit("candidate mappers are only modelled for HBM3, LPDDR5 and DDR5")
    if mapper not in dram_model.BASELINES and dram != "hbm3" and channels != 1:
        raise SystemExit("LPDDR5 / DDR5 candidates are modelled for one channel only")
    native = mapper if mapper in dram_model.BASELINES else "RoBaRaCoCh"
    # AdaptiveCAP writes its counters here at finalize (unique per trace/mapper/policy).
    stats_path = f"{trace}.{mapper}.{policy}.policy_stats.json" if is_stateful(policy) and not arr_out else ""
    wrows = weight_rows(trace, dram, channels) if policy.startswith("RAdaptive") or policy.endswith(
        tuple(REGION_SUFFIX)) else ""
    d = DRAMS[dram]
    ctrls = [
        d["controller"](
            dram=d["make_dram"](),
            scheduler=ramulator.scheduler.FRFCFS(),
            refresh_manager=d["refresh"](),
            row_policy=make_policy(policy, f"{stats_path}.ch{i}" if stats_path and channels > 1 else stats_path,
                                   wrows, f"{policy_log}.ch{i}" if policy_log and channels > 1 else policy_log,
                                   f"{arr_out}.ch{i}" if arr_out else "", f"{arr_in}.ch{i}" if arr_in else ""),
            addr_mapper=getattr(ramulator.addr_mapper, native)(),
        )
        for i in range(channels)
    ]
    mem = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=ctrls,
        channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
    )
    # One trace request per frontend tick. With several channels the frontend ticks
    # `channels` times per memory cycle, otherwise it caps the system at ~2 channels'
    # worth (B4d); one channel keeps the original 1:1 setting.
    fe = ramulator.frontend.LoadStoreTrace(clock_ratio=channels if channels > 1 else 1, path=trace)

    t0 = time.time()
    sim = ramulator.Simulation(fe, mem)
    sim.run()
    sim.finalize()
    wall = time.time() - t0

    c = sim.stats["memory_system"]["controller"]
    per_ch = c if isinstance(c, list) else [c]
    tot = {k: sum(float(ch[k]) for ch in per_ch) for k in SUM_KEYS}
    cycles = max(float(ch["cycles"]) for ch in per_ch)

    accesses = tot["row_hits"] + tot["row_misses"] + tot["row_conflicts"]
    acts = tot["row_misses"] + tot["row_conflicts"]
    reads = tot["num_read_reqs_served"]
    out = {
        "dram": dram, "mapper": mapper, "policy": policy, "channels": channels,
        "row_hits": int(tot["row_hits"]),
        "row_misses": int(tot["row_misses"]),
        "row_conflicts": int(tot["row_conflicts"]),
        "hit_rate": tot["row_hits"] / accesses if accesses else 0.0,
        "miss_rate": tot["row_misses"] / accesses if accesses else 0.0,
        "conflict_rate": tot["row_conflicts"] / accesses if accesses else 0.0,
        "acc_per_act": accesses / acts if acts else float("inf"),
        "bw_MBps": tot["total_throughput_MBps"],
        "avg_read_lat_cyc": tot["read_latency"] / reads if reads else 0.0,
        "cycles": int(cycles),
        "wall_s": round(wall, 2),
    }
    # Policy counters: always present so every CSV row has the same columns.
    out.update({f"pol_{k}": "" for k in POLICY_STATS + PRED_STATS})
    if stats_path:
        out.update({f"pol_{k}": v for k, v in read_policy_stats(stats_path, channels).items()})
    return out


def read_policy_stats(stats_path, channels):
    """Sum the policy counters over channels (one file per channel when channels > 1).
    Numbers add; "a|b|c" strings add element-wise. Until 2026-12-20 every channel wrote
    the same file, so older multi-channel pol_* columns hold one channel only."""
    paths = [f"{stats_path}.ch{i}" for i in range(channels)] if channels > 1 else [stats_path]
    tot = {}
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for k, v in json.loads(f.read()).items():
                if isinstance(v, str):
                    vals = [int(x) for x in v.split("|")]
                    old = [int(x) for x in tot[k].split("|")] if k in tot else [0] * len(vals)
                    tot[k] = "|".join(str(a + b) for a, b in zip(old, vals))
                else:
                    tot[k] = tot.get(k, 0) + v
        os.remove(path)
    return tot


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", required=True)
    p.add_argument("--dram", default="hbm3", choices=sorted(DRAMS))
    p.add_argument("--mapper", default="RoBaRaCoCh", choices=MAPPERS)
    p.add_argument("--policy", default="Open", help="Open, Closed, ClosedCAP<n>, Adaptive, Adaptive<lo>_<hi>")
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--policy-log", default="", help="PredCAP only: write one line per row close here")
    args = p.parse_args(argv)

    res = simulate(args.trace, args.dram, args.mapper, args.policy, args.channels, args.policy_log)
    # Ramulator logs to stdout, so mark the result line for the sweep to find.
    print("RESULT " + json.dumps(res))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
