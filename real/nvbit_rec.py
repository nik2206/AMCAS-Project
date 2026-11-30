"""Read records written by bench/nvbit_amcas (B7b, plan step 2b)."""
import numpy as np

REC = np.dtype([("launch", "<u8"), ("t", "<u8"), ("cta_x", "<i4"), ("cta_y", "<i4"), ("cta_z", "<i4"),
                ("warp", "<i4"), ("sm", "<i4"), ("kind", "<i4"), ("op", "<i4"), ("mask", "<u4"),
                ("addrs", "<u8", (32,))])
assert REC.itemsize == 304


def read(path, with_addrs=True):
    r = np.fromfile(path, dtype=REC)
    return r if with_addrs else r[[n for n in REC.names if n != "addrs"]]


def launches(path):
    """Text sidecar: matched launches (idx, launch id, captured, grid, block, name)."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("matched_idx"):
                continue
            idx, lid, cap, grid, block, name = line.rstrip("\n").split("\t", 5)
            rows.append({"idx": int(idx), "launch": int(lid), "captured": cap == "1",
                         "grid": tuple(map(int, grid.split(","))), "block": tuple(map(int, block.split(","))),
                         "name": name})
    return rows
