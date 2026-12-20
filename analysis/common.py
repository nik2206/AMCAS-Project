"""Shared plotting style and helpers for the analysis scripts (A2 onwards)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Reference categorical palette, slots 1-3 in fixed order (light surface).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
INK, INK2, GRID = "#1a1a19", "#5f5e58", "#e4e3df"
EMPTY = "#f0efec"  # neutral cell for "no data / bank unused"
# Sequential blue ramp, steps 100 -> 700 (light = low).
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                 "#256abf", "#184f95", "#0d366b"])

MAPPERS = ["RoBaRaCoCh", "ChRaBaRoCo", "MOP4CLXOR"]
POLICIES = ["Open", "Closed", "ClosedCAP4"]
SHORT = {"Open": "Open", "Closed": "Closed", "ClosedCAP4": "CAP4"}
PEAK_GBPS = 51.2  # one HBM3 channel
METRICS = ["hit_rate", "miss_rate", "conflict_rate", "acc_per_act", "bw_MBps", "avg_read_lat_cyc"]


def res_dir(exp):
    """Folder of experiment `exp` (e.g. "b4g"): results/<part>/<exp>_<description>/.

    Result folders are grouped by project part and named <id>_<what it tests>;
    the id prefix alone is enough to find one. Falls back to results/<exp>.
    """
    base = os.path.join(ROOT, "results")
    for part in sorted(os.listdir(base)):
        d = os.path.join(base, part)
        if os.path.isdir(d):
            for name in os.listdir(d):
                if name == exp or name.startswith(exp + "_"):
                    return os.path.join(d, name)
    return os.path.join(base, exp)


def load(exp):
    """results.csv with the trace params expanded into columns."""
    df = pd.read_csv(os.path.join(res_dir(exp), "results.csv"))
    params = pd.DataFrame([json.loads(p) for p in df.params], index=df.index)
    return df.join(params[[c for c in params if c not in df]])


def summarize(df, keys):
    """Mean and std over seeds for every combination of keys."""
    g = df.groupby(keys)[METRICS]
    out = g.mean().join(g.std().add_suffix("_std")).reset_index()
    out["n_seeds"] = g.size().values
    return out


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def heatmap(ax, mat, rows, cols, vmax, fmt, title):
    """Annotated heatmap; text flips to white on the dark half of the ramp."""
    ax.imshow(mat, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=7, rotation=90)
    ax.set_yticks(range(len(rows)), rows, fontsize=7)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # Thin surface-coloured gaps between mapper groups.
    for x in range(len(POLICIES), len(cols), len(POLICIES)):
        ax.axvline(x - 0.5, color=SURFACE, linewidth=3)
    ax.set_title(title, color=INK, fontsize=10, loc="left")


def table_heatmaps(s, row_keys, row_label, title, path):
    """Two heatmaps (hit rate, bandwidth): one row per trace, one column per mapper x policy."""
    rows = s[row_keys].drop_duplicates().apply(tuple, axis=1).tolist()
    cols = [(m, p) for m in MAPPERS for p in POLICIES]
    idx = s.set_index(row_keys + ["mapper", "policy"])

    def mat(col, scale):
        return np.array([[idx.loc[r + c, col] * scale if r + c in idx.index else np.nan for c in cols] for r in rows])

    labels = [row_label(r) for r in rows]
    collabels = [f"{m} · {SHORT[p]}" for m, p in cols]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows) + 2.6), facecolor=SURFACE)
    heatmap(axes[0], mat("hit_rate", 100), labels, collabels, 100, "{:.0f}", "Row-buffer hit rate (%)")
    heatmap(axes[1], mat("bw_MBps", 1e-3), labels, collabels, PEAK_GBPS, "{:.1f}",
            f"Bandwidth (GB/s; channel peak {PEAK_GBPS})")
    axes[1].set_yticks([])
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return path
