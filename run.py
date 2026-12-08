#!/usr/bin/env python3
"""
run_all.py - run every experiment for the paper, then plot the final measures.

Put this file next to experiment.py and run it from that folder:

    python run_all.py                 # run everything not yet finished, then plot
    python run_all.py --plot-only     # just (re)make the summary plots and CSV
    python run_all.py --run-only      # just run
    python run_all.py --dry-run       # print the commands without running them
    python run_all.py --force         # rerun conditions that already have results

A condition whose results/<name>/summary.json already exists is skipped, so you
can stop (Ctrl+C) and restart without losing finished work.

Outputs (in results/summary_plots/):
  <exp>_<size>.png/.pdf       one figure per geometry: its chosen measures vs the
                              (J,K) settings, obstacle (blue) next to the
                              no-obstacle baseline (grey); dots = single seeds
  circle_by_size.png/.pdf     all circle sizes overlaid, one panel per measure
  wall_by_size.png/.pdf       all wall heights overlaid, one panel per measure
  summary_table.csv           mean/std/n of every measure for every condition
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ the grid (edit here)

AGENTS = 100
TMAX = 200           # simulated time per run
SEEDS = 3
SEED0 = 0            # same seeds in every condition

# (experiment, size in model units); size is ignored for "none"
GEOMETRIES = [("none", 0.0),
              ("circle", 0.25), ("circle", 0.5), ("circle", 0.75),
              ("wall", 0.5), ("wall", 1.0)]

# (J, K, exploratory?)
PARAMS = [(1.0, 0.5, True), (1.0, 0.0, True),
          (1.0, -0.3, False), (1.0, -0.7, False), (1.5, -0.7, False)]

# measures to plot (key as it appears in summary.json, axis label)
CIRCLE_MEASURES = [("lock_R", "Phase-angle lock strength"),
                   ("abs_lock_w", "|winding| of best lock"),
                   ("ring_squeeze", "Ring squeeze"),
                   ("ring_size", "Ring size")]
WALL_MEASURES = [("ecc_ratio", "Eccentricity ratio (minor/major)"),
                 ("smoothness", "Neighbour phase smoothness")]


# ------------------------------------------------------------------ helpers

def cond_name(exp, size, J, K, agents, tmax):
    """Must match the folder name that experiment.py creates."""
    return f"{exp}_size{size:g}_J{J:g}_K{K:g}_N{agents}_T{tmax:g}"


def load_runs(out, exp, size, J, K, args):
    path = out / cond_name(exp, size, J, K, args.agents, args.tmax) / "summary.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)["per_run"]


def values(runs, key):
    if runs is None:
        return None
    v = [r[key] for r in runs if key in r]
    return np.array(v, dtype=float) if v else None


def mean_std(v):
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def param_labels():
    return [f"J={J:g}\nK={K:g}" for J, K, _ in PARAMS]


def shade_exploratory(ax, label=False):
    idx = [i for i, p in enumerate(PARAMS) if p[2]]
    for i in idx:
        ax.axvspan(i - 0.5, i + 0.5, color="0.93", lw=0, zorder=0)
    if label and idx:
        ax.text(np.mean(idx), 1.0, "exploratory", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6, color="0.4")


def draw_series(ax, series, offset, color, label=None, dots=True, marker="o", ls="none"):
    """series: list (one entry per PARAMS item) of arrays of per-seed values, or None."""
    xs, ms, ss = [], [], []
    for i, v in enumerate(series):
        if v is None:
            continue
        m, s = mean_std(v)
        xs.append(i + offset); ms.append(m); ss.append(s)
        if dots:
            ax.scatter(np.full(len(v), i + offset) + np.linspace(-0.04, 0.04, len(v)), v,
                       s=8, color=color, alpha=0.45, lw=0, zorder=2)
    if xs:
        ax.errorbar(xs, ms, yerr=ss, color=color, marker=marker, ms=4, lw=1.0 if ls != "none" else 0,
                    ls=ls, capsize=2, elinewidth=1.0, label=label, zorder=3)
    return bool(xs)


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})


def available(measures, out, exp, size, args):
    """Keep only measures that actually appear in this geometry's results."""
    keep = []
    for key, title in measures:
        found = any(values(load_runs(out, exp, size, J, K, args), key) is not None for J, K, _ in PARAMS)
        if found:
            keep.append((key, title))
        else:
            print(f"  note: measure '{key}' not found in {exp} {size:g} results, skipping that panel")
    return keep


# ------------------------------------------------------------------ running

def run_everything(args, out):
    todo = [(e, s, J, K) for (e, s) in GEOMETRIES for (J, K, _) in PARAMS]
    failed = []
    for n, (exp, size, J, K) in enumerate(todo, 1):
        name = cond_name(exp, size, J, K, args.agents, args.tmax)
        if (out / name / "summary.json").exists() and not args.force:
            print(f"[{n:2d}/{len(todo)}] skip   {name}")
            continue
        cmd = [sys.executable, str(HERE / "experiment.py"), exp,
               "--size", f"{size:g}", "--J", f"{J:g}", "--K", f"{K:g}",
               "--agents", str(args.agents), "--tmax", f"{args.tmax:g}",
               "--seeds", str(args.seeds), "--seed0", str(args.seed0),
               "--workers", str(args.workers), "--out", str(out)]
        if args.no_condition_plots:
            cmd.append("--no-plots")
        print(f"[{n:2d}/{len(todo)}] run    {name}")
        if args.dry_run:
            print("        " + " ".join(cmd))
            continue
        if subprocess.run(cmd, cwd=HERE).returncode != 0:
            print(f"        FAILED: {name}")
            failed.append(name)
    if failed:
        print("\nFailed conditions:\n  " + "\n  ".join(failed))
    return failed


# ------------------------------------------------------------------ plotting

def plot_geometry(out, plots, exp, size, measures, args):
    measures = available(measures, out, exp, size, args)
    if not measures:
        return
    ncols = 2
    nrows = math.ceil(len(measures) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.8 * nrows), squeeze=False)
    xs = np.arange(len(PARAMS))
    for k, ax in enumerate(axes.flat):
        if k >= len(measures):
            ax.axis("off")
            continue
        key, title = measures[k]
        shade_exploratory(ax, label=(k == 0))
        base = [values(load_runs(out, "none", 0.0, J, K, args), key) for J, K, _ in PARAMS]
        obst = [values(load_runs(out, exp, size, J, K, args), key) for J, K, _ in PARAMS]
        draw_series(ax, base, -0.13, "0.45", label="no obstacle", marker="s")
        draw_series(ax, obst, +0.13, "C0", label=f"{exp} {size:g}")
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(param_labels() if k // ncols == nrows - 1 or k + ncols >= len(measures) else [])
        ax.set_xlim(-0.6, len(PARAMS) - 0.4)
        if k == 0:
            ax.legend(loc="best", frameon=False)
    fig.suptitle(f"{exp} {size:g}: final measures (mean of last 25% of run) vs (J, K); "
                 f"dots = seeds, bars = mean \u00b1 std", fontsize=8)
    fig.tight_layout()
    stem = f"{exp}_{size:g}"
    fig.savefig(plots / f"{stem}.png", dpi=200)
    fig.savefig(plots / f"{stem}.pdf")
    plt.close(fig)


def plot_by_size(out, plots, exp, measures, args):
    sizes = [s for (e, s) in GEOMETRIES if e == exp]
    measures = available(measures, out, exp, sizes[0], args)
    if not measures:
        return
    ncols = 2
    nrows = math.ceil(len(measures) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.8 * nrows), squeeze=False)
    xs = np.arange(len(PARAMS))
    n_series = len(sizes) + 1
    offsets = np.linspace(-0.2, 0.2, n_series)
    for k, ax in enumerate(axes.flat):
        if k >= len(measures):
            ax.axis("off")
            continue
        key, title = measures[k]
        shade_exploratory(ax, label=(k == 0))
        base = [values(load_runs(out, "none", 0.0, J, K, args), key) for J, K, _ in PARAMS]
        draw_series(ax, base, offsets[0], "0.45", label="no obstacle", dots=False, marker="s", ls="--")
        for j, size in enumerate(sizes):
            ser = [values(load_runs(out, exp, size, J, K, args), key) for J, K, _ in PARAMS]
            draw_series(ax, ser, offsets[j + 1], f"C{j}", label=f"{exp} {size:g}", dots=False, ls="-")
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels(param_labels() if k + ncols >= len(measures) else [])
        ax.set_xlim(-0.6, len(PARAMS) - 0.4)
        if k == 0:
            ax.legend(loc="best", frameon=False)
    fig.suptitle(f"{exp}: all sizes, final measures vs (J, K); bars = mean \u00b1 std over seeds", fontsize=8)
    fig.tight_layout()
    fig.savefig(plots / f"{exp}_by_size.png", dpi=200)
    fig.savefig(plots / f"{exp}_by_size.pdf")
    plt.close(fig)


def write_table(out, plots, args):
    rows = []
    for (exp, size) in GEOMETRIES:
        for (J, K, expl) in PARAMS:
            runs = load_runs(out, exp, size, J, K, args)
            if runs is None:
                continue
            keys = [k for k in runs[0] if k not in ("seed", "lock_w_signed_median")]
            for key in keys:
                v = values(runs, key)
                m, s = mean_std(v)
                rows.append([exp, f"{size:g}", f"{J:g}", f"{K:g}", int(expl), key, m, s, len(v)])
    with open(plots / "summary_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "size", "J", "K", "exploratory", "measure", "mean", "std", "n_seeds"])
        w.writerows(rows)
    return len(rows)


def make_plots(args, out):
    style()
    plots = out / "summary_plots"
    plots.mkdir(parents=True, exist_ok=True)
    missing = [cond_name(e, s, J, K, args.agents, args.tmax) for (e, s) in GEOMETRIES for (J, K, _) in PARAMS
               if not (out / cond_name(e, s, J, K, args.agents, args.tmax) / "summary.json").exists()]
    if missing:
        print(f"\nWarning: {len(missing)} of {len(GEOMETRIES) * len(PARAMS)} conditions have no results yet; "
              f"their points are left out.")
    for exp, size in GEOMETRIES:
        if exp == "circle":
            plot_geometry(out, plots, exp, size, CIRCLE_MEASURES, args)
        elif exp == "wall":
            plot_geometry(out, plots, exp, size, WALL_MEASURES, args)
    plot_by_size(out, plots, "circle", CIRCLE_MEASURES, args)
    plot_by_size(out, plots, "wall", WALL_MEASURES, args)
    n = write_table(out, plots, args)
    print(f"\nSummary plots and table ({n} rows) written to {plots}/")


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description="Run all experiments and plot the final measures.")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--run-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print commands without running")
    p.add_argument("--force", action="store_true", help="rerun conditions that already have results")
    p.add_argument("--workers", type=int, default=3, help="parallel processes for the seeds of one condition")
    p.add_argument("--agents", type=int, default=AGENTS)
    p.add_argument("--tmax", type=float, default=TMAX)
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--seed0", type=int, default=SEED0)
    p.add_argument("--out", default="results")
    p.add_argument("--no-condition-plots", action="store_true",
                   help="skip the per-condition time-series/snapshot figures (faster)")
    args = p.parse_args()

    out = HERE / args.out
    if not args.plot_only:
        run_everything(args, out)
    if not args.run_only and not args.dry_run:
        make_plots(args, out)


if __name__ == "__main__":
    main()