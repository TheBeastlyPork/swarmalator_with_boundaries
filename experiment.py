#!/usr/bin/env python3
"""
Experiments
-----------
none: bro
circle : a filled circular occluder centred on the screen centre.
         --size is its RADIUS in model units.
wall   : a thin vertical occluder whose base sits at the screen centre and
         which extends UP by --size model units.
         --size is its HEIGHT in model units.

(model units * SCALE = pixels; SCALE comes from common.py)

Examples
--------
  python experiment.py circle --size 0.5 --J 1.0 --K -0.5
  python experiment.py wall   --size 1.0 --J 1.0 --K -0.3 --agents 100 --tmax 300 --seeds 5
  python experiment.py circle --size 0.5 --viz             # watch it (one window per seed)
  python experiment.py wall --size 1.0 --seeds 5 --workers 4

Every run writes a folder under results/ containing
  timeseries.csv   every logged measure, every seed, every logged time
  summary.json     parameters, per-seed and across-seed tail averages, provenance
  final_states.npz final positions/phases (model units) for every seed
  timeseries.png/.pdf   mean +/- std over seeds of the main measures
  snapshots.png/.pdf    final swarm for every seed, coloured by phase
Re-running the same command overwrites that folder.
"""
import os
import sys

if "--viz" not in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")     # pygame without opening a window
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common   # constants only; run parameters are pushed into it by _setup()

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- setup

_ctx = {}


def _setup(cfg):
    """Import the project modules AFTER putting this run's parameters into common.

    swarm.py and measures.py do `from common import *`, which copies values at
    import time (e.g. measures.percent_stuck divides by SWARM_SIZE), so the
    parameters have to be in place before those imports happen.
    """
    if not _ctx:
        common.J, common.K = cfg["J"], cfg["K"]
        common.SWARM_SIZE = cfg["agents"]
        import swarm, boundary, measures
        _ctx.update(swarm=swarm, boundary=boundary, measures=measures)
    return _ctx


def build_boundaries(cfg, Boundary):
    """Obstacle as a list of axis-aligned Boundary rectangles (pixel coordinates)."""
    W, H, S = common.SCREEN_WIDTH, common.SCREEN_HEIGHT, common.SCALE
    cx, cy = W / 2, H / 2
    size_px = cfg["size"] * S
    out = []
    if cfg["experiment"] == "circle":
        # stack of horizontal strips whose widths follow the circle
        n = max(1, int(round(2 * size_px / cfg["cell"])))
        strip_h = 2 * size_px / n
        for k in range(n):
            dy = -size_px + (k + 0.5) * strip_h
            half = math.sqrt(max(size_px ** 2 - dy ** 2, 0.0))
            out.append(Boundary((cx, cy + dy),
                                (max(1, int(round(2 * half))), max(1, int(math.ceil(strip_h))))))
    elif cfg["experiment"] == "wall":
        w_px = max(1, int(round(cfg["wall_width"] * S)))
        h_px = max(1, int(round(size_px)))
        out.append(Boundary((cx, cy - h_px / 2), (w_px, h_px)))   # base at centre, grows upward
    elif cfg["experiment"] == "none":
        pass # we ain't do nothing
    else:
        print("BAD INPUT")
    return out


def spawn_agents(cfg, rng, boundaries, Swarmulator):
    """Random start, same recipe as main.py: uniform over the screen, kept clear of obstacles."""
    W, H, S, A = common.SCREEN_WIDTH, common.SCREEN_HEIGHT, common.SCALE, common.AGENT_SIZE
    m = 2 * cfg["margin"] * S
    keep_out = [b.rect.inflate(m, m) for b in boundaries]
    swarm = []
    while len(swarm) < cfg["agents"]:
        if cfg["spawn_radius"] is not None:                     # compact start around the centre
            r = cfg["spawn_radius"] * S * math.sqrt(rng.uniform())
            ang = rng.uniform(0, 2 * math.pi)
            x, y = W / 2 + r * math.cos(ang), H / 2 + r * math.sin(ang)
        else:
            x, y = rng.uniform(A / 2, W - A / 2), rng.uniform(A / 2, H - A / 2)
        if any(k.collidepoint(x, y) for k in keep_out):
            continue
        swarm.append(Swarmulator((x, y), rng.uniform(0, 2 * math.pi)))
    return swarm


# --------------------------------------------------------------------------- one run

def run_single(cfg, seed, progress=False):
    """Simulate one seed. Returns a dict of results, or None if the window was closed."""
    ctx = _setup(cfg)
    Swarmulator = ctx["swarm"].Swarmulator
    Boundary = ctx["boundary"].Boundary
    measure_all = ctx["measures"].measure_all
    S = common.SCALE

    rng = np.random.default_rng(seed)
    boundaries = build_boundaries(cfg, Boundary)
    swarm = spawn_agents(cfg, rng, boundaries, Swarmulator)

    dt = cfg["dt"]
    n_steps = int(math.ceil(cfg["tmax"] / dt))

    viz = cfg["viz"]
    if viz:
        import pygame
        pygame.init()
        screen = pygame.display.set_mode((common.SCREEN_WIDTH, common.SCREEN_HEIGHT))
        pygame.display.set_caption(f"{cfg['experiment']} size={cfg['size']}  seed={seed}")
        font = pygame.font.SysFont(None, 24)
        clock = pygame.time.Clock()

    times, series = [], {}
    t_wall = time.perf_counter()
    for step in range(1, n_steps + 1):
        for a in swarm: a.calculate(swarm, boundaries)
        for a in swarm: a.update(dt, boundaries)

        if step % cfg["log_every"] == 0 or step == n_steps:
            m = measure_all(swarm, boundaries)
            th = np.array([a.th for a in swarm])
            m["R_sync"] = abs(np.mean(np.exp(1j * th)))
            times.append(step * dt)
            for k, v in m.items():
                series.setdefault(k, []).append(float(v))

        if viz:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return None
            screen.fill((232, 234, 230))
            for a in swarm: a.draw(screen)
            for b in boundaries: b.draw(screen)
            label = f"t={step * dt:6.1f}/{cfg['tmax']:g}  J={cfg['J']:g}  K={cfg['K']:g}  seed={seed}"
            screen.blit(font.render(label, True, (40, 40, 40)), (10, 10))
            pygame.display.flip()
            if cfg["fps"] > 0:
                clock.tick(cfg["fps"])

        if progress and (step % max(1, n_steps // 20) == 0):
            el = time.perf_counter() - t_wall
            eta = el / step * (n_steps - step)
            print(f"\r  seed {seed}: {100 * step / n_steps:3.0f}%  elapsed {el:5.0f}s  eta {eta:5.0f}s   ",
                  end="", flush=True)
    if progress:
        print()
    if viz:
        pygame.quit()

    return {
        "seed": seed,
        "t": np.array(times),
        "series": {k: np.array(v) for k, v in series.items()},
        "pos": np.array([a.pos for a in swarm]) / S,           # model units (y points down, like the screen)
        "th": np.array([a.th for a in swarm]),
        "rects": [[b.rect.x / S, b.rect.y / S, b.rect.w / S, b.rect.h / S] for b in boundaries],
        "seconds": time.perf_counter() - t_wall,
    }


# --------------------------------------------------------------------------- analysis

SKIP_IN_SUMMARY = {"lockangle"}      # circular quantity (degrees): a plain average is meaningless


def _tail_value(name, y, mask):
    if name == "lock_w":
        y = np.abs(y)                # |winding|; the signed handedness is stored separately
    return float(np.mean(y[mask]))


def summarize(results, cfg):
    t = results[0]["t"]
    t_start = t[-1] * (1.0 - cfg["tail"])
    mask = t >= t_start

    per_run = []
    for r in results:
        row = {"seed": int(r["seed"])}
        for k, y in r["series"].items():
            if k in SKIP_IN_SUMMARY:
                continue
            row["abs_lock_w" if k == "lock_w" else k] = _tail_value(k, y, mask)
        row["lock_w_signed_median"] = float(np.median(r["series"]["lock_w"][mask]))
        per_run.append(row)

    names = [k for k in per_run[0] if k not in ("seed", "lock_w_signed_median")]
    aggregate = {}
    for k in names:
        vals = np.array([row[k] for row in per_run])
        aggregate[k] = {"mean": float(vals.mean()),
                        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                        "min": float(vals.min()), "max": float(vals.max())}
    return per_run, aggregate, float(t_start), float(t[-1])


def print_table(cfg, aggregate, n_runs, t_start, t_end):
    print()
    print(f"=== {cfg['experiment']}  size={cfg['size']:g}  J={cfg['J']:g}  K={cfg['K']:g}  "
          f"N={cfg['agents']}  seeds={n_runs} ===")
    print(f"Average over the last {100 * cfg['tail']:.0f}% of the run (t = {t_start:.1f} to {t_end:.1f}); "
          f"+/- is the std across seeds.")
    print(f"{'measure':<16}{'mean':>12}{'+/- std':>12}{'min':>12}{'max':>12}")
    for k, v in aggregate.items():
        print(f"{k:<16}{v['mean']:>12.4f}{v['std']:>12.4f}{v['min']:>12.4f}{v['max']:>12.4f}")
    print()


# --------------------------------------------------------------------------- plots

PANELS = [
    ("ring_squeeze", "Ring squeeze\n(5-95% radial spread)"),
    ("ecc_ratio", "Eccentricity ratio\n(minor / major)"),
    ("R_sync", "Phase sync order R"),
    ("lock_R", "Phase-angle lock strength"),
    ("lock_w", "|winding| of best lock"),
    ("smoothness", "Neighbour phase smoothness"),
    ("speed_hi", "95th pct agent speed"),
    ("ring_size", "Ring size (model units)"),
    ("%_stuck", "% agents overlapping obstacle"),
]


def _title(cfg, n_runs):
    return (f"{cfg['experiment']} size {cfg['size']:g}   J={cfg['J']:g}  K={cfg['K']:g}  "
            f"N={cfg['agents']}   {n_runs} seeds")


def plot_timeseries(results, cfg, t_start, out):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.4), sharex=True)
    t = results[0]["t"]
    for ax, (key, title) in zip(axes.flat, PANELS):
        Y = np.array([np.abs(r["series"][key]) if key == "lock_w" else r["series"][key] for r in results])
        mean, std = Y.mean(axis=0), (Y.std(axis=0, ddof=1) if len(Y) > 1 else np.zeros(Y.shape[1]))
        ax.axvspan(t_start, t[-1], color="0.92", lw=0)
        for y in Y:
            ax.plot(t, y, color="C0", lw=0.5, alpha=0.25)
        ax.fill_between(t, mean - std, mean + std, color="C0", alpha=0.25, lw=0)
        ax.plot(t, mean, color="C0", lw=1.4)
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("simulation time")
    fig.suptitle(_title(cfg, len(results)), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "timeseries.png", dpi=200)
    fig.savefig(out / "timeseries.pdf")
    plt.close(fig)


def plot_snapshots(results, cfg, out):
    from matplotlib.patches import Rectangle
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n + 0.8, 3.4), squeeze=False, constrained_layout=True)
    axes = axes[0]
    allpos = np.concatenate([r["pos"] for r in results])
    rects = np.array(results[0]["rects"]).reshape(-1, 4)
    x_lo, x_hi = allpos[:, 0].min(), allpos[:, 0].max()
    y_lo, y_hi = allpos[:, 1].min(), allpos[:, 1].max()
    if len(rects):
        x_lo = min(x_lo, rects[:, 0].min()); x_hi = max(x_hi, (rects[:, 0] + rects[:, 2]).max())
        y_lo = min(y_lo, rects[:, 1].min()); y_hi = max(y_hi, (rects[:, 1] + rects[:, 3]).max())
    pad = 0.15 * max(x_hi - x_lo, y_hi - y_lo)
    sc = None
    for ax, r in zip(axes, results):
        for x, y, w, h in r["rects"]:
            ax.add_patch(Rectangle((x, y), w, h, color="0.35", alpha=0.55, lw=0))
        sc = ax.scatter(r["pos"][:, 0], r["pos"][:, 1], c=r["th"] % (2 * np.pi), cmap="hsv",
                        vmin=0, vmax=2 * np.pi, s=14, edgecolors="k", linewidths=0.3)
        ax.set_xlim(x_lo - pad, x_hi + pad)
        ax.set_ylim(y_hi + pad, y_lo - pad)            # y flipped: same orientation as the pygame window
        ax.set_aspect("equal")
        ax.set_title(f"seed {r['seed']}")
        ax.tick_params(labelsize=7)
    fig.suptitle(_title(cfg, n) + "  (final state)", fontsize=9)
    cb = fig.colorbar(sc, ax=list(axes), shrink=0.7, pad=0.02)
    cb.set_label("phase")
    cb.set_ticks([0, math.pi, 2 * math.pi]); cb.set_ticklabels(["0", "\u03c0", "2\u03c0"])
    fig.savefig(out / "snapshots.png", dpi=200)
    fig.savefig(out / "snapshots.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- saving

def _sha1(path):
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        return None


def provenance():
    info = {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "file_sha1": {n: _sha1(HERE / n) for n in ("swarm.py", "common.py", "boundary.py",
                                                       "measures.py", "experiment.py")}}
    try:
        import pygame
        info["pygame"] = pygame.version.ver
    except ImportError:
        pass
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                                            text=True, timeout=5).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True,
                               text=True, timeout=5).stdout.strip()
        info["git_dirty"] = bool(dirty)
    except (OSError, subprocess.SubprocessError):
        info["git_commit"] = None
    return info


def save_all(results, cfg, per_run, aggregate, t_start, t_end, out):
    out.mkdir(parents=True, exist_ok=True)
    cols = list(results[0]["series"])
    with open(out / "timeseries.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "t"] + cols)
        for r in results:
            for i, tt in enumerate(r["t"]):
                w.writerow([r["seed"], f"{tt:.6g}"] + [f"{r['series'][c][i]:.8g}" for c in cols])
    np.savez_compressed(out / "final_states.npz",
                        seeds=np.array([r["seed"] for r in results]),
                        pos=np.array([r["pos"] for r in results]),
                        th=np.array([r["th"] for r in results]),
                        rects=np.array(results[0]["rects"]))
    meta = {
        "config": {k: v for k, v in cfg.items() if k not in ("viz", "fps")},
        "constants": {"SCALE": common.SCALE, "AGENT_SIZE": common.AGENT_SIZE,
                      "SCREEN": [common.SCREEN_WIDTH, common.SCREEN_HEIGHT]},
        "tail_window": [t_start, t_end],
        "per_run": per_run,
        "aggregate": aggregate,
        "provenance": provenance(),
        "run_seconds": [r["seconds"] for r in results],
    }
    with open(out / "summary.json", "w") as f:
        json.dump(meta, f, indent=2)


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Swarmalator obstacle experiments.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("experiment", choices=["none","circle", "wall"])
    p.add_argument("--size", "--radius", "--height", dest="size", type=float, required=True,
                   help="circle: radius; wall: height (model units)")
    p.add_argument("-J", "--J", type=float, default=common.J, help="J (default: value in common.py)")
    p.add_argument("-K", "--K", type=float, default=common.K, help="K (default: value in common.py)")
    p.add_argument("--agents", type=int, default=common.SWARM_SIZE)
    p.add_argument("--tmax", type=float, default=300.0, help="simulated time (model time units)")
    p.add_argument("--dt", type=float, default=common.DT, help="integration step")
    p.add_argument("--seeds", type=int, default=3, help="number of independent runs to average")
    p.add_argument("--seed0", type=int, default=0, help="first seed (seeds are seed0 .. seed0+seeds-1)")
    p.add_argument("--tail", type=float, default=0.25, help="final fraction of the run used for averages")
    p.add_argument("--log-every", type=int, default=5, help="log measures every this many steps")
    p.add_argument("--viz", action="store_true", help="show a pygame window (runs seeds one after another)")
    p.add_argument("--fps", type=int, default=60, help="frame cap with --viz (0 = unlimited)")
    p.add_argument("--workers", type=int, default=1, help="parallel processes for seeds (not with --viz)")
    p.add_argument("--wall-width", type=float, default=0.07, help="wall thickness, model units (~10 px)")
    p.add_argument("--cell", type=float, default=10.0, help="circle strip height in pixels (smaller = rounder, slower)")
    p.add_argument("--margin", type=float, default=0.33, help="spawn keep-out distance around obstacle, model units")
    p.add_argument("--spawn-radius", type=float, default=None,
                   help="start agents in a disc of this radius around the centre (default: whole screen, like main.py)")
    p.add_argument("--out", default="results", help="output root folder")
    p.add_argument("--tag", default="", help="optional text appended to the output folder name")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()

    cfg = {"experiment": a.experiment, "size": a.size, "J": a.J, "K": a.K, "agents": a.agents,
           "tmax": a.tmax, "dt": a.dt, "seeds": a.seeds, "seed0": a.seed0, "tail": a.tail,
           "log_every": a.log_every, "viz": a.viz, "fps": a.fps, "wall_width": a.wall_width,
           "cell": a.cell, "margin": a.margin, "spawn_radius": a.spawn_radius}
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    workers = 1 if a.viz else max(1, min(a.workers, len(seeds)))

    name = f"{a.experiment}_size{a.size:g}_J{a.J:g}_K{a.K:g}_N{a.agents}_T{a.tmax:g}"
    if a.tag:
        name += f"_{a.tag}"
    out = Path(a.out) / name

    S = common.SCALE
    print(f"{a.experiment}: size {a.size:g} model units = {a.size * S:.0f} px (SCALE={S}); "
          f"{len(seeds)} seeds, {math.ceil(a.tmax / a.dt)} steps each, dt={a.dt:g}, workers={workers}")

    results = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_single, cfg, s): s for s in seeds}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(f"  seed {r['seed']} done in {r['seconds']:.0f}s")
    else:
        for s in seeds:
            r = run_single(cfg, s, progress=True)
            if r is None:
                print("Window closed, stopping without saving.")
                return
            results.append(r)
    results.sort(key=lambda r: r["seed"])

    per_run, aggregate, t_start, t_end = summarize(results, cfg)
    print_table(cfg, aggregate, len(results), t_start, t_end)
    save_all(results, cfg, per_run, aggregate, t_start, t_end, out)
    if not a.no_plots:
        plot_timeseries(results, cfg, t_start, out)
        plot_snapshots(results, cfg, out)
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()