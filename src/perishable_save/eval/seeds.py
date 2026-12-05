"""Robustness: rerun the whole matched-fill evaluation on independently generated worlds.

A different seed redraws everything random: daily and hourly demand, rain, promos,
picking slips, damage, rain-delayed deliveries. The catalogue, festivals and
policies stay the same. Each world gets its own gut-feel history and its own
freshly trained forecasters, then every policy is tuned to that world's gut-feel
fill rate, exactly as in the headline run. Seeds are fixed up front (the
published seed 42 plus 1-4), never chosen after seeing results.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from perishable_save.config import Config

DEFAULT_SEEDS = (42, 1, 2, 3, 4)
POLICIES = ("p0", "p1", "p2", "p3", "p3cr", "p4", "p5")
KPIS = ("waste_pct", "fill_rate_pct", "stockout_hours_pct", "waste_value_inr",
        "gross_profit_inr", "markdown_value_inr")


def run_seed(cfg: Config, seed: int, policies=POLICIES) -> pd.DataFrame:
    """One row per policy: test-window KPIs at gut feel's fill rate, for world `seed`."""
    from perishable_save.data_gen import generate_world
    from perishable_save.eval.backtest import evaluate

    cfg = cfg.model_copy(update={"seed": seed})
    world = generate_world(cfg)
    rep = evaluate(cfg, world, list(policies), progress=False)
    h = rep.headline
    rows = [{"seed": seed, "policy": h["baseline"], "knob": None,
             **{k: h["baseline_kpis"].get(k, 0.0) for k in KPIS}}]
    for p in policies[1:]:
        ch = h["challengers"].get(p)
        if ch is None:                          # gut feel's fill rate outside this sweep
            rows.append({"seed": seed, "policy": p, "knob": None})
            continue
        rows.append({"seed": seed, "policy": p, "knob": ch["value"],
                     **{k: ch["kpis"].get(k, 0.0) for k in KPIS}})
    return pd.DataFrame(rows)


def _worker(args):
    cfg, seed, policies = args
    return run_seed(cfg, seed, policies)


def seed_study(cfg: Config, seeds=DEFAULT_SEEDS, policies=POLICIES,
               jobs: int = 1) -> pd.DataFrame:
    """All seeds, long format, with waste change vs gut feel and vs P1 per seed."""
    tasks = [(cfg, s, tuple(policies)) for s in seeds]
    if jobs > 1:
        # Each process gets a share of the cores, so LightGBM doesn't oversubscribe.
        os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // jobs)))
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            parts = list(pool.map(_worker, tasks))
    else:
        parts = [_worker(t) for t in tasks]
    df = pd.concat(parts, ignore_index=True)
    base = df[df["policy"] == "p0"].set_index("seed")["waste_pct"]
    p1 = df[df["policy"] == "p1"].set_index("seed")["waste_pct"]
    df["waste_vs_p0_pct"] = (100 * (df["waste_pct"] / df["seed"].map(base) - 1)).round(1)
    df["waste_vs_p1_pct"] = (100 * (df["waste_pct"] / df["seed"].map(p1) - 1)).round(1)
    profit0 = df[df["policy"] == "p0"].set_index("seed")["gross_profit_inr"]
    df["profit_vs_p0_inr"] = (df["gross_profit_inr"] - df["seed"].map(profit0)).round(0)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per policy: mean, standard deviation and range across seeds."""
    cols = ["waste_pct", "fill_rate_pct", "stockout_hours_pct", "waste_vs_p0_pct",
            "waste_vs_p1_pct", "profit_vs_p0_inr"]
    g = df.groupby("policy", sort=False)[cols]
    out = pd.concat({"mean": g.mean(), "std": g.std(ddof=1), "min": g.min(), "max": g.max()},
                    axis=1)
    n = df.dropna(subset=["waste_pct"]).groupby("policy").size()
    out.insert(0, ("n", "seeds"), n.reindex(out.index))
    return out.round(2)


def format_summary(df: pd.DataFrame) -> str:
    s = summarize(df)
    lines = [f"{'policy':<6} {'n':>2}  {'waste %':>14}  {'vs gut feel':>16}  {'vs P1':>16}  "
             f"{'empty-shelf h %':>15}"]
    for p, r in s.iterrows():
        lines.append(
            f"{p:<6} {int(r[('n', 'seeds')]):>2}  "
            f"{r[('mean', 'waste_pct')]:>6.2f} +/- {r[('std', 'waste_pct')]:<5.2f}  "
            f"{r[('mean', 'waste_vs_p0_pct')]:>+7.1f} +/- {r[('std', 'waste_vs_p0_pct')]:<5.1f}%  "
            f"{r[('mean', 'waste_vs_p1_pct')]:>+7.1f} +/- {r[('std', 'waste_vs_p1_pct')]:<5.1f}%  "
            f"{r[('mean', 'stockout_hours_pct')]:>9.2f}")
    return "\n".join(lines)
