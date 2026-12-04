"""Backtesting harness: score policies on a common held-out window.

The simulator is already a rolling-origin backtest by construction: each night
the policy only sees what happened up to that day. On top of that this module
* scores every run on the same test window (config `eval.test_start` -> end),
* sweeps each policy's knob to trace a waste vs fill-rate curve, and
* runs a challenger at the knob setting that *matches the baseline's fill rate*,
  so "X% less waste" is always measured at equal availability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from perishable_save.config import Config
from perishable_save.data_gen import World
from perishable_save.policy import SwitchPolicy, make_policy
from perishable_save.sim import SimResult, simulate
from perishable_save.sim.metrics import kpis_by, window_kpis

CURVE_COLS = ["waste_pct", "fill_rate_pct", "stockout_hours_pct", "waste_value_inr",
              "gross_profit_inr", "avg_units_on_hand", "lost_sales_units", "markdown_value_inr"]

# Phase 5 ablation: each step switches on one more idea on top of the previous.
ABLATION_STEPS = [
    ("p3", "P3: newsvendor, one service level"),
    ("p3cr", "+ per-SKU critical ratio"),
    ("p4", "+ shelf-life aware (P4)"),
    ("p5", "+ markdowns (P5)"),
]


def eval_window(cfg: Config, world: World) -> tuple[int, int]:
    """Day indices [start, end) of the held-out test window."""
    _, _, D = world.shape
    if cfg.eval is None:
        return 0, D
    start = int(world.calendar.dates.searchsorted(pd.Timestamp(cfg.eval.test_start)))
    if not 0 < start < D:
        raise ValueError(f"eval.test_start {cfg.eval.test_start} outside the simulated period")
    return start, D


def run_policy(world: World, name: str, deploy_day: int | None = None, **params) -> SimResult:
    """Simulate a policy. With `deploy_day`, P0 runs until then and `name` takes over
    (how a store would roll out a new system; trained models never see their test days)."""
    pol = make_policy(name, world.cfg, world=world, **params)
    if deploy_day is not None and name != "p0":
        pol = SwitchPolicy(make_policy("p0", world.cfg), pol, deploy_day)
    return simulate(world, pol)


def score(res: SimResult, window: tuple[int, int]) -> dict:
    return window_kpis(res, *window)


def sweep(world: World, name: str, param: str, values: list[float],
          window: tuple[int, int], progress: bool = False,
          deploy_day: int | None = None) -> pd.DataFrame:
    """Run `name` once per knob value; one row of test-window KPIs per run."""
    rows = []
    for v in values:
        k = score(run_policy(world, name, deploy_day, **{param: v}), window)
        rows.append({"policy": name, "param": param, "value": v,
                     **{c: k[c] for c in CURVE_COLS}})
        if progress:
            print(f"    {name} {param}={v:<6} waste {k['waste_pct']:>5}%  "
                  f"fill {k['fill_rate_pct']:>5}%")
    return pd.DataFrame(rows)


def interp_at_fill(curve: pd.DataFrame, fill: float, column: str) -> float:
    """Linear interpolation of `column` at a target fill rate (NaN if out of range)."""
    c = curve.sort_values("fill_rate_pct")
    x = c["fill_rate_pct"].to_numpy()
    if not x.min() <= fill <= x.max():
        return float("nan")
    return float(np.interp(fill, x, c[column].to_numpy()))


def match_fill(world: World, name: str, param: str, curve: pd.DataFrame, target: float,
               window: tuple[int, int], tol: float = 0.05, max_runs: int = 6,
               deploy_day: int | None = None) -> tuple[float, SimResult] | None:
    """Find the knob value whose fill rate matches `target`.

    Bracketed search: start from the two swept settings that straddle the target,
    then repeatedly run a point between them (half interpolation, half midpoint,
    so the bracket always shrinks even when the curve is noisy) and keep the
    run closest to the target. Returns None if the target is outside the sweep.
    """
    pts = curve.sort_values("value")[["value", "fill_rate_pct"]].to_numpy()
    lo = hi = None
    for (v0, f0), (v1, f1) in zip(pts[:-1], pts[1:], strict=True):
        if f0 <= target <= f1:
            lo, hi = (v0, f0), (v1, f1)
            break
    if lo is None:
        return None

    best: tuple[float, float, SimResult] | None = None   # (|gap|, knob, result)
    for _ in range(max_runs):
        span = hi[1] - lo[1]
        interp = lo[0] + (target - lo[1]) * (hi[0] - lo[0]) / span if span > 0 else lo[0]
        knob = 0.5 * interp + 0.5 * (0.5 * (lo[0] + hi[0]))
        res = run_policy(world, name, deploy_day, **{param: knob})
        fill = score(res, window)["fill_rate_pct"]
        gap = abs(fill - target)
        if best is None or gap < best[0]:
            best = (gap, knob, res)
        if gap < tol:
            break
        if fill < target:
            lo = (knob, fill)
        else:
            hi = (knob, fill)
    return best[1], best[2]


@dataclass
class EvalReport:
    window: tuple[int, int]
    window_dates: tuple[str, str]
    baseline: str
    table: pd.DataFrame                       # one row per named run
    by_category: pd.DataFrame                 # waste / fill per category per run
    curves: pd.DataFrame                      # all sweep points
    headline: dict = field(default_factory=dict)
    runs: dict[str, SimResult] = field(default_factory=dict)
    ablation: pd.DataFrame = field(default_factory=pd.DataFrame)


def ablation_table(headline: dict) -> pd.DataFrame:
    """P3 -> +CR -> +shelf -> +markdowns, every step at the baseline's fill rate."""
    ch = headline.get("challengers", {})
    steps = [(p, label) for p, label in ABLATION_STEPS if p in ch]
    if len(steps) < 2:
        return pd.DataFrame()
    rows, prev, first = [], None, None
    for p, label in steps:
        k = ch[p]["kpis"]
        row = {
            "policy": p,
            "step": label,
            "waste_pct": k["waste_pct"],
            "fill_rate_pct": k["fill_rate_pct"],
            "stockout_hours_pct": k["stockout_hours_pct"],
            "waste_value_inr": k["waste_value_inr"],
            "markdown_value_inr": k.get("markdown_value_inr", 0.0),
            "gross_profit_inr": k["gross_profit_inr"],
            "step_waste_change_pct": (None if prev is None else
                                      round(100 * (k["waste_pct"] / prev["waste_pct"] - 1), 1)),
            "step_profit_change_inr": (None if prev is None else
                                       round(k["gross_profit_inr"] - prev["gross_profit_inr"])),
            "waste_vs_p3_pct": (0.0 if first is None else
                                round(100 * (k["waste_pct"] / first["waste_pct"] - 1), 1)),
        }
        rows.append(row)
        prev = k
        first = first or k
    return pd.DataFrame(rows)


def evaluate(cfg: Config, world: World, policies: list[str], baseline: str = "p0",
             do_sweep: bool = True, progress: bool = True, deploy: bool = True) -> EvalReport:
    """Score policies on the test window.

    With `deploy=True` (default) every challenger goes live on the first test day,
    inheriting the shelf and history that P0 produced, just like a real rollout.
    """
    window = eval_window(cfg, world)
    deploy_day = window[0] if deploy else None
    dates = world.calendar.dates
    w_dates = (str(dates[window[0]].date()), str(dates[window[1] - 1].date()))
    policies = [baseline] + [p for p in policies if p != baseline]

    runs: dict[str, SimResult] = {}
    labels: dict[str, str] = {}
    for p in policies:
        runs[p] = run_policy(world, p, deploy_day)
        labels[p] = f"{p} (default)"

    curves = pd.DataFrame()
    if do_sweep and cfg.eval is not None:
        parts = []
        for p in policies:
            sw = cfg.eval.sweeps.get(p)
            if sw is None:
                continue
            if progress:
                print(f"  sweeping {p}.{sw.param} over {len(sw.values)} values")
            parts.append(sweep(world, p, sw.param, sw.values, window, progress, deploy_day))
        curves = pd.concat(parts, ignore_index=True) if parts else curves

    base_k = score(runs[baseline], window)
    headline: dict = {"baseline": baseline, "baseline_kpis": base_k, "challengers": {}}

    # Matched-availability runs: tune each challenger's knob to the baseline fill rate.
    for p in policies[1:]:
        if curves.empty or p not in set(curves["policy"]):
            continue
        cp = curves[curves["policy"] == p]
        param = cp["param"].iloc[0]
        found = match_fill(world, p, param, cp, base_k["fill_rate_pct"], window,
                           deploy_day=deploy_day)
        if found is None:
            continue
        knob, res = found
        key = f"{p}@matched"
        runs[key] = res
        k = score(res, window)
        labels[key] = f"{p} ({param}={knob:.3f}, fill matched to {baseline})"
        headline["challengers"][p] = {
            "param": param,
            "value": round(knob, 4),
            "kpis": k,
            "waste_reduction_pct": round(100 * (1 - k["waste_pct"] / base_k["waste_pct"]), 1),
            "waste_value_saved_inr": round(base_k["waste_value_inr"] - k["waste_value_inr"], 0),
            "fill_rate_change_pp": round(k["fill_rate_pct"] - base_k["fill_rate_pct"], 2),
            "stockout_hours_change_pp": round(
                k["stockout_hours_pct"] - base_k["stockout_hours_pct"], 2),
            "gross_profit_change_inr": round(
                k["gross_profit_inr"] - base_k["gross_profit_inr"], 0),
        }

    # Challenger vs challenger: all matched to the same fill rate, so compare directly.
    ch = headline["challengers"]
    headline["pairwise"] = {
        f"{a}_vs_{b}": round(100 * (1 - ch[a]["kpis"]["waste_pct"]
                                     / max(ch[b]["kpis"]["waste_pct"], 1e-9)), 1)
        for a in ch for b in ch if a > b
    }

    table = pd.DataFrame([{"run": key, "description": labels[key], **score(r, window)}
                          for key, r in runs.items()])
    cat_rows = []
    for key, r in runs.items():
        for cat, k in kpis_by(r, "category", *window).items():
            cat_rows.append({"run": key, "category": cat, "waste_pct": k["waste_pct"],
                             "fill_rate_pct": k["fill_rate_pct"],
                             "stockout_hours_pct": k["stockout_hours_pct"]})

    return EvalReport(window, w_dates, baseline, table, pd.DataFrame(cat_rows), curves,
                      headline, runs, ablation_table(headline))


def write_report(rep: EvalReport, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": out_dir / "metrics.csv",
        "by_category": out_dir / "by_category.csv",
        "curves": out_dir / "curves.csv",
        "headline": out_dir / "headline.json",
    }
    if not rep.ablation.empty:
        paths["ablation"] = out_dir / "ablation.csv"
        rep.ablation.to_csv(paths["ablation"], index=False)
    rep.table.to_csv(paths["metrics"], index=False)
    rep.by_category.to_csv(paths["by_category"], index=False)
    rep.curves.to_csv(paths["curves"], index=False)
    with open(paths["headline"], "w", encoding="utf-8") as fh:
        json.dump({"eval_window": rep.window_dates, **rep.headline}, fh, indent=2)
    return paths


def format_table(rep: EvalReport) -> str:
    cols = ["run", "waste_pct", "fill_rate_pct", "stockout_hours_pct", "waste_value_inr",
            "gross_profit_inr"]
    t = rep.table[cols].copy()
    t.columns = ["run", "waste %", "fill %", "stock-out hrs %", "write-offs Rs", "gross profit Rs"]
    for c in ("write-offs Rs", "gross profit Rs"):
        t[c] = t[c].map(lambda v: f"{v:,.0f}")
    return t.to_string(index=False)


def format_ablation(rep: EvalReport) -> str:
    a = rep.ablation
    if a.empty:
        return ""
    t = pd.DataFrame({
        "step": a["step"],
        "waste %": a["waste_pct"],
        "vs prev": a["step_waste_change_pct"].map(lambda v: "" if pd.isna(v) else f"{v:+.0f}%"),
        "fill %": a["fill_rate_pct"],
        "stock-out hrs %": a["stockout_hours_pct"],
        "markdowns Rs": a["markdown_value_inr"].map(lambda v: f"{v:,.0f}"),
        "gross profit Rs": a["gross_profit_inr"].map(lambda v: f"{v:,.0f}"),
    })
    return t.to_string(index=False)
