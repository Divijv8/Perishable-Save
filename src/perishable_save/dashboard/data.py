"""Data layer for the Streamlit dashboard (no Streamlit imports, so it is testable).

Two kinds of data:

* **Precomputed results** (sweep curves, ablation, matched-fill knobs). Making
  them takes ~4 minutes of sweeps, so ``export_app_data`` copies the output of
  ``python -m perishable_save eval`` into ``app/data/``. That folder is
  committed, so a cloud deploy starts instantly.
* **Prebuilt models** (``export_app_models``): the trained forecaster and the
  store order desk (P5's nightly working for the test window). Building them
  takes ~30 s on a laptop but minutes on a throttled free cloud CPU, so they
  ship in ``app/data/`` too and the app falls back to building them only if
  the files are missing or won't load.
* **Live simulations** (a store x SKU timeline, the policy playground). Each
  run takes 1-3 s and the app caches it.
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from perishable_save.config import PROJECT_ROOT, Config, load_config
from perishable_save.data_gen import World, generate_world
from perishable_save.eval.backtest import eval_window, run_policy
from perishable_save.sim import SimResult, simulate
from perishable_save.sim.engine import build_pairs
from perishable_save.sim.metrics import on_hand_at_day_start, window_kpis

EVAL_DIR = PROJECT_ROOT / "data" / "sim" / "eval"
APP_DATA = PROJECT_ROOT / "app" / "data"
RESULT_FILES = ("headline.json", "curves.csv", "ablation.csv", "by_category.csv", "metrics.csv")
OPTIONAL_FILES = ("seeds.csv",)        # `python -m perishable_save seeds`; shown when present
FORECASTER_FILE = "forecaster.pkl"     # our own model, written by export_app_models
ORDER_DESK_FILE = "order_desk.npz"

# Policies the dashboard can replay. P2 / P3cr live in the ablation numbers only.
DASH_POLICIES = ("p0", "p1", "p3", "p4", "p5")

# Freshness bands for the batch-expiry view: (label, first bucket, last bucket),
# bucket i = i+1 sellable days left.
AGE_BANDS = (("1 day left", 0, 0), ("2 days", 1, 1), ("3-4 days", 2, 3),
             ("5-7 days", 4, 6), ("8+ days", 7, 10_000))


# ----------------------------------------------------------------------------
# Precomputed results
# ----------------------------------------------------------------------------
def export_app_data(src: Path = EVAL_DIR, dst: Path = APP_DATA) -> list[Path]:
    """Copy the eval outputs the dashboard needs into the committed app folder."""
    missing = [f for f in RESULT_FILES if not (src / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"missing {missing} in {src}; run `python -m perishable_save eval "
            "--policies p0 p1 p2 p3 p3cr p4 p5` first")
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for f in RESULT_FILES + tuple(f for f in OPTIONAL_FILES if (src / f).exists()):
        shutil.copy2(src / f, dst / f)
        out.append(dst / f)
    return out


def export_app_models(dst: Path = APP_DATA) -> list[Path]:
    """Train the forecaster and replay P5's nights once, and save both for the app."""
    from perishable_save.dashboard.orders import build_order_desk
    from perishable_save.forecast import get_forecaster

    world = build_world()
    tf = get_forecaster(world, "recovered")
    dst.mkdir(parents=True, exist_ok=True)
    model = dst / FORECASTER_FILE
    model.write_bytes(pickle.dumps(tf, protocol=pickle.HIGHEST_PROTOCOL))
    headline = load_results(dst).headline
    desk = build_order_desk(world, **matched_params(headline, "p5"))
    return [model, desk.save(dst / ORDER_DESK_FILE)]


def load_forecaster(world: World, src: Path = APP_DATA):
    """The shipped forecaster, registered for `world`; None if missing or unreadable."""
    from perishable_save.forecast import use_forecaster

    path = src / FORECASTER_FILE
    if not path.exists():
        return None
    try:
        tf = pickle.loads(path.read_bytes())    # written by export_app_models, not user input
    except Exception:                           # e.g. a library version mismatch
        return None
    use_forecaster(world, tf)
    return tf


@dataclass
class Results:
    headline: dict
    curves: pd.DataFrame
    ablation: pd.DataFrame
    by_category: pd.DataFrame
    metrics: pd.DataFrame
    source: Path
    seeds: pd.DataFrame | None = None     # the same eval on other worlds, if it was run

    @property
    def window_dates(self) -> tuple[str, str]:
        return tuple(self.headline["eval_window"])


def results_dir() -> Path:
    """The freshest folder holding a complete set of results."""
    candidates = [d for d in (EVAL_DIR, APP_DATA)
                  if all((d / f).exists() for f in RESULT_FILES)]
    if not candidates:
        raise FileNotFoundError(
            "no evaluation results found; run `python -m perishable_save eval "
            "--policies p0 p1 p2 p3 p3cr p4 p5` then `python -m perishable_save app-data`")
    return max(candidates, key=lambda d: (d / "headline.json").stat().st_mtime)


def load_results(folder: Path | None = None) -> Results:
    d = folder or results_dir()
    with open(d / "headline.json", encoding="utf-8") as fh:
        headline = json.load(fh)
    return Results(
        headline=headline,
        curves=pd.read_csv(d / "curves.csv"),
        ablation=pd.read_csv(d / "ablation.csv"),
        by_category=pd.read_csv(d / "by_category.csv"),
        metrics=pd.read_csv(d / "metrics.csv"),
        source=d,
        seeds=pd.read_csv(d / "seeds.csv") if (d / "seeds.csv").exists() else None,
    )


def matched_params(headline: dict, name: str) -> dict:
    """The knob setting that gives `name` the baseline's fill rate ({} = config default)."""
    ch = headline.get("challengers", {}).get(name)
    return {} if ch is None else {ch["param"]: ch["value"]}


# ----------------------------------------------------------------------------
# Live simulation
# ----------------------------------------------------------------------------
def build_world(cfg: Config | None = None) -> World:
    return generate_world(cfg or load_config())


def run_matched(world: World, name: str, headline: dict) -> SimResult:
    """Replay a policy exactly as scored: live from the test start, fill matched to P0."""
    deploy = eval_window(world.cfg, world)[0]
    return run_policy(world, name, deploy_day=deploy, **matched_params(headline, name))


def pair_index(pairs: pd.DataFrame, store_id: str, sku_id: str) -> int:
    hit = np.flatnonzero((pairs["store_id"] == store_id).to_numpy()
                         & (pairs["sku_id"] == sku_id).to_numpy())
    if len(hit) != 1:
        raise KeyError(f"no pair {store_id} x {sku_id}")
    return int(hit[0])


def hourly_frame(res: SimResult, p: int, start: int, end: int) -> pd.DataFrame:
    """One row per hour: stock at the end of the hour, sales, true demand."""
    dates = res.world.calendar.dates[start:end]
    ts = (np.repeat(dates.to_numpy(), 24)
          + np.tile(np.arange(24), len(dates)).astype("timedelta64[h]"))
    on_hand = res.on_hand_end[p, start:end].ravel()
    return pd.DataFrame({
        "time": ts,
        "on_hand": on_hand,
        "sold": res.sold[p, start:end].ravel(),
        "demand": res.true_demand[p, start:end].ravel(),
        "empty": on_hand == 0,
    })


def daily_frame(res: SimResult, p: int, start: int, end: int) -> pd.DataFrame:
    sl = slice(start, end)
    return pd.DataFrame({
        "date": res.world.calendar.dates[sl],
        "received": res.received[p, sl],
        "sold": res.sold[p, sl].sum(axis=1),
        "demand": res.true_demand[p, sl].sum(axis=1),
        "expired": res.expired[p, sl],
        "damaged": res.damaged[p, sl],
        "marked_down": res.markdown_units[p, sl],
        "empty_hours": (res.on_hand_end[p, sl] == 0).sum(axis=1),
    })


def age_frame(res: SimResult, p: int, start: int, end: int) -> pd.DataFrame:
    """Closing stock per day split into freshness bands (long format)."""
    stock = res.stock_by_age[p, start:end]          # (days, R)
    dates = res.world.calendar.dates[start:end]
    rows = []
    for label, lo, hi in AGE_BANDS:
        units = stock[:, lo : hi + 1].sum(axis=1)
        rows.append(pd.DataFrame({"date": dates, "band": label, "units": units}))
    return pd.concat(rows, ignore_index=True)


def waste_by_pair(res: SimResult, start: int, end: int) -> pd.DataFrame:
    """Waste per store x SKU over the window, worst first by rupees written off."""
    sl = slice(start, end)
    cost = res.pairs["unit_cost"].to_numpy()
    expired = res.expired[:, sl].sum(axis=1)
    damaged = res.damaged[:, sl].sum(axis=1)
    received = res.received[:, sl].sum(axis=1)
    available = on_hand_at_day_start(res, start) + received
    df = res.pairs[["store_id", "store_name", "sku_id", "name", "category",
                    "shelf_life_days", "case_pack"]].copy()
    df["expired"] = expired
    df["damaged"] = damaged
    df["waste_pct"] = np.round(100 * (expired + damaged) / np.maximum(available, 1), 1)
    df["write_off_inr"] = np.round((expired + damaged) * cost)
    return df.sort_values("write_off_inr", ascending=False).reset_index(drop=True)


def waste_by(res: SimResult, column: str, start: int, end: int) -> pd.DataFrame:
    """KPIs per value of a pairs column (category, store_id, ...)."""
    rows = []
    for v in res.pairs[column].unique():
        m = (res.pairs[column] == v).to_numpy()
        k = window_kpis(res, start, end, m)
        rows.append({column: v, "waste_pct": k["waste_pct"], "fill_rate_pct": k["fill_rate_pct"],
                     "units_expired": k["units_expired"], "units_damaged": k["units_damaged"],
                     "waste_value_inr": k["waste_value_inr"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Policy playground
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    """What-if levers. Defaults reproduce the evaluated setting."""

    lead_extra_days: int = 0          # every supplier gets slower by this many days
    fefo: float | None = None         # override every store's FEFO compliance (0-1)
    markdown_depth: float = 0.40      # last-day discount (2 days left gets half of it)
    p1_service_level: float = 0.90
    p5_penalty: float = 1.3


def scenario_world(world: World, sc: Scenario) -> World:
    """A copy of the world with slower suppliers and/or different picking discipline."""
    stores, skus = world.stores.copy(), world.skus.copy()
    if sc.fefo is not None:
        stores["fefo_compliance"] = float(sc.fefo)
    if sc.lead_extra_days:
        skus["lead_time_days"] = skus["lead_time_days"] + int(sc.lead_extra_days)
    return dataclasses.replace(world, stores=stores, skus=skus)


def run_scenario(world: World, forecaster, sc: Scenario) -> dict[str, SimResult]:
    """P0, P1 and P5 under the scenario. P1 / P5 go live on the test start as usual.

    The forecaster is the one trained on the *original* store's history; with a
    longer lead time only its protection period is stretched (no retraining).
    """
    from perishable_save.forecast.features import FeatureContext
    from perishable_save.policy import SwitchPolicy, make_policy
    from perishable_save.policy.p45_smart import SmartNewsvendor

    w = scenario_world(world, sc)
    cfg = w.cfg
    deploy = eval_window(cfg, w)[0]
    pairs = build_pairs(w)
    fc = dataclasses.replace(
        forecaster, ctx=FeatureContext.from_world(w, pairs, forecaster.ctx.early_share))
    depth = float(sc.markdown_depth)
    p5 = SmartNewsvendor(
        fc, pairs, name="p5", stockout_penalty=sc.p5_penalty,
        salvage_frac=cfg.policies.p5.salvage_frac, per_sku_cr=True, shelf_aware=True,
        markdowns=depth > 0, schedule={1: depth, 2: depth / 2},
        markdown_demand_haircut=cfg.markdown.demand_haircut if cfg.markdown else 0.8,
    )
    p0 = make_policy("p0", cfg)
    p1 = make_policy("p1", cfg, service_level=sc.p1_service_level)
    return {
        "p0": simulate(w, p0),
        "p1": simulate(w, SwitchPolicy(make_policy("p0", cfg), p1, deploy)),
        "p5": simulate(w, SwitchPolicy(make_policy("p0", cfg), p5, deploy)),
    }


SCENARIO_KPIS = ("waste_pct", "fill_rate_pct", "stockout_hours_pct", "waste_value_inr",
                 "markdown_value_inr", "gross_profit_inr")


def scenario_table(runs: dict[str, SimResult]) -> pd.DataFrame:
    rows = []
    for name, res in runs.items():
        win = eval_window(res.world.cfg, res.world)
        k = window_kpis(res, *win)
        rows.append({"policy": name, **{c: k[c] for c in SCENARIO_KPIS}})
    return pd.DataFrame(rows)
