"""Package the synthetic worlds as a standalone, documented dataset (Kaggle / Hugging Face).

    python -m perishable_save export-dataset            # -> dataset/

One folder per world (seed). Every world shares the catalogue (stores, SKUs) and
differs in everything random: demand, rain, promos, damage, delivery delays.
Each world holds the hidden truth (what shoppers wanted) next to what the store
recorded while ordering by gut feel, which is what makes it useful: you can
score any demand-recovery or forecasting method against the real answer.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from perishable_save.config import PROJECT_ROOT, Config
from perishable_save.data_gen import generate_world, true_demand_frame
from perishable_save.sim.metrics import window_kpis
from perishable_save.sim.outputs import (
    orders_frame,
    receipts_frame,
    sales_hourly_frame,
    waste_log_frame,
)

DEFAULT_OUT = PROJECT_ROOT / "dataset"
DEFAULT_SEEDS = (42, 1, 2, 3, 4)
SLUG = "dark-store-perishables-synthetic"
TITLE = "Dark Store Perishables: Sales vs True Demand"
SUBTITLE = "Synthetic hourly sales, stock-outs and the hidden demand behind them"
REPO = "https://github.com/Divijv8/Perishable-Save"
APP = "https://perishable-save.streamlit.app"


def daily_panel(res) -> pd.DataFrame:
    """One row per store x SKU x day: the table most people will start from."""
    P, D, _ = res.sold.shape
    p_idx, d_idx = (a.ravel() for a in np.indices((P, D)))
    world = res.world
    price = world.price.reshape(P, D)
    promo = world.promo_disc.reshape(P, D)
    true = res.true_demand.sum(axis=-1)
    sold = res.sold.sum(axis=-1)
    return pd.DataFrame({
        "date": world.calendar.dates[d_idx],
        "store_id": res.pairs["store_id"].to_numpy()[p_idx],
        "sku_id": res.pairs["sku_id"].to_numpy()[p_idx],
        "units_sold": sold.ravel(),
        "stockout_hours": (res.on_hand_end == 0).sum(axis=-1).ravel(),
        "on_hand_close": res.on_hand_end[:, :, -1].ravel(),
        "units_received": res.received.ravel(),
        "units_expired": res.expired.ravel(),
        "units_damaged": res.damaged.ravel(),
        "price": price.ravel().astype(np.float32),
        "promo_discount": promo.ravel().astype(np.float32),
        "true_demand": true.ravel(),
        "lost_sales": (true - sold).ravel(),
    })


def _world_stats(seed: int, res) -> dict:
    k = window_kpis(res)
    true = res.true_demand.sum()
    out = (res.on_hand_end == 0).any(axis=-1)                     # (P, D) sell-out days
    t_day, s_day = res.true_demand.sum(axis=-1), res.sold.sum(axis=-1)
    return {
        "seed": seed,
        "true_demand_units": int(true),
        "units_sold": int(k["units_sold"]),
        "demand_hidden_pct": round(100 * (true - res.sold.sum()) / true, 2),
        "hidden_on_sellout_days_pct": round(100 * (1 - s_day[out].sum() / t_day[out].sum()), 1),
        "waste_pct": k["waste_pct"],
        "fill_rate_pct": k["fill_rate_pct"],
        "stockout_hours_pct": k["stockout_hours_pct"],
        "write_offs_inr": k["waste_value_inr"],
    }


def export_world(cfg: Config, seed: int, out: Path) -> dict:
    """Simulate gut-feel ordering on world `seed` and write its tables to `out`."""
    from perishable_save.policy import make_policy
    from perishable_save.sim import simulate

    cfg = cfg.model_copy(update={"seed": seed})
    world = generate_world(cfg)
    res = simulate(world, make_policy("p0", cfg))
    out.mkdir(parents=True, exist_ok=True)
    world.calendar.frame.to_csv(out / "calendar.csv", index=False)
    true_demand_frame(world).to_parquet(out / "true_demand_hourly.parquet", index=False)
    sales_hourly_frame(res).to_parquet(out / "sales_hourly.parquet", index=False)
    daily_panel(res).to_csv(out / "daily_panel.csv", index=False)
    orders_frame(res).drop(columns="policy").to_csv(out / "orders.csv", index=False)
    receipts_frame(res).to_csv(out / "receipts.csv", index=False)
    waste_log_frame(res).to_csv(out / "waste_log.csv", index=False)
    return _world_stats(seed, res)


def export_dataset(cfg: Config, out: Path = DEFAULT_OUT, seeds=DEFAULT_SEEDS,
                   kaggle_user: str = "YOUR_KAGGLE_USERNAME") -> list[Path]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    world0 = generate_world(cfg)
    world0.stores.to_csv(out / "stores.csv", index=False)
    world0.skus.to_csv(out / "skus.csv", index=False)
    stats = [export_world(cfg, s, out / f"world_{s}") for s in seeds]
    pd.DataFrame(stats).to_csv(out / "worlds.csv", index=False)
    card = data_card(cfg, stats, seeds)
    (out / "README.md").write_text(card, encoding="utf-8")
    (out / "LICENSE.txt").write_text(LICENSE, encoding="utf-8")
    (out / "starter_notebook.ipynb").write_text(json.dumps(starter_notebook(seeds[0]), indent=1),
                                                encoding="utf-8")
    meta = {
        "title": TITLE,
        "subtitle": SUBTITLE,
        "id": f"{kaggle_user}/{SLUG}",
        "description": card.split("\n", 2)[2].strip(),      # the card, minus its title
        "licenses": [{"name": "CC-BY-4.0"}],
        "keywords": ["retail and shopping", "food", "time series analysis", "simulations"],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sorted(p for p in out.rglob("*") if p.is_file())


# ----------------------------------------------------------------------------
# Data card
# ----------------------------------------------------------------------------
LICENSE = f"""{TITLE}
Synthetic data generated by Perishable Save ({REPO}).

Licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).
You may share and adapt it for any purpose, including commercially, as long as you
give credit (a link to {REPO} is enough).
Full text: https://creativecommons.org/licenses/by/4.0/legalcode
"""


def data_card(cfg: Config, stats: list[dict], seeds) -> str:
    s0 = stats[0]
    n_s, n_k, n_d = len(cfg.stores), len(cfg.skus), cfg.n_days
    worlds = "\n".join(
        f"| `world_{s['seed']}` | {s['true_demand_units']:,} | {s['units_sold']:,} | "
        f"{s['demand_hidden_pct']}% | {s['waste_pct']}% | {s['fill_rate_pct']}% | "
        f"{s['stockout_hours_pct']}% | ₹{s['write_offs_inr'] / 1e5:.1f} L |" for s in stats)
    festivals = ", ".join(f.name for f in cfg.festivals)
    return f"""# {TITLE}

**{SUBTITLE}.** {n_s} quick-commerce dark stores × {n_k} perishable items × {n_d} days, hour by hour, in {len(seeds)} independently generated worlds.

> **This data is synthetic.** It was generated by the open-source simulator in [Perishable Save]({REPO}). No real store, company or customer data was used, and the store and item names are generic.

## Why this dataset exists

When an item sells out, the till records **sales**, not **demand**. If paneer is gone by 6 pm, the evening's shoppers never show up in the data. Every real retail dataset has this blind spot, so no one can check how well a method recovers the demand it hides.

Here you can. Each world contains:

- **what the store recorded** while a manager ordered by gut feel (today's sales + 60%): hourly sales, stock on the shelf, stock-outs, orders, deliveries, waste;
- **the hidden truth**: how many shoppers wanted each item in every hour, including the ones who found an empty shelf.

In `world_{s0['seed']}`, sales hide **{s0['demand_hidden_pct']}%** of true demand overall but **{s0['hidden_on_sellout_days_pct']}%** on the days an item sold out, and the store still bins **{s0['waste_pct']}%** of its stock.

## Good uses

- **Censored-demand recovery:** rebuild true demand from `sales_hourly` + `stockout_flag`, then score yourself against `true_demand_hourly`.
- **Forecasting perishables:** daily or hourly, with festivals, rain, cricket matches, salary weeks and promos as drivers. Suggested split (the one Perishable Save used): train Jan–Sep, validate Oct, test Nov–Dec.
- **Inventory and ordering policies:** shelf lives, case packs, minimum orders and lead times are all in `skus.csv`. The full simulator to test a policy against is in the [repo]({REPO}).
- **Robustness:** run the same method on all {len(seeds)} worlds and report a spread, not a single number.

## Files

| File | Rows | Description |
|---|---|---|
| `stores.csv` | {n_s} | The dark stores (shared by all worlds) |
| `skus.csv` | {n_k} | The perishable items (shared by all worlds) |
| `worlds.csv` | {len(seeds)} | One summary line per world |
| `world_*/calendar.csv` | {n_d} | Daily events: festivals, rain, matches, salary weeks |
| `world_*/daily_panel.csv` | {n_s * n_k * n_d:,} | **Start here.** One row per store × item × day, observed columns plus `true_demand` |
| `world_*/sales_hourly.parquet` | {n_s * n_k * n_d * 24:,} | What the till and shelf recorded, per hour |
| `world_*/true_demand_hourly.parquet` | {n_s * n_k * n_d * 24:,} | **Hidden truth:** demand per hour |
| `world_*/orders.csv` | ~35k | Orders placed at closing time |
| `world_*/receipts.csv` | ~35k | Deliveries, each a batch with its own expiry date |
| `world_*/waste_log.csv` | ~14k | Units expired or damaged per store × item × day |
| `starter_notebook.ipynb` | | Loads the data, measures the hidden demand, compares forecasts trained on sales vs truth |

Join keys: `store_id`, `sku_id`, and `timestamp` (hourly) or `date` (daily). Timestamps mark the start of the hour, in store-local time.

### `stores.csv`
| Column | Meaning |
|---|---|
| `store_id`, `store_name` | e.g. DS-01, Residential Hub |
| `profile` | residential, tech_park, student or premium: shapes the weekly and hourly demand curve |
| `area_sqft` | Store size |
| `fefo_compliance` | Share of picks that take the oldest batch first (first-expiry-first-out); the rest take a random batch |
| `cold_storage_capacity` | Units the store can hold; deliveries beyond it are rejected |

### `skus.csv`
| Column | Meaning |
|---|---|
| `sku_id`, `name`, `category` | Categories: dairy, bakery, eggs_protein, fruits, vegetables |
| `shelf_life_days` | Sellable days for a perfectly fresh unit |
| `unit_cost`, `mrp`, `margin_pct` | Purchase cost and shelf price (₹), margin as a share of MRP |
| `case_pack`, `moq` | Orders are rounded up to whole cases and at least the minimum order quantity |
| `lead_time_days` | Days from order (at closing) to delivery (06:00) |
| `freshness_at_receipt_lo/hi` | Share of shelf life left when a delivery arrives, drawn between these bounds |
| `supplier_id` | Supplier group |

### `calendar.csv`
`date`, `dow` (0 = Monday), `dow_name`, `month`, `is_festival`, `festival_name`, `is_rain`, `is_heavy_rain` (heavy rain can delay deliveries by a day), `is_match_day` (evening cricket-league matches), `is_salary_week` (first 7 days of the month). Festivals: {festivals}.

### `daily_panel.csv`
| Column | Meaning |
|---|---|
| `units_sold` | Units sold that day (censored by stock-outs) |
| `stockout_hours` | Hours (of 24) that ended with an empty shelf |
| `on_hand_close` | Units on the shelf at closing |
| `units_received`, `units_expired`, `units_damaged` | Deliveries, expiries and damage that day |
| `price`, `promo_discount` | Selling price and promo discount (0 = none) |
| `true_demand` | **Hidden truth:** units shoppers wanted. Use it to evaluate, not as a feature |
| `lost_sales` | `true_demand − units_sold` |

### `sales_hourly.parquet`
`timestamp`, `store_id`, `sku_id`, `units_sold`, `price`, `promo_flag`, `on_hand_end` (units left at the end of the hour), `stockout_flag` (`on_hand_end == 0`).

### `true_demand_hourly.parquet`
`timestamp`, `store_id`, `sku_id`, `true_demand` (units wanted), `expected_demand` (the mean of the distribution `true_demand` was drawn from: the noise-free signal).

### `orders.csv`, `receipts.csv`, `waste_log.csv`
- `orders`: `order_date`, `qty_suggested` (before case and MOQ rounding), `qty_ordered`, `due_date`.
- `receipts`: `received_at`, `qty_received`, `qty_rejected_no_space`, `shelf_life_remaining_days`, `expiry_date` (last sellable day of that batch).
- `waste_log`: `date`, `units_expired`, `units_damaged`, `write_off_value` (₹ at purchase cost).

## The worlds

Same stores, items and festival dates; independent demand, weather, promos, picking and damage. Each was run for a year with gut-feel ordering.

| World | True demand (units) | Units sold | Demand hidden | Waste | Fill rate | Empty-shelf hours | Write-offs |
|---|---|---|---|---|---|---|---|
{worlds}

## How it was generated

1. **Demand.** Each store × item × hour is a Negative Binomial draw around a mean built from the item's base rate, store type, weekday, hour-of-day curve, seasonality, festivals, rain, cricket matches, salary week and promos.
2. **The store.** An hourly simulator receives deliveries at 06:00, sells from the shelf (oldest batch first only as often as `fefo_compliance` says), applies random damage, bins what expired at closing, and places tonight's order: today's sales + 60%, bumped after a stock-out, rounded to cases and the minimum order.
3. **Supply.** Lead times per item, heavy rain sometimes delays a delivery by a day, and deliveries that don't fit in cold storage are rejected.

Everything is deterministic from the config and seed: `python -m perishable_save export-dataset` in the [repo]({REPO}) rebuilds this dataset exactly.

## Benchmark

On the Nov–Dec test window of `world_42`, a LightGBM quantile forecast on recovered demand, with shelf-life-aware newsvendor ordering and markdowns, wasted 1.68% of stock instead of gut feel's 9.05%, at the same fill rate. Across all {len(seeds)} worlds, waste fell by 85% ± 2%. Details, code and a live dashboard: [repo]({REPO}), [app]({APP}).

## Limitations

- Synthetic: the absolute numbers belong to this simulated world. Use it to compare methods, not to estimate a real store's waste.
- All worlds share one design (catalogue, store types, festival dates and simulator rules), so they vary in randomness, not in structure.
- Shoppers who find an empty shelf simply leave; nobody switches to a similar item.
- One year, 2025, Indian festival calendar, prices in ₹.

## Licence and citation

CC BY 4.0. Please credit *Perishable Save* and link {REPO}.
"""


# ----------------------------------------------------------------------------
# Starter notebook (plain pandas + matplotlib, runs on Kaggle as-is)
# ----------------------------------------------------------------------------
def _cell(kind: str, src: str) -> dict:
    lines = src.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": lines}


def starter_notebook(seed: int) -> dict:
    cells = [
        _cell("markdown", f"""
# Sales are not demand: a first look

Each world in this dataset has what a dark store **recorded** (sales, stock, stock-outs) and what shoppers **actually wanted** (`true_demand`). This notebook measures the gap and shows what it does to a forecast. Data is synthetic, from [Perishable Save]({REPO}).
"""),
        _cell("code", f"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Works on Kaggle (/kaggle/input/...) and locally (next to this notebook).
hits = sorted(Path("/kaggle/input").glob("*/stores.csv")) if Path("/kaggle/input").exists() else []
ROOT = hits[0].parent if hits else Path(".")
WORLD = ROOT / "world_{seed}"

skus = pd.read_csv(ROOT / "skus.csv")
daily = pd.read_csv(WORLD / "daily_panel.csv", parse_dates=["date"]).merge(
    skus[["sku_id", "name", "category", "shelf_life_days"]], on="sku_id")
daily.head()
"""),
        _cell("markdown", """
## How much demand do sales hide?

Overall the gap looks small, because most days don't sell out. On the days that do, it's large.
"""),
        _cell("code", """
sold_out = daily["stockout_hours"] > 0
hidden = lambda d: 1 - d["units_sold"].sum() / d["true_demand"].sum()
print(f"Demand hidden, all days:      {hidden(daily):.1%}")
print(f"Demand hidden, sell-out days: {hidden(daily[sold_out]):.1%}  ({sold_out.mean():.0%} of days)")
daily[sold_out].groupby("category").apply(hidden).sort_values().rename("hidden on sell-out days")
"""),
        _cell("markdown", """
## One sell-out day, hour by hour

The till stops counting when the shelf empties. The shoppers keep coming.
"""),
        _cell("code", """
hourly = pd.read_parquet(WORLD / "sales_hourly.parquet").merge(
    pd.read_parquet(WORLD / "true_demand_hourly.parquet"), on=["timestamp", "store_id", "sku_id"])

# A day that opened with stock and sold out part-way: the most lost sales among those.
partial = daily[sold_out & (daily["units_sold"] > 0) & daily["stockout_hours"].between(3, 12)]
day = partial.sort_values("lost_sales").iloc[-1]
h = hourly[(hourly["store_id"] == day["store_id"]) & (hourly["sku_id"] == day["sku_id"])
           & (hourly["timestamp"].dt.normalize() == day["date"])]
ax = h.plot(x="timestamp", y=["true_demand", "units_sold"], drawstyle="steps-mid", figsize=(9, 3.5),
            title=f"{day['name']} at {day['store_id']}, {day['date']:%d %b}: {day['lost_sales']} units lost")
for t in h.loc[h["stockout_flag"], "timestamp"]:
    ax.axvspan(t - pd.Timedelta("30min"), t + pd.Timedelta("30min"), color="red", alpha=0.12, lw=0)
ax.set_ylabel("units per hour"); plt.show()
"""),
        _cell("markdown", """
## What it does to a forecast

A 7-day moving average, the simplest forecast there is, trained on sales vs on true demand, then scored against true demand on the Nov–Dec test window. Both run a little low (Nov–Dec is busier than the weeks before it), but the one trained on sales is further off. Ordering from it runs the shelf out more often, which hides more demand next time.
"""),
        _cell("code", """
d = daily.sort_values("date").copy()
g = d.groupby(["store_id", "sku_id"])
d["fc_from_sales"] = g["units_sold"].transform(lambda s: s.shift(1).rolling(7).mean())
d["fc_from_truth"] = g["true_demand"].transform(lambda s: s.shift(1).rolling(7).mean())
test = d[d["date"] >= "2025-11-01"].dropna()

for col in ["fc_from_sales", "fc_from_truth"]:
    bias = test[col].sum() / test["true_demand"].sum() - 1
    print(f"{col:>14}: bias vs true demand {bias:+.1%}")
"""),
        _cell("markdown", f"""
## Where to go next

- Rebuild true demand from `sales_hourly` using the hours each item was in stock, and score it against `true_demand`.
- Forecast with the calendar (festivals, rain, matches, salary weeks) and promos.
- Check your method on every `world_*` folder, not just one.
- Turn a forecast into orders with case packs and shelf lives from `skus.csv`. The simulator to test it in is in the [repo]({REPO}).
"""),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
