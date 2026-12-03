"""Static figures for the README and posts (Phase 1 sanity + Phase 2 inventory)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from perishable_save.data_gen import World  # noqa: E402
from perishable_save.sim.engine import SimResult  # noqa: E402
from perishable_save.sim.outputs import kpi_by_pair, kpi_summary  # noqa: E402

# Validated categorical palette (fixed order, never cycled) + recessive inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
CRITICAL = "#dc3c3d"
STOCKOUT_FILL = "#f6c9c9"

CATEGORY_LABEL = {
    "dairy": "Dairy",
    "bakery": "Bakery",
    "eggs_protein": "Eggs & protein",
    "fruits": "Fruits",
    "vegetables": "Vegetables & herbs",
}
PROFILE_LABEL = {
    "residential": "Residential",
    "tech_park": "Tech park",
    "student": "Student belt",
    "premium": "Premium",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 2.0,
            "font.family": "sans-serif",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT_2, fontsize=9.5, va="bottom")


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _direct_label(ax, x, y, text, color_idx):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT)
    ax.plot([x], [y], "o", ms=5, color=SERIES[color_idx], zorder=5)


# ----------------------------------------------------------------------------
# Phase 1 - is the synthetic world believable?
# ----------------------------------------------------------------------------
def weekly_pattern(world: World, out_dir: Path) -> Path:
    S, K, D = world.shape
    daily = world.true_demand.sum(axis=(1, 3))                      # (S, D)
    dow = world.calendar.dates.day_of_week.to_numpy()
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in range(S):
        by_dow = np.array([daily[s, dow == i].mean() for i in range(7)])
        idx = 100 * by_dow / by_dow.mean()
        prof = PROFILE_LABEL[world.stores.loc[s, "profile"]]
        ax.plot(range(7), idx, color=SERIES[s], label=prof, marker="o", ms=5)
        _direct_label(ax, 6, idx[-1], prof, s)
    ax.axhline(100, color=TEXT_2, lw=0.8, ls=":")
    ax.set_xticks(range(7), days)
    ax.set_xlim(-0.3, 7.4)
    ax.set_ylabel("Demand index (store's weekly average = 100)")
    ax.set_title("Every store has its own week", pad=22)
    _subtitle(ax, "Average true demand by day of week, all perishables")
    ax.legend(loc="lower left", ncol=2)
    return _save(fig, out_dir, "p1_01_weekly_pattern.png")


def hourly_curve(world: World, out_dir: Path) -> Path:
    S, _, _ = world.shape
    by_hour = world.true_demand.sum(axis=(1, 2))                    # (S, 24)
    share = 100 * by_hour / by_hour.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in range(S):
        prof = PROFILE_LABEL[world.stores.loc[s, "profile"]]
        ax.plot(range(24), share[s], color=SERIES[s], label=prof)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlim(0, 23)
    ax.set_ylim(0, None)
    ax.set_ylabel("Share of daily orders (%)")
    ax.set_title("Breakfast rush, lunch at the office, midnight cravings", pad=22)
    _subtitle(ax, "Share of daily perishable demand by hour, per store type")
    ax.legend(loc="upper left", ncol=4)
    return _save(fig, out_dir, "p1_02_hourly_curve.png")


def sku_year(world: World, out_dir: Path, store_id: str = "DS-01", sku_id: str = "SKU-004") -> Path:
    s = int(np.flatnonzero(world.stores["store_id"] == store_id)[0])
    k = int(np.flatnonzero(world.skus["sku_id"] == sku_id)[0])
    name = world.skus.loc[k, "name"]
    dates = world.calendar.dates
    daily = world.true_demand[s, k].sum(axis=1)
    smooth = pd.Series(daily, index=dates).rolling(7, center=True, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(dates, daily, width=1.0, color="#b6d5f8", label="Daily demand")
    ax.plot(dates, smooth, color=SERIES[0], label="7-day average")
    top = daily.max()
    shown = [f for f in world.cfg.festivals
             if f.name in ("Holi", "Eid al-Fitr", "Janmashtami", "Navratri", "Diwali", "Christmas")]
    for i, f in enumerate(shown):
        x = pd.Timestamp(f.date)
        ax.axvline(x, color=TEXT_2, lw=0.8, ls=":")
        # Alternate label heights so close festivals don't collide.
        ax.text(x, top * (1.12 if i % 2 else 1.04), f.name, ha="center", fontsize=8.5, color=TEXT)
    ax.set_ylim(0, top * 1.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylabel("Units per day")
    ax.set_title(f"A year of {name} demand at one dark store", pad=22)
    _subtitle(ax, f"{store_id} ({world.stores.loc[s, 'store_name']}), true demand with "
                  "festivals, weather, promos and growth trend")
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "p1_03_sku_year.png")


def rain_effect(world: World, out_dir: Path) -> Path:
    cal = world.calendar
    months = cal.dates.month.to_numpy()
    cats = world.skus["category"].to_numpy()
    daily = world.true_demand.sum(axis=(0, 3))                      # (K, D)
    rows = []
    for c in CATEGORY_LABEL:
        d = daily[cats == c].sum(axis=0)
        # Compare rainy vs dry days *within the same month*, so seasonality and
        # growth trend don't leak into the rain effect.
        lifts = []
        for m in (6, 7, 8, 9):
            in_m = months == m
            if (in_m & cal.is_rain).any() and (in_m & ~cal.is_rain).any():
                lifts.append(d[in_m & cal.is_rain].mean() / d[in_m & ~cal.is_rain].mean() - 1)
        rows.append((CATEGORY_LABEL[c], 100 * float(np.mean(lifts))))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 4))
    labels, vals = zip(*rows, strict=True)
    ax.barh(labels, vals, color=SERIES[0], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"+{v:.0f}%" if v >= 0 else f"{v:.0f}%", va="center",
                fontsize=9, color=TEXT)
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Demand on rainy days vs dry days (%)")
    ax.set_title("When it rains, nobody steps out", pad=22)
    _subtitle(ax, "Rainy vs dry days in the same month, Jun-Sep, all stores. "
                  "Bread and pakoda ingredients jump most")
    return _save(fig, out_dir, "p1_04_rain_effect.png")


def seasonal_fruits(world: World, out_dir: Path) -> Path:
    picks = ["SKU-024", "SKU-025", "SKU-026", "SKU-023"]
    months = world.calendar.dates.month.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, sku in enumerate(picks):
        k = int(np.flatnonzero(world.skus["sku_id"] == sku)[0])
        d = world.true_demand[:, k].sum(axis=(0, 2))
        m = np.array([d[months == mm].mean() for mm in range(1, 13)])
        name = world.skus.loc[k, "name"]
        ax.plot(range(1, 13), m, color=SERIES[i], label=name, marker="o", ms=4)
    ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylim(0, None)
    ax.set_ylabel("Avg units/day (all stores)")
    ax.set_title("Seasonal fruit: stock it in season, drop it after", pad=22)
    _subtitle(ax, "Monthly average daily demand")
    ax.legend(loc="upper right")
    return _save(fig, out_dir, "p1_05_seasonal_fruits.png")


# ----------------------------------------------------------------------------
# Phase 2 - what does gut-feel ordering do?
# ----------------------------------------------------------------------------
def _pick_story_pair(res: SimResult) -> int:
    """A high-volume pair that both wastes and stocks out - the P0 story."""
    df = kpi_by_pair(res)
    df = df[df["true_demand"] > df["true_demand"].quantile(0.5)]
    score = df["waste_pct"] * df["stockout_hours_pct"]
    best = score.idxmax()
    return int(best)


def inventory_timeline(res: SimResult, out_dir: Path, pair: int | None = None,
                       start_day: int = 120, n_days: int = 42) -> Path:
    p = _pick_story_pair(res) if pair is None else pair
    row = res.pairs.iloc[p]
    dates = res.world.calendar.dates
    end_day = start_day + n_days
    hours = pd.date_range(dates[start_day], periods=n_days * 24, freq="h")
    on_hand = res.on_hand_end[p, start_day:end_day].ravel()
    waste = (res.expired[p, start_day:end_day] + res.damaged[p, start_day:end_day])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.15})
    out = on_hand == 0
    ax1.fill_between(hours, 0, 1, where=out, transform=ax1.get_xaxis_transform(),
                     color=STOCKOUT_FILL, step="post", lw=0, label="Out of stock")
    ax1.step(hours, on_hand, where="post", color=SERIES[0], lw=1.4, label="Units on shelf")
    ax1.set_ylim(0, None)
    ax1.set_ylabel("Units on shelf")
    ax1.set_title(f"Gut-feel ordering: {row['name']} at {row['store_id']}", pad=22)
    _subtitle(ax1, "Too much stock one day, empty shelf the next. Red bands = hours out of stock")
    ax1.legend(loc="upper right", ncol=2)

    day_x = dates[start_day:end_day] + pd.Timedelta(hours=23)
    ax2.bar(day_x, waste, width=0.7, color=CRITICAL)
    ax2.set_ylabel("Units binned")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax2.text(0, 1.04, "Expired or damaged at end of day", transform=ax2.transAxes,
             fontsize=9, color=TEXT_2)
    return _save(fig, out_dir, "p2_01_inventory_timeline.png")


def censored_demand(res: SimResult, out_dir: Path, pair: int | None = None,
                    start_day: int | None = None, n_days: int = 56) -> Path:
    if pair is None:
        # High-volume pair with the largest *share* of demand lost to stock-outs.
        df = kpi_by_pair(res)
        df = df[df["true_demand"] > df["true_demand"].quantile(0.5)]
        pair = int((df["lost_sales_units"] / df["true_demand"]).idxmax())
    if start_day is None:
        # Window with the most lost demand for that pair.
        lost = (res.true_demand[pair].sum(axis=1) - res.sold[pair].sum(axis=1)).astype(float)
        window = np.convolve(lost, np.ones(n_days), mode="valid")
        start_day = int(window.argmax())
    row = res.pairs.iloc[pair]
    dates = res.world.calendar.dates[start_day : start_day + n_days]
    true_d = res.true_demand[pair, start_day : start_day + n_days].sum(axis=1)
    sold = res.sold[pair, start_day : start_day + n_days].sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(dates, sold, true_d, where=true_d > sold, color=STOCKOUT_FILL, lw=0,
                    label="Demand the data never saw")
    ax.plot(dates, true_d, color=SERIES[1], label="True demand (hidden)")
    ax.plot(dates, sold, color=SERIES[0], label="Recorded sales")
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Units per day")
    ax.set_title("Your sales data is lying to you", pad=22)
    lost = 100 * (1 - sold.sum() / max(true_d.sum(), 1))
    _subtitle(ax, f"{row['name']} at {row['store_id']}: on sell-out days, sales stop at the stock "
                  f"level. {lost:.0f}% of demand in this window was never recorded")
    ax.legend(loc="upper left", ncol=3)
    return _save(fig, out_dir, "p2_02_censored_demand.png")


def category_scorecard(res: SimResult, out_dir: Path) -> Path:
    k = kpi_summary(res)["by_category"]
    cats = list(CATEGORY_LABEL)
    labels = [CATEGORY_LABEL[c] for c in cats]
    waste = [k[c]["waste_pct"] for c in cats]
    so = [k[c]["stockout_hours_pct"] for c in cats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True,
                                   gridspec_kw={"wspace": 0.08})
    for ax, vals, title, color in (
        (ax1, waste, "Waste: % of stock binned", SERIES[1]),
        (ax2, so, "Stock-outs: % of hours with an empty shelf", SERIES[0]),
    ):
        ax.barh(labels, vals, color=color, height=0.55)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.02, i, f"{v:.1f}%", va="center", fontsize=9, color=TEXT)
        ax.set_xlim(0, max(vals) * 1.2)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_title(title, fontsize=10.5, pad=8)
    ax1.invert_yaxis()
    o = kpi_summary(res)["overall"]
    fig.suptitle(
        f"Gut-feel ordering wastes {o['waste_pct']:.1f}% of perishables AND runs out "
        f"{o['stockout_hours_pct']:.1f}% of the time",
        x=0.125, ha="left", fontsize=13, fontweight="bold", color=TEXT, y=1.1,
    )
    fig.text(0.125, 1.01, f"P0 policy, 4 dark stores x 40 SKUs x 365 days. "
             f"Write-offs: Rs {o['waste_value_inr'] / 1e5:.1f} lakh",
             fontsize=9.5, color=TEXT_2)
    return _save(fig, out_dir, "p2_03_category_scorecard.png")


def make_all(world: World, res: SimResult | None, out_dir: Path) -> list[Path]:
    _style()
    paths = [
        weekly_pattern(world, out_dir),
        hourly_curve(world, out_dir),
        sku_year(world, out_dir),
        rain_effect(world, out_dir),
        seasonal_fruits(world, out_dir),
    ]
    if res is not None:
        paths += [
            inventory_timeline(res, out_dir),
            censored_demand(res, out_dir),
            category_scorecard(res, out_dir),
        ]
    return paths
