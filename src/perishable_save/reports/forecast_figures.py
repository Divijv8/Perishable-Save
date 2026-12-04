"""Phase 4 figures: demand recovery and forecast calibration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from perishable_save.reports.figures import (
    SERIES,
    STOCKOUT_FILL,
    TEXT,
    TEXT_2,
    _save,
    _style,
    _subtitle,
)
from perishable_save.sim.engine import SimResult
from perishable_save.sim.outputs import kpi_by_pair

VARIANT_COLOR = {"raw": SERIES[4], "recovered": SERIES[6]}     # same as P2 / P3 in eval charts
VARIANT_LABEL = {
    "raw": "Trained on raw sales (P2)",
    "recovered": "Trained on recovered demand (P3)",
}


def recovery_accuracy(report: pd.DataFrame, out_dir: Path) -> Path:
    labels = {"raw sales": "Recorded sales (no fix)", "R1 hourly profile": "R1 hourly profile",
              "R2 censored NB": "R2 censored NB (daily)"}
    df = report.copy()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(df))
    ax.barh(y, df["bias_pct"], color=SERIES[0], height=0.5)
    for i, r in df.reset_index(drop=True).iterrows():
        v = r["bias_pct"]
        # Labels always sit right of the bar end / zero line, clear of the axis labels.
        ax.text(max(v, 0) + 0.6, i, f"{v:+.1f}%   (avg error {r['wmape_pct']:.1f}%)",
                va="center", ha="left", fontsize=9, color=TEXT)
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_yticks(y, [labels.get(m, m) for m in df["method"]])
    ax.invert_yaxis()
    lim = max(abs(df["bias_pct"]).max() * 1.3, 10)
    ax.set_xlim(-lim, lim * 2.2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Estimated vs true demand on sell-out days (0 = perfect)")
    ax.set_title("Filling the gaps: the hourly signal is what works", pad=22)
    n = int(df["censored_days"].iloc[0])
    _subtitle(ax, f"{n:,} store x SKU days that ran out under gut-feel ordering. "
                  "Daily-only R2 can't tell a 9 am sell-out from an 11 pm one")
    return _save(fig, out_dir, "p4_01_recovery_accuracy.png")


def recovered_demand(history: SimResult, recovered: np.ndarray, out_dir: Path,
                     n_days: int = 56) -> Path:
    df = kpi_by_pair(history)
    df = df[df["true_demand"] > df["true_demand"].quantile(0.5)]
    pair = int((df["lost_sales_units"] / df["true_demand"]).idxmax())
    lost = (history.true_demand[pair].sum(axis=1) - history.sold[pair].sum(axis=1)).astype(float)
    start = int(np.convolve(lost, np.ones(n_days), mode="valid").argmax())
    sl = slice(start, start + n_days)
    row = history.pairs.iloc[pair]
    dates = history.world.calendar.dates[sl]
    true_d = history.true_demand[pair, sl].sum(axis=1)
    sold = history.sold[pair, sl].sum(axis=1)
    rec = recovered[pair, sl]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.fill_between(dates, sold, true_d, where=true_d > sold, color=STOCKOUT_FILL, lw=0,
                    label="Demand the POS never saw")
    ax.plot(dates, true_d, color=SERIES[1], label="True demand (hidden)")
    ax.plot(dates, sold, color=SERIES[0], label="Recorded sales")
    ax.plot(dates, rec, color=SERIES[6], ls="--", label="Recovered (R1)")
    ax.set_ylim(0, max(true_d.max(), rec.max()) * 1.3)   # headroom for the legend
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Units per day")
    ax.set_title("Reading the demand the shelf never showed", pad=22)
    _subtitle(ax, f"{row['name']} at {row['store_id']}. Using the hours the item was still in "
                  "stock, R1 rebuilds the sell-out days from that item's usual daily rhythm")
    ax.legend(loc="upper left", ncol=4)
    return _save(fig, out_dir, "p4_02_recovered_demand.png")


def censoring_stress_chart(stress: pd.DataFrame, out_dir: Path, q: float = 0.9) -> Path:
    s = stress[np.isclose(stress["quantile"], q)]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for v in ("raw", "recovered"):
        d = s[s["variant"] == v].sort_values("hidden_demand_pct")
        ax.plot(d["hidden_demand_pct"], 100 * d["coverage"], color=VARIANT_COLOR[v],
                marker="o", ms=6, label=VARIANT_LABEL[v])
        last = d.iloc[-1]
        ax.annotate(f"{100 * last['coverage']:.0f}%", (last["hidden_demand_pct"],
                    100 * last["coverage"]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.axhline(100 * q, color=TEXT_2, lw=1, ls=":")
    ax.text(s["hidden_demand_pct"].min(), 100 * q + 0.5, f"target: {q:.0%} of days covered",
            fontsize=8.5, color=TEXT_2, va="bottom")
    ax.set_xlabel("Share of demand hidden by stock-outs in the training history (%)")
    ax.set_ylabel(f"Days true demand <= P{int(q * 100)} forecast (%)")
    ax.set_ylim(min(65, 100 * s["coverage"].min() - 3), 95)
    ax.set_xlim(None, s["hidden_demand_pct"].max() * 1.12)
    ax.grid(axis="x", visible=True)
    ax.set_title("The more a store runs out, the more its sales data lies", pad=22)
    _subtitle(ax, f"Same model, same features. Coverage of the P{int(q * 100)} forecast on the "
                  "Nov-Dec test window, measured against true demand")
    ax.legend(loc="lower left")
    return _save(fig, out_dir, "p4_03_censoring_stress.png")


def calibration_chart(report: pd.DataFrame, out_dir: Path) -> Path:
    r = report[report["window"] == "test"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0.5, 1.0], [50, 100], color=TEXT_2, lw=1, ls=":", label="Perfect calibration")
    for v in ("raw", "recovered"):
        d = r[r["variant"] == v].sort_values("quantile")
        ax.plot(d["quantile"], 100 * d["coverage"], color=VARIANT_COLOR[v], marker="o", ms=5,
                label=VARIANT_LABEL[v])
    ax.set_xlabel("Quantile asked for")
    ax.set_ylabel("Share of days true demand fell below it (%)")
    ax.grid(axis="x", visible=True)
    ax.set_title("Forecast calibration", pad=22)
    _subtitle(ax, "Nov-Dec test window, gut-feel history (2.8% of demand hidden)")
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "p4_04_calibration.png")


def make_forecast_figures(recovery: pd.DataFrame, forecast: pd.DataFrame,
                          stress: pd.DataFrame | None, history: SimResult,
                          recovered: np.ndarray, out_dir: Path) -> list[Path]:
    _style()
    paths = [recovery_accuracy(recovery, out_dir),
             recovered_demand(history, recovered, out_dir),
             calibration_chart(forecast, out_dir)]
    if stress is not None and not stress.empty:
        paths.append(censoring_stress_chart(stress, out_dir))
    return paths
