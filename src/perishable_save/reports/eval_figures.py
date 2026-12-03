"""Phase 3+ figures: the waste vs availability trade-off and policy comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from perishable_save.eval.backtest import EvalReport
from perishable_save.reports.figures import (
    CATEGORY_LABEL,
    SERIES,
    TEXT,
    TEXT_2,
    _save,
    _style,
    _subtitle,
)

# Colour follows the policy (entity), never its rank, so later charts stay consistent.
POLICY_COLOR = {"p0": SERIES[1], "p1": SERIES[0], "p2": SERIES[2], "p3": SERIES[6],
                "p4": SERIES[5], "p5": SERIES[4]}
POLICY_LABEL = {
    "p0": "P0 gut feel",
    "p1": "P1 moving avg + safety stock",
    "p2": "P2 newsvendor (raw sales)",
    "p3": "P3 newsvendor (recovered demand)",
    "p4": "P4 + shelf-life aware",
    "p5": "P5 + markdowns",
}
PARAM_FMT = {
    "buffer": lambda v: f"+{v:.0%}",
    "service_level": lambda v: f"SL {v:.1%}".replace(".0%", "%"),
}


def tradeoff_curve(rep: EvalReport, out_dir: Path) -> Path:
    curves = rep.curves
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for pol in curves["policy"].unique():
        # Plot in knob order: the line traces "turning the safety dial up".
        c = curves[curves["policy"] == pol].sort_values("value")
        color = POLICY_COLOR.get(pol, SERIES[7])
        ax.plot(c["fill_rate_pct"], c["waste_pct"], color=color, marker="o", ms=6,
                label=POLICY_LABEL.get(pol, pol), zorder=3)
        # Selective knob labels: the two ends of the dial only.
        fmt = PARAM_FMT.get(c["param"].iloc[0], lambda v: f"{v:g}")
        lo, hi = c.iloc[0], c.iloc[-1]
        ax.annotate(fmt(lo["value"]), (lo["fill_rate_pct"], lo["waste_pct"]),
                    xytext=(0, -15), textcoords="offset points", ha="center",
                    fontsize=8, color=TEXT_2)
        ax.annotate(fmt(hi["value"]), (hi["fill_rate_pct"], hi["waste_pct"]),
                    xytext=(9, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=TEXT_2)

    base = rep.headline["baseline_kpis"]
    bx, by = base["fill_rate_pct"], base["waste_pct"]
    ax.plot([bx], [by], "o", ms=15, mfc="none", mec=TEXT, mew=1.5, zorder=4)
    ax.annotate("Today: gut feel", (bx, by), xytext=(-12, 14), textcoords="offset points",
                ha="right", fontsize=9.5, color=TEXT, fontweight="bold")

    for pol, ch in rep.headline["challengers"].items():
        k = ch["kpis"]
        cx, cy = k["fill_rate_pct"], k["waste_pct"]
        ax.plot([cx], [cy], "o", ms=15, mfc="none", mec=TEXT, mew=1.5, zorder=4)
        ax.annotate("", xy=(cx, cy), xytext=(bx, by),
                    arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 1.2,
                                "shrinkA": 9, "shrinkB": 9, "ls": "--"})
        ax.annotate(f"{POLICY_LABEL.get(pol, pol).split(' ')[0]}: "
                    f"{ch['waste_reduction_pct']:.0f}% less waste\nat the same availability",
                    (cx, cy), xytext=(14, -6), textcoords="offset points", ha="left",
                    va="top", fontsize=9.5, color=TEXT, fontweight="bold")

    ax.set_xlabel("Availability: fill rate (% of true demand served)")
    ax.set_ylabel("Waste (% of stock expired or damaged)")
    ax.set_ylim(0, None)
    x_hi = curves["fill_rate_pct"].max()
    ax.set_xlim(None, x_hi + 0.6)  # room for the end-of-dial labels
    ax.grid(axis="x", visible=True)
    ax.set_title("Same shelf availability, far less food in the bin", pad=22)
    _subtitle(ax, f"Each line sweeps one policy's safety setting. Test window "
                  f"{rep.window_dates[0]} to {rep.window_dates[1]}, 4 stores x 40 SKUs. "
                  "Lower-right is better")
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "p3_01_tradeoff_curve.png")


def category_comparison(rep: EvalReport, out_dir: Path) -> Path:
    """Waste % by category: baseline vs each challenger at matched availability."""
    runs = [rep.baseline] + [f"{p}@matched" for p in rep.headline["challengers"]]
    cats = list(CATEGORY_LABEL)
    df = rep.by_category
    fig, ax = plt.subplots(figsize=(9, 4.6))
    n = len(runs)
    h = 0.8 / n
    y = np.arange(len(cats))
    vmax = df["waste_pct"].max()
    for i, run in enumerate(runs):
        pol = run.split("@")[0]
        vals = [float(df[(df["run"] == run) & (df["category"] == c)]["waste_pct"].iloc[0])
                for c in cats]
        label = POLICY_LABEL.get(pol, pol) + (" (fill matched)" if "@" in run else "")
        ax.barh(y + (i - (n - 1) / 2) * h, vals, height=h * 0.85,
                color=POLICY_COLOR.get(pol, SERIES[7]), label=label)
        for yy, v in zip(y + (i - (n - 1) / 2) * h, vals, strict=True):
            ax.text(v + vmax * 0.01, yy, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [CATEGORY_LABEL[c] for c in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, vmax * 1.15)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Waste (% of stock binned)")
    ax.set_title("Where the waste goes away", pad=22)
    _subtitle(ax, "Waste by category, gut feel vs challenger at the same overall fill rate")
    ax.legend(loc="center right")
    return _save(fig, out_dir, "p3_02_category_comparison.png")


def make_eval_figures(rep: EvalReport, out_dir: Path) -> list[Path]:
    _style()
    paths = []
    if not rep.curves.empty:
        paths.append(tradeoff_curve(rep, out_dir))
    if rep.headline.get("challengers"):
        paths.append(category_comparison(rep, out_dir))
    return paths
