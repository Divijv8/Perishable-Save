"""Phase 3+ figures: the waste vs availability trade-off, policy comparisons, ablation."""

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
# Line charts show at most P0, P1 and the best challenger: orange / blue / teal is the
# only trio that passes the colour-vision checks on all pairs, so the winner (P5) owns teal.
POLICY_COLOR = {"p0": SERIES[1], "p1": SERIES[0], "p2": SERIES[4], "p3": SERIES[6],
                "p3cr": SERIES[3], "p4": SERIES[5], "p5": SERIES[2]}
POLICY_LABEL = {
    "p0": "P0 gut feel",
    "p1": "P1 moving avg + safety stock",
    "p2": "P2 newsvendor (raw sales)",
    "p3": "P3 newsvendor (recovered demand)",
    "p3cr": "P3 + per-SKU critical ratio",
    "p4": "P4 shelf-life aware",
    "p5": "P5 shelf-life aware + markdowns",
}
PARAM_FMT = {
    "buffer": lambda v: f"+{v:.0%}",
    "service_level": lambda v: f"SL {v:.1%}".replace(".0%", "%"),
    "stockout_penalty": lambda v: f"penalty {v:g}x",
}


def _best_challenger(rep: EvalReport) -> str | None:
    chs = rep.headline.get("challengers", {})
    if not chs:
        return None
    return max(chs.items(), key=lambda kv: kv[1]["waste_reduction_pct"])[0]


def _shown_policies(rep: EvalReport) -> list[str]:
    """Baseline, P1 (the textbook method) and the best challenger: three lines stay readable."""
    shown = [rep.baseline, "p1", _best_challenger(rep)]
    out = []
    for p in shown:
        if p and p not in out:
            out.append(p)
    return out


def tradeoff_curve(rep: EvalReport, out_dir: Path) -> Path:
    shown = _shown_policies(rep)
    curves = rep.curves[rep.curves["policy"].isin(shown)]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for pol in [p for p in shown if p in set(curves["policy"])]:
        # Plot in knob order: the line traces "turning the safety dial up".
        c = curves[curves["policy"] == pol].sort_values("value")
        color = POLICY_COLOR.get(pol, SERIES[7])
        ax.plot(c["fill_rate_pct"], c["waste_pct"], color=color, marker="o", ms=6,
                label=POLICY_LABEL.get(pol, pol), zorder=3)
        # Selective knob labels: the two ends of the dial only.
        fmt = PARAM_FMT.get(c["param"].iloc[0], lambda v: f"{v:g}")
        lo, hi = c.iloc[0], c.iloc[-1]
        if pol == rep.baseline:   # low ends crowd together; label only the baseline's
            ax.annotate(fmt(lo["value"]), (lo["fill_rate_pct"], lo["waste_pct"]),
                        xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8, color=TEXT_2)
        ax.annotate(fmt(hi["value"]), (hi["fill_rate_pct"], hi["waste_pct"]),
                    xytext=(9, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=TEXT_2)

    base = rep.headline["baseline_kpis"]
    bx, by = base["fill_rate_pct"], base["waste_pct"]
    ax.plot([bx], [by], "o", ms=15, mfc="none", mec=TEXT, mew=1.5, zorder=4)
    ax.annotate("Today: gut feel", (bx, by), xytext=(-12, 14), textcoords="offset points",
                ha="right", fontsize=9.5, color=TEXT, fontweight="bold")

    # Annotate only the best challenger, so the chart stays readable as policies are added.
    chs = rep.headline["challengers"]
    if chs:
        pol = _best_challenger(rep)
        ch = chs[pol]
        k = ch["kpis"]
        cx, cy = k["fill_rate_pct"], k["waste_pct"]
        ax.plot([cx], [cy], "o", ms=15, mfc="none", mec=TEXT, mew=1.5, zorder=4)
        ax.annotate("", xy=(cx, cy), xytext=(bx, by),
                    arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": 1.2,
                                "shrinkA": 9, "shrinkB": 9, "ls": "--"})
        text = (f"{pol.upper()}: {ch['waste_reduction_pct']:.0f}% less waste than gut feel"
                "\nat the same availability")
        vs_p1 = rep.headline.get("pairwise", {}).get(f"{pol}_vs_p1")
        if vs_p1 is not None and pol != "p1":
            text += f"\n({vs_p1:.0f}% less than P1)"
        # The bottom-right corner is crowded by the curves; the takeaway sits in the
        # empty upper-left, the circle + arrow already mark the point.
        ax.text(0.02, 0.70, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=10, color=TEXT, fontweight="bold")

    ax.set_xlabel("Availability: fill rate (% of true demand served)")
    ax.set_ylabel("Waste (% of stock expired or damaged)")
    ax.set_ylim(0, None)
    x_hi = curves["fill_rate_pct"].max()
    ax.set_xlim(None, x_hi + 0.7)  # room for the end-of-dial labels
    ax.grid(axis="x", visible=True)
    ax.set_title("Same shelf availability, far less food in the bin", pad=22)
    _subtitle(ax, f"Each line sweeps one policy's safety setting. Test window "
                  f"{rep.window_dates[0]} to {rep.window_dates[1]}, 4 stores x 40 SKUs. "
                  "Lower-right is better")
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "p3_01_tradeoff_curve.png")


def category_comparison(rep: EvalReport, out_dir: Path) -> Path:
    """Waste % by category: baseline vs each challenger at matched availability."""
    runs = [p if p == rep.baseline else f"{p}@matched" for p in _shown_policies(rep)
            if p == rep.baseline or p in rep.headline["challengers"]]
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


def ablation_chart(rep: EvalReport, out_dir: Path) -> Path:
    """Waste at the same fill rate as gut feel: the baseline, then each idea stacked on."""
    chs = rep.headline["challengers"]
    base = rep.headline["baseline_kpis"]
    rows = [(rep.baseline, POLICY_LABEL[rep.baseline], base["waste_pct"], None)]
    if "p1" in chs:
        rows.append(("p1", POLICY_LABEL["p1"], chs["p1"]["kpis"]["waste_pct"], None))
    for _, r in rep.ablation.iterrows():
        rows.append((r["policy"], r["step"], r["waste_pct"], r["step_waste_change_pct"]))

    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 1.6))
    y = np.arange(len(rows))
    vals = [r[2] for r in rows]
    vmax = max(vals)
    ax.barh(y, vals, height=0.66, color=[POLICY_COLOR.get(r[0], SERIES[7]) for r in rows],
            edgecolor="white", linewidth=2)
    for yy, (_, _, v, step) in zip(y, rows, strict=True):
        text = f"{v:.1f}%"
        if step is not None and not np.isnan(step):
            text += f"   ({step:+.0f}% vs step above)"
        ax.text(v + vmax * 0.012, yy, text, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, [r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, vmax * 1.45)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Waste (% of stock expired or damaged)")
    total = 100 * (1 - vals[-1] / vals[0])
    ax.set_title(f"Each idea removes more waste: {total:.0f}% less than gut feel", pad=22)
    _subtitle(ax, f"Every bar is tuned to the same fill rate as gut feel "
                  f"({base['fill_rate_pct']:.1f}% of demand served), test window "
                  f"{rep.window_dates[0]} to {rep.window_dates[1]}")
    return _save(fig, out_dir, "p5_01_ablation.png")


SEED_ROWS = ("p0", "p1", "p3", "p3cr", "p4", "p5")   # same steps as the ablation chart


def seeds_chart(df, out_dir: Path, published_seed: int = 42) -> Path:
    """Waste at gut feel's fill rate, one dot per independently generated world."""
    _style()
    rows = [p for p in SEED_ROWS if p in set(df["policy"])]
    seeds = sorted(df["seed"].unique())
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 1.9))
    vmax = df["waste_pct"].max()
    for i, pol in enumerate(rows):
        d = df[(df["policy"] == pol)].dropna(subset=["waste_pct"])
        color = POLICY_COLOR.get(pol, SERIES[7])
        jitter = np.linspace(-0.12, 0.12, len(d)) if len(d) > 1 else np.zeros(1)
        ax.scatter(d["waste_pct"], i + jitter, s=46, color=color, edgecolor="white",
                   linewidth=1.2, zorder=3)
        pub = d[d["seed"] == published_seed]
        if not pub.empty:
            j = jitter[list(d["seed"]).index(published_seed)]
            ax.scatter(pub["waste_pct"], [i + j], s=150, facecolor="none", edgecolor=TEXT,
                       linewidth=1.2, zorder=4)
        m, sd = d["waste_pct"].mean(), d["waste_pct"].std(ddof=1)
        ax.plot([m, m], [i - 0.3, i + 0.3], color=TEXT, lw=2, zorder=2)
        text = f"{m:.2f}% ± {sd:.2f}"
        if pol != "p0":
            vs = d["waste_vs_p0_pct"]
            text += f"   ({vs.mean():+.0f}% vs gut feel, range {vs.min():+.0f} to {vs.max():+.0f})"
        ax.text(d["waste_pct"].max() + vmax * 0.05, i, text, va="center", fontsize=8.5,
                color=TEXT)
    ax.set_yticks(range(len(rows)), [POLICY_LABEL[p] for p in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, vmax * 1.75)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Waste (% of stock expired or damaged), at gut feel's fill rate")
    ax.set_title(f"Not a lucky seed: the same ranking in {len(seeds)} independent worlds", pad=22)
    _subtitle(ax, "Each dot is one simulated year with its own demand, weather and promos; "
                  "bar = mean, ring = the published run (seed 42)")
    return _save(fig, out_dir, "p7_01_seeds.png")


def make_eval_figures(rep: EvalReport, out_dir: Path) -> list[Path]:
    _style()
    paths = []
    if not rep.curves.empty:
        paths.append(tradeoff_curve(rep, out_dir))
    if rep.headline.get("challengers"):
        paths.append(category_comparison(rep, out_dir))
    if not rep.ablation.empty:
        paths.append(ablation_chart(rep, out_dir))
    return paths
