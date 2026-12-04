"""Interactive Plotly charts for the dashboard.

Same visual system as the static report figures: colour follows the policy,
recessive grid, text in text inks, hover on every mark. Line charts show at
most three policies (P0, P1, best) because orange / blue / teal is the only
trio that passes the colour-vision checks on every pair.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from perishable_save.dashboard.data import AGE_BANDS
from perishable_save.reports.eval_figures import PARAM_FMT, POLICY_COLOR, POLICY_LABEL
from perishable_save.reports.figures import (
    CATEGORY_LABEL,
    GRID,
    SERIES,
    STOCKOUT_FILL,
    TEXT,
    TEXT_2,
)

SHORT_LABEL = {
    "p0": "P0 gut feel",
    "p1": "P1 moving average",
    "p2": "P2 newsvendor (raw sales)",
    "p3": "P3 newsvendor",
    "p3cr": "P3 + critical ratio",
    "p4": "P4 shelf-life aware",
    "p5": "P5 + markdowns",
}
# Short enough to leave room for the bars on a phone.
ABLATION_LABEL = {"p3": "P3 newsvendor", "p3cr": "+ critical ratio",
                  "p4": "+ shelf-life aware", "p5": "+ markdowns (P5)"}
# Ordinal blue ramp (validated, light end >= 2:1 on white): stale -> fresh.
AGE_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"


def color(policy: str) -> str:
    return POLICY_COLOR.get(policy, SERIES[7])


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        template="none",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": FONT, "size": 13, "color": TEXT},
        margin={"l": 10, "r": 10, "t": 40 if legend else 16, "b": 10},
        hoverlabel={"bgcolor": "white", "bordercolor": GRID, "font": {"color": TEXT}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0,
                "font": {"size": 12, "color": TEXT}},
        showlegend=legend,
        barcornerradius=4,
    )
    axis = {"gridcolor": GRID, "zeroline": False, "linecolor": GRID, "ticks": "",
            "tickfont": {"color": TEXT_2}, "title": {"font": {"color": TEXT_2, "size": 12}},
            "automargin": True}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
def tradeoff(curves: pd.DataFrame, headline: dict, policies: list[str]) -> go.Figure:
    fig = go.Figure()
    for pol in policies:
        c = curves[curves["policy"] == pol].sort_values("value")
        if c.empty:
            continue
        fmt = PARAM_FMT.get(c["param"].iloc[0], lambda v: f"{v:g}")
        fig.add_trace(go.Scatter(
            x=c["fill_rate_pct"], y=c["waste_pct"], mode="lines+markers",
            name=SHORT_LABEL.get(pol, pol),
            line={"color": color(pol), "width": 2}, marker={"size": 9, "color": color(pol),
                                                           "line": {"color": "white", "width": 2}},
            customdata=[fmt(v) for v in c["value"]],
            hovertemplate=("<b>%{y:.2f}% waste</b> at %{x:.2f}% fill<br>"
                           f"{SHORT_LABEL.get(pol, pol)}, setting %{{customdata}}<extra></extra>"),
        ))
    base = headline["baseline_kpis"]
    fig.add_trace(go.Scatter(
        x=[base["fill_rate_pct"]], y=[base["waste_pct"]], mode="markers+text",
        marker={"size": 20, "color": "rgba(0,0,0,0)", "line": {"color": TEXT, "width": 1.5}},
        text=["Today"], textposition="top left", textfont={"color": TEXT, "size": 12},
        hoverinfo="skip", showlegend=False))
    fig.update_xaxes(title_text="Fill rate (% of true demand served)", ticksuffix="%")
    fig.update_yaxes(title_text="Waste (% of stock binned)", ticksuffix="%", rangemode="tozero")
    return style(fig, 440)


def ablation(abl: pd.DataFrame, headline: dict) -> go.Figure:
    chs = headline.get("challengers", {})
    base = headline["baseline_kpis"]
    rows = [("p0", "P0 gut feel", base["waste_pct"], None)]
    if "p1" in chs:
        rows.append(("p1", "P1 moving average", chs["p1"]["kpis"]["waste_pct"], None))
    for _, r in abl.iterrows():
        rows.append((r["policy"], ABLATION_LABEL.get(r["policy"], r["step"]), r["waste_pct"],
                     r["step_waste_change_pct"]))
    labels = [r[1] for r in rows]
    vals = [r[2] for r in rows]
    text = [f"{v:.1f}%" + ("" if s is None or pd.isna(s) else f"  ({s:+.0f}%)")
            for _, _, v, s in rows]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker={"color": [color(r[0]) for r in rows]},
        text=text, textposition="outside", textfont={"color": TEXT, "size": 12},
        cliponaxis=False,
        hovertemplate="<b>%{x:.2f}% waste</b><br>%{y}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="Waste, same fill rate", ticksuffix="%",
                     range=[0, max(vals) * 1.35])
    return style(fig, 60 * len(rows) + 80, legend=False)


# ----------------------------------------------------------------------------
# Store x SKU explorer
# ----------------------------------------------------------------------------
def on_hand(hourly: dict[str, pd.DataFrame]) -> go.Figure:
    """One panel per policy: stock on the shelf, empty-shelf hours shaded."""
    n = len(hourly)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    ymax = max(float(df["on_hand"].max()) for df in hourly.values()) * 1.05 or 1.0
    for i, (pol, df) in enumerate(hourly.items(), start=1):
        empty = df[df["empty"]]
        fig.add_trace(go.Bar(
            x=empty["time"], y=[ymax] * len(empty), width=3_600_000,
            marker={"color": STOCKOUT_FILL, "line": {"width": 0}}, name="Shelf empty",
            legendgroup="empty", showlegend=i == 1,
            hovertemplate="<b>Shelf empty</b><br>%{x|%a %d %b, %H:00}<extra></extra>",
        ), row=i, col=1)
        fig.add_trace(go.Scatter(
            x=df["time"], y=df["on_hand"], mode="lines", line_shape="hv",
            line={"color": color(pol), "width": 2}, name=SHORT_LABEL.get(pol, pol),
            customdata=df[["sold", "demand"]].to_numpy(),
            hovertemplate=("<b>%{y} on the shelf</b><br>%{x|%a %d %b, %H:00}<br>"
                           "sold %{customdata[0]} of %{customdata[1]} wanted<extra></extra>"),
        ), row=i, col=1)
        # The panel is named on its own axis (units on the shelf).
        fig.update_yaxes(range=[0, ymax], title_text=SHORT_LABEL.get(pol, pol), row=i, col=1)
    fig.update_layout(bargap=0)
    return style(fig, 180 * n + 70)


def daily_waste(daily: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for pol, df in daily.items():
        fig.add_trace(go.Bar(
            x=df["date"], y=df["expired"] + df["damaged"], name=SHORT_LABEL.get(pol, pol),
            marker={"color": color(pol)},
            customdata=df[["expired", "damaged", "marked_down"]].to_numpy(),
            hovertemplate=("<b>%{y} binned</b> (%{customdata[0]} expired, "
                           "%{customdata[1]} damaged)<br>%{x|%a %d %b}"
                           "<br>%{customdata[2]} sold on markdown<extra></extra>"),
        ))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.1)
    fig.update_yaxes(title_text="units binned per day", rangemode="tozero")
    return style(fig, 300)


def stock_by_age(age: pd.DataFrame) -> go.Figure:
    """Closing stock by days left: stale stock (light) at the bottom, fresh on top."""
    fig = go.Figure()
    for (label, _, _), c in zip(AGE_BANDS, AGE_COLORS, strict=True):
        d = age[age["band"] == label]
        fig.add_trace(go.Bar(
            x=d["date"], y=d["units"], name=label,
            marker={"color": c, "line": {"color": "white", "width": 1}},
            hovertemplate=f"<b>%{{y}} units</b> with {label.lower()}<br>"
                          "%{x|%a %d %b}, closing time<extra></extra>",
        ))
    fig.update_layout(barmode="stack", bargap=0.15)
    fig.update_yaxes(title_text="units on the shelf at closing", rangemode="tozero")
    return style(fig, 320)


# ----------------------------------------------------------------------------
# Waste breakdown
# ----------------------------------------------------------------------------
def grouped_waste(frames: dict[str, pd.DataFrame], column: str,
                  labels: dict | None = None) -> go.Figure:
    """Waste % per group (category / store), one bar colour per policy."""
    fig = go.Figure()
    order = None
    for pol, df in frames.items():
        df = df.copy()
        if order is None:
            order = list(df.sort_values("waste_pct", ascending=False)[column])
        df = df.set_index(column).loc[order].reset_index()
        names = [(labels or {}).get(v, v) for v in df[column]]
        fig.add_trace(go.Bar(
            x=df["waste_pct"], y=names, orientation="h", name=SHORT_LABEL.get(pol, pol),
            marker={"color": color(pol)},
            text=[f"{v:.1f}%" for v in df["waste_pct"]], textposition="outside",
            textfont={"size": 11, "color": TEXT}, cliponaxis=False,
            customdata=df[["waste_value_inr", "fill_rate_pct"]].to_numpy(),
            hovertemplate=("<b>%{x:.1f}% waste</b>, Rs %{customdata[0]:,.0f} written off"
                           "<br>%{y}, fill %{customdata[1]:.1f}%<extra>"
                           f"{SHORT_LABEL.get(pol, pol)}</extra>"),
        ))
    xmax = max(float(df["waste_pct"].max()) for df in frames.values())
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="Waste (% of stock binned)", ticksuffix="%",
                     range=[0, xmax * 1.25])
    n = len(next(iter(frames.values())))
    return style(fig, max(260, 34 * n * len(frames) + 90))


def category_labels() -> dict[str, str]:
    return dict(CATEGORY_LABEL)


def policy_label(p: str) -> str:
    return POLICY_LABEL.get(p, p)
