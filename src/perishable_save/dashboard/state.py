"""Streamlit caches around the data layer: everything expensive happens once per server."""

from __future__ import annotations

import streamlit as st

from perishable_save.dashboard import data
from perishable_save.eval.backtest import eval_window


@st.cache_data(show_spinner=False)
def results() -> data.Results:
    return data.load_results()


@st.cache_resource(show_spinner="Building the synthetic world (4 stores x 40 SKUs x 1 year)...")
def world():
    return data.build_world()


@st.cache_resource(show_spinner="Loading the demand forecaster...")
def forecaster():
    from perishable_save.forecast import get_forecaster

    # Shipped in app/data; train here only if that file is missing or won't load.
    return data.load_forecaster(world()) or get_forecaster(world(), "recovered")


def window() -> tuple[int, int]:
    w = world()
    return eval_window(w.cfg, w)


@st.cache_resource(show_spinner="Simulating a year of orders...", max_entries=8)
def matched_run(name: str):
    """A policy replayed exactly as evaluated (live from 1 Nov, fill matched to P0)."""
    if name in ("p3", "p4", "p5"):
        forecaster()           # train under its own spinner first
    return data.run_matched(world(), name, results().headline)


@st.cache_data(show_spinner="Running P0, P1 and P5 under your scenario...", max_entries=32)
def scenario(lead_extra_days: int, fefo: float | None, markdown_depth: float,
             p1_service_level: float, p5_penalty: float):
    sc = data.Scenario(lead_extra_days, fefo, markdown_depth, p1_service_level, p5_penalty)
    runs = data.run_scenario(world(), forecaster(), sc)
    return data.scenario_table(runs)


@st.cache_resource(show_spinner="Loading tonight's orders...")
def order_desk():
    """P5's nightly working at the evaluated setting: shipped in app/data, else replayed."""
    from perishable_save.dashboard.orders import build_order_desk, load_order_desk

    path = data.APP_DATA / data.ORDER_DESK_FILE
    if path.exists():
        return load_order_desk(world(), path)
    forecaster()
    return build_order_desk(world(), **data.matched_params(results().headline, "p5"))


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def rupees(v: float) -> str:
    """Indian-style short money: Rs 4.3 L, Rs 98k."""
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.1f} L"
    if a >= 1e3:
        return f"{sign}₹{a / 1e3:.0f}k"
    return f"{sign}₹{a:.0f}"
