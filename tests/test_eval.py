import numpy as np
import pandas as pd
import pytest

from perishable_save.config import EvalParams, Sweep
from perishable_save.eval import eval_window, evaluate, interp_at_fill, sweep
from perishable_save.policy import MovingAveragePolicy, OrderState, make_policy
from perishable_save.sim import kpi_summary
from perishable_save.sim.metrics import on_hand_at_day_start, window_kpis


# ---------------------------------------------------------------- P1 policy
def _state(sales, on_hand=0, on_order=0, lead=1):
    P = sales.shape[0]
    inv = np.zeros((P, 3), dtype=int)
    inv[:, 0] = on_hand
    pipe = np.zeros((P, 2), dtype=int)
    pipe[:, 0] = on_order
    return OrderState(day=sales.shape[1] - 1, dates=pd.DatetimeIndex([]), pairs=pd.DataFrame(),
                      sales_hist=sales, stockout_hours_hist=np.zeros_like(sales),
                      inventory=inv, pipeline=pipe, lead_time=np.full(P, lead), receipt_hour=0)


def test_p1_flat_demand_orders_mean_times_lead():
    sales = np.full((1, 7), 10)
    q = MovingAveragePolicy(window_days=7, service_level=0.95).order(_state(sales, lead=2))
    assert q[0] == pytest.approx(20.0)        # sigma = 0 -> no safety stock


def test_p1_higher_service_level_orders_more():
    rng = np.random.default_rng(0)
    sales = rng.poisson(20, size=(5, 14))
    lo = MovingAveragePolicy(service_level=0.7).order(_state(sales))
    hi = MovingAveragePolicy(service_level=0.99).order(_state(sales))
    assert (hi >= lo).all() and (hi > lo).any()


def test_p1_subtracts_inventory_position():
    sales = np.full((1, 7), 10)
    q = MovingAveragePolicy().order(_state(sales, on_hand=4, on_order=3))
    assert q[0] == pytest.approx(3.0)
    assert MovingAveragePolicy().order(_state(sales, on_hand=50))[0] == 0


def test_make_policy_overrides(cfg):
    assert make_policy("p1", cfg, service_level=0.8).service_level == 0.8
    assert make_policy("p0", cfg, buffer=0.1).buffer == 0.1
    with pytest.raises(ValueError):
        make_policy("nope", cfg)


# ---------------------------------------------------------------- metrics
def test_full_window_matches_summary(result):
    assert window_kpis(result) == kpi_summary(result)["overall"]


def test_windows_add_up(result):
    _, D = result.received.shape
    a, b = window_kpis(result, 0, 30), window_kpis(result, 30, D)
    full = window_kpis(result)
    for k in ("units_sold", "true_demand", "units_expired", "units_damaged", "stockout_hours"):
        assert a[k] + b[k] == full[k]


def test_on_hand_at_day_start_is_consistent(result):
    """Stock at the start of day d+1 = start of day d + received - sold - waste on day d."""
    for d in (0, 10, 40):
        start = on_hand_at_day_start(result, d)
        nxt = on_hand_at_day_start(result, d + 1)
        flow = (result.received[:, d] - result.sold[:, d].sum(axis=1)
                - result.expired[:, d] - result.damaged[:, d])
        assert np.array_equal(start + flow, nxt)


# ---------------------------------------------------------------- harness
def test_interp_at_fill():
    c = pd.DataFrame({"fill_rate_pct": [90, 95, 99], "waste_pct": [2, 4, 10],
                      "value": [0.5, 0.9, 0.99]})
    assert interp_at_fill(c, 97, "waste_pct") == pytest.approx(7.0)
    assert np.isnan(interp_at_fill(c, 80, "waste_pct"))


@pytest.fixture(scope="module")
def eval_cfg(cfg):
    return cfg.model_copy(update={"eval": EvalParams(
        test_start="2025-02-01",
        sweeps={"p0": Sweep(param="buffer", values=[0.0, 0.6, 1.2]),
                "p1": Sweep(param="service_level", values=[0.5, 0.9, 0.99])},
    )})


def test_eval_window(eval_cfg, world):
    start, end = eval_window(eval_cfg, world)
    assert world.calendar.dates[start] == pd.Timestamp("2025-02-01")
    assert end == world.shape[2]


def test_sweep_more_safety_means_more_fill_and_waste(eval_cfg, world):
    w = eval_window(eval_cfg, world)
    s = sweep(world, "p1", "service_level", [0.5, 0.99], w)
    assert s["fill_rate_pct"].iloc[1] > s["fill_rate_pct"].iloc[0]
    assert s["waste_pct"].iloc[1] > s["waste_pct"].iloc[0]


def test_evaluate_matches_fill_rate(eval_cfg, world):
    rep = evaluate(eval_cfg, world, ["p0", "p1"], progress=False)
    assert set(rep.table["run"]) >= {"p0", "p1"}
    assert len(rep.curves) == 6
    base = rep.headline["baseline_kpis"]["fill_rate_pct"]
    ch = rep.headline["challengers"].get("p1")
    if ch is not None:  # baseline fill inside P1's swept range
        assert abs(ch["kpis"]["fill_rate_pct"] - base) < 0.3
        assert "p1@matched" in set(rep.table["run"])
