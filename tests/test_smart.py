"""Phase 5: per-SKU critical ratio, shelf projection, markdowns, P4 / P5."""

import numpy as np
import pandas as pd
import pytest

from perishable_save.config import EvalParams
from perishable_save.data_gen import generate_world
from perishable_save.eval.backtest import ablation_table, run_policy, score
from perishable_save.forecast.model import interp_grid
from perishable_save.policy import GutFeelPolicy, SwitchPolicy, make_policy
from perishable_save.policy.base import Policy
from perishable_save.policy.costs import critical_ratio
from perishable_save.policy.shelf import project_expiry
from perishable_save.sim import simulate
from perishable_save.sim.metrics import window_kpis


# ---------------------------------------------------------------- pure maths
def test_interp_grid_per_row_tau_matches_scalar():
    qs = (0.5, 0.8, 0.9)
    grid = np.array([[10.0, 16.0, 20.0], [1.0, 2.0, 3.0]])
    out = interp_grid(grid, qs, np.array([0.65, 0.9]))
    assert out == pytest.approx([13.0, 3.0])
    assert interp_grid(grid, qs, 0.65) == pytest.approx([13.0, 1.5])
    assert interp_grid(grid, qs, 0.1) == pytest.approx([10.0, 1.0])   # clipped to the grid


def _pairs(**cols):
    base = {"mrp": [28.0, 45.0], "unit_cost": [25.0, 30.0], "shelf_life_days": [2, 30],
            "freshness_at_receipt_lo": [0.6, 0.55], "freshness_at_receipt_hi": [0.9, 0.9]}
    return pd.DataFrame(base | cols)


def test_critical_ratio_milk_lean_onion_generous():
    pairs = _pairs()                     # 2-day milk vs 30-day onion
    tau = critical_ratio(pairs, protection=np.array([1.25, 2.25]), stockout_penalty=1.0)
    assert tau[0] < tau[1]
    assert ((tau >= 0.5) & (tau <= 0.99)).all()
    hi = critical_ratio(pairs, np.array([1.25, 2.25]), stockout_penalty=8.0)
    assert (hi >= tau).all()
    salv = critical_ratio(pairs, np.array([1.25, 2.25]), stockout_penalty=1.0, salvage_frac=0.5)
    assert (salv >= tau).all()


def test_project_expiry_fefo():
    inv = np.array([[10, 0, 4]])                  # 10 die tomorrow, 4 in three days
    pipe = np.array([[6, 0]])                     # 6 arrive tomorrow, 2 days of life
    proj = project_expiry(inv, pipe, mu_daily=np.array([4.0]), rem_new=np.array([2]),
                          lead=np.array([1]))
    # Day 1: oldest (10) first, sells 4 -> 6 expire. Day 2: pipeline (6) sells 4 -> 2 expire.
    assert proj.expiring[0, 1] == pytest.approx(6.0)
    assert proj.expiring[0, 2] == pytest.approx(2.0)
    assert proj.expiring[0, 3] == pytest.approx(0.0)
    assert proj.expire_before[0] == pytest.approx(6.0)       # lead 1 -> only day 1 counts
    assert proj.ahead[0] == pytest.approx(20.0)              # all of it lands before/with it


# ---------------------------------------------------------------- engine
class _AlwaysMarkdown(Policy):
    """P0 ordering, last-day stock always 40% off."""

    name = "md_test"

    def __init__(self, disc):
        self.inner = GutFeelPolicy()
        self.disc = disc

    def order(self, state):
        return self.inner.order(state)

    def markdown(self, day):
        return np.array([self.disc])


def test_markdowns_sell_extra_and_keep_books_balanced(cfg, world, result):
    res = simulate(world, _AlwaysMarkdown(0.4))
    assert res.induced_sold.sum() > 0
    assert res.markdown_units.sum() >= res.induced_sold.sum()
    assert res.markdown_value.sum() > 0
    lhs = res.initial_on_hand + res.received.sum(axis=1)
    rhs = (res.sold.sum(axis=(1, 2)) + res.expired.sum(axis=1) + res.damaged.sum(axis=1)
           + res.final_on_hand)
    assert np.array_equal(lhs, rhs)
    assert (res.base_sold <= res.true_demand).all()
    k, k0 = window_kpis(res), window_kpis(result)
    assert k["markdown_value_inr"] > 0 and k0["markdown_value_inr"] == 0
    assert k["units_expired"] < k0["units_expired"]


def test_zero_markdown_is_identical_to_none(world, result):
    res = simulate(world, _AlwaysMarkdown(0.0))
    assert np.array_equal(res.sold, result.sold)
    assert np.array_equal(res.expired, result.expired)


def test_switch_policy_delegates_markdown():
    sw = SwitchPolicy(GutFeelPolicy(), _AlwaysMarkdown(0.4), switch_day=5)
    assert sw.markdown(4) is None
    assert sw.markdown(5) == pytest.approx([0.4])


# ---------------------------------------------------------------- P4 / P5
@pytest.fixture(scope="module")
def fworld(cfg):
    c = cfg.model_copy(update={
        "n_days": 120,
        "eval": EvalParams(val_start="2025-03-15", test_start="2025-04-01"),
    })
    return generate_world(c)


@pytest.mark.parametrize("name", ["p3cr", "p4", "p5"])
def test_smart_policies_run_and_stay_sane(fworld, name):
    deploy = int(fworld.calendar.dates.searchsorted(pd.Timestamp("2025-04-01")))
    res = run_policy(fworld, name, deploy_day=deploy)
    k = score(res, (deploy, fworld.shape[2]))
    assert 85 < k["fill_rate_pct"] <= 100
    assert 0 <= k["waste_pct"] < 15
    assert np.isfinite(res.ordered_raw).all() and (res.ordered_raw >= 0).all()
    # Before go-live the store runs P0, so nothing is discounted.
    assert res.markdown_units[:, :deploy].sum() == 0
    if name == "p5":
        assert res.markdown_units[:, deploy:].sum() > 0
    else:
        assert res.markdown_units.sum() == 0


def test_p5_never_discounts_fresh_stock(fworld):
    pol = make_policy("p5", fworld.cfg, world=fworld)
    shelf = pol.shelf
    # Bucket b has b+1 days left; a 2-day SKU arriving with 2 days left is never marked down.
    two_day = shelf == 2
    assert two_day.any()
    assert (pol.md_template[two_day, 1] == 0).all()
    assert (pol.md_template[two_day, 0] > 0).all()


def test_ablation_table_steps():
    k = lambda w, g: {"waste_pct": w, "fill_rate_pct": 97.0, "stockout_hours_pct": 3.0,  # noqa: E731
                      "waste_value_inr": 1.0, "gross_profit_inr": g, "markdown_value_inr": 0.0}
    headline = {"challengers": {"p3": {"kpis": k(3.0, 100)}, "p4": {"kpis": k(2.4, 110)},
                                "p5": {"kpis": k(1.8, 105)}}}
    a = ablation_table(headline)
    assert list(a["policy"]) == ["p3", "p4", "p5"]
    assert a["step_waste_change_pct"].iloc[1] == pytest.approx(-20.0)
    assert a["waste_vs_p3_pct"].iloc[2] == pytest.approx(-40.0)
    assert a["step_profit_change_inr"].iloc[2] == -5
