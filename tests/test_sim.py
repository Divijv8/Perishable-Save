import numpy as np

from perishable_save.policy import make_policy
from perishable_save.sim import kpi_summary, simulate
from perishable_save.sim.outputs import (
    orders_frame,
    receipts_frame,
    sales_hourly_frame,
    waste_log_frame,
)


def test_inventory_is_conserved(result):
    """Initial stock + receipts == sold + expired + damaged + final stock, per pair."""
    lhs = result.initial_on_hand + result.received.sum(axis=1)
    rhs = (
        result.sold.sum(axis=(1, 2))
        + result.expired.sum(axis=1)
        + result.damaged.sum(axis=1)
        + result.final_on_hand
    )
    assert np.array_equal(lhs, rhs)


def test_sales_never_exceed_true_demand(result):
    assert (result.base_sold <= result.true_demand).all()


def test_sales_censored_only_when_shelf_empty(result):
    short = result.base_sold < result.true_demand
    assert (result.on_hand_end[short] == 0).all()


def test_no_negative_stock(result):
    assert (result.on_hand_end >= 0).all()
    assert (result.final_on_hand >= 0).all()


def test_batches_never_fresher_than_shelf_life(result):
    shelf = result.pairs["shelf_life_days"].to_numpy()[:, None]
    assert (result.rem_at_receipt <= shelf).all()


def test_orders_respect_case_pack_and_moq(result):
    case = result.pairs["case_pack"].to_numpy()[:, None]
    moq = result.pairs["moq"].to_numpy()[:, None]
    q = result.ordered
    placed = q > 0
    assert ((q % case)[placed] == 0).all()
    assert (q >= np.where(placed, moq, 0)).all()


def test_simulation_is_deterministic(cfg, world, result):
    again = simulate(world, make_policy("p0", cfg))
    assert np.array_equal(again.sold, result.sold)
    assert np.array_equal(again.expired, result.expired)


def test_p0_both_wastes_and_stocks_out(result):
    o = kpi_summary(result)["overall"]
    assert o["waste_pct"] > 1
    assert o["stockout_hours"] > 0
    assert 50 < o["fill_rate_pct"] <= 100


def test_output_frames(result):
    sales = sales_hourly_frame(result)
    P, D, _ = result.sold.shape
    assert len(sales) == P * D * 24
    assert sales["units_sold"].sum() == result.sold.sum()
    assert (sales["stockout_flag"] == (sales["on_hand_end"] == 0)).all()
    rec = receipts_frame(result)
    assert rec["qty_received"].sum() == result.received.sum()
    assert (rec["expiry_date"] >= rec["received_at"].dt.normalize()).all()
    assert orders_frame(result)["qty_ordered"].sum() == result.ordered.sum()
    w = waste_log_frame(result)
    assert w["units_expired"].sum() == result.expired.sum()
