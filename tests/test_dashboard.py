"""Phase 6: dashboard data layer + every page renders without errors."""

import numpy as np
import pandas as pd
import pytest

from perishable_save.dashboard import data
from perishable_save.dashboard.charts import ablation, on_hand, stock_by_age, tradeoff
from perishable_save.sim.metrics import window_kpis

ROOT = data.PROJECT_ROOT


# ---------------------------------------------------------------- data layer
def test_closing_stock_by_age_matches_shelf(result):
    """The daily freshness snapshot is the same stock the hourly log ends the day with."""
    assert np.array_equal(result.stock_by_age.sum(axis=2), result.on_hand_end[:, :, 23])


def test_pair_frames_are_consistent(result):
    p = data.pair_index(result.pairs, "DS-01", "SKU-001")
    hourly = data.hourly_frame(result, p, 10, 17)
    daily = data.daily_frame(result, p, 10, 17)
    age = data.age_frame(result, p, 10, 17)
    assert len(hourly) == 7 * 24 and len(daily) == 7
    assert hourly["sold"].sum() == daily["sold"].sum()
    assert (hourly["empty"] == (hourly["on_hand"] == 0)).all()
    assert daily["empty_hours"].sum() == hourly["empty"].sum()
    assert age.groupby("date")["units"].sum().tolist() == \
        hourly["on_hand"].to_numpy().reshape(7, 24)[:, -1].tolist()
    with pytest.raises(KeyError):
        data.pair_index(result.pairs, "DS-99", "SKU-001")


def test_waste_tables_add_up(result):
    k = window_kpis(result, 0, 60)
    per_pair = data.waste_by_pair(result, 0, 60)
    assert per_pair["expired"].sum() == k["units_expired"]
    assert per_pair["damaged"].sum() == k["units_damaged"]
    assert per_pair["write_off_inr"].is_monotonic_decreasing
    cats = data.waste_by(result, "category", 0, 60)
    assert cats["units_expired"].sum() == k["units_expired"]


def test_scenario_world_changes_only_a_copy(world):
    sc = data.Scenario(lead_extra_days=1, fefo=0.5)
    w2 = data.scenario_world(world, sc)
    assert (w2.skus["lead_time_days"] == world.skus["lead_time_days"] + 1).all()
    assert (w2.stores["fefo_compliance"] == 0.5).all()
    assert (world.stores["fefo_compliance"] != 0.5).any()       # original untouched
    assert w2.true_demand is world.true_demand                  # same demand, no copy


def test_app_results_roundtrip(tmp_path):
    out = data.export_app_data(src=data.APP_DATA, dst=tmp_path)
    names = {p.name for p in out}
    assert set(data.RESULT_FILES) <= names <= set(data.RESULT_FILES + data.OPTIONAL_FILES)
    res = data.load_results(tmp_path)
    assert res.headline["baseline"] == "p0"
    assert {"p0", "p1", "p5"} <= set(res.curves["policy"])
    assert data.matched_params(res.headline, "p5").keys() == {"stockout_penalty"}
    assert data.matched_params(res.headline, "nope") == {}
    with pytest.raises(FileNotFoundError):
        data.export_app_data(src=tmp_path / "missing", dst=tmp_path / "x")


def test_charts_build(result):
    res = data.load_results(data.APP_DATA)
    assert len(tradeoff(res.curves, res.headline, ["p0", "p1", "p5"]).data) == 4  # + ring
    assert len(ablation(res.ablation, res.headline).data[0].y) == len(res.ablation) + 2
    p = data.pair_index(result.pairs, "DS-02", "SKU-010")
    fig = on_hand({"p0": data.hourly_frame(result, p, 0, 7)})
    assert any(t.name == "Shelf empty" for t in fig.data)
    assert len(stock_by_age(data.age_frame(result, p, 0, 7)).data) == len(data.AGE_BANDS)


# ---------------------------------------------------------------- the app itself
@pytest.mark.app
@pytest.mark.parametrize("view", ["tonight", "overview", "explorer", "waste", "playground"])
def test_page_renders(view):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]
    if view == "overview":
        assert at.metric[0].value.startswith("-")


# ---------------------------------------------------------------- the store-facing order desk
@pytest.fixture(scope="module")
def desk():
    from perishable_save.dashboard.orders import build_order_desk

    w = data.build_world()
    return build_order_desk(w, **data.matched_params(data.load_results().headline, "p5"))


@pytest.mark.app
def test_order_desk_reproduces_p5(desk):
    """The recorded run is the evaluated P5 run, not a lookalike."""
    from perishable_save.eval.backtest import eval_window

    start, end = eval_window(desk.world.cfg, desk.world)
    k = window_kpis(desk.result, start, end)
    p5 = data.load_results().headline["challengers"]["p5"]["kpis"]
    assert k["waste_pct"] == p5["waste_pct"] and k["fill_rate_pct"] == p5["fill_rate_pct"]
    assert desk.nights[0] == start - 1
    plan = desk.plans[desk.nights[0]]
    assert {"median", "target", "on_hand", "expire_before", "cap", "uncapped", "rounded_down",
            "inventory", "on_the_way", "week_sales", "gut_feel", "markdown"} <= plan.keys()


@pytest.mark.app
def test_order_sheet_matches_what_was_ordered(desk):
    from perishable_save.dashboard import orders

    day = desk.nights[8]
    sheet = orders.order_sheet(desk, day, "DS-01")
    assert len(sheet) == len(desk.world.skus)
    p = np.flatnonzero((desk.result.pairs["store_id"] == "DS-01").to_numpy())
    assert sheet["order_units"].sum() == desk.result.ordered[p, day].sum()
    assert (sheet["order_cases"] * sheet["case_pack"] >= sheet["order_units"]).all()
    assert (sheet["order_units"] % sheet["case_pack"] == 0).all()
    assert (sheet["arrives"] > desk.date(day)).all()
    skipped = sheet[sheet["order_units"] == 0]
    assert (skipped["note"] != "").all()                     # every skip says why

    csv = orders.supplier_csv(sheet, "DS-01", desk.date(day)).decode().splitlines()
    assert csv[0].startswith("store,order_date,supplier,sku")
    assert len(csv) - 1 == (sheet["order_units"] > 0).sum()


@pytest.mark.app
def test_markdowns_and_recap(desk):
    from perishable_save.dashboard import orders

    day = desk.nights[8]
    md = orders.markdown_list(desk, day, "DS-01")
    assert (md["discount"] > 0).all() and (md["units"] > 0).all()
    assert (md["price_marked_down"] < md["price_now"]).all()
    recap = orders.day_recap(desk, day, "DS-01")
    assert recap["empty_hours"].between(0, 24).all()
    assert recap["binned"].sum() == (desk.result.expired[:, day] + desk.result.damaged[:, day])[
        (desk.result.pairs["store_id"] == "DS-01").to_numpy()].sum()


@pytest.mark.app
def test_shipped_app_files_match_a_fresh_build(desk, tmp_path):
    """app/data/order_desk.npz and forecaster.pkl are what the code builds today."""
    from perishable_save.dashboard import orders
    from perishable_save.forecast import get_forecaster

    shipped = orders.load_order_desk(desk.world, data.APP_DATA / data.ORDER_DESK_FILE)
    again = orders.load_order_desk(desk.world, desk.save(tmp_path / "desk.npz"))
    assert shipped.nights == desk.nights == again.nights
    for day in (desk.nights[0], desk.nights[8], desk.nights[-1]):
        for other in (shipped, again):
            pd.testing.assert_frame_equal(orders.order_sheet(other, day, "DS-02"),
                                          orders.order_sheet(desk, day, "DS-02"))
            pd.testing.assert_frame_equal(orders.markdown_list(other, day, "DS-02"),
                                          orders.markdown_list(desk, day, "DS-02"))
            pd.testing.assert_frame_equal(orders.day_recap(other, day, "DS-02"),
                                          orders.day_recap(desk, day, "DS-02"))

    trained = get_forecaster(desk.world, "recovered")
    w2 = data.build_world()
    loaded = data.load_forecaster(w2)
    assert loaded is not None and get_forecaster(w2, "recovered") is loaded
    hist = desk.result.sold.sum(axis=-1).astype(float)
    day = desk.nights[8]
    assert np.allclose(loaded.quantile_grid(hist, day), trained.quantile_grid(hist, day))
    assert data.load_forecaster(w2, tmp_path) is None            # missing file -> train instead
