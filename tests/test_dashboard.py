"""Phase 6: dashboard data layer + every page renders without errors."""

import numpy as np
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
    assert {p.name for p in out} == set(data.RESULT_FILES)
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
@pytest.mark.parametrize("view", ["overview", "explorer", "waste", "playground"])
def test_page_renders(view):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=600).run()
    assert not at.exception, [e.value for e in at.exception]
    if view == "overview":
        assert at.metric[0].value.startswith("-")
