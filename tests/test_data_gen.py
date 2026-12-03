import numpy as np
import pandas as pd

from perishable_save.config import load_config
from perishable_save.data_gen import generate_world
from perishable_save.data_gen.demand import festival_multiplier, hour_shares


def test_shapes_and_nonnegative(world, cfg):
    S, K, D = world.shape
    assert (S, K, D) == (len(cfg.stores), len(cfg.skus), cfg.n_days)
    assert world.true_demand.shape == (S, K, D, 24)
    assert (world.true_demand >= 0).all()
    assert (world.mu >= 0).all()


def test_deterministic_given_seed(cfg, world):
    again = generate_world(cfg)
    assert np.array_equal(again.true_demand, world.true_demand)


def test_different_seed_changes_data(cfg, world):
    other = generate_world(cfg.model_copy(update={"seed": cfg.seed + 1}))
    assert not np.array_equal(other.true_demand, world.true_demand)


def test_hour_shares_sum_to_one(cfg):
    shares = hour_shares(cfg)
    assert np.allclose(shares.sum(axis=-1), 1.0)


def test_diwali_lifts_paneer():
    cfg = load_config()
    dates = pd.date_range(cfg.start_date, periods=cfg.n_days)
    fest = festival_multiplier(cfg, dates)
    k = [s.id for s in cfg.skus].index("SKU-004")
    diwali = dates.get_loc(pd.Timestamp("2025-10-20"))
    assert fest[k, diwali] > 1.5


def test_tech_park_quiet_on_sunday():
    cfg = load_config()
    w = generate_world(cfg)
    s = [st.id for st in cfg.stores].index("DS-02")
    daily = w.true_demand[s].sum(axis=(0, 2))
    dow = w.calendar.dates.day_of_week
    assert daily[dow == 6].mean() < 0.7 * daily[dow == 1].mean()
