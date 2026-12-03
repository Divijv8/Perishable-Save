import numpy as np

from perishable_save.sim.inventory import age_one_day, pick, round_orders, sell


def test_pick_fefo_takes_oldest_first():
    inv = np.array([[3, 5, 2]])
    take = pick(inv, np.array([6]), oldest_first=True)
    assert take.tolist() == [[3, 3, 0]]


def test_pick_lefo_takes_freshest_first():
    inv = np.array([[3, 5, 2]])
    take = pick(inv, np.array([6]), oldest_first=False)
    assert take.tolist() == [[0, 4, 2]]


def test_pick_caps_at_on_hand():
    inv = np.array([[1, 1, 1]])
    assert pick(inv, np.array([10])).sum() == 3


def test_sell_never_negative_and_never_exceeds_demand():
    rng = np.random.default_rng(0)
    inv = rng.integers(0, 10, size=(50, 6))
    start = inv.sum(axis=1).copy()
    demand = rng.integers(0, 40, size=50)
    sold = sell(inv, demand, np.full(50, 0.7), rng)
    assert (inv >= 0).all()
    assert (sold <= demand).all()
    assert (sold <= start).all()
    assert (start - inv.sum(axis=1) == sold).all()
    # Whenever demand was not fully served, the shelf must be empty.
    assert ((sold == demand) | (inv.sum(axis=1) == 0)).all()


def test_age_one_day_expires_bucket_zero_and_shifts():
    inv = np.array([[4, 2, 7]])
    expired = age_one_day(inv)
    assert expired.tolist() == [4]
    assert inv.tolist() == [[2, 7, 0]]


def test_round_orders_case_pack_and_moq():
    raw = np.array([0.0, 0.2, 11.0, 13.0, -5.0, np.nan])
    case = np.array([6, 6, 6, 6, 6, 6])
    moq = np.array([12, 12, 12, 12, 12, 12])
    assert round_orders(raw, case, moq).tolist() == [0, 12, 12, 18, 0, 0]
