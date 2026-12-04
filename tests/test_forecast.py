import numpy as np
import pytest

from perishable_save.config import EvalParams
from perishable_save.data_gen import generate_world
from perishable_save.demand import censored_days, recover_profile, score_recovery
from perishable_save.demand.recovery import _nb_conditional_mean
from perishable_save.eval.backtest import run_policy
from perishable_save.forecast import FEATURES, features_at, get_forecaster, p0_history
from perishable_save.forecast.features import protection_target
from perishable_save.forecast.train import recovery_report
from perishable_save.policy import GutFeelPolicy, SwitchPolicy, make_policy


# ---------------------------------------------------------------- recovery maths
def _uniform(P=1):
    return np.full((P, 24), 1 / 24)


def test_r1_rebuilds_half_day_stockout():
    sold = np.zeros((1, 1, 24), dtype=int)
    on_hand = np.full((1, 1, 24), 5)
    sold[0, 0, :12] = 1                      # 1/hour until noon...
    on_hand[0, 0, 11:] = 0                   # ...then the shelf is empty
    est = recover_profile(sold, on_hand, _uniform(), fallback=np.array([99.0]))
    # 11 clean hours sold 11 -> rate 24/day; censored hours keep at least what sold
    assert est[0, 0] == pytest.approx(24.0)


def test_r1_leaves_clean_days_alone():
    rng = np.random.default_rng(1)
    sold = rng.poisson(2, size=(3, 5, 24))
    on_hand = np.full((3, 5, 24), 10)
    est = recover_profile(sold, on_hand, _uniform(3), fallback=np.zeros(3))
    assert np.allclose(est, sold.sum(axis=-1))


def test_r1_all_day_stockout_uses_fallback():
    sold = np.zeros((1, 1, 24), dtype=int)
    on_hand = np.zeros((1, 1, 24), dtype=int)
    est = recover_profile(sold, on_hand, _uniform(), fallback=np.array([7.0]))
    assert est[0, 0] == pytest.approx(7.0)


def test_nb_conditional_mean():
    mu, r = np.array([10.0, 10.0]), np.array([5.0, 5.0])
    out = _nb_conditional_mean(mu, r, np.array([0.0, 25.0]))
    assert out[0] == pytest.approx(10.0, rel=1e-6)   # no censoring -> the mean
    assert out[1] >= 25.0                            # never below the observed floor


def test_score_recovery_raw_is_biased_low():
    true = np.array([[10, 20]])
    sales = np.array([[10, 12]])
    cens = np.array([[False, True]])
    rep = score_recovery(true, sales, {"perfect": true.astype(float)}, cens)
    raw = rep.set_index("method").loc["raw sales"]
    assert raw["bias_pct"] < 0
    assert rep.set_index("method").loc["perfect", "hidden_demand_recovered_pct"] == 100.0


# ---------------------------------------------------------------- small trained world
@pytest.fixture(scope="module")
def fworld(cfg):
    c = cfg.model_copy(update={
        "n_days": 120,
        "eval": EvalParams(val_start="2025-03-15", test_start="2025-04-01"),
    })
    return generate_world(c)


def test_features_and_target_shapes(fworld):
    tf = get_forecaster(fworld, "raw")
    h = p0_history(fworld)
    X, scale = features_at(h.sold.sum(axis=-1)[:, :41], 40, tf.ctx)
    assert X.shape == (160, len(FEATURES))
    assert (scale > 0).all()
    series = np.ones((160, 120))
    t = protection_target(series, 10, tf.ctx)
    assert np.allclose(t, tf.ctx.lead + tf.ctx.early_share)
    assert np.isnan(protection_target(series, 119, tf.ctx)).all()


def test_quantiles_monotone_and_ordered(fworld):
    tf = get_forecaster(fworld, "recovered")
    h = p0_history(fworld)
    series = tf.series(h.sold, h.on_hand_end)[:, :81]
    grid = tf.quantile_grid(series, 80)
    assert (np.diff(grid, axis=1) >= -1e-9).all()
    lo, hi = tf.order_up_to(series, 80, 0.6), tf.order_up_to(series, 80, 0.97)
    assert (hi >= lo - 1e-9).all() and (hi > lo).any()


def test_r1_beats_raw_sales_on_real_history(fworld):
    rep = recovery_report(fworld).set_index("method")
    assert rep.loc["R1 hourly profile", "mae_units"] < rep.loc["raw sales", "mae_units"]
    assert abs(rep.loc["R1 hourly profile", "bias_pct"]) < abs(rep.loc["raw sales", "bias_pct"])
    assert censored_days(p0_history(fworld).on_hand_end).any()


# ---------------------------------------------------------------- policies + rollout
def test_switch_policy_hands_over():
    class Const:
        def __init__(self, v):
            self.v, self.name = v, f"c{v}"

        def order(self, state):
            return np.full(2, self.v)

    sw = SwitchPolicy(Const(1.0), Const(2.0), switch_day=5)

    class S:
        day = 0
    S.day = 3
    assert sw.order(S)[0] == 1.0
    S.day = 4                                  # night before go-live: new policy orders
    assert sw.order(S)[0] == 2.0


def test_deployed_run_matches_p0_before_go_live(fworld):
    deploy = 90
    a = run_policy(fworld, "p3", deploy_day=deploy)
    b = p0_history(fworld)
    assert np.array_equal(a.sold[:, :deploy], b.sold[:, :deploy])
    assert not np.array_equal(a.ordered[:, deploy:], b.ordered[:, deploy:])


def test_trained_policies_order_sensibly(fworld):
    for name in ("p2", "p3"):
        lo = run_policy(fworld, name, deploy_day=90, service_level=0.6)
        hi = run_policy(fworld, name, deploy_day=90, service_level=0.97)
        assert (lo.ordered >= 0).all()
        assert hi.ordered[:, 90:].sum() > lo.ordered[:, 90:].sum()


def test_make_policy_needs_world_for_trained(cfg):
    with pytest.raises(ValueError):
        make_policy("p3", cfg)
    assert isinstance(make_policy("p0", cfg), GutFeelPolicy)
