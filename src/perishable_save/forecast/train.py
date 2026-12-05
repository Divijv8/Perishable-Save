"""Train, evaluate and cache the demand forecasters behind P2 and P3.

Both variants share the same features, model and ordering rule. The ONLY
difference is the demand series they learn from:

    variant "raw"        (P2): observed POS sales, censored by stock-outs
    variant "recovered"  (P3): sales with sell-out days repaired by R1

Data split (from config): train on history before `eval.val_start`, report
validation on [val_start, test_start), policies are scored on [test_start, end).
The history is the P0 (gut-feel) run: that is what a real store would have.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from perishable_save.data_gen import World
from perishable_save.demand import (
    censored_days,
    hour_profile,
    recover_em,
    recover_profile,
    score_recovery,
)
from perishable_save.forecast.features import (
    HISTORY_DAYS,
    FeatureContext,
    features_at,
    protection_target,
)
from perishable_save.forecast.model import QuantileForecaster
from perishable_save.sim import SimResult, simulate

VARIANTS = ("raw", "recovered")
FIRST_ROW_DAY = 28           # need four weeks of history for the lag features


@dataclass
class TrainedForecaster:
    """A quantile model plus what it needs at order time: how to turn POS logs into
    the demand series it was trained on, and its feature context."""
    variant: str
    ctx: FeatureContext
    shares: np.ndarray          # (P, 24) intra-day profile (for online recovery)
    fallback: np.ndarray        # (P,) long-run daily demand (zero-sales-trap escape)
    model: QuantileForecaster
    train_end: int
    n_rows: int

    def series(self, sold_hourly: np.ndarray, on_hand_hourly: np.ndarray) -> np.ndarray:
        """(P, n) daily demand series the model was trained on, from POS logs."""
        if self.variant == "raw":
            return sold_hourly.sum(axis=-1).astype(float)
        return recover_profile(sold_hourly, on_hand_hourly, self.shares, self.fallback)

    def order_up_to(self, series_hist: np.ndarray, day: int, tau) -> np.ndarray:
        """(P,) tau-quantile (scalar or per pair) of protection-period demand, in units."""
        X, scale = features_at(series_hist, day, self.ctx)
        return self.model.predict(X, tau) * scale * self.ctx.protection

    def quantile_grid(self, series_hist: np.ndarray, day: int) -> np.ndarray:
        X, scale = features_at(series_hist, day, self.ctx)
        return self.model.predict_grid(X) * (scale * self.ctx.protection)[:, None]


def _groups(pairs: pd.DataFrame) -> np.ndarray:
    return (pairs["store_idx"].to_numpy() * 100
            + pd.Categorical(pairs["category"]).codes.astype(int))


def build_training_set(series: np.ndarray, ctx: FeatureContext, start: int, end: int):
    """Stack feature rows for nights d in [start, end) whose targets end before `end`."""
    Xs, ys = [], []
    hist = series[:, :end]
    for d in range(max(start, FIRST_ROW_DAY), end):
        target = protection_target(hist, d, ctx)
        ok = np.isfinite(target)
        if not ok.any():
            continue
        X, scale = features_at(series[:, : d + 1], d, ctx)
        Xs.append(X[ok])
        ys.append(target[ok] / (scale[ok] * ctx.protection[ok]))
    return np.vstack(Xs), np.concatenate(ys)


def train_forecaster(world: World, history: SimResult, variant: str, train_end: int,
                     num_boost_round: int = 300, quantiles=None) -> TrainedForecaster:
    """Fit the global quantile model on days before `train_end` of `history`.

    `variant` is 'raw' (learn from sales as recorded) or 'recovered' (sell-out
    days rebuilt from the hours the item was still in stock)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    pairs = history.pairs
    receipt_hour = world.cfg.sim.receipt_hour
    sold = history.sold[:, :train_end]
    on_hand = history.on_hand_end[:, :train_end]

    shares = hour_profile(sold, on_hand, _groups(pairs))
    early_share = shares[:, :receipt_hour].sum(axis=1)
    ctx = FeatureContext.from_world(world, pairs, early_share)

    # Long-run fallback = mean recovered demand over the training period.
    rough = recover_profile(sold, on_hand, shares, sold.sum(axis=-1).mean(axis=1))
    fallback = rough.mean(axis=1)

    qf = (QuantileForecaster(num_boost_round=num_boost_round) if quantiles is None
          else QuantileForecaster(quantiles, num_boost_round=num_boost_round))
    tf = TrainedForecaster(variant, ctx, shares, fallback, qf, train_end, 0)
    series = tf.series(history.sold, history.on_hand_end)
    X, y = build_training_set(series, ctx, 0, train_end)
    tf.model.fit(X, y)
    tf.n_rows = len(y)
    return tf


# ----------------------------------------------------------------------------
# Cache: training once per world/variant per process keeps sweeps fast.
# ----------------------------------------------------------------------------
_HISTORY: dict[int, SimResult] = {}
_MODELS: dict[tuple[int, str], TrainedForecaster] = {}


def split_days(world: World) -> tuple[int, int]:
    """(val_start, test_start) day indices from config."""
    ev = world.cfg.eval
    dates = world.calendar.dates
    if ev is None:
        raise ValueError("config needs an `eval` section (val_start / test_start)")
    val = int(dates.searchsorted(pd.Timestamp(ev.val_start)))
    test = int(dates.searchsorted(pd.Timestamp(ev.test_start)))
    if not FIRST_ROW_DAY + 14 < val <= test < len(dates):
        raise ValueError("need val_start/test_start inside the simulated period, after warm-up")
    return val, test


def p0_history(world: World) -> SimResult:
    """The gut-feel year: the only history a real store would have to learn from."""
    key = id(world)
    if key not in _HISTORY:
        from perishable_save.policy import make_policy
        _HISTORY[key] = simulate(world, make_policy("p0", world.cfg))
    return _HISTORY[key]


def get_forecaster(world: World, variant: str) -> TrainedForecaster:
    """The forecaster for `world`, trained on P0's history up to the validation start
    (cached per world and variant)."""
    key = (id(world), variant)
    if key not in _MODELS:
        val, _ = split_days(world)
        _MODELS[key] = train_forecaster(world, p0_history(world), variant, train_end=val)
    return _MODELS[key]


def use_forecaster(world: World, tf: TrainedForecaster) -> None:
    """Hand a ready model (e.g. loaded from disk) to every later `get_forecaster` call."""
    _MODELS[(id(world), tf.variant)] = tf


# ----------------------------------------------------------------------------
# Offline evaluation against the hidden truth
# ----------------------------------------------------------------------------
def recovery_report(world: World, history: SimResult | None = None) -> pd.DataFrame:
    """How well R1 / R2 reconstruct true daily demand on P0's sell-out days."""
    h = history or p0_history(world)
    tf = get_forecaster(world, "recovered")
    sales = h.sold.sum(axis=-1)
    true = h.true_demand.sum(axis=-1)
    cens = censored_days(h.on_hand_end)
    r1 = recover_profile(h.sold, h.on_hand_end, tf.shares, tf.fallback)
    r2 = recover_em(sales, cens, world.calendar.dates.day_of_week.to_numpy())
    return score_recovery(true, sales, {"R1 hourly profile": r1, "R2 censored NB": r2}, cens)


def score_forecaster(tf: TrainedForecaster, history: SimResult, a: int, b: int) -> list[dict]:
    """Per-quantile coverage / pinball / bias vs TRUE protection demand, nights [a, b).

    Features come from the (censored) history, exactly as the store would see it.
    """
    true_daily = history.true_demand.sum(axis=-1).astype(float)
    series = tf.series(history.sold, history.on_hand_end)
    preds, truth = [], []
    for d in range(a, b):
        t = protection_target(true_daily, d, tf.ctx)
        ok = np.isfinite(t)
        if not ok.any():
            continue
        preds.append(tf.quantile_grid(series[:, max(0, d + 1 - HISTORY_DAYS): d + 1], d)[ok])
        truth.append(t[ok])
    P_, T_ = np.vstack(preds), np.concatenate(truth)
    rows = []
    for j, q in enumerate(tf.model.quantiles):
        err = T_ - P_[:, j]
        rows.append({"variant": tf.variant, "quantile": q,
                     "coverage": round(float((T_ <= P_[:, j]).mean()), 4),
                     "pinball_units": round(float(np.mean(np.maximum(q * err, (q - 1) * err))), 3),
                     "bias_pct": round(100 * float((P_[:, j] - T_).sum() / T_.sum()), 2)})
    return rows


def forecast_report(world: World, variants=VARIANTS) -> pd.DataFrame:
    """Quantile calibration + pinball loss vs TRUE protection demand, val and test windows."""
    h = p0_history(world)
    val, test = split_days(world)
    _, _, D = world.shape
    rows = []
    for v in variants:
        tf = get_forecaster(world, v)
        for window, (a, b) in (("validation", (val, test)), ("test", (test, D))):
            rows += [{"window": window, **r} for r in score_forecaster(tf, h, a, b)]
    return pd.DataFrame(rows)


def censoring_stress(world: World, buffers=(-0.2, 0.0, 0.2, 0.4, 0.6),
                     progress: bool = False) -> pd.DataFrame:
    """How forecast calibration degrades as the training history gets more censored.

    A leaner historical policy (smaller P0 buffer) runs out more often, hiding
    more demand. Train P2-style (raw) and P3-style (recovered) models on each
    history and score them on the test window against the truth.
    """
    from perishable_save.policy import GutFeelPolicy

    val, test = split_days(world)
    _, _, D = world.shape
    rows = []
    for b in buffers:
        hist = simulate(world, GutFeelPolicy(buffer=b))
        sold = hist.sold[:, :val].sum()
        true = hist.true_demand[:, :val].sum()
        hidden = 100 * (1 - sold / true)
        for v in VARIANTS:
            tf = train_forecaster(world, hist, v, val, num_boost_round=200,
                                  quantiles=(0.5, 0.9))
            for r in score_forecaster(tf, hist, test, D):
                rows.append({"history_buffer": b, "hidden_demand_pct": round(hidden, 2), **r})
        if progress:
            print(f"    history buffer {b:+.0%}: {hidden:.1f}% of demand hidden by stock-outs")
    return pd.DataFrame(rows)
