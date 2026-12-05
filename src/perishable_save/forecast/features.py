"""Features for forecasting protection-period demand.

The target: total demand from tonight until the delivery *after* the one we are
ordering now lands, i.e. days d+1 .. d+L plus the early-morning hours of
day d+L+1 (before the 06:00 delivery). That is exactly what the order-up-to
level has to cover, so a quantile of it *is* the order-up-to level.

Everything is scaled by the item's recent demand level, so one global model can
serve a 120/day milk and a 3/day kiwi. Features use only information available
at the order cutoff: the store's own history, its promo plan and the public
calendar (festivals, salary week, match schedule). No future weather.

`features_at` is the single code path used both for training (looping over
history) and live in the policy (each night), so the two cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from perishable_save.data_gen import World

HISTORY_DAYS = 35          # how much history a feature row needs
MIN_SCALE = 0.5

FEATURES = [
    # static / categorical
    "store", "sku", "category", "profile", "lead_time", "shelf_life", "mrp", "log_scale",
    # recent demand (scaled by level)
    "lag1", "lag2", "lag3", "lag4", "lag5", "lag6", "lag7",
    "rm7", "rm14", "std7", "same_dow_4w", "trend_7_28", "zero_days_7",
    # target-day calendar
    "target_dow", "month", "doy_sin", "doy_cos", "festival_code", "festival_in_window",
    "salary_week", "match_day", "promo_disc", "promo_in_window",
    # observed weather (today and recent, never the future)
    "rain_today", "rain_last3",
]
CATEGORICAL = ["store", "sku", "category", "profile", "target_dow", "month", "festival_code"]


@dataclass
class FeatureContext:
    """Per-pair constants and calendar arrays the features are built from."""
    store_idx: np.ndarray
    sku_idx: np.ndarray
    cat_idx: np.ndarray
    profile_idx: np.ndarray
    lead: np.ndarray
    shelf: np.ndarray
    mrp: np.ndarray
    early_share: np.ndarray       # (P,) share of a day's demand before the delivery hour
    dow: np.ndarray               # (D,)
    month: np.ndarray
    doy: np.ndarray
    festival_code: np.ndarray
    is_festival: np.ndarray
    salary: np.ndarray
    match: np.ndarray
    rain: np.ndarray
    promo_disc: np.ndarray        # (P, D) planned promos are known in advance

    @property
    def n_days(self) -> int:
        return len(self.dow)

    @property
    def protection(self) -> np.ndarray:
        """(P,) protection period in days."""
        return self.lead + self.early_share

    @classmethod
    def from_world(cls, world: World, pairs: pd.DataFrame, early_share: np.ndarray):
        cal = world.calendar
        dates = cal.dates
        names = np.asarray(cal.festival_name, dtype=object)
        lookup = {n: i + 1 for i, n in enumerate(sorted({x for x in names if x}))}
        fest_codes = np.array([lookup.get(x, 0) for x in names], dtype=int)   # 0 = no festival
        P = len(pairs)
        return cls(
            store_idx=pairs["store_idx"].to_numpy(),
            sku_idx=pairs["sku_idx"].to_numpy(),
            cat_idx=pd.Categorical(pairs["category"]).codes.astype(int),
            profile_idx=pd.Categorical(pairs["profile"]).codes.astype(int),
            lead=pairs["lead_time_days"].to_numpy(),
            shelf=pairs["shelf_life_days"].to_numpy(),
            mrp=pairs["mrp"].to_numpy().astype(float),
            early_share=np.asarray(early_share, dtype=float),
            dow=dates.day_of_week.to_numpy(),
            month=dates.month.to_numpy(),
            doy=dates.day_of_year.to_numpy(),
            festival_code=fest_codes,
            is_festival=fest_codes > 0,
            salary=cal.is_salary_week.astype(float),
            match=cal.is_match.astype(float),
            rain=cal.is_rain.astype(float),
            promo_disc=world.promo_disc.reshape(P, -1),
        )


def _tail(series: np.ndarray, n: int) -> np.ndarray:
    """Last n columns, left-padded with NaN if history is shorter."""
    P, t = series.shape
    if t >= n:
        return series[:, t - n:].astype(float)
    pad = np.full((P, n - t), np.nan)
    return np.concatenate([pad, series.astype(float)], axis=1)


def features_at(series_hist: np.ndarray, d: int, ctx: FeatureContext):
    """Feature matrix for ordering on the night of day `d`.

    series_hist : (P, n) daily demand estimates whose LAST column is today (day d)
    d           : absolute day index, used for the calendar
    Returns (X (P, F) float, scale (P,)).
    """
    h = _tail(series_hist, HISTORY_DAYS)                                # (P, 35)
    with np.errstate(invalid="ignore", divide="ignore"):
        rm28 = np.nanmean(h[:, -28:], axis=1)
        rm14 = np.nanmean(h[:, -14:], axis=1)
        rm7 = np.nanmean(h[:, -7:], axis=1)
        std7 = np.nanstd(h[:, -7:], axis=1)
        # Same weekday as the target day (d+1) over the last 4 weeks.
        same_dow = np.nanmean(h[:, [-7, -14, -21, -28]], axis=1)
        zero7 = (h[:, -7:] == 0).sum(axis=1).astype(float)
    rm28 = np.nan_to_num(rm28, nan=0.0)
    scale = np.maximum(rm28, MIN_SCALE)

    D = ctx.n_days
    nd = min(d + 1, D - 1)                                              # target day
    win = slice(nd, min(nd + 3, D))
    P = h.shape[0]
    lags = h[:, -1:-8:-1] / scale[:, None]                              # lag1..lag7

    cols = [
        ctx.store_idx, ctx.sku_idx, ctx.cat_idx, ctx.profile_idx,
        ctx.lead, ctx.shelf, ctx.mrp, np.log(scale),
        *lags.T,
        rm7 / scale, rm14 / scale, std7 / scale, same_dow / scale,
        np.where(rm28 > 0, rm7 / np.maximum(rm28, 1e-9), np.nan), zero7,
        np.full(P, ctx.dow[nd]), np.full(P, ctx.month[nd]),
        np.full(P, np.sin(2 * np.pi * ctx.doy[nd] / 365.25)),
        np.full(P, np.cos(2 * np.pi * ctx.doy[nd] / 365.25)),
        np.full(P, ctx.festival_code[nd]), np.full(P, float(ctx.festival_code[win].max() > 0)),
        np.full(P, ctx.salary[nd]), np.full(P, ctx.match[nd]),
        ctx.promo_disc[:, nd], ctx.promo_disc[:, win].max(axis=1),
        np.full(P, ctx.rain[min(d, D - 1)]),
        np.full(P, ctx.rain[max(d - 2, 0): d + 1].sum()),
    ]
    X = np.column_stack(cols).astype(float)
    return X, scale


def protection_target(series: np.ndarray, d: int, ctx: FeatureContext) -> np.ndarray:
    """(P,) demand from day d+1 until the next-but-one delivery. NaN if beyond the data."""
    P, D = series.shape
    out = np.full(P, np.nan)
    for L in np.unique(ctx.lead):
        m = ctx.lead == L
        if d + L + 1 >= D:
            continue
        full = series[m, d + 1 : d + 1 + L].sum(axis=1)
        out[m] = full + ctx.early_share[m] * series[m, d + 1 + L]
    return out
