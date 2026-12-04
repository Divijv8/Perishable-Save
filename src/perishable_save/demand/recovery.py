"""Recover true demand from sales that were cut short by stock-outs.

When the shelf is empty, the POS records zero sales, but customers still wanted
the item. A model trained on raw sales therefore learns that demand is lower than
it really is, orders less, causes more stock-outs, and the loop feeds itself.

Two estimators, both using only what a real store logs (hourly sales + shelf
stock), never the hidden truth:

R1  Hourly-profile interpolation
    Each store x SKU has a typical intra-day demand curve, learned from days
    that never ran out. On a censored day, sales in the in-stock hours tell us
    the day's demand *rate*; scale it up to the hours we were out of stock.

R2  Censored Negative Binomial (Tobit-style EM, daily level)
    Treat a sell-out day's sales as "demand >= sales". Fit a smooth level x
    day-of-week mean and, for censored days, replace sales by
    E[D | D >= sales] under a Negative Binomial. Iterate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import nbinom

MIN_INFORMATIVE_SHARE = 0.15   # need >=15% of a day's demand curve in stock to trust R1
FALLBACK_LOOKBACK = 14


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def censored_hours(on_hand_hourly: np.ndarray) -> np.ndarray:
    """(P, n, 24) True where the shelf was empty at the end of the hour.

    The hour the stock ran out is included: its sales were cut short too.
    """
    return on_hand_hourly == 0


def censored_days(on_hand_hourly: np.ndarray) -> np.ndarray:
    """(P, n) True if the item was out of stock at any point that day."""
    return censored_hours(on_hand_hourly).any(axis=-1)


def hour_profile(sold: np.ndarray, on_hand: np.ndarray, group: np.ndarray,
                 prior_strength: float = 50.0) -> np.ndarray:
    """(P, 24) share of daily demand per hour, learned from fully in-stock days.

    Pairs with few clean days borrow strength from their group (same store and
    category) via a Dirichlet-style prior.
    """
    clean = ~censored_days(on_hand)                                # (P, n)
    counts = (sold * clean[..., None]).sum(axis=1).astype(float)  # (P, 24)
    P = counts.shape[0]
    prior = np.zeros_like(counts)
    for g in np.unique(group):
        m = group == g
        tot = counts[m].sum(axis=0)
        prior[m] = tot / max(tot.sum(), 1.0)
    shares = counts + prior_strength * prior
    shares /= shares.sum(axis=1, keepdims=True)
    # Never let an hour be exactly zero (keeps the rate estimate finite).
    shares = np.maximum(shares, 1e-4)
    return shares / shares.sum(axis=1, keepdims=True).reshape(P, 1)


def _trailing_nanmean(x: np.ndarray, window: int) -> np.ndarray:
    """(P, n) mean of the previous `window` non-NaN values (excluding today)."""
    df = pd.DataFrame(x.T)
    return df.shift(1).rolling(window, min_periods=1).mean().to_numpy().T


# ----------------------------------------------------------------------------
# R1 - hourly profile interpolation
# ----------------------------------------------------------------------------
def recover_profile(sold: np.ndarray, on_hand: np.ndarray, shares: np.ndarray,
                    fallback: np.ndarray) -> np.ndarray:
    """(P, n) recovered daily demand.

    sold, on_hand : (P, n, 24) hourly POS sales and end-of-hour stock
    shares        : (P, 24) intra-day demand profile
    fallback      : (P,) long-run daily demand, used when a day carries no signal
                    (e.g. out of stock all day, the zero-sales trap)
    """
    cens = censored_hours(on_hand)
    open_ = ~cens
    unc_sales = (sold * open_).sum(axis=-1).astype(float)           # demand fully observed
    unc_share = (shares[:, None, :] * open_).sum(axis=-1)           # share of the day in stock
    cens_sales = (sold * cens).sum(axis=-1).astype(float)

    informative = unc_share >= MIN_INFORMATIVE_SHARE
    rate = np.where(informative, unc_sales / np.maximum(unc_share, 1e-9), np.nan)
    est = unc_sales + np.maximum(rate * (1 - unc_share), cens_sales)

    # Uninformative days: trailing mean of informative estimates, else long-run fallback.
    trailing = _trailing_nanmean(np.where(informative, est, np.nan), FALLBACK_LOOKBACK)
    filler = np.where(np.isnan(trailing), fallback[:, None], trailing)
    est = np.where(informative, est, filler)

    total_sales = sold.sum(axis=-1)
    return np.maximum(est, total_sales)                             # never below what we sold


# ----------------------------------------------------------------------------
# R2 - censored Negative Binomial EM
# ----------------------------------------------------------------------------
def _nb_conditional_mean(mu: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """E[D | D >= s] for D ~ NB(mean mu, dispersion r).

    Uses k * pmf_r(k) = mu * pmf_{r+1}(k-1), so the partial expectation below s
    is mu * F_{r+1}(s-2).
    """
    p = r / (r + mu)
    tail = nbinom.sf(s - 1, r, p)                                   # P(D >= s)
    below = mu * nbinom.cdf(s - 2, r + 1, p)                        # E[D; D < s]
    out = (mu - below) / np.maximum(tail, 1e-12)
    return np.where(tail > 1e-9, np.maximum(out, s), s)


def recover_em(daily_sales: np.ndarray, censored: np.ndarray, dow: np.ndarray,
               smooth_days: int = 15) -> np.ndarray:
    """(P, n) recovered daily demand via a censored Negative Binomial (Tobit-style).

    The mean (smooth level x day-of-week) and dispersion are fitted on in-stock
    days only; feeding imputed values back into the mean makes it drift upwards.
    Known weakness: with daily data alone it cannot tell an 11 pm sell-out
    (almost nothing lost) from a 9 am one, so it over-corrects. See R1.
    """
    s = daily_sales.astype(float)
    clean = np.where(censored, np.nan, s)
    with np.errstate(invalid="ignore"):
        dowf = np.stack([np.nanmean(clean[:, dow == k], axis=1) for k in range(7)], axis=1)
        dowf = dowf / np.maximum(np.nanmean(dowf, axis=1, keepdims=True), 1e-9)
    dowf = np.where(np.isfinite(dowf) & (dowf > 0), dowf, 1.0)
    level = (pd.DataFrame((clean / dowf[:, dow]).T)
             .rolling(smooth_days, center=True, min_periods=1).mean()
             .ffill().bfill().to_numpy().T)
    level = np.where(np.isfinite(level), level, np.nanmean(s, axis=1, keepdims=True))
    mu = np.maximum(level * dowf[:, dow], 0.05)

    # Method-of-moments dispersion per pair: Var = mu + mu^2 / r.
    num = np.nanmean(np.where(~censored, mu**2, np.nan), axis=1)
    den = np.nanmean(np.where(~censored, (s - mu) ** 2 - mu, np.nan), axis=1)
    r = np.clip(np.where(den > 0, num / np.maximum(den, 1e-9), 50.0), 1.0, 50.0)
    r = np.broadcast_to(r[:, None], mu.shape)
    return np.where(censored, _nb_conditional_mean(mu, r, s), s)


# ----------------------------------------------------------------------------
# Scoring (uses hidden truth - evaluation only)
# ----------------------------------------------------------------------------
def score_recovery(true_daily: np.ndarray, sales_daily: np.ndarray,
                   estimates: dict[str, np.ndarray], censored: np.ndarray) -> pd.DataFrame:
    """Accuracy of each estimator on censored days."""
    t = true_daily[censored].astype(float)
    s = sales_daily[censored].astype(float)
    hidden = (t - s).sum()
    rows = []
    for name, est in {"raw sales": sales_daily.astype(float), **estimates}.items():
        e = est[censored]
        rows.append({
            "method": name,
            "censored_days": int(censored.sum()),
            "mae_units": round(float(np.abs(e - t).mean()), 2),
            "wmape_pct": round(100 * float(np.abs(e - t).sum() / max(t.sum(), 1)), 1),
            "bias_pct": round(100 * float((e - t).sum() / max(t.sum(), 1)), 1),
            "hidden_demand_recovered_pct": round(100 * float((e - s).sum() / max(hidden, 1)), 1),
        })
    return pd.DataFrame(rows)
