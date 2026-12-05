"""True (uncensored) hourly demand generator.

Hourly demand for store s, SKU k, day d, hour h is Negative Binomial with mean

    mu = base_daily[k] x store_mult[s,k] x dow[s,d] x profile_month[s,d] x season[k,d]
         x festival[k,d] x rain[k,d] x salary[d] x trend[d] x promo[s,k,d]
         x noise[s,k,d] x store_noise[s,d] x hour_share[s,k,h] x match[s,k,d,h]

Everything here is the *hidden truth*. The simulator later censors it into
observed sales.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from perishable_save.config import Config
from perishable_save.data_gen.calendar import Calendar, build_calendar
from perishable_save.data_gen.catalog import build_skus, build_stores, expected_daily_units

# Independent RNG streams so tweaking one driver doesn't reshuffle the others.
_STREAM = {"calendar": 1, "promo": 2, "noise": 3, "demand": 4}


def rng_for(cfg: Config, stream: str) -> np.random.Generator:
    return np.random.default_rng([cfg.seed, _STREAM[stream]])


@dataclass
class World:
    """Everything the simulator needs to know about the (synthetic) real world."""

    cfg: Config
    stores: pd.DataFrame
    skus: pd.DataFrame
    calendar: Calendar
    mu: np.ndarray            # (S, K, D, 24) expected hourly demand
    true_demand: np.ndarray   # (S, K, D, 24) realised hourly demand (int)
    promo_disc: np.ndarray    # (S, K, D) promo discount, 0 when none
    price: np.ndarray         # (S, K, D) selling price

    @property
    def shape(self) -> tuple[int, int, int]:
        S, K, D, _ = self.true_demand.shape
        return S, K, D


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def monthly_curve(values12: list[float], dates: pd.DatetimeIndex) -> np.ndarray:
    """Smoothly interpolate 12 monthly multipliers to daily values (mid-month anchors)."""
    anchors = np.array([15.2 + 30.44 * i for i in range(12)])
    doy = dates.day_of_year.to_numpy().astype(float)
    xp = np.concatenate([anchors - 365.25, anchors, anchors + 365.25])
    fp = np.tile(np.asarray(values12, dtype=float), 3)
    return np.interp(doy, xp, fp)


def hour_shares(cfg: Config) -> np.ndarray:
    """(S, K, 24) share of a day's demand falling in each hour."""
    hours = np.arange(24) + 0.5
    out = np.zeros((len(cfg.stores), len(cfg.skus), 24))
    cache: dict[tuple[str, str], np.ndarray] = {}
    for s, st in enumerate(cfg.stores):
        prof = cfg.profiles[st.profile]
        for k, sku in enumerate(cfg.skus):
            key = (st.profile, sku.category)
            if key not in cache:
                tilt = cfg.category_hour_tilt.get(sku.category)
                w = np.full(24, prof.hour_floor)
                for centre, width, weight in prof.hour_peaks:
                    dist = np.abs(hours - centre)
                    dist = np.minimum(dist, 24 - dist)  # circular: 23:30 is next to 00:30
                    t = 1.0
                    if tilt is not None:
                        if centre < 11:
                            t = tilt.morning
                        elif centre >= 17:
                            t = tilt.evening
                    w += weight * t * np.exp(-0.5 * (dist / width) ** 2)
                cache[key] = w / w.sum()
            out[s, k] = cache[key]
    return out


def festival_multiplier(cfg: Config, dates: pd.DatetimeIndex) -> np.ndarray:
    """(K, D). Most specific key wins (SKU > category > all); overlapping festivals multiply."""
    K, D = len(cfg.skus), len(dates)
    out = np.ones((K, D))
    for f in cfg.festivals:
        start = pd.Timestamp(f.date) - pd.Timedelta(days=f.days_before)
        end = pd.Timestamp(f.date) + pd.Timedelta(days=f.duration - 1)
        mask = (dates >= start) & (dates <= end)
        if not mask.any():
            continue
        for k, sku in enumerate(cfg.skus):
            m = f.effects.get(sku.id, f.effects.get(sku.category, f.effects.get("all", 1.0)))
            out[k, mask] *= m
    return out


def promo_schedule(cfg: Config, S: int, K: int, D: int, rng: np.random.Generator) -> np.ndarray:
    """(S, K, D) discount fraction during random promo windows."""
    p = cfg.promos
    disc = np.zeros((S, K, D))
    lam = p.per_sku_store_per_year * D / 365
    for s in range(S):
        for k in range(K):
            for _ in range(rng.poisson(lam)):
                start = rng.integers(0, D)
                length = rng.integers(p.length_days[0], p.length_days[1] + 1)
                disc[s, k, start : start + length] = rng.uniform(*p.discount)
    return disc


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------
def generate_world(cfg: Config) -> World:
    """Build the synthetic world: stores, SKUs, calendar, prices, promos and the
    hidden true demand per store x SKU x day x hour (Negative Binomial)."""
    cal = build_calendar(cfg, rng_for(cfg, "calendar"))
    dates = cal.dates
    S, K, D = len(cfg.stores), len(cfg.skus), len(dates)
    dow = dates.day_of_week.to_numpy()

    # --- static store x sku level -------------------------------------------
    level = expected_daily_units(cfg)                          # (S, K)

    # --- store x day --------------------------------------------------------
    store_day = np.ones((S, D))
    for s, st in enumerate(cfg.stores):
        prof = cfg.profiles[st.profile]
        store_day[s] = np.asarray(prof.dow_mult)[dow] * monthly_curve(prof.month_mult, dates)

    # --- sku x day ----------------------------------------------------------
    season = np.stack([monthly_curve(sku.season, dates) for sku in cfg.skus])   # (K, D)
    festival = festival_multiplier(cfg, dates)                                   # (K, D)

    w = cfg.weather
    rain_lift = (
        w.overall_rain_lift * cal.is_rain + w.heavy_rain_extra_lift * cal.is_heavy_rain
    )                                                                            # (D,)
    rain_sens = np.array([sku.rain_sens for sku in cfg.skus])                    # (K,)
    rain = np.clip(1 + rain_lift[None, :] + rain_sens[:, None] * cal.is_rain[None, :], 0.3, None)

    # --- day ----------------------------------------------------------------
    salary = 1 + cfg.salary_week.lift * cal.is_salary_week
    trend = 1 + cfg.trend.annual_growth * np.arange(D) / 365

    # --- promos -------------------------------------------------------------
    disc = promo_schedule(cfg, S, K, D, rng_for(cfg, "promo"))
    elasticity = np.array([cfg.categories[sku.category].elasticity for sku in cfg.skus])
    promo = (1 - disc) ** (-elasticity[None, :, None])                          # (S, K, D)
    mrp = np.array([sku.mrp for sku in cfg.skus])
    price = np.round(mrp[None, :, None] * (1 - disc), 2)

    # --- noise --------------------------------------------------------------
    nrng = rng_for(cfg, "noise")
    n = cfg.noise
    noise = np.exp(nrng.normal(-0.5 * n.day_sigma**2, n.day_sigma, (S, K, D)))
    store_noise = np.exp(nrng.normal(-0.5 * n.store_day_sigma**2, n.store_day_sigma, (S, D)))

    daily_mu = (
        level[:, :, None]
        * store_day[:, None, :]
        * season[None]
        * festival[None]
        * rain[None]
        * (salary * trend)[None, None, :]
        * promo
        * noise
        * store_noise[:, None, :]
    )                                                                            # (S, K, D)

    # --- hourly split + cricket-night evening bump --------------------------
    shares = hour_shares(cfg)                                                    # (S, K, 24)
    mu = daily_mu[..., None] * shares[:, :, None, :]                             # (S, K, D, 24)

    c = cfg.cricket
    cat_lift = np.array([c.category_lift.get(sku.category, 0.0) for sku in cfg.skus])
    store_lift = np.array([c.store_mult.get(st.profile, 1.0) for st in cfg.stores])
    day_lift = cal.is_match * np.where(cal.is_final, c.final_lift_mult, 1.0)    # (D,)
    hour_mask = np.zeros(24)
    hour_mask[c.evening_hours] = 1.0
    match = 1 + (
        store_lift[:, None, None, None]
        * cat_lift[None, :, None, None]
        * day_lift[None, None, :, None]
        * hour_mask[None, None, None, :]
    )
    mu = mu * match

    # --- sample counts: Negative Binomial (overdispersed Poisson) -----------
    r = np.array([cfg.categories[sku.category].dispersion for sku in cfg.skus])
    r_full = np.broadcast_to(r[None, :, None, None], mu.shape)
    p = r_full / (r_full + mu)
    true_demand = rng_for(cfg, "demand").negative_binomial(r_full, p).astype(np.int32)

    return World(
        cfg=cfg,
        stores=build_stores(cfg),
        skus=build_skus(cfg),
        calendar=cal,
        mu=mu,
        true_demand=true_demand,
        promo_disc=disc,
        price=price,
    )


def true_demand_frame(world: World) -> pd.DataFrame:
    """Long format (store x sku x hour). This is the HIDDEN ground truth."""
    S, K, D = world.shape
    s_idx, k_idx, d_idx, h_idx = (a.ravel() for a in np.indices((S, K, D, 24)))
    store_ids = world.stores["store_id"].to_numpy()
    sku_ids = world.skus["sku_id"].to_numpy()
    dates = world.calendar.dates
    ts = dates[d_idx] + pd.to_timedelta(h_idx, unit="h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "store_id": pd.Categorical(store_ids[s_idx]),
            "sku_id": pd.Categorical(sku_ids[k_idx]),
            "true_demand": world.true_demand.ravel(),
            "expected_demand": world.mu.ravel().astype(np.float32),
        }
    )
