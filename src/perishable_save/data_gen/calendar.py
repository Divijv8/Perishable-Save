"""Daily calendar: festivals, weather, cricket nights, salary weeks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from perishable_save.config import Config


@dataclass
class Calendar:
    """One year of days with the events that move demand: rain, festivals, cricket
    matches, salary weeks."""
    frame: pd.DataFrame          # one row per day (written to calendar.csv)
    dates: pd.DatetimeIndex
    is_rain: np.ndarray          # (D,) bool
    is_heavy_rain: np.ndarray    # (D,) bool
    is_match: np.ndarray         # (D,) bool
    is_final: np.ndarray         # (D,) bool
    is_salary_week: np.ndarray   # (D,) bool
    festival_name: np.ndarray    # (D,) object, "" when none


def _simulate_rain(cfg: Config, dates: pd.DatetimeIndex, rng: np.random.Generator):
    w = cfg.weather
    D = len(dates)
    rain = np.zeros(D, dtype=bool)
    months = dates.month.to_numpy() - 1
    for d in range(D):
        p = w.rain_prob_by_month[months[d]]
        if d > 0 and rain[d - 1]:
            # Rain clusters: yesterday's rain raises today's probability.
            p = p + (1 - p) * w.persistence
        rain[d] = rng.random() < p
    heavy = rain & (rng.random(D) < w.heavy_rain_share)
    return rain, heavy


def build_calendar(cfg: Config, rng: np.random.Generator) -> Calendar:
    """Draw the calendar for `cfg` (rain is a Markov chain; festivals and matches
    come from the config)."""
    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
    D = len(dates)

    rain, heavy = _simulate_rain(cfg, dates, rng)

    c = cfg.cricket
    in_season = (dates >= pd.Timestamp(c.season_start)) & (dates <= pd.Timestamp(c.season_end))
    is_final = dates == pd.Timestamp(c.final_date)
    is_match = (in_season & (rng.random(D) < c.match_prob)) | is_final

    is_salary = dates.day.to_numpy() <= cfg.salary_week.days

    fest = np.array([""] * D, dtype=object)
    for f in cfg.festivals:
        start = pd.Timestamp(f.date) - pd.Timedelta(days=f.days_before)
        end = pd.Timestamp(f.date) + pd.Timedelta(days=f.duration - 1)
        mask = (dates >= start) & (dates <= end)
        for i in np.flatnonzero(mask):
            fest[i] = f.name if not fest[i] else f"{fest[i]} / {f.name}"

    frame = pd.DataFrame(
        {
            "date": dates.date,
            "dow": dates.day_of_week,
            "dow_name": dates.day_name(),
            "month": dates.month,
            "is_festival": fest != "",
            "festival_name": fest,
            "is_rain": rain,
            "is_heavy_rain": heavy,
            "is_match_day": is_match,
            "is_salary_week": is_salary,
        }
    )
    return Calendar(frame, dates, rain, heavy, np.asarray(is_match), np.asarray(is_final),
                    is_salary, fest)
