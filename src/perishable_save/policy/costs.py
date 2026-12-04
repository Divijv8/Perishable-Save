"""Per-SKU newsvendor economics: how much does one unit too few / too many cost?

    Cu (under-stock) = lost margin  +  goodwill penalty x MRP
                       (a customer who finds the item missing may churn to
                       another app; `stockout_penalty` prices that in)
    Co (over-stock)  = unit cost x (1 - salvage) x P(a leftover unit expires)

The leftover term matters: an unsold onion (30-day shelf life) is sold
tomorrow, an unsold 2-day milk packet is likely binned. We approximate the
chance a leftover expires by protection period / remaining shelf life at
receipt, clipped to [0.05, 1].

    critical ratio  tau = Cu / (Cu + Co)    -> order up to Q_tau(demand)

`salvage_frac` is what markdowns recover from would-be waste (P5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TAU_MIN, TAU_MAX = 0.5, 0.99   # stay inside the trained quantile grid


def remaining_life_at_receipt(pairs: pd.DataFrame) -> np.ndarray:
    """(P,) typical sellable days left when a delivery lands."""
    shelf = pairs["shelf_life_days"].to_numpy()
    frac = (pairs["freshness_at_receipt_lo"].to_numpy()
            + pairs["freshness_at_receipt_hi"].to_numpy()) / 2
    return np.clip(np.ceil(shelf * frac), 1, shelf).astype(int)


def unit_costs(pairs: pd.DataFrame, protection: np.ndarray, stockout_penalty: float = 1.0,
               salvage_frac: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(Cu, Co) per pair, in INR."""
    mrp = pairs["mrp"].to_numpy(dtype=float)
    cost = pairs["unit_cost"].to_numpy(dtype=float)
    rem = remaining_life_at_receipt(pairs)
    p_expire = np.clip(np.asarray(protection, dtype=float) / rem, 0.05, 1.0)
    cu = (mrp - cost) + stockout_penalty * mrp
    co = cost * (1.0 - salvage_frac) * p_expire
    return cu, co


def critical_ratio(pairs: pd.DataFrame, protection: np.ndarray, stockout_penalty: float = 1.0,
                   salvage_frac: float = 0.0) -> np.ndarray:
    """(P,) per-SKU service level tau = Cu / (Cu + Co), clipped to the model's range."""
    cu, co = unit_costs(pairs, protection, stockout_penalty, salvage_frac)
    return np.clip(cu / (cu + co), TAU_MIN, TAU_MAX)
