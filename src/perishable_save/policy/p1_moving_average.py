"""P1 - moving average + safety stock (the textbook baseline).

Periodic review, order-up-to policy:

    S  = mu * T + z * sigma * sqrt(T)
    order = max(0, S - on_hand - on_order)

    mu, sigma = mean / std of the last `window_days` of *observed* daily sales
    T         = protection period (lead time + hours until the delivery lands)
    z         = NormalInv(service_level)

Better than gut feel because the buffer scales with how *volatile* an item is
instead of a flat +60%. Still naive in two ways that later phases fix:
* it learns from censored sales (a sell-out day looks like a slow day) -> P3
* it ignores weekly patterns, festivals and stock that is about to expire -> P2/P4
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from perishable_save.policy.base import OrderState, Policy


class MovingAveragePolicy(Policy):
    """P1, the textbook baseline: order up to a moving average of sales over the
    protection period plus z x sigma safety stock for the chosen service level."""
    name = "p1"

    def __init__(self, window_days: int = 7, service_level: float = 0.95):
        if not 0 < service_level < 1:
            raise ValueError("service_level must be in (0, 1)")
        self.window_days = window_days
        self.service_level = service_level
        self.z = NormalDist().inv_cdf(service_level)

    def order(self, state: OrderState) -> np.ndarray:
        hist = state.sales_hist[:, -self.window_days :].astype(float)
        mu = hist.mean(axis=1)
        sigma = hist.std(axis=1, ddof=1) if hist.shape[1] > 1 else np.sqrt(mu)
        T = state.protection_days
        target = mu * T + self.z * sigma * np.sqrt(T)
        position = state.on_hand + state.on_order
        return np.maximum(target - position, 0.0)
