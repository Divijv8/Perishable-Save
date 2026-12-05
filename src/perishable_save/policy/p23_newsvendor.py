"""P2 / P3 - newsvendor ordering on a quantile forecast.

    S     = Q_tau( demand until the next-but-one delivery )   <- LightGBM quantile model
    order = max(0, S - on_hand - on_order)

P2 and P3 are identical except for the demand history the model learned from
and reads each night:

    P2 "naive":     raw POS sales (a sell-out day looks like a slow day)
    P3 "recovered": sales with stock-out hours filled in by R1

So any gap between them is the cost of ignoring censoring, nothing else.
Here tau is one global service level (the swept knob); Phase 5 replaces it with
a per-SKU critical ratio Cu / (Cu + Co).
"""

from __future__ import annotations

import numpy as np

from perishable_save.forecast.features import HISTORY_DAYS
from perishable_save.policy.base import OrderState, Policy

# Online recovery needs a little extra history so its trailing fallback is warm.
_LOOKBACK = HISTORY_DAYS + 14


class NewsvendorPolicy(Policy):
    """P2 / P3: order up to the service-level quantile of the LightGBM forecast of
    demand until the delivery after next. P2 learns from raw sales, P3 from
    recovered demand; the policy itself is identical."""
    def __init__(self, forecaster, service_level: float = 0.95, name: str = "p2"):
        if not 0 < service_level < 1:
            raise ValueError("service_level must be in (0, 1)")
        self.forecaster = forecaster
        self.service_level = service_level
        self.name = name

    def order(self, state: OrderState) -> np.ndarray:
        if state.sold_hourly is None or state.on_hand_hourly is None:
            raise ValueError("NewsvendorPolicy needs hourly history in OrderState")
        series = self.forecaster.series(state.sold_hourly[:, -_LOOKBACK:],
                                        state.on_hand_hourly[:, -_LOOKBACK:])
        target = self.forecaster.order_up_to(series, state.day, self.service_level)
        position = state.on_hand + state.on_order
        return np.maximum(target - position, 0.0)
