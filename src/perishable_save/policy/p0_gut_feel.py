"""P0 - the gut-feel store manager.

"Order what we sold today, plus a fat buffer to be safe. If we ran out, order even more."

Deliberately naive, and realistic for that reason:
* It plans from *sales*, not demand, so a sell-out day looks like a slow day.
* It panics after a stock-out and over-corrects, which creates waste.
* It ignores weekday patterns, festivals and how close the stock on the shelf is to expiry.
This policy generates the "historical" data that later policies learn from.
"""

from __future__ import annotations

import numpy as np

from perishable_save.policy.base import OrderState, Policy


class GutFeelPolicy(Policy):
    """P0, the store today: today's sales plus a flat buffer (+60%) for each day of
    cover. After a stock-out it orders from the higher of today and the weekly
    average, plus 50%, the way a manager pads orders by hand."""
    name = "p0"

    def __init__(self, buffer: float = 0.60, panic_bump: float = 0.50, memory_days: int = 7):
        self.buffer = buffer
        self.panic_bump = panic_bump
        self.memory_days = memory_days

    def order(self, state: OrderState) -> np.ndarray:
        today = state.sales_hist[:, -1].astype(float)
        recent = state.sales_hist[:, -self.memory_days :].mean(axis=1)
        ran_out = state.stockout_hours_hist[:, -1] > 0

        # After a stock-out the manager remembers "it usually sells more than this".
        base = np.where(ran_out, np.maximum(today, recent) * (1 + self.panic_bump), today)
        # Empty shelf and no sales memory (e.g. first days of mango season):
        # reorder at least something, which the supplier rounds up to a case.
        base = np.where(ran_out & (base < 1), 1.0, base)

        # Cover the days until the *next* delivery after this one.
        target = base * (1 + self.buffer) * state.lead_time
        position = state.on_hand + state.on_order
        return np.maximum(target - position, 0.0)
