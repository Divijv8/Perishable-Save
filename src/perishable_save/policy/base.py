"""Ordering policy interface shared by every policy (P0 ... P5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OrderState:
    """What a store manager can see when placing tonight's order.

    Policies only get *observed* information (sales, stock-outs, shelf state).
    True demand is never exposed here.
    """

    day: int                     # index of the day that just closed
    dates: pd.DatetimeIndex
    pairs: pd.DataFrame          # one row per store x SKU pair (attributes)
    sales_hist: np.ndarray       # (P, day+1) daily observed sales so far
    stockout_hours_hist: np.ndarray  # (P, day+1) hours with zero stock on hand
    inventory: np.ndarray        # (P, R) on hand by days-to-expiry bucket (after tonight's expiry)
    pipeline: np.ndarray         # (P, H) units already ordered, arriving on day+1, day+2, ...
    lead_time: np.ndarray        # (P,) days
    receipt_hour: int = 6        # deliveries land at this hour

    @property
    def protection_days(self) -> np.ndarray:
        """Days of demand tonight's inventory position must cover.

        The order placed tonight lands at `receipt_hour` on day+L; the *next*
        order lands at `receipt_hour` on day+L+1. So we must cover from now
        until then: L days plus the early-morning hours before the delivery.
        """
        return self.lead_time + self.receipt_hour / 24

    @property
    def on_hand(self) -> np.ndarray:
        return self.inventory.sum(axis=1)

    @property
    def on_order(self) -> np.ndarray:
        return self.pipeline.sum(axis=1)


class Policy(ABC):
    name: str = "base"

    @abstractmethod
    def order(self, state: OrderState) -> np.ndarray:
        """Desired order quantity per pair (float, before case/MOQ rounding)."""
