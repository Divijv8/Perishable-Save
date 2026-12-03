"""KPIs over any day window of a simulation run.

These use the hidden true demand, so they are for *evaluation only*; a policy
never sees them.
"""

from __future__ import annotations

import numpy as np

from perishable_save.sim.engine import SimResult


def on_hand_at_day_start(res: SimResult, day: int) -> np.ndarray:
    """(P,) units on the shelf at 00:00 of `day` (after the previous night's expiry)."""
    if day == 0:
        return res.initial_on_hand
    prev = day - 1
    return res.on_hand_end[:, prev, 23] - res.damaged[:, prev] - res.expired[:, prev]


def window_kpis(
    res: SimResult,
    start: int = 0,
    end: int | None = None,
    mask: np.ndarray | None = None,
) -> dict:
    """Waste, fill rate, stock-outs and money for days [start, end) and pairs in `mask`."""
    P, D = res.received.shape
    end = D if end is None else end
    if not 0 <= start < end <= D:
        raise ValueError(f"bad window [{start}, {end}) for {D} days")
    m = np.ones(P, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    sl = slice(start, end)

    cost = res.pairs["unit_cost"].to_numpy()[m]
    price = res.world.price.reshape(P, D)[m, sl]
    sold_d = res.sold[m, sl].sum(axis=2)
    demand_d = res.true_demand[m, sl].sum(axis=2)
    received = res.received[m, sl]
    waste_d = res.expired[m, sl] + res.damaged[m, sl]

    available = on_hand_at_day_start(res, start)[m].sum() + received.sum()
    sold = sold_d.sum()
    demand = demand_d.sum()
    waste_units = waste_d.sum()
    revenue = float((sold_d * price).sum())
    purchase = float((received.sum(axis=1) * cost).sum())
    waste_value = float((waste_d.sum(axis=1) * cost).sum())
    on_hand = res.on_hand_end[m, sl]
    so_hours = int((on_hand == 0).sum())
    total_hours = int(on_hand.size)

    return {
        "pairs": int(m.sum()),
        "days": int(end - start),
        "units_available": int(available),
        "units_sold": int(sold),
        "units_expired": int(res.expired[m, sl].sum()),
        "units_damaged": int(res.damaged[m, sl].sum()),
        "true_demand": int(demand),
        "lost_sales_units": int(demand - sold),
        "waste_pct": round(100 * waste_units / max(available, 1), 2),
        "fill_rate_pct": round(100 * sold / max(demand, 1), 2),
        "stockout_hours": so_hours,
        "stockout_hours_pct": round(100 * so_hours / max(total_hours, 1), 2),
        "avg_units_on_hand": round(float(on_hand.mean()) * int(m.sum()), 1),
        "waste_value_inr": round(waste_value, 0),
        "revenue_inr": round(revenue, 0),
        "purchase_cost_inr": round(purchase, 0),
        "gross_profit_inr": round(revenue - purchase, 0),
    }


def kpis_by(res: SimResult, column: str, start: int = 0, end: int | None = None) -> dict:
    """window_kpis split by a pairs column, e.g. 'category' or 'store_id'."""
    col = res.pairs[column]
    return {v: window_kpis(res, start, end, (col == v).to_numpy()) for v in col.unique()}
