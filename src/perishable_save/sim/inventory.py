"""Vectorised batch-inventory primitives.

Inventory is an integer matrix ``inv[P, R]``: P store x SKU pairs, R freshness
buckets. Bucket ``i`` holds units with ``i + 1`` sellable days left, i.e.
bucket 0 expires at the end of today. Each receipt is one batch dropped into
the bucket matching its remaining shelf life.
"""

from __future__ import annotations

import numpy as np


def pick(inv: np.ndarray, qty: np.ndarray, oldest_first: bool = True) -> np.ndarray:
    """Units taken from each bucket to fill ``qty`` per row.

    ``oldest_first=True`` is FEFO (first-expiry-first-out). ``False`` models a
    picker grabbing the freshest stock from the front of the shelf.
    Never takes more than is on hand; unmet quantity is simply lost.
    """
    view = inv if oldest_first else inv[:, ::-1]
    cum = np.cumsum(view, axis=1)
    taken_cum = np.minimum(cum, qty[:, None])
    take = np.diff(taken_cum, axis=1, prepend=0)
    return take if oldest_first else take[:, ::-1]


def sell(
    inv: np.ndarray,
    demand: np.ndarray,
    fefo_compliance: np.ndarray,
    rng: np.random.Generator,
    return_take: bool = False,
):
    """Serve one hour of demand in place. Returns units sold per row
    (or the (P, R) units taken from each freshness bucket if ``return_take``).

    Each unit of demand is picked correctly (oldest batch) with probability
    ``fefo_compliance``; otherwise the picker takes the freshest batch.
    """
    correct = rng.binomial(demand, fefo_compliance)
    wrong = demand - correct
    t1 = pick(inv, wrong, oldest_first=False)
    inv -= t1
    t2 = pick(inv, correct, oldest_first=True)
    inv -= t2
    if return_take:
        return t1 + t2
    return t1.sum(axis=1) + t2.sum(axis=1)


def age_one_day(inv: np.ndarray) -> np.ndarray:
    """End-of-day ageing in place. Returns units that expired (bucket 0)."""
    expired = inv[:, 0].copy()
    inv[:, :-1] = inv[:, 1:]
    inv[:, -1] = 0
    return expired


def round_orders(raw: np.ndarray, case_pack: np.ndarray, moq: np.ndarray) -> np.ndarray:
    """Supplier constraints: whole cases, at least the MOQ, zero stays zero."""
    raw = np.nan_to_num(raw, nan=0.0)
    cases = np.ceil(np.maximum(raw, 0) / case_pack - 1e-9)
    qty = (cases * case_pack).astype(np.int64)
    qty = np.where(qty > 0, np.maximum(qty, moq), 0)
    return qty.astype(np.int64)
