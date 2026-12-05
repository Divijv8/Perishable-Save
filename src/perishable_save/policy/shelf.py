"""Project the shelf forward a few days to see which units will die unsold.

Inputs are what a manager sees at night: stock by days-to-expiry, the open
orders, and a demand estimate. Stock is consumed oldest-first (FEFO) at the
expected daily rate; whatever is still there after its last sellable day is
projected waste.

Offsets count days from tomorrow (offset 1). After tonight's ageing, bucket
``i`` is last sellable on offset ``i + 1``. Pipeline column ``j`` lands on
offset ``j + 1`` with ``rem_new`` days of life, so it is last sellable on
offset ``j + rem_new``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Projection:
    """Where tonight's stock is headed if demand runs at its expected rate."""
    expiring: np.ndarray     # (P, T+1) units projected to expire at the end of offset t
    ahead: np.ndarray        # (P,) older stock still on the shelf when tonight's order lands
    expire_before: np.ndarray  # (P,) projected waste up to and including the arrival day


def project_expiry(
    inv: np.ndarray,
    pipeline: np.ndarray,
    mu_daily: np.ndarray,
    rem_new: np.ndarray,
    lead: np.ndarray,
    horizon: int | None = None,
) -> Projection:
    """Project the shelf forward oldest batch first (FEFO) at `mu_daily` units a day.

    `inv` is stock by days of life left, `pipeline` orders not yet delivered and
    `rem_new` the life a new delivery arrives with. Returns what expires on each
    future day, what is still ahead of tonight's order when it lands, and the
    projected waste before it arrives."""
    P, R = inv.shape
    lead = np.asarray(lead, dtype=int)
    rem_new = np.asarray(rem_new, dtype=int)
    H = pipeline.shape[1]
    T = int(max(horizon or 0, lead.max(), R))
    # Stock indexed by its last sellable offset.
    L = np.zeros((P, T + H + int(rem_new.max()) + 2))
    L[:, 1 : R + 1] = inv
    rows = np.arange(P)
    expiring = np.zeros((P, T + 1))
    ahead = np.zeros(P)
    mu = np.maximum(np.asarray(mu_daily, dtype=float), 0.0)

    for t in range(1, T + 1):
        j = t - 1
        if j < H:
            np.add.at(L, (rows, j + rem_new), pipeline[:, j])
        on_arrival = lead == t
        ahead[on_arrival] = L[on_arrival, t:].sum(axis=1)
        # FEFO: the earliest-expiring stock goes first.
        avail = L[:, t:]
        cum = np.cumsum(avail, axis=1)
        taken = np.diff(np.minimum(cum, mu[:, None]), axis=1, prepend=0.0)
        L[:, t:] = avail - taken
        expiring[:, t] = L[:, t]
        L[:, t] = 0.0

    upto = np.arange(T + 1)[None, :] <= lead[:, None]
    return Projection(expiring=expiring, ahead=ahead,
                      expire_before=(expiring * upto).sum(axis=1))
