"""Hourly discrete-time dark-store simulator.

Daily cycle for every store x SKU pair:

    00:00 ... 05:59   sell from what's left on the shelf
    06:00             supplier delivery lands (may slip a day on heavy-rain days;
                      trimmed if the cold room is full), each batch with its own expiry
    06:00 ... 23:59   sell hour by hour, FEFO with a store-specific compliance rate
    end of day        random damage, then bucket-0 stock expires and everything ages
    order cutoff      the policy sees today's sales / stock-outs / shelf and orders;
                      the order arrives `lead_time` days later at 06:00

Sales are capped by stock on hand, which is how true demand becomes *censored*
observed sales.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from perishable_save.data_gen import World
from perishable_save.policy.base import OrderState, Policy
from perishable_save.sim.inventory import age_one_day, pick, round_orders, sell

SIM_STREAM = 10


@dataclass
class SimResult:
    """Everything one policy did over the year, per store x SKU pair (P), day (D)
    and hour. Hidden `true_demand` is kept next to what the POS saw (`sold`) so
    evaluation can score against the truth."""
    world: World
    policy_name: str
    pairs: pd.DataFrame
    initial_on_hand: np.ndarray   # (P,)
    final_on_hand: np.ndarray     # (P,)
    sold: np.ndarray              # (P, D, 24)
    on_hand_end: np.ndarray       # (P, D, 24) stock left at the end of each hour
    received: np.ndarray          # (P, D)
    rejected: np.ndarray          # (P, D) trimmed for lack of cold-storage room
    delayed: np.ndarray           # (P, D) units whose delivery slipped to the next day
    rem_at_receipt: np.ndarray    # (P, D) sellable days left on the batch received
    ordered_raw: np.ndarray       # (P, D) policy's wish before rounding
    ordered: np.ndarray           # (P, D) actual order after case pack / MOQ
    expired: np.ndarray           # (P, D)
    damaged: np.ndarray           # (P, D)
    # Markdowns (P5). Zero for every other policy.
    induced_sold: np.ndarray | None = None    # (P, D, 24) extra units sold *because* of a discount
    markdown_units: np.ndarray | None = None  # (P, D) units sold at a discount (base + induced)
    markdown_value: np.ndarray | None = None  # (P, D) INR given away as discount
    # (P, D, R) stock left at closing time by sellable days left (bucket 0 dies tonight)
    stock_by_age: np.ndarray | None = None

    def __post_init__(self):
        P, D = self.received.shape
        if self.induced_sold is None:
            self.induced_sold = np.zeros((P, D, 24), dtype=np.int32)
        if self.markdown_units is None:
            self.markdown_units = np.zeros((P, D), dtype=np.int64)
        if self.markdown_value is None:
            self.markdown_value = np.zeros((P, D))

    @property
    def base_sold(self) -> np.ndarray:
        """(P, D, 24) sales to demand that existed without a discount."""
        return self.sold - self.induced_sold

    @property
    def true_demand(self) -> np.ndarray:
        S, K, D = self.world.shape
        return self.world.true_demand.reshape(S * K, D, 24)


def build_pairs(world: World) -> pd.DataFrame:
    """One row per store x SKU pair, store-major (p = s * K + k)."""
    st = world.stores.reset_index(drop=True)
    sk = world.skus.reset_index(drop=True)
    pairs = st.merge(sk, how="cross")
    S, K = len(st), len(sk)
    pairs["store_idx"] = np.repeat(np.arange(S), K)
    pairs["sku_idx"] = np.tile(np.arange(K), S)
    return pairs


def simulate(world: World, policy: Policy, seed_offset: int = 0) -> SimResult:
    """Run `policy` over the whole calendar, hour by hour.

    Each day: receive deliveries at the receipt hour, sell hourly demand from the
    shelf (FEFO with each store's compliance rate, plus markdown buyers), apply
    damage, bin what expired, then place tonight's order through case-pack and
    MOQ rounding. Deterministic for a given world, policy and `seed_offset`."""
    cfg = world.cfg
    rng = np.random.default_rng([cfg.seed, SIM_STREAM, seed_offset])
    S, K, D = world.shape
    P = S * K
    pairs = build_pairs(world)

    shelf = pairs["shelf_life_days"].to_numpy()
    lead = pairs["lead_time_days"].to_numpy()
    case = pairs["case_pack"].to_numpy()
    moq = pairs["moq"].to_numpy()
    fefo = pairs["fefo_compliance"].to_numpy()
    fresh_lo = pairs["freshness_at_receipt_lo"].to_numpy()
    fresh_hi = pairs["freshness_at_receipt_hi"].to_numpy()
    damage_rate = np.array([cfg.categories[c].damage_rate for c in pairs["category"]])
    store_idx = pairs["store_idx"].to_numpy()
    capacity = world.stores["cold_storage_capacity"].to_numpy()

    R = int(shelf.max())
    max_lead = int(lead.max())
    true = world.true_demand.reshape(P, D, 24)
    heavy_rain = world.calendar.is_heavy_rain
    delay_p = cfg.weather.delivery_delay_prob_heavy
    rows = np.arange(P)
    mu = world.mu.reshape(P, D, 24)
    price = world.price.reshape(P, D)
    elasticity = np.array([cfg.categories[c].elasticity for c in pairs["category"]])
    visibility = cfg.markdown.visibility if cfg.markdown is not None else 0.0

    def batch_bucket() -> np.ndarray:
        frac = rng.uniform(fresh_lo, fresh_hi)
        rem = np.clip(np.ceil(shelf * frac), 1, shelf).astype(int)
        return rem

    # ---- initial state: a store that has been running a while ---------------
    exp_daily = world.mu[:, :, 0, :].sum(axis=-1).reshape(P)
    inv = np.zeros((P, R), dtype=np.int64)
    init_qty = np.rint(cfg.sim.initial_days_of_cover * exp_daily).astype(np.int64)
    init_rem = batch_bucket()
    inv[rows, init_rem - 1] += init_qty
    initial_on_hand = inv.sum(axis=1).copy()

    arrivals = np.zeros((P, D + max_lead + 2), dtype=np.int64)
    seed_orders = round_orders(exp_daily, case, moq)
    for j in range(max_lead):
        arrivals[:, j] += np.where(j < lead, seed_orders, 0)

    # ---- records -------------------------------------------------------------
    sold = np.zeros((P, D, 24), dtype=np.int32)
    on_hand_end = np.zeros((P, D, 24), dtype=np.int32)
    received = np.zeros((P, D), dtype=np.int64)
    rejected = np.zeros((P, D), dtype=np.int64)
    delayed = np.zeros((P, D), dtype=np.int64)
    rem_rec = np.zeros((P, D), dtype=np.int16)
    ordered_raw = np.zeros((P, D))
    ordered = np.zeros((P, D), dtype=np.int64)
    expired = np.zeros((P, D), dtype=np.int64)
    damaged = np.zeros((P, D), dtype=np.int64)
    sales_hist = np.zeros((P, D), dtype=np.int64)
    stockout_hist = np.zeros((P, D), dtype=np.int64)
    induced = np.zeros((P, D, 24), dtype=np.int32)
    base_sold = np.zeros((P, D, 24), dtype=np.int32)
    md_units = np.zeros((P, D), dtype=np.int64)
    md_value = np.zeros((P, D))
    stock_by_age = np.zeros((P, D, R), dtype=np.int32)

    receipt_hour = cfg.sim.receipt_hour

    for d in range(D):
        md = policy.markdown(d)
        if md is not None:
            # (R,) for every pair or (P, R) per pair; bucket i = i+1 days left.
            md = np.atleast_2d(np.asarray(md, dtype=float))
            md = np.pad(md, ((0, 0), (0, max(R - md.shape[1], 0))))[:, :R]
            md = np.broadcast_to(md, (P, R))
            md_on = md > 0
        for h in range(24):
            if h == receipt_hour:
                incoming = arrivals[:, d].copy()
                # Supply shock: some deliveries slip a day in heavy rain.
                if heavy_rain[d]:
                    slip = (rng.random(P) < delay_p) & (incoming > 0)
                    arrivals[slip, d + 1] += incoming[slip]
                    delayed[slip, d] = incoming[slip]
                    incoming[slip] = 0
                # Cold-storage cap: trim proportionally per store if the room is full.
                store_on_hand = np.bincount(store_idx, inv.sum(axis=1), minlength=S)
                store_incoming = np.bincount(store_idx, incoming, minlength=S)
                room = np.maximum(capacity - store_on_hand, 0)
                frac = np.where(
                    store_incoming > 0,
                    np.minimum(1.0, room / np.maximum(store_incoming, 1)),
                    1.0,
                )
                accepted = np.floor(incoming * frac[store_idx]).astype(np.int64)
                rejected[:, d] = incoming - accepted
                rem = batch_bucket()
                inv[rows, rem - 1] += accepted
                received[:, d] = accepted
                rem_rec[:, d] = np.where(accepted > 0, rem, 0)

            demand_h = true[:, d, h].astype(np.int64)
            if md is None or not md_on.any():  # no RNG drawn: history stays identical
                sold[:, d, h] = sell(inv, demand_h, fefo, rng)
                base_sold[:, d, h] = sold[:, d, h]
            else:
                take = sell(inv, demand_h, fefo, rng, return_take=True)
                # A visible discount pulls in extra buyers. Lift follows the same
                # constant-elasticity curve as promos, damped by how many shoppers
                # actually see the "expiring soon" badge. Only marked-down stock
                # can serve them (oldest first: that is what is on offer).
                stocked = (inv > 0) & md_on
                disc = np.where(stocked, md, 0.0).max(axis=1)
                lift = (1 - disc) ** (-elasticity) - 1
                extra = rng.poisson(mu[:, d, h] * visibility * lift)
                md_inv = np.where(md_on, inv, 0)
                t3 = pick(md_inv, extra, oldest_first=True)
                inv -= t3
                take = take + t3
                n_extra = t3.sum(axis=1)
                induced[:, d, h] = n_extra
                sold[:, d, h] = take.sum(axis=1)
                base_sold[:, d, h] = sold[:, d, h] - n_extra
                md_units[:, d] += (take * md_on).sum(axis=1)
                md_value[:, d] += (take * md).sum(axis=1) * price[:, d]
            on_hand_end[:, d, h] = inv.sum(axis=1)

        stock_by_age[:, d] = inv
        # Managers (and policies) forecast *base* demand: units pulled in by a
        # discount are tagged in the POS and kept out of the history.
        sales_hist[:, d] = base_sold[:, d].sum(axis=1)
        stockout_hist[:, d] = (on_hand_end[:, d] == 0).sum(axis=1)

        dmg = rng.binomial(inv, damage_rate[:, None])
        inv -= dmg
        damaged[:, d] = dmg.sum(axis=1)
        expired[:, d] = age_one_day(inv)

        state = OrderState(
            day=d,
            dates=world.calendar.dates,
            pairs=pairs,
            sales_hist=sales_hist[:, : d + 1],
            stockout_hours_hist=stockout_hist[:, : d + 1],
            inventory=inv.copy(),
            pipeline=arrivals[:, d + 1 : d + 2 + max_lead].copy(),
            lead_time=lead,
            receipt_hour=receipt_hour,
            sold_hourly=base_sold[:, : d + 1],
            on_hand_hourly=on_hand_end[:, : d + 1],
        )
        raw = np.asarray(policy.order(state), dtype=float)
        q = round_orders(raw, case, moq)
        ordered_raw[:, d] = raw
        ordered[:, d] = q
        arrivals[rows, d + lead] += q

    return SimResult(
        world=world,
        policy_name=policy.name,
        pairs=pairs,
        initial_on_hand=initial_on_hand,
        final_on_hand=inv.sum(axis=1),
        sold=sold,
        on_hand_end=on_hand_end,
        received=received,
        rejected=rejected,
        delayed=delayed,
        rem_at_receipt=rem_rec,
        ordered_raw=ordered_raw,
        ordered=ordered,
        expired=expired,
        damaged=damaged,
        induced_sold=induced,
        markdown_units=md_units,
        markdown_value=md_value,
        stock_by_age=stock_by_age,
    )
