"""The store-facing view: what to order tonight, what to discount tomorrow, and why.

Numbers come straight from the P5 policy as it ran in the simulator (the same
run the results pages score). Each night we keep the policy's working - the
demand forecast, the stock it counted, what it expects to expire - and turn it
into an order sheet with short, rule-based notes. Nothing here is generated
text: every note maps to a specific number in the plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from perishable_save.data_gen import World
from perishable_save.eval.backtest import eval_window
from perishable_save.policy import SwitchPolicy, make_policy
from perishable_save.policy.base import OrderState, Policy
from perishable_save.sim import SimResult, simulate
from perishable_save.sim.inventory import round_orders

BUSIER, QUIETER = 1.25, 0.75   # flag a demand change vs last week beyond +25% / -25%


class _Recorder(Policy):
    """Runs P0 until go-live, then P5, keeping P5's working for every night."""

    def __init__(self, world: World, **p5_params):
        cfg = world.cfg
        self.deploy = eval_window(cfg, world)[0]
        self.smart = make_policy("p5", cfg, world=world, **p5_params)
        self.inner = SwitchPolicy(make_policy("p0", cfg), self.smart, self.deploy)
        self.gut = make_policy("p0", cfg)
        self.name = "p5"
        self.plans: dict[int, dict] = {}

    def order(self, state: OrderState) -> np.ndarray:
        q = self.inner.order(state)
        if state.day + 1 >= self.deploy:
            plan = dict(self.smart.last_plan)
            plan.update(
                inventory=state.inventory.copy(),
                on_the_way=state.pipeline.sum(axis=1),
                week_sales=state.sales_hist[:, -7:].mean(axis=1),
                gut_feel=self.gut.order(state),
                markdown=self.inner.markdown(state.day + 1),
            )
            self.plans[state.day] = plan
        return q

    def markdown(self, day: int):
        return self.inner.markdown(day)


@dataclass
class OrderDesk:
    """A P5 run plus its nightly working, ready to be sliced by store and night."""

    world: World
    result: SimResult
    plans: dict[int, dict] = field(repr=False)

    @property
    def nights(self) -> list[int]:
        """Days whose closing-time order P5 placed (the night before go-live onwards)."""
        return sorted(d for d in self.plans if d + 1 < self.result.received.shape[1])

    def date(self, day: int) -> pd.Timestamp:
        return self.world.calendar.dates[day]


def build_order_desk(world: World, **p5_params) -> OrderDesk:
    rec = _Recorder(world, **p5_params)
    res = simulate(world, rec)
    return OrderDesk(world, res, rec.plans)


# ----------------------------------------------------------------------------
# Notes: one short reason per line, each tied to a number in the plan
# ----------------------------------------------------------------------------
def _events(world: World, day: int, last: int) -> list[str]:
    """Calendar events between tomorrow and the end of the cover period."""
    cal = world.calendar
    out = []
    for d in range(day + 1, min(last, len(cal.dates) - 1) + 1):
        name = cal.festival_name[d]
        if name:
            out.append(f"{name} on {cal.dates[d]:%a %d %b}")
        elif cal.is_match[d]:
            out.append(f"match night {cal.dates[d]:%a %d}")
    return list(dict.fromkeys(out))[:1]


def _note(r: pd.Series) -> str:
    parts = []
    if r["order_units"] == 0:
        if r["rounded_down"]:
            parts.append(f"Skipped: a case of {r['case_pack']} would mostly expire")
        elif r["cap"] <= 0.5:
            parts.append("Shelf already holds what can sell before it expires")
        else:
            parts.append("Enough stock until the next delivery")
    else:
        if r["rounded_down"]:
            parts.append("Rounded down a case: a full extra case would mostly expire")
        elif r["uncapped"] > r["cap"] + 0.5:
            parts.append("Capped at what can sell before it expires")
    if r["expire_unsold"] >= 1:
        parts.append(f"{r['expire_unsold']:.0f} on the shelf likely to expire unsold, "
                     "not counted as stock")
    if r["promo"] > 0:
        parts.append(f"promo {r['promo']:.0%} off")
    if r["event"]:
        parts.append(r["event"])
    change = r["daily_demand"] / r["week_sales"] - 1 if r["week_sales"] >= 3 else 0.0
    if change > BUSIER - 1:
        parts.append(f"expect busier than last week (+{change:.0%})")
    elif change < QUIETER - 1:
        parts.append(f"expect quieter than last week ({change:.0%})")
    text = "; ".join(parts)
    return text[:1].upper() + text[1:]


# ----------------------------------------------------------------------------
# Tables for one store and one night
# ----------------------------------------------------------------------------
def order_sheet(desk: OrderDesk, day: int, store_id: str) -> pd.DataFrame:
    """One row per item at `store_id` for the order placed at closing on `day`."""
    plan = desk.plans[day]
    res, w = desk.result, desk.world
    pairs = res.pairs
    m = (pairs["store_id"] == store_id).to_numpy()
    idx = np.flatnonzero(m)
    lead = pairs["lead_time_days"].to_numpy()[idx]
    protection = lead + w.cfg.sim.receipt_hour / 24
    case = pairs["case_pack"].to_numpy()[idx]
    moq = pairs["moq"].to_numpy()[idx]
    S, K, D = w.shape
    promo = w.promo_disc.reshape(S * K, D)

    df = pairs.loc[idx, ["sku_id", "name", "category", "supplier_id", "shelf_life_days",
                         "unit_cost", "mrp"]].reset_index(drop=True)
    df["case_pack"] = case
    df["on_shelf"] = plan["on_hand"][idx].round().astype(int)
    df["expires_tomorrow"] = plan["inventory"][idx, 0].astype(int)
    df["on_the_way"] = plan["on_the_way"][idx].astype(int)
    df["expire_unsold"] = np.round(plan["expire_before"][idx])
    df["demand_expected"] = np.round(plan["median"][idx])
    df["demand_plan_for"] = np.round(plan["target"][idx])
    df["daily_demand"] = plan["median"][idx] / protection
    df["week_sales"] = plan["week_sales"][idx]
    df["order_units"] = res.ordered[idx, day]
    df["order_cases"] = -(-df["order_units"] // case)
    df["order_cost"] = df["order_units"] * df["unit_cost"]
    df["gut_feel_units"] = round_orders(plan["gut_feel"][idx], case, moq)
    df["arrives"] = [desk.date(day) + pd.Timedelta(days=int(L)) for L in lead]
    df["cap"] = plan["cap"][idx]
    df["uncapped"] = plan["uncapped"][idx]
    df["rounded_down"] = plan["rounded_down"][idx]
    df["promo"] = [promo[p, min(day + int(L), D - 1)] for p, L in zip(idx, lead, strict=True)]
    df["event"] = [(_events(w, day, day + int(L)) or [""])[0] for L in lead]
    df["note"] = df.apply(_note, axis=1)
    return df.sort_values(["order_units", "category", "name"],
                          ascending=[False, True, True]).reset_index(drop=True)


def markdown_list(desk: OrderDesk, day: int, store_id: str) -> pd.DataFrame:
    """Batches to show at a discount tomorrow (day + 1), from tonight's plan."""
    plan = desk.plans[day]
    md = plan["markdown"]
    pairs = desk.result.pairs
    cols = ["sku_id", "name", "category", "units", "days_left", "discount", "price_now",
            "price_marked_down"]
    if md is None:
        return pd.DataFrame(columns=cols)
    md = np.broadcast_to(np.atleast_2d(md), plan["inventory"].shape)
    S, K, D = desk.world.shape
    price = desk.world.price.reshape(S * K, D)[:, min(day + 1, D - 1)]
    rows = []
    for p in np.flatnonzero((pairs["store_id"] == store_id).to_numpy()):
        for b in np.flatnonzero(md[p] > 0):
            units = int(plan["inventory"][p, b])
            if units <= 0:
                continue
            rows.append({"sku_id": pairs.at[p, "sku_id"], "name": pairs.at[p, "name"],
                         "category": pairs.at[p, "category"], "units": units,
                         "days_left": int(b + 1), "discount": float(md[p, b]),
                         "price_now": float(price[p]),
                         "price_marked_down": round(float(price[p]) * (1 - md[p, b]), 2)})
    return pd.DataFrame(rows, columns=cols).sort_values(["days_left", "units"],
                                                       ascending=[True, False])


def day_recap(desk: OrderDesk, day: int, store_id: str) -> pd.DataFrame:
    """What the store saw today (POS and shelf only - no hidden demand)."""
    res = desk.result
    pairs = res.pairs
    idx = np.flatnonzero((pairs["store_id"] == store_id).to_numpy())
    df = pairs.loc[idx, ["sku_id", "name", "category"]].reset_index(drop=True)
    df["sold"] = res.sold[idx, day].sum(axis=1)
    df["binned"] = res.expired[idx, day] + res.damaged[idx, day]
    df["empty_hours"] = (res.on_hand_end[idx, day] == 0).sum(axis=1)
    df["sold_on_markdown"] = res.markdown_units[idx, day]
    return df


def supplier_csv(sheet: pd.DataFrame, store_id: str, day: pd.Timestamp) -> bytes:
    """The order as suppliers want it: one line per item with cases, sorted by supplier."""
    out = sheet[sheet["order_units"] > 0].sort_values(["supplier_id", "name"])
    out = pd.DataFrame({
        "store": store_id,
        "order_date": f"{day:%Y-%m-%d}",
        "supplier": out["supplier_id"],
        "sku": out["sku_id"],
        "item": out["name"],
        "cases": out["order_cases"],
        "case_pack": out["case_pack"],
        "units": out["order_units"],
        "deliver_on": [f"{d:%Y-%m-%d}" for d in out["arrives"]],
        "unit_cost_inr": out["unit_cost"],
        "line_total_inr": out["order_cost"].round(2),
    })
    return out.to_csv(index=False).encode("utf-8")
