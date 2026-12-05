"""P4 / P5 - the "smart" newsvendor. Each step can be switched on alone, which
is what the ablation table measures:

  per_sku_cr   tau = Cu / (Cu + Co) per store x SKU instead of one global
               service level (see costs.py). Milk gets a lean target,
               onions a generous one.
  shelf_aware  (P4) project the shelf forward with FEFO (see shelf.py):
               - stock that will expire before it can sell is not cover;
               - never order more than can sell before the batch dies,
                 given the older stock that sells first;
               - when a whole case would overshoot that cap, round the case
                 *down* if the shelf can still cover the period.
  markdowns    (P5) each night, flag the batches projected to die unsold
               and put them on "expiring soon" discount the next day
               (default 20% off at 2 days left, 40% off on the last day).
               Fresh-from-supplier stock is never discounted.

All three share P3's LightGBM quantile forecaster on recovered demand.
"""

from __future__ import annotations

import numpy as np

from perishable_save.forecast.model import interp_grid
from perishable_save.policy.base import OrderState, Policy
from perishable_save.policy.costs import critical_ratio, remaining_life_at_receipt, unit_costs
from perishable_save.policy.p23_newsvendor import _LOOKBACK
from perishable_save.policy.shelf import project_expiry

DEFAULT_SCHEDULE = {1: 0.40, 2: 0.20}   # days left -> discount
_N_SAMPLES = 20                          # demand draws for the rounding decision


class SmartNewsvendor(Policy):
    """P3cr / P4 / P5: the newsvendor with per-SKU costs, shelf life and markdowns.

    Flags switch each idea on: `per_sku_cr` sets each item's quantile from its own
    Cu / (Cu + Co); `shelf_aware` ignores stock that will expire unsold, caps the
    order at what can sell before it expires and rounds cases by expected cost;
    `markdowns` discounts batches projected to expire. The last plan is kept in
    `last_plan` for the store-facing order sheet."""
    def __init__(
        self,
        forecaster,
        pairs,
        name: str = "p4",
        service_level: float = 0.95,
        stockout_penalty: float = 1.0,
        salvage_frac: float = 0.0,
        per_sku_cr: bool = True,
        shelf_aware: bool = True,
        markdowns: bool = False,
        schedule: dict[int, float] | None = None,
        markdown_demand_haircut: float = 0.8,
    ):
        self.forecaster = forecaster
        self.name = name
        self.service_level = service_level
        self.per_sku_cr = per_sku_cr
        self.shelf_aware = shelf_aware
        self.markdowns = markdowns
        self.case = pairs["case_pack"].to_numpy()
        self.moq = pairs["moq"].to_numpy()
        self.shelf = pairs["shelf_life_days"].to_numpy()
        self.rem_new = remaining_life_at_receipt(pairs)
        protection = forecaster.ctx.protection
        self.cu, _ = unit_costs(pairs, protection, stockout_penalty, salvage_frac)
        self.waste_cost = pairs["unit_cost"].to_numpy(dtype=float) * (1.0 - salvage_frac)
        self.tau = (critical_ratio(pairs, protection, stockout_penalty, salvage_frac)
                    if per_sku_cr else np.full(len(pairs), service_level))
        self.median_idx = list(forecaster.model.quantiles).index(0.5)
        self.haircut = markdown_demand_haircut
        # Discount by bucket (bucket b = b+1 days left), only for aged stock.
        R = int(self.shelf.max())
        sched = schedule or DEFAULT_SCHEDULE
        days_left = np.arange(1, R + 1)
        base = np.array([sched.get(int(k), 0.0) for k in days_left])
        self.md_template = np.where(days_left[None, :] < self.shelf[:, None], base[None, :], 0.0)
        self._md_for: tuple[int, np.ndarray] | None = None
        # The working behind the most recent order, for the store-facing order sheet.
        self.last_plan: dict | None = None

    # ------------------------------------------------------------------
    def order(self, state: OrderState) -> np.ndarray:
        if state.sold_hourly is None or state.on_hand_hourly is None:
            raise ValueError("SmartNewsvendor needs hourly history in OrderState")
        fc = self.forecaster
        series = fc.series(state.sold_hourly[:, -_LOOKBACK:], state.on_hand_hourly[:, -_LOOKBACK:])
        grid = fc.quantile_grid(series, state.day)            # (P, G) protection demand
        target = interp_grid(grid, fc.model.quantiles, self.tau)
        position = state.on_hand + state.on_order
        P = len(target)
        self.last_plan = {
            "day": state.day,
            "median": grid[:, self.median_idx].copy(),   # expected demand until next delivery
            "target": target,                            # plan-for level (tau-quantile)
            "tau": self.tau,
            "on_hand": state.on_hand.astype(float),
            "on_order": state.on_order.astype(float),
            "expire_before": np.zeros(P),
            "cap": np.full(P, np.inf),
            "uncapped": np.maximum(target - position, 0.0),
            "rounded_down": np.zeros(P, dtype=bool),
        }
        if not (self.shelf_aware or self.markdowns):
            return np.maximum(target - position, 0.0)

        protection = fc.ctx.protection
        med_daily = grid[:, self.median_idx] / protection
        proj = project_expiry(state.inventory, state.pipeline, med_daily, self.rem_new,
                              state.lead_time)
        if self.markdowns:
            self._plan_markdowns(state, med_daily)
        if not self.shelf_aware:
            return np.maximum(target - position, 0.0)

        eff_pos = position - proj.expire_before     # dying stock is not cover
        raw = np.maximum(target - eff_pos, 0.0)
        # Never buy more than can sell before the batch dies (older stock sells first).
        q_daily = target / protection
        cap = np.maximum(q_daily * self.rem_new - proj.ahead, 0.0)
        self.last_plan.update(expire_before=proj.expire_before.copy(), cap=cap,
                              uncapped=raw.copy())
        raw = np.minimum(raw, cap)
        out = self._round_shelf_aware(raw, eff_pos, grid, state.lead_time)
        self.last_plan["rounded_down"] = out < raw - 1e-9
        return out

    def _demand_samples(self, grid: np.ndarray) -> np.ndarray:
        """(P, N) equally likely protection-period demand draws from the quantile grid.
        The model only learns tau >= 0.5; the lower half is mirrored around the median."""
        qs = self.forecaster.model.quantiles
        u = (np.arange(_N_SAMPLES) + 0.5) / _N_SAMPLES
        P = grid.shape[0]
        out = np.empty((P, _N_SAMPLES))
        med = grid[:, self.median_idx]
        for i, ui in enumerate(u):
            if ui >= 0.5:
                out[:, i] = interp_grid(grid, qs, ui)
            else:
                out[:, i] = np.maximum(2 * med - interp_grid(grid, qs, 1 - ui), 0.0)
        return out

    def _round_shelf_aware(self, raw, eff_pos, grid, lead) -> np.ndarray:
        """Suppliers sell whole cases. Instead of always rounding up, pick the case
        count (down or up) with the lower expected cost:

            Cu x E[units short before the next delivery]
          + Co x E[units of the new batch still unsold when it expires]
        """
        up = np.ceil(raw / self.case - 1e-9) * self.case
        up = np.where(up > 0, np.maximum(up, self.moq), 0)
        down = np.floor(raw / self.case + 1e-9) * self.case
        down = np.where(down >= self.moq, down, 0)
        if not np.any(up != down):
            return raw
        dp = self._demand_samples(grid)                          # protection-period demand
        protection = self.forecaster.ctx.protection
        life = (lead - 1 + self.rem_new) / protection          # until the new batch expires
        dl = dp * life[:, None]

        def cost(q):
            y = (eff_pos + q)[:, None]
            short = np.maximum(dp - y, 0.0).mean(axis=1)
            waste = np.minimum(q[:, None], np.maximum(y - dl, 0.0)).mean(axis=1)
            return self.cu * short + self.waste_cost * waste

        go_down = (up != down) & (cost(down) < cost(up))
        return np.where(go_down, down, raw)

    def _plan_markdowns(self, state: OrderState, med_daily: np.ndarray) -> None:
        """Flag tomorrow's at-risk batches: projected to expire even if demand is
        a bit soft (haircut), considering only the stock already on the shelf."""
        inv = state.inventory
        proj = project_expiry(inv, np.zeros((inv.shape[0], 0)), med_daily * self.haircut,
                              self.rem_new, state.lead_time, horizon=inv.shape[1])
        R = inv.shape[1]
        at_risk = proj.expiring[:, 1 : R + 1] >= 0.5     # bucket b expires at offset b+1
        self._md_for = (state.day + 1, np.where(at_risk, self.md_template[:, :R], 0.0))

    def markdown(self, day: int):
        if self._md_for is None or self._md_for[0] != day:
            return None
        return self._md_for[1]
