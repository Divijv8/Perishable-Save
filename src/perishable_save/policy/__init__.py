"""Ordering policies P0 ... P5 and the registry the CLI / backtest use."""

from __future__ import annotations

from perishable_save.config import Config
from perishable_save.policy.base import OrderState, Policy
from perishable_save.policy.p0_gut_feel import GutFeelPolicy
from perishable_save.policy.p1_moving_average import MovingAveragePolicy
from perishable_save.policy.switch import SwitchPolicy

__all__ = [
    "OrderState",
    "Policy",
    "GutFeelPolicy",
    "MovingAveragePolicy",
    "SwitchPolicy",
    "make_policy",
    "POLICIES",
    "TRAINED",
    "SMART",
]

POLICIES = {
    "p0": "Gut feel (today's sales + flat buffer)",
    "p1": "Moving average + safety stock",
    "p2": "Newsvendor on LightGBM quantiles, trained on raw sales",
    "p3": "Newsvendor on LightGBM quantiles, trained on recovered demand",
    "p3cr": "P3 with a per-SKU critical ratio Cu / (Cu + Co)",
    "p4": "P3cr + shelf-life-aware ordering",
    "p5": "P4 + markdowns on batches projected to expire",
}
# Policies that need a trained forecaster -> which demand history it learns from.
TRAINED = {"p2": "raw", "p3": "recovered", "p3cr": "recovered", "p4": "recovered",
           "p5": "recovered"}
# Ablation steps: what each smart policy switches on.
SMART = {
    "p3cr": {"per_sku_cr": True, "shelf_aware": False, "markdowns": False},
    "p4": {"per_sku_cr": True, "shelf_aware": True, "markdowns": False},
    "p5": {"per_sku_cr": True, "shelf_aware": True, "markdowns": True},
}


def make_policy(name: str, cfg: Config, world=None, **overrides) -> Policy:
    """Build a policy from config; keyword overrides win (used by parameter sweeps).

    Trained policies (p2, p3) need the `world` to train/fetch their forecaster.
    """
    if name == "p0":
        params = cfg.policies.p0.model_dump() | overrides
        return GutFeelPolicy(**params)
    if name == "p1":
        params = cfg.policies.p1.model_dump() | overrides
        params["window_days"] = int(params["window_days"])
        return MovingAveragePolicy(**params)
    if name in TRAINED:
        if world is None:
            raise ValueError(f"policy {name} needs world= to train its forecaster")
        from perishable_save.forecast import get_forecaster
        from perishable_save.policy.p23_newsvendor import NewsvendorPolicy

        params = getattr(cfg.policies, name).model_dump() | overrides
        if name in SMART:
            from perishable_save.policy.p45_smart import SmartNewsvendor
            from perishable_save.sim.engine import build_pairs

            md = cfg.markdown
            return SmartNewsvendor(
                get_forecaster(world, TRAINED[name]), build_pairs(world), name=name,
                **params, **SMART[name],
                schedule=md.schedule if md else None,
                markdown_demand_haircut=md.demand_haircut if md else 0.8,
            )
        return NewsvendorPolicy(get_forecaster(world, TRAINED[name]),
                                service_level=params["service_level"], name=name)
    raise ValueError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
