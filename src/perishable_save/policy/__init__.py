"""Ordering policies. Later phases add P2 ... P5 to the registry."""

from __future__ import annotations

from perishable_save.config import Config
from perishable_save.policy.base import OrderState, Policy
from perishable_save.policy.p0_gut_feel import GutFeelPolicy
from perishable_save.policy.p1_moving_average import MovingAveragePolicy

__all__ = [
    "OrderState",
    "Policy",
    "GutFeelPolicy",
    "MovingAveragePolicy",
    "make_policy",
    "POLICIES",
]

POLICIES = {
    "p0": "Gut feel (today's sales + flat buffer)",
    "p1": "Moving average + safety stock",
}


def make_policy(name: str, cfg: Config, **overrides) -> Policy:
    """Build a policy from config; keyword overrides win (used by parameter sweeps)."""
    if name == "p0":
        params = cfg.policies.p0.model_dump() | overrides
        return GutFeelPolicy(**params)
    if name == "p1":
        params = cfg.policies.p1.model_dump() | overrides
        params["window_days"] = int(params["window_days"])
        return MovingAveragePolicy(**params)
    raise ValueError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
