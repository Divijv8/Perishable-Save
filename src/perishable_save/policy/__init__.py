"""Ordering policies. Later phases add P1 ... P5 to the registry."""

from __future__ import annotations

from perishable_save.config import Config
from perishable_save.policy.base import OrderState, Policy
from perishable_save.policy.p0_gut_feel import GutFeelPolicy

__all__ = ["OrderState", "Policy", "GutFeelPolicy", "make_policy", "POLICIES"]

POLICIES = {"p0": "Gut feel (yesterday's sales + buffer)"}


def make_policy(name: str, cfg: Config) -> Policy:
    if name == "p0":
        p = cfg.policies.p0
        return GutFeelPolicy(buffer=p.buffer, panic_bump=p.panic_bump)
    raise ValueError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
