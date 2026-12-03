"""Store and SKU master tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from perishable_save.config import Config


def expected_daily_units(cfg: Config) -> np.ndarray:
    """Rough (S, K) daily demand before calendar effects. Used for sizing."""
    out = np.zeros((len(cfg.stores), len(cfg.skus)))
    for s, st in enumerate(cfg.stores):
        for k, sku in enumerate(cfg.skus):
            out[s, k] = (
                sku.base_daily
                * st.scale
                * st.category_mult[sku.category]
                * st.sku_mult.get(sku.id, 1.0)
            )
    return out


def build_stores(cfg: Config) -> pd.DataFrame:
    exp = expected_daily_units(cfg)
    rows = []
    for s, st in enumerate(cfg.stores):
        rows.append(
            {
                "store_id": st.id,
                "store_name": st.name,
                "profile": st.profile,
                "area_sqft": st.area_sqft,
                "fefo_compliance": st.fefo_compliance,
                # cold storage sized as N days of average total throughput (units)
                "cold_storage_capacity": int(
                    round(cfg.sim.cold_storage_days_of_cover * exp[s].sum())
                ),
            }
        )
    return pd.DataFrame(rows)


def build_skus(cfg: Config) -> pd.DataFrame:
    rows = []
    for sku in cfg.skus:
        cat = cfg.categories[sku.category]
        rows.append(
            {
                "sku_id": sku.id,
                "name": sku.name,
                "category": sku.category,
                "shelf_life_days": sku.shelf_life_days,
                "unit_cost": sku.unit_cost,
                "mrp": sku.mrp,
                "margin_pct": round((sku.mrp - sku.unit_cost) / sku.mrp, 3),
                "case_pack": sku.case_pack,
                "moq": sku.moq,
                "lead_time_days": sku.lead_time_days,
                "freshness_at_receipt_lo": cat.freshness_at_receipt[0],
                "freshness_at_receipt_hi": cat.freshness_at_receipt[1],
                "supplier_id": f"SUP-{sku.category[:3].upper()}",
            }
        )
    return pd.DataFrame(rows)
