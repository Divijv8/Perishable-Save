"""Turn a SimResult into the tables a real dark store would log, plus KPIs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from perishable_save.sim.engine import SimResult
from perishable_save.sim.metrics import kpis_by, window_kpis


def _pair_ids(res: SimResult):
    return res.pairs["store_id"].to_numpy(), res.pairs["sku_id"].to_numpy()


def sales_hourly_frame(res: SimResult) -> pd.DataFrame:
    """Observed (censored) sales - what the store's POS actually recorded."""
    P, D, H = res.sold.shape
    store_ids, sku_ids = _pair_ids(res)
    p_idx, d_idx, h_idx = (a.ravel() for a in np.indices((P, D, H)))
    S, K, _ = res.world.shape
    price = res.world.price.reshape(P, D)
    disc = res.world.promo_disc.reshape(P, D)
    on_hand = res.on_hand_end.ravel()
    return pd.DataFrame(
        {
            "timestamp": res.world.calendar.dates[d_idx] + pd.to_timedelta(h_idx, unit="h"),
            "store_id": pd.Categorical(store_ids[p_idx]),
            "sku_id": pd.Categorical(sku_ids[p_idx]),
            "units_sold": res.sold.ravel(),
            "price": price[p_idx, d_idx].astype(np.float32),
            "promo_flag": disc[p_idx, d_idx] > 0,
            "on_hand_end": on_hand,
            "stockout_flag": on_hand == 0,
        }
    )


def _daily_frame(res: SimResult, values: dict[str, np.ndarray]) -> pd.DataFrame:
    P, D = res.received.shape
    store_ids, sku_ids = _pair_ids(res)
    p_idx, d_idx = (a.ravel() for a in np.indices((P, D)))
    df = pd.DataFrame(
        {
            "date": res.world.calendar.dates[d_idx],
            "store_id": store_ids[p_idx],
            "sku_id": sku_ids[p_idx],
        }
    )
    for k, v in values.items():
        df[k] = v.ravel()
    return df


def receipts_frame(res: SimResult) -> pd.DataFrame:
    df = _daily_frame(
        res,
        {
            "qty_received": res.received,
            "qty_rejected_no_space": res.rejected,
            "shelf_life_remaining_days": res.rem_at_receipt,
        },
    )
    df = df[df["qty_received"] > 0].copy()
    df = df.rename(columns={"date": "received_date"})
    df["received_at"] = df["received_date"] + pd.Timedelta(hours=res.world.cfg.sim.receipt_hour)
    # Last day the batch can be sold.
    df["expiry_date"] = df["received_date"] + pd.to_timedelta(
        df["shelf_life_remaining_days"] - 1, unit="D"
    )
    return df[["store_id", "sku_id", "received_at", "qty_received", "qty_rejected_no_space",
               "shelf_life_remaining_days", "expiry_date"]].reset_index(drop=True)


def orders_frame(res: SimResult) -> pd.DataFrame:
    lead = res.pairs["lead_time_days"].to_numpy()
    df = _daily_frame(
        res, {"qty_suggested": np.round(res.ordered_raw, 2), "qty_ordered": res.ordered}
    )
    df = df[df["qty_ordered"] > 0].copy()
    df = df.rename(columns={"date": "order_date"})
    lead_map = dict(zip(res.pairs["sku_id"], lead, strict=False))
    df["due_date"] = df["order_date"] + pd.to_timedelta(df["sku_id"].map(lead_map), unit="D")
    df["policy"] = res.policy_name
    return df.reset_index(drop=True)


def waste_log_frame(res: SimResult) -> pd.DataFrame:
    cost = res.pairs["unit_cost"].to_numpy()[:, None]
    df = _daily_frame(
        res,
        {
            "units_expired": res.expired,
            "units_damaged": res.damaged,
            "write_off_value": (res.expired + res.damaged) * cost,
        },
    )
    return df[(df["units_expired"] > 0) | (df["units_damaged"] > 0)].reset_index(drop=True)


# ----------------------------------------------------------------------------
# KPIs (these use the hidden truth -> evaluation only)
# ----------------------------------------------------------------------------
def kpi_summary(res: SimResult, start: int = 0, end: int | None = None) -> dict:
    """Overall / per-category / per-store KPIs for days [start, end) (default: full run)."""
    return {
        "policy": res.policy_name,
        "overall": window_kpis(res, start, end),
        "by_category": kpis_by(res, "category", start, end),
        "by_store": kpis_by(res, "store_id", start, end),
    }


def kpi_by_pair(res: SimResult, start: int = 0, end: int | None = None) -> pd.DataFrame:
    rows = []
    for i, r in res.pairs.iterrows():
        m = np.zeros(len(res.pairs), bool)
        m[i] = True
        rows.append({"store_id": r["store_id"], "sku_id": r["sku_id"], "name": r["name"],
                     "category": r["category"], **window_kpis(res, start, end, m)})
    return pd.DataFrame(rows)


def write_sim_outputs(res: SimResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "sales_hourly": out_dir / "sales_hourly.parquet",
        "receipts": out_dir / "receipts.csv",
        "orders": out_dir / "orders.csv",
        "waste_log": out_dir / "waste_log.csv",
        "kpi_by_pair": out_dir / f"kpi_by_pair_{res.policy_name}.csv",
        "summary": out_dir / f"summary_{res.policy_name}.json",
    }
    sales_hourly_frame(res).to_parquet(paths["sales_hourly"], index=False)
    receipts_frame(res).to_csv(paths["receipts"], index=False)
    orders_frame(res).to_csv(paths["orders"], index=False)
    waste_log_frame(res).to_csv(paths["waste_log"], index=False)
    kpi_by_pair(res).to_csv(paths["kpi_by_pair"], index=False)
    with open(paths["summary"], "w", encoding="utf-8") as fh:
        json.dump(kpi_summary(res), fh, indent=2)
    return paths
