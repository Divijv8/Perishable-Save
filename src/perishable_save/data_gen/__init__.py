"""Phase 1: synthetic world generator (catalogue, calendar, true demand)."""

from __future__ import annotations

from pathlib import Path

from perishable_save.data_gen.demand import World, generate_world, true_demand_frame

__all__ = ["World", "generate_world", "true_demand_frame", "write_world"]


def write_world(world: World, out_dir: Path) -> dict[str, Path]:
    """Write master data + hidden ground truth. Returns written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "stores": out_dir / "stores.csv",
        "skus": out_dir / "skus.csv",
        "calendar": out_dir / "calendar.csv",
        "true_demand": out_dir / "true_demand_hourly.parquet",
    }
    world.stores.to_csv(paths["stores"], index=False)
    world.skus.to_csv(paths["skus"], index=False)
    world.calendar.frame.to_csv(paths["calendar"], index=False)
    true_demand_frame(world).to_parquet(paths["true_demand"], index=False)
    return paths
