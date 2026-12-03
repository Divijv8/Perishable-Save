"""Phase 2: hourly batch-level inventory simulator."""

from perishable_save.sim.engine import SimResult, build_pairs, simulate
from perishable_save.sim.outputs import kpi_summary, write_sim_outputs

__all__ = ["SimResult", "build_pairs", "simulate", "kpi_summary", "write_sim_outputs"]
