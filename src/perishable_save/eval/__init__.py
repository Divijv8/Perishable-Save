"""Phase 3: evaluation harness (held-out window, sweeps, matched-availability runs)."""

from perishable_save.eval.backtest import (
    EvalReport,
    ablation_table,
    eval_window,
    evaluate,
    format_ablation,
    format_table,
    interp_at_fill,
    sweep,
    write_report,
)

__all__ = [
    "EvalReport",
    "ablation_table",
    "eval_window",
    "evaluate",
    "format_ablation",
    "format_table",
    "interp_at_fill",
    "sweep",
    "write_report",
]
