"""Phase 3: evaluation harness (held-out window, sweeps, matched-availability runs)."""

from perishable_save.eval.backtest import (
    EvalReport,
    eval_window,
    evaluate,
    format_table,
    interp_at_fill,
    sweep,
    write_report,
)

__all__ = ["EvalReport", "evaluate", "format_table", "interp_at_fill", "sweep",
           "eval_window", "write_report"]
