"""Command line entry point.

    python -m perishable_save generate              # Phase 1: world + true demand
    python -m perishable_save simulate --policy p0  # Phase 2: censored sales, waste log
    python -m perishable_save plots                 # figures -> reports/figures
    python -m perishable_save eval --policies p0 p1 # Phase 3: test-window scores + curves
    python -m perishable_save all                   # everything
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from perishable_save.config import PROJECT_ROOT, load_config


def _world(args):
    from perishable_save.data_gen import generate_world

    cfg = load_config(args.config)
    t = time.perf_counter()
    world = generate_world(cfg)
    S, K, D = world.shape
    print(f"[world] {S} stores x {K} SKUs x {D} days x 24h "
          f"-> {world.true_demand.sum():,} units of true demand ({time.perf_counter() - t:.1f}s)")
    return cfg, world


def cmd_generate(args) -> None:
    from perishable_save.data_gen import write_world

    cfg, world = _world(args)
    for name, p in write_world(world, cfg.output_path()).items():
        print(f"  wrote {name:<12} {p.relative_to(PROJECT_ROOT)}")


def _run_sim(args, cfg, world):
    from perishable_save.policy import make_policy
    from perishable_save.sim import simulate

    t = time.perf_counter()
    res = simulate(world, make_policy(args.policy, cfg))
    print(f"[sim] policy={args.policy} ({time.perf_counter() - t:.1f}s)")
    return res


def _print_kpis(res) -> None:
    from perishable_save.sim import kpi_summary

    k = kpi_summary(res)
    o = k["overall"]
    print(f"  waste {o['waste_pct']}% | fill rate {o['fill_rate_pct']}% | "
          f"stock-out hours {o['stockout_hours_pct']}% | write-offs Rs {o['waste_value_inr']:,.0f}")
    for c, v in k["by_category"].items():
        print(f"    {c:<13} waste {v['waste_pct']:>5}%  fill {v['fill_rate_pct']:>5}%  "
              f"stock-out hrs {v['stockout_hours_pct']:>5}%")


def cmd_simulate(args) -> None:
    from perishable_save.sim import write_sim_outputs

    cfg, world = _world(args)
    res = _run_sim(args, cfg, world)
    # P0 is the store's "history": it lives next to the raw data. Other policies go to data/sim/.
    out = cfg.output_path() if args.policy == "p0" else PROJECT_ROOT / "data" / "sim" / args.policy
    if args.out:
        out = Path(args.out)
    for name, p in write_sim_outputs(res, out).items():
        print(f"  wrote {name:<12} {p}")
    _print_kpis(res)


def cmd_plots(args) -> None:
    from perishable_save.reports.figures import make_all

    cfg, world = _world(args)
    res = _run_sim(args, cfg, world)
    out = PROJECT_ROOT / "reports" / "figures"
    for p in make_all(world, res, out):
        print(f"  figure {p.relative_to(PROJECT_ROOT)}")


def cmd_eval(args) -> None:
    from perishable_save.eval import evaluate, format_table, write_report
    from perishable_save.reports.eval_figures import make_eval_figures

    cfg, world = _world(args)
    t = time.perf_counter()
    rep = evaluate(cfg, world, args.policies, baseline=args.baseline, do_sweep=not args.no_sweep)
    print(f"[eval] test window {rep.window_dates[0]} -> {rep.window_dates[1]} "
          f"({time.perf_counter() - t:.1f}s)\n")
    print(format_table(rep))
    for pol, ch in rep.headline["challengers"].items():
        print(f"\n  >> {pol} vs {rep.baseline} at matched fill rate ({ch['param']}={ch['value']}): "
              f"{ch['waste_reduction_pct']}% less waste, "
              f"Rs {ch['waste_value_saved_inr']:,.0f} fewer write-offs, "
              f"stock-out hours {ch['stockout_hours_change_pp']:+} pp, "
              f"gross profit Rs {ch['gross_profit_change_inr']:+,.0f}")
    out = PROJECT_ROOT / "data" / "sim" / "eval"
    for name, p in write_report(rep, out).items():
        print(f"  wrote {name:<12} {p.relative_to(PROJECT_ROOT)}")
    for p in make_eval_figures(rep, PROJECT_ROOT / "reports" / "figures"):
        print(f"  figure {p.relative_to(PROJECT_ROOT)}")


def cmd_all(args) -> None:
    from perishable_save.data_gen import write_world
    from perishable_save.reports.figures import make_all
    from perishable_save.sim import kpi_summary, write_sim_outputs

    cfg, world = _world(args)
    write_world(world, cfg.output_path())
    res = _run_sim(args, cfg, world)
    write_sim_outputs(res, cfg.output_path())
    make_all(world, res, PROJECT_ROOT / "reports" / "figures")
    _print_kpis(res)
    print(json.dumps(kpi_summary(res)["overall"], indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="perishable_save", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to sim.yaml (default: configs/sim.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("generate", help="Phase 1: catalogue, calendar, true demand").set_defaults(
        fn=cmd_generate)
    for name, fn, hlp in (
        ("simulate", cmd_simulate, "Phase 2: run a policy through the simulator"),
        ("plots", cmd_plots, "render figures to reports/figures"),
        ("all", cmd_all, "generate + simulate + plots"),
    ):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--policy", default="p0")
        if name == "simulate":
            sp.add_argument("--out", default=None, help="output folder override")
        sp.set_defaults(fn=fn)

    ev = sub.add_parser("eval", help="Phase 3: score policies on the test window + trade-off curve")
    ev.add_argument("--policies", nargs="+", default=["p0", "p1"])
    ev.add_argument("--baseline", default="p0")
    ev.add_argument("--no-sweep", action="store_true", help="skip the knob sweeps (fast)")
    ev.set_defaults(fn=cmd_eval)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
