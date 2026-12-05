"""Command line entry point.

    python -m perishable_save generate              # Phase 1: world + true demand
    python -m perishable_save simulate --policy p0  # Phase 2: censored sales, waste log
    python -m perishable_save plots                 # figures -> reports/figures
    python -m perishable_save train                 # Phase 4: recovery + forecasters + reports
    python -m perishable_save eval --policies p0 p1 p2 p3 p3cr p4 p5  # scores, curves, ablation
    python -m perishable_save seeds --jobs 5        # Phase 7: the eval on 5 independent worlds
    python -m perishable_save carousel              # Phase 7: launch slides -> reports/figures
    python -m perishable_save export-dataset        # the synthetic worlds as a Kaggle dataset
    python -m perishable_save app-data              # Phase 6: copy eval results for the dashboard
    python -m perishable_save all                   # everything

Dashboard: streamlit run app/streamlit_app.py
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


def cmd_train(args) -> None:
    import pandas as pd

    from perishable_save.forecast import forecast_report, get_forecaster, p0_history
    from perishable_save.forecast.train import censoring_stress, recovery_report
    from perishable_save.reports.forecast_figures import make_forecast_figures

    cfg, world = _world(args)
    out = PROJECT_ROOT / "data" / "sim" / "forecast"
    out.mkdir(parents=True, exist_ok=True)
    for v in ("raw", "recovered"):
        t = time.perf_counter()
        tf = get_forecaster(world, v)
        print(f"[train] {v:<9} {tf.n_rows:,} rows x {len(tf.model.quantiles)} quantiles "
              f"({time.perf_counter() - t:.1f}s)")

    rec = recovery_report(world)
    print("\nDemand recovery on gut-feel sell-out days (vs hidden truth):")
    print(rec.to_string(index=False))
    rec.to_csv(out / "recovery.csv", index=False)

    fr = forecast_report(world)
    fr.to_csv(out / "forecast_calibration.csv", index=False)
    test = fr[fr["window"] == "test"].pivot(index="quantile", columns="variant",
                                            values=["coverage", "pinball_units"])
    print("\nQuantile forecasts on the test window (coverage vs true demand):")
    print(test.round(3).to_string())

    imp = get_forecaster(world, "recovered").model.feature_importance()
    pd.Series(imp, name="gain").to_csv(out / "feature_importance.csv")
    print("\nTop features (P90 model, gain):", ", ".join(list(imp)[:8]))

    stress = None
    if not args.no_stress:
        print("\nCensoring stress test (train on leaner, more censored histories):")
        stress = censoring_stress(world, progress=True)
        stress.to_csv(out / "censoring_stress.csv", index=False)
        s90 = stress[stress["quantile"] == 0.9].pivot(
            index="hidden_demand_pct", columns="variant", values="coverage")
        print(s90.round(3).to_string())

    h = p0_history(world)
    tf = get_forecaster(world, "recovered")
    recovered = tf.series(h.sold, h.on_hand_end)
    for p in make_forecast_figures(rec, fr, stress, h, recovered,
                                   PROJECT_ROOT / "reports" / "figures"):
        print(f"  figure {p.relative_to(PROJECT_ROOT)}")


def cmd_eval(args) -> None:
    from perishable_save.eval import evaluate, format_ablation, format_table, write_report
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
    if not rep.ablation.empty:
        fill = rep.headline["baseline_kpis"]["fill_rate_pct"]
        print(f"\n[ablation] each step at {rep.baseline}'s fill rate ({fill}%)\n")
        print(format_ablation(rep))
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


def cmd_app_data(args) -> None:
    from perishable_save.dashboard.data import export_app_data, export_app_models

    for p in export_app_data():
        print(f"  wrote {p.relative_to(PROJECT_ROOT)}")
    print("[app-data] training the forecaster and replaying P5's nights (~30 s)...")
    for p in export_app_models():
        print(f"  wrote {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1e6:.1f} MB)")
    print("[app-data] done. Run the dashboard with: streamlit run app/streamlit_app.py")


def cmd_seeds(args) -> None:
    from perishable_save.eval.seeds import format_summary, seed_study, summarize
    from perishable_save.reports.eval_figures import seeds_chart

    cfg = load_config(args.config)
    t = time.perf_counter()
    print(f"[seeds] full matched-fill eval on worlds {args.seeds} ({args.jobs} at a time; "
          "each trains its own forecasters, ~4 min)")
    df = seed_study(cfg, args.seeds, jobs=args.jobs)
    print(f"[seeds] done in {time.perf_counter() - t:.0f}s")
    print()
    print(format_summary(df))
    out = PROJECT_ROOT / "data" / "sim" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "seeds.csv", index=False)
    summarize(df).to_csv(out / "seeds_summary.csv")
    print()
    print(f"  wrote {(out / 'seeds.csv').relative_to(PROJECT_ROOT)}")
    fig = seeds_chart(df, PROJECT_ROOT / "reports" / "figures")
    print(f"  figure {fig.relative_to(PROJECT_ROOT)}")


def cmd_export_dataset(args) -> None:
    from perishable_save.data_gen.export import export_dataset

    cfg = load_config(args.config)
    out = Path(args.out) if args.out else PROJECT_ROOT / "dataset"
    t = time.perf_counter()
    paths = export_dataset(cfg, out, args.seeds, args.kaggle_user)
    size = sum(p.stat().st_size for p in paths) / 1e6
    print(f"[dataset] {len(paths)} files, {size:.0f} MB in {out} ({time.perf_counter() - t:.0f}s)")
    print("  upload: kaggle datasets create -p dataset --dir-mode zip   (after setting the id "
          "in dataset-metadata.json)")


def cmd_carousel(args) -> None:
    from perishable_save.reports.carousel import make_carousel

    paths = make_carousel()
    print(f"[carousel] {len(paths) - 1} slides")
    for p in paths:
        print(f"  wrote {p.relative_to(PROJECT_ROOT)}")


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

    tr = sub.add_parser("train", help="Phase 4: demand recovery + quantile forecasters + reports")
    tr.add_argument("--no-stress", action="store_true", help="skip the censoring stress test")
    tr.set_defaults(fn=cmd_train)

    ev = sub.add_parser("eval", help="Phase 3: score policies on the test window + trade-off curve")
    ev.add_argument("--policies", nargs="+", default=["p0", "p1"])
    ev.add_argument("--baseline", default="p0")
    ev.add_argument("--no-sweep", action="store_true", help="skip the knob sweeps (fast)")
    ev.set_defaults(fn=cmd_eval)

    sd = sub.add_parser("seeds", help="Phase 7: rerun the matched-fill eval on other worlds")
    sd.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
    sd.add_argument("--jobs", type=int, default=1, help="worlds to run in parallel")
    sd.set_defaults(fn=cmd_seeds)

    ex = sub.add_parser("export-dataset", help="the synthetic worlds as a documented dataset")
    ex.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
    ex.add_argument("--out", default=None, help="output folder (default: dataset/)")
    ex.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME",
                    help="your Kaggle username, for the id in dataset-metadata.json")
    ex.set_defaults(fn=cmd_export_dataset)

    sub.add_parser("carousel", help="Phase 7: LinkedIn carousel PDF from the committed results"
                   ).set_defaults(fn=cmd_carousel)

    sub.add_parser("app-data", help="Phase 6: copy eval results into app/data for the dashboard"
                   ).set_defaults(fn=cmd_app_data)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
