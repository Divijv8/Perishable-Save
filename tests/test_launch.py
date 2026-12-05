"""Phase 7: the seed study's summary maths and the launch assets render."""

import numpy as np
import pandas as pd

from perishable_save.eval.seeds import KPIS, format_summary, summarize


def _fake_study() -> pd.DataFrame:
    """Two worlds, three policies, numbers chosen so the expected stats are obvious."""
    rows = []
    for seed, scale in ((1, 1.0), (2, 2.0)):
        for pol, waste in (("p0", 10.0), ("p1", 5.0), ("p5", 2.0)):
            rows.append({"seed": seed, "policy": pol, "knob": None,
                         **{k: 1.0 for k in KPIS}, "waste_pct": waste * scale,
                         "gross_profit_inr": 100.0 * scale})
    df = pd.DataFrame(rows)
    base = df[df["policy"] == "p0"].set_index("seed")["waste_pct"]
    p1 = df[df["policy"] == "p1"].set_index("seed")["waste_pct"]
    df["waste_vs_p0_pct"] = 100 * (df["waste_pct"] / df["seed"].map(base) - 1)
    df["waste_vs_p1_pct"] = 100 * (df["waste_pct"] / df["seed"].map(p1) - 1)
    df["profit_vs_p0_inr"] = 0.0
    return df


def test_seed_summary():
    s = summarize(_fake_study())
    assert s.loc["p5", ("n", "seeds")] == 2
    assert s.loc["p5", ("mean", "waste_vs_p0_pct")] == -80.0     # same ratio in both worlds
    assert s.loc["p5", ("std", "waste_vs_p0_pct")] == 0.0
    assert s.loc["p5", ("mean", "waste_pct")] == 3.0
    assert np.isclose(s.loc["p5", ("std", "waste_pct")], np.std([2, 4], ddof=1), atol=0.01)
    assert "p5" in format_summary(_fake_study())


def test_seeds_chart_and_carousel(tmp_path):
    from perishable_save.reports.carousel import make_carousel
    from perishable_save.reports.eval_figures import seeds_chart

    study = _fake_study()
    fig = seeds_chart(study, tmp_path)
    assert fig.exists() and fig.stat().st_size > 10_000
    csv = tmp_path / "seeds.csv"
    study.to_csv(csv, index=False)
    paths = make_carousel(out_dir=tmp_path / "carousel", seeds_csv=csv, seeds_fig=fig)
    assert paths[0].suffix == ".pdf" and len(paths) == 9
    from PIL import Image
    assert all(Image.open(p).size == (1080, 1350) for p in paths[1:])


def test_dataset_export_tables(cfg, result):
    """The daily panel adds up to the hourly logs, and the card + notebook are well formed."""
    import json

    from perishable_save.data_gen.export import daily_panel, data_card, starter_notebook

    d = daily_panel(result)
    P, D, _ = result.sold.shape
    assert len(d) == P * D
    assert d["units_sold"].sum() == result.sold.sum()
    assert d["true_demand"].sum() == result.true_demand.sum()
    assert (d["lost_sales"] >= 0).all() and (d["stockout_hours"].between(0, 24)).all()

    nb = starter_notebook(42)
    json.dumps(nb)
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")      # every cell is valid Python
    stats = [{"seed": 42, "true_demand_units": 1, "units_sold": 1, "demand_hidden_pct": 2.8,
              "hidden_on_sellout_days_pct": 14.4,
              "waste_pct": 8.8, "fill_rate_pct": 97.2, "stockout_hours_pct": 4.1,
              "write_offs_inr": 3e6}]
    card = data_card(cfg, stats, [42])
    assert "This data is synthetic" in card and "world_42" in card
