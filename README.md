# Perishable Save

**Dark stores throw away food because they order by feel. Ordering by cost, shelf life and *true* demand cuts that waste by 81% at the same availability.**

[![Live demo](https://img.shields.io/badge/live%20demo-perishable--save.streamlit.app-257de0)](https://perishable-save.streamlit.app)
[![Kaggle dataset](https://img.shields.io/badge/kaggle-dataset-20beff)](https://www.kaggle.com/datasets/divijverma/dark-store-perishables-synthetic)
[![CI](https://github.com/Divijv8/Perishable-Save/actions/workflows/ci.yml/badge.svg)](https://github.com/Divijv8/Perishable-Save/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

![Perishable Save dashboard](reports/figures/p7_00_hero.gif)

| Held-out Nov–Dec test, same availability as today (97.6% of demand served) | |
|---|---|
| Waste vs gut-feel ordering | **−81%** (9.05% → 1.68% of stock binned) |
| Waste vs the textbook moving-average method | **−60%** (4.20% → 1.68%) |
| Write-offs avoided, 4 stores, 2 months | **₹4.3 lakh** |
| Gross profit | **+₹5.1 lakh** |

**Not a lucky seed.** Rerun on 5 independently generated worlds (seeds fixed in advance, each with its own demand, weather, promos and freshly trained models), P5 cuts waste by **85% ± 2%** vs gut feel (range 81–87%) and **60% ± 2%** vs the textbook method. The published run, seed 42, is the most conservative of the five.

*All data is synthetic: a simulated network of 4 dark stores × 40 perishable SKUs over one year. Why that's useful, and what it can't tell you, is under [Limitations](#limitations).*

---

## The problem

A quick-commerce dark store promises delivery in 10 minutes, so running out feels worse than binning stock. Managers pad every order ("today's sales plus 60%"), and the store ends up wasting food **and** still running out, because the padding goes to the wrong items on the wrong days.

There's a second, hidden trap: **sales are not demand.** When paneer sells out at 6 pm, the till records 40 sales, but 55 people wanted it. Train a forecast on those sales and it learns to order less, the shelf empties earlier, the next day's sales look even lower, and the manager goes back to padding by hand.

## How it works

```mermaid
flowchart LR
    A["POS sales<br/>(cut short by stock-outs)"] --> B["Recover true demand<br/>from the hours the item<br/>was still in stock"]
    B --> C["LightGBM quantile forecast<br/>of demand until the<br/>delivery after next"]
    C --> D["Per-item target<br/>Cu / (Cu + Co)"]
    D --> E["Shelf-life check:<br/>drop stock that will expire,<br/>cap, round cases by cost"]
    E --> F["Tonight's order<br/>+ tomorrow's markdowns"]
    F -. "scored in an hourly simulator:<br/>batches, FEFO picking, lead times,<br/>case packs, damage" .-> A
```

1. **Recover demand.** On a sell-out day, the hours the item was still on the shelf tell you what the rest of the day would have sold. On those days raw sales were 14.4% short of true demand; the rebuilt series is within 1.2%.
2. **Forecast a range, not a number.** One global LightGBM model predicts 9 quantiles (P50–P99) of demand over the protection period for all 160 store × items.
3. **Pick the quantile from costs** (the newsvendor rule). Missing an item costs its margin plus the chance the customer switches apps (Cu). A leftover costs its price times the chance it expires (Co). Thin-margin 2-day milk gets a lean target; 30-day onions a generous one.
4. **Respect shelf life.** Project the shelf forward oldest batch first. Stock that will die unsold doesn't count as cover, the order is capped at what can sell before it expires, and case-pack rounding goes up *or* down, whichever costs less.
5. **Mark down what's still at risk.** Batches projected to expire get 20% off at 2 days left and 40% on the last day.

Every claim is measured the same way: go live on 1 Nov in the same simulated year that gut feel ran, tune the policy's safety dial until its fill rate matches gut feel's, and compare waste.

## Results

![Waste vs fill-rate trade-off](reports/figures/p3_01_tradeoff_curve.png)

Each line sweeps one policy's safety dial from lean to generous; lower-right is better. At any availability, the new ordering wastes a fraction of what gut feel or the textbook method does.

| Policy (fill matched to gut feel) | Waste | Empty-shelf hours | Write-offs (2 months) | Gross profit |
|---|---|---|---|---|
| P0 gut feel (+60% buffer) | 9.05% | 4.05% | ₹5.31 L | ₹17.3 L |
| P1 moving average + safety stock | 4.20% | 3.89% | ₹2.20 L | ₹21.5 L |
| P3 LightGBM newsvendor on recovered demand | 2.81% | 2.94% | ₹1.50 L | ₹22.3 L |
| P4 + per-item costs + shelf-life aware | 2.22% | 3.81% | ₹1.20 L | **₹22.7 L** |
| **P5 + markdowns** | **1.68%** | 3.91% | **₹0.98 L** | ₹22.4 L |

![Where the gain comes from](reports/figures/p5_01_ablation.png)

**Your sales data is lying to you.** The more often a store ran out, the worse a model trained on raw sales gets. With 15% of demand hidden by stock-outs, a "90% service level" forecast trained on sales really covers 73% of days. The same model trained on recovered demand stays at 87–88%, however lean the history.

![Censoring stress test](reports/figures/p4_03_censoring_stress.png)

![Five independent worlds](reports/figures/p7_01_seeds.png)

The ranking never changes across the five worlds, and P5's lead over the textbook method stays between 58% and 64%. The full phase-by-phase write-up, with every table, is in [docs/results.md](docs/results.md).

## What a store manager gets

The [live app](https://perishable-save.streamlit.app) opens on **Tonight's order**: per store, what to order in supplier cases, when it arrives, what's on the shelf and expiring, and a plain reason wherever the number isn't the obvious one ("Skipped: a case of 6 would mostly expire", "3 on the shelf likely to expire unsold, not counted as stock"). Below it: which batches to mark down tomorrow, and how today went. One click exports the order as a supplier CSV.

![Tonight's order](reports/figures/p6_00_tonight.png)

The notes are fixed rules, each tied to a number in the plan, and every figure on the page comes from the same run that's scored above. Under *Results* you can replay any store × item hour by hour, compare policies by category and store, and re-run the test with slower suppliers, sloppier FEFO picking or deeper markdowns.

## The dataset

The synthetic worlds are packaged as a standalone dataset with a data card and a starter notebook: 5 worlds × 4 stores × 40 perishables × 365 days, with **what the store recorded next to what shoppers actually wanted**, hour by hour. Real retail data never has that second part. It's public on **[Kaggle](https://www.kaggle.com/datasets/divijverma/dark-store-perishables-synthetic)** (CC BY 4.0); `python -m perishable_save export-dataset` rebuilds it in `dataset/`.

## Limitations

- **The data is synthetic.** Demand, stores and prices are generated: Negative Binomial demand with festivals, rain, cricket matches, salary weeks and promos, with gut-feel waste landing in the 5–15% range reported for fresh food. That's what makes demand recovery *provable*, since the true demand is known, but the absolute numbers belong to this simulated world. Real POS data is the obvious next step.
- **Five worlds, one design.** The error bars come from 5 independently generated years, but they all share the same catalogue, store types, festival calendar and simulator assumptions. They capture randomness, not a wrong model of how stores work.
- **The win is measured at today's availability.** Every policy is tuned to gut feel's 97.6% fill rate. At other fill rates the gaps differ (see the curve).
- **Same units served, but more empty-shelf hours for P4/P5.** Across the 5 worlds P5's shelves are empty 4.5% of hours, vs 3.4% for P3 and 4.2% for gut feel. Rounding cases down means slow, short-life items like coriander or mint sometimes sit empty in quiet hours. Few units are lost, so fill rate holds, but a shopper may still see "out of stock". A floor on empty hours per item is the obvious fix, at some cost in waste.
- **Markdowns buy waste reduction, not profit.** They gave away ₹0.68 L in two months, mostly to shoppers who'd have bought anyway, so P4 is the more profitable policy. The markdown demand model is simple and probably understates cannibalisation.
- **The forecaster has never seen Christmas.** It trains on Jan–Sep, so its top quantiles are slightly under-confident in Nov–Dec (P90 covers 87–88%).
- **About a third of the remaining waste is damage**, which no ordering policy removes.
- **Out of scope:** stock transfers between stores, dynamic pricing beyond markdowns, supplier reliability beyond rain delays.

## Run it yourself

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev,app]"

python -m perishable_save all     # generate world -> simulate gut feel -> figures  (~15 s)
python -m perishable_save train   # demand recovery + LightGBM forecasters + stress test (~2.5 min)
python -m perishable_save eval --policies p0 p1 p2 p3 p3cr p4 p5   # curves + ablation (~4 min)
python -m perishable_save seeds --jobs 5   # the same eval on 5 independent worlds (~8 min)
python -m perishable_save app-data   # results + trained model + order desk -> app/data
streamlit run app/streamlit_app.py   # the dashboard
pytest                               # 73 tests (-m "not app" skips the 1-min page renders)
```

Or `make data | sim | plots | train | eval-all | seeds | app-data | app | test`; `python -m perishable_save carousel` renders the launch slides. Everything is deterministic from `configs/sim.yaml`.

```
src/perishable_save/
├── data_gen/    synthetic stores, SKUs, calendar, true demand
├── sim/         hourly inventory simulator: batches, FEFO, lead times, case packs, markdowns
├── demand/      demand recovery for sell-out days
├── forecast/    features + LightGBM quantile model
├── policy/      P0 gut feel ... P5 smart newsvendor, shelf-life projection, costs
├── eval/        matched-fill backtests, sweeps, ablation
├── dashboard/   data layer, Plotly charts, the store order desk
└── reports/     figures
app/             Streamlit app (views/ + committed data/)
docs/            the original plan and spec, the full results write-up
```

**Stack:** Python, NumPy, pandas, LightGBM, pydantic, Plotly, Streamlit, pytest, ruff, GitHub Actions.

---

*Built as a personal project. All data is synthetic, and the store and SKU names are generic. The original build plan and data spec are in [docs/plan.md](docs/plan.md).*
