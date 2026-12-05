# Results, phase by phase

The detailed write-up behind the [README](../README.md): every number here comes from `python -m perishable_save eval` on the held-out test window (1 Nov - 31 Dec 2025) of the synthetic world. The original build plan and data spec are in [plan.md](plan.md).

## Where we are: the gut-feel baseline (P0)

| Metric | Value |
|---|---|
| Waste (expired + damaged) | **8.8%** of stock |
| Fill rate (sold / true demand) | 97.2% |
| Hours with an empty shelf | 4.1% |
| Write-offs over 1 year, 4 stores | ₹29.8 lakh |

So the gut-feel store wastes food **and** still runs out. Later phases aim to fix both at once.

![P0 scorecard](../reports/figures/p2_03_category_scorecard.png)
![Inventory timeline](../reports/figures/p2_01_inventory_timeline.png)

## Results: P0 → P5 on the held-out test window

**Protocol.** The test window is **1 Nov – 31 Dec 2025**. Every challenger **goes live on 1 Nov**, inheriting the shelf and the history that gut feel (P0) produced, just like a real rollout. Trained models only ever see data from before 1 Oct. Each challenger's safety knob is tuned so its fill rate matches P0's (97.5%), so every comparison is at **equal availability**.

| Run (fill matched to P0) | Waste | Fill rate | Stock-out hours | Write-offs (2 months) | Gross profit |
|---|---|---|---|---|---|
| P0 gut feel (+60% buffer) | 9.05% | 97.57% | 4.05% | ₹5.31 L | ₹17.3 L |
| P1 moving avg + safety stock | 4.20% | 97.57% | 3.89% | ₹2.20 L | ₹21.5 L |
| P2 LightGBM newsvendor, raw sales | 2.87% | 97.53% | 2.92% | ₹1.51 L | ₹22.3 L |
| P3 LightGBM newsvendor, recovered demand | 2.81% | 97.53% | 2.94% | ₹1.50 L | ₹22.3 L |
| P3 + per-SKU critical ratio | 2.71% | 97.58% | 2.56% | ₹1.47 L | ₹22.4 L |
| P4 + shelf-life aware | 2.22% | 97.59% | 3.81% | ₹1.20 L | ₹22.7 L |
| **P5 + markdowns** | **1.68%** | **97.60%** | **3.91%** | **₹0.98 L** | **₹22.4 L** |

- **P5 vs gut feel: 81% less waste**, ₹4.3 L fewer write-offs and +₹5.1 L gross profit in two months, at the same availability.
- **P5 vs the textbook baseline P1: 60% less waste** (P3 alone: 33%). That is well past the ≥25% target against the *strong* baseline.
- **Most profitable: P4** (+₹5.4 L vs gut feel). Markdowns buy the last chunk of waste reduction with discount money; see the Phase 5 notes.

![Trade-off curve](../reports/figures/p3_01_tradeoff_curve.png)
![Category comparison](../reports/figures/p3_02_category_comparison.png)

## Robustness: five independent worlds

`python -m perishable_save seeds --jobs 5` reruns the whole matched-fill evaluation on worlds generated from seeds 42 (the published one), 1, 2, 3 and 4, fixed before any were run. A new seed redraws demand, rain, promos, picking slips, damage and delivery delays; each world gets its own gut-feel history and freshly trained forecasters, and every policy is re-tuned to that world's gut-feel fill rate.

| Policy | Waste (mean ± sd) | vs gut feel | vs P1 | Empty-shelf hours |
|---|---|---|---|---|
| P0 gut feel | 8.86% ± 0.42 | | | 4.19% |
| P1 moving avg + safety stock | 3.38% ± 0.50 | −62% ± 5 | | 3.86% |
| P2 newsvendor, raw sales | 2.37% ± 0.36 | −73% ± 5 | −30% ± 6 | 3.41% |
| P3 newsvendor, recovered demand | 2.34% ± 0.29 | −74% ± 4 | −31% ± 4 | 3.36% |
| P3 + per-SKU critical ratio | 2.13% ± 0.34 | −76% ± 4 | −37% ± 4 | 3.04% |
| P4 + shelf-life aware | 1.79% ± 0.25 | −80% ± 3 | −47% ± 3 | 4.46% |
| **P5 + markdowns** | **1.33% ± 0.20** | **−85% ± 2** | **−60% ± 2** | 4.49% |

![Five independent worlds](../reports/figures/p7_01_seeds.png)

- **The ranking never changes**, and every step of the ablation helps in every world.
- **The published seed is the most conservative.** Seed 42 gives P5 −81% vs gut feel; the other four give −84% to −87%.
- **The empty-shelf trade-off is real.** Seed 42 flattered P4/P5 here: on average their shelves are empty 4.5% of hours, more than P3 (3.4%) and slightly more than gut feel (4.2%), even though fill rate is matched. Rounding cases down on slow, short-life items is the cause.
- **P2 vs P3 stays a wash at this level of censoring** (−73% vs −74%), as in the main run. Recovery pays off in the stress test, not here.

## Phase 4 insight: your sales data is lying to you

When an item sells out, the POS records *sales*, not *demand*. On the 9,119 store × SKU days that ran out under gut feel, raw sales under-state demand by **14.4%**. Using the hours the item was still in stock, **R1 (hourly-profile recovery)** rebuilds those days to within **1.2%** of the truth.

![Recovery accuracy](../reports/figures/p4_01_recovery_accuracy.png)
![Recovered demand](../reports/figures/p4_02_recovered_demand.png)

**Does it matter? It depends on how often you ran out.** Our gut-feel history only hides 2.8% of demand, so P2 and P3 end up close. The stress test trains the same model on leaner, more censored histories and checks the P90 forecast against true demand:

| Demand hidden in training history | 2.8% | 4.5% | 6.5% | 10.4% | 15.2% |
|---|---|---|---|---|---|
| P90 coverage, trained on raw sales | 86.3% | 84.2% | 81.9% | 77.9% | **73.1%** |
| P90 coverage, trained on recovered demand | 87.9% | 87.3% | 87.6% | 87.4% | **87.5%** |

![Censoring stress test](../reports/figures/p4_03_censoring_stress.png)

A model trained on raw sales quietly loses its safety margin as stock-outs increase. It thinks it's ordering for a 90% service level when it's really ordering for about 73%. That makes it order even less, which causes more stock-outs, and the cycle feeds itself. Recovered demand breaks that loop. In the live test, P3 also serves 0.5–1.1 pp more demand than P2 at equal waste when both run lean.

**Honest notes**
- **R2, the daily censored Negative Binomial, over-corrects** (+8.4% bias). With daily data alone it can't tell an 11 pm sell-out (almost nothing lost) from a 9 am one. The hourly signal is what makes recovery work.
- **Both models are slightly under-confident at the top quantiles** on Nov–Dec (P90 covers about 87–88%). Christmas and New Year's Eve never appear in the Jan–Sep training data.
- **The zero-sales trap P1 fell into is gone for P2 too.** The global model's seasonal features keep off-season items alive even without recovery.

## Phase 5: where the gain comes from (ablation)

Each step adds one idea on top of the previous one, and each is re-tuned to the same fill rate as gut feel (97.6%):

| Step | Waste | vs step above | Stock-out hours | Discounts given | Gross profit |
|---|---|---|---|---|---|
| P3: newsvendor, one service level for all SKUs | 2.81% | | 2.94% | ₹0 | ₹22.34 L |
| + per-SKU critical ratio Cu / (Cu + Co) | 2.71% | −4% | 2.56% | ₹0 | ₹22.37 L |
| + shelf-life aware ordering (P4) | 2.22% | **−18%** | 3.81% | ₹0 | **₹22.66 L** |
| + markdowns on at-risk batches (P5) | **1.68%** | **−24%** | 3.91% | ₹0.68 L | ₹22.36 L |

![Ablation](../reports/figures/p5_01_ablation.png)

**What each idea does**
- **Per-SKU critical ratio.** A missing item costs its margin plus a goodwill penalty (the customer may switch apps); a leftover costs its purchase price times the chance it expires before selling. Thin-margin 2-day milk gets a lean target and 30-day onions a generous one. On its own this barely moves waste, but it spends the safety stock better: **13% fewer empty-shelf hours** at the same waste.
- **Shelf-life aware (P4).** The policy projects the shelf forward, oldest batch first. Stock that will die unsold no longer counts as cover, and the order is capped at what can sell before it expires. The biggest win is in **case-pack rounding**: coriander comes 20 to a case with a 2-day life, so "always round up" bins a lot of it. P4 picks the case count, down or up, with the lower expected cost.
- **Markdowns (P5).** Each night the policy flags batches projected to expire unsold. The next day they show **20% off at 2 days left and 40% off on the last day**, and extra buyers arrive in line with each category's price elasticity. Of 6,422 discounted units, 1,641 were sales that wouldn't otherwise have happened. Stock fresh from the supplier is never discounted.

**Honest notes**
- **P4/P5 run out more often, in hours, at the same fill rate** (3.8–3.9% vs 2.9% for P3). Rounding cases down means slow, short-life SKUs (coriander, mint, off-season mango) sometimes go empty in quiet hours. Few units are lost, so fill stays matched, but a customer may still see "out of stock". A floor on empty hours per SKU is an easy follow-up if that matters more than waste.
- **Markdowns are a waste lever, not a profit lever, at these margins.** They gave away ₹0.68 L in two months, mostly to shoppers who would have bought anyway. That leaves P5 ₹0.3 L below P4 in gross profit. Stores that value waste reduction for its own sake (ESG targets, food-safety risk) will want P5; a store that only cares about profit stops at P4.
- **The markdown model is simple.** Uplift = base rate × 50% visibility × ((1 − discount)^−elasticity − 1). Shoppers switching from fresh full-price stock to the discounted batch only happens through FEFO picking, so cannibalisation is probably understated.
- **Damage is a floor no ordering policy removes.** Under P5, about 1,100 units are damaged against 2,300 expired, so a third of the remaining waste is handling, not ordering.

## Phase 6: the dashboard

`streamlit run app/streamlit_app.py` (live at [perishable-save.streamlit.app](https://perishable-save.streamlit.app)) opens on the page a store manager would use, with the analysis behind it under *Results*.

| Page | What you can do |
|---|---|
| **Tonight's order** (Store) | Pick a store and a closing date. Get the order to place tonight in supplier cases, when each line arrives, what's on the shelf and on order, and the forecast it covers. Below that: a short list of reasons where the order differs from the obvious one (a case skipped because it would mostly expire, a festival or match night coming up, stock likely to die unsold not counted), the batches to mark down tomorrow at 20% or 40% off, and a recap of today (sold, binned, items that ran out). One click downloads the order as a supplier CSV |
| **Overview** | Headline numbers, the waste vs fill-rate curve (hover any point for its setting), the ablation and how it works |
| **Store × SKU explorer** | Pick a store, an item and up to 3 policies. See stock on the shelf hour by hour with empty-shelf hours shaded, units binned per day, and closing stock by days left (tomorrow's bin, visible today) |
| **Policy playground** | Slow suppliers down by a day or two, change FEFO picking discipline, set the markdown depth, turn P1's and P5's safety dials, then re-run the two-month test for P0, P1 and P5 (about 6 s) |
| **Waste breakdown** | Gut feel vs any policy by category and store, and the 15 costliest store × items left |

![Tonight's order](../reports/figures/p6_00_tonight.png)

*Every number on this page comes from the same P5 run that is scored above (1.68% waste, 97.6% fill). The notes are fixed rules tied to a number in the plan, not generated text.*

![Dashboard overview](../reports/figures/p6_01_dashboard_overview.png)
![Store x SKU explorer](../reports/figures/p6_02_dashboard_explorer.png)

*Coriander at the Residential Hub: gut feel bins 19.6% of it, P5 2.3%, and the shelf is empty fewer hours.*

**How it stays fast.** The sweep results (about 4 min to compute) are exported once to `app/data/` with `python -m perishable_save app-data`. The same command also saves the trained forecaster (`forecaster.pkl`, 8.5 MB) and the order desk, P5's nightly working for the test window (`order_desk.npz`, 0.5 MB). That folder is committed, so the app never re-runs the sweeps, never trains a model, and opens Tonight's order in about 5 s on a cold start instead of about 35 s. That matters on the free cloud tier, which throttles CPU-heavy apps. Only the explorer's and playground's policy replays (1–3 s each) run live; they are cached for the whole server, and playground scenarios are cached by their slider values.

**Deploying to Streamlit Community Cloud** (needs your GitHub account, so it's a manual step):
1. Commit `app/`, `app/data/` (including `forecaster.pkl` and `order_desk.npz`), `.streamlit/config.toml` and `requirements.txt`, then push.
2. At [share.streamlit.io](https://share.streamlit.io), choose *Create app → from GitHub*, pick this repo, branch `main`, main file `app/streamlit_app.py`, and Python 3.12 under *Advanced settings*.
3. Open the URL on your phone. After a cold start the first page takes a few seconds; after that it's instant. If you change the policies or the eval, re-run `python -m perishable_save app-data` and commit `app/data/` again.
