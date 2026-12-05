# Perishable Save: the original plan

Written before any code, kept as the spec the project was built against. Status marks were updated as each phase landed; results are in [results.md](results.md) and the [README](../README.md).

## Table of Contents

1. [The Problem](#1-the-problem)
2. [Core Idea](#2-core-idea)
3. [What "Success" Looks Like](#3-what-success-looks-like)
4. [System Architecture](#4-system-architecture)
5. [Synthetic Data Spec](#5-synthetic-data-spec)
6. [Ordering Policies (Baseline → Smart)](#6-ordering-policies-baseline--smart)
7. [Evaluation Framework](#7-evaluation-framework)
8. [Execution Plan (Phase by Phase)](#8-execution-plan-phase-by-phase)
9. [Repo Structure](#9-repo-structure)
10. [Tech Stack](#10-tech-stack)
11. [Risks & Mitigations](#11-risks--mitigations)
12. [Launch Plan (LinkedIn / X)](#12-launch-plan-linkedin--x)
13. [Stretch Goals](#13-stretch-goals)

---

## 1. The Problem

Dark stores (Blinkit, Zepto, Swiggy Instamart style) are small warehouses of 2,500–4,000 sq ft. Each one serves a radius of about 2–3 km and promises delivery in 10 minutes. Their waste comes from a mix of causes:

| Waste source | Example | Lever |
|---|---|---|
| Demand forecast error | A rainy evening, Diwali week, an IPL final | Better forecasting |
| Order policy | Ordering enough bread to cover 99% of days "just in case" | A stock level chosen from costs (newsvendor) |
| Supplier constraints | Minimum order quantities, crate sizes, fixed delivery slots | Smarter rounding |
| Shelf life on arrival | Curd that should arrive with 7 days left arrives with 3 | Ordering that accounts for shelf life |
| Picking discipline | Pickers grab the newest stock instead of the oldest (first-expiry-first-out not followed) | Measuring how often FEFO is followed |
| No end-of-life action | Items expire untouched | Markdowns, transfers between stores |

**The hidden trap: sales ≠ demand.** If paneer sells out at 6 pm, that day's "sales = 40" really means "demand ≥ 40". A model trained on raw sales under-forecasts, which leads to more stockouts. That pushes managers to pad orders by hand, which brings back the waste. This project breaks that loop.

---

## 2. Core Idea

```
 ┌───────────────┐    ┌───────────────────┐    ┌───────────────────┐    ┌──────────────┐
 │ Censored sales│ -> │ Recover true      │ -> │ Forecast a range  │ -> │ Newsvendor    │
 │ + stockout    │    │ demand (fix the   │    │ of demand         │    │ order qty     │
 │ flags         │    │ sell-out days)    │    │ (P10…P90)         │    │ + shelf life  │
 └───────────────┘    └───────────────────┘    └───────────────────┘    └──────┬───────┘
                                                                               │
                                       ┌───────────────────────────────────────▼──────┐
                                       │ Simulator: aging inventory, FEFO picking,     │
                                       │ supplier lead time, markdowns → waste & fill  │
                                       └───────────────────────────────────────────────┘
```

**Newsvendor rule.** For every SKU × store × day, order up to the quantile of demand given by

```
critical_ratio = Cu / (Cu + Co)

Cu = cost of being short  = lost margin + penalty for losing the customer
Co = cost of overstocking = unit cost − salvage value (from markdown, donation or nothing)
```

A high-margin item that drives customers away when missing gets a high ratio (around 0.95). Cheap bananas with high waste get a low one (around 0.70). That's one formula, set per item.

---

## 3. What "Success" Looks Like

**Headline target:**
> Cut perishable waste by **≥ 25%** while keeping availability (fill rate) **at the same level or higher**, compared with the baseline ordering policy.

> **Update after Phase 3:** the textbook P1 baseline already gets 54% less waste than gut feel at the same fill rate. So the headline for the smart policies (P3–P5) is measured against **P1**, the strong baseline. The P0 comparison is still reported as the "vs today" number. **Status after Phase 4: P3 is 33% below P1, so the target is met. After Phase 5: P5 is 60% below P1 and 81% below gut feel.**

**The key chart:** a curve with **availability % on the x-axis and waste % on the y-axis**. Each policy is a line traced by sweeping its service-level setting. The smart policy's curve should sit strictly below the baseline's (it is never worse at any availability level).

**The key demo:** a Streamlit app where you pick a store and a SKU, drag a service-level slider, and watch the inventory, waste and stockouts update. You'll record a GIF of it for the posts.

---

## 4. System Architecture

| Module | Responsibility |
|---|---|
| `data_gen` | Creates realistic synthetic **true demand**, then censors it through the simulator to produce **observed sales** |
| `sim` | Discrete-time inventory simulator with per-batch shelf life, lead times, case packs, FEFO compliance and markdowns |
| `demand` | Corrects sales on sell-out days to estimate true demand |
| `forecast` | Quantile forecasts (P10–P90) per SKU × store × day |
| `policy` | Ordering policies: baseline, newsvendor, newsvendor that accounts for shelf life |
| `eval` | Backtests policies in the simulator; computes waste, fill rate, profit and the curves |
| `app` | Streamlit dashboard |

**Key design rule:** the simulator is the **single source of truth** for waste. Forecast accuracy alone doesn't prove anything. Every claim is measured by running a policy through the simulator.

---

## 5. Synthetic Data Spec

Yes, we generate our own data. This is a **feature**: because we know the *true* demand, we can prove that recovering demand from stockout days works. Real datasets can never show that.

### 5.1 Entities

**Dark stores (3–5), each with a locality profile:**

| Store | Profile | Demand personality |
|---|---|---|
| DS-01 | Residential family area | Steady demand, weekend spikes, high dairy |
| DS-02 | Tech park / offices | Weekday-heavy, low on Sundays, snacks and fruit at lunch |
| DS-03 | Student / PG belt | Late-night peaks, eggs, bread, instant food, exam-season effects |
| DS-04 *(opt.)* | Premium high-rise | Exotic produce, low price sensitivity |

**SKUs (~40 perishables in 5 categories):**

| Category | Example SKUs | Shelf life (days) | Typical arrival freshness |
|---|---|---|---|
| Dairy | Toned milk 500 ml, curd 400 g, paneer 200 g, butter, buttermilk | 2–10 | 60–90% of shelf life left |
| Bakery | White bread, brown bread, pav, buns | 3–5 | 70–95% |
| Eggs & protein | Eggs (6/12), tofu | 7–21 | 70–90% |
| Fruits | Banana, apple, papaya, pomegranate, grapes | 3–14 | Variable |
| Vegetables & herbs | Tomato, onion, potato, spinach, coriander, mint, capsicum | 2–30 | Herbs short, onion and potato long |

Each SKU has these attributes: `unit_cost`, `mrp`, `shelf_life_days`, `case_pack`, `moq`, `lead_time_days`, `supplier_id`, `base_demand`, `price_elasticity`, `weather_sensitivity`.

### 5.2 Demand Generator (true demand)

Hourly demand for each SKU × store follows a **Negative Binomial** distribution (to capture overdispersion), with mean

```
λ(t) = base × store_mult × day_of_week × hour_curve(store_profile)
         × seasonality(month) × festival(t) × weather(t) × salary_cycle(t)
         × event(t) × price_effect(t) × trend × noise
```

| Driver | How it's modelled |
|---|---|
| Day of week | Profile-specific multipliers (offices crash on Sunday, residential peaks then) |
| Hour of day | Morning dairy peak at 7–9 am, evening at 6–9 pm, late night in the student belt |
| Festivals | Diwali, Holi, Navratri (onion and garlic demand down), Raksha Bandhan, Eid, Christmas. Effects vary by SKU (paneer and milk ↑, some ↓) |
| Weather | Simulated rain days. Rain raises app orders overall and lowers footfall elsewhere, and spikes snacks and bread |
| Salary cycle | +5–10% in the first week of the month |
| Events | Cricket match nights raise snack and bread demand |
| Price / promo | Random promo windows with elasticity. Markdowns also feed in here |
| Cannibalization *(opt.)* | When white bread is out, some demand shifts to brown bread |

### 5.3 Censoring (observed sales)

Run the simulator with a deliberately mediocre "historical" policy that mimics a manager's gut feel:
`observed_sales = min(true_demand, on_hand_inventory)` each hour.
Record the `stockout_hour` when on-hand stock hits zero.

**Outputs (`data/raw/`):**

| File | Grain | Columns (key) |
|---|---|---|
| `stores.csv` | store | store_id, profile, area_sqft, fefo_compliance, cold_storage_capacity |
| `skus.csv` | sku | sku_id, name, category, shelf_life_days, unit_cost, mrp, case_pack, moq, lead_time_days |
| `calendar.csv` | day | date, dow, is_festival, festival_name, is_rain, is_heavy_rain, is_match_day, is_salary_week |
| `sales_hourly.parquet` | store×sku×hour | units_sold, price, promo_flag, on_hand_end, **stockout_flag** |
| `true_demand_hourly.parquet` | store×sku×hour | true_demand, expected_demand (**hidden**: used only for evaluation) |
| `orders.csv` | store×sku×day | qty_suggested (before rounding), qty_ordered, due_date, policy |
| `receipts.csv` | batch | store_id, sku_id, received_at, qty_received, qty_rejected_no_space, shelf_life_remaining_days, expiry_date |
| `waste_log.csv` | store×sku×day | units_expired, units_damaged, write_off_value |
| `summary_p0.json`, `kpi_by_pair_p0.csv` | - | KPIs (computed using the hidden truth) |

**Scale:** 4 stores × 40 SKUs × 365 days × 24 hours ≈ **1.4 M hourly rows**. That's small enough for pandas or polars on a laptop.

**Reproducibility:** everything is driven by `configs/sim.yaml` and a fixed `seed`.

---

## 6. Ordering Policies (Baseline → Smart)

| # | Policy | Description | Purpose |
|---|---|---|---|
| P0 | **Gut feel** | Today's sales + 60% buffer, ×1.5 after a stock-out, minus stock on hand and on order | Mimics today's manual ordering; produces the "historical" data |
| P1 | **Moving average + safety stock** | 7-day MA + z·σ, rounded up to case pack | Standard textbook baseline |
| P2 | **Newsvendor (naive)** | LightGBM quantile forecast of protection-period demand trained on **raw sales**; order up to its τ-quantile (one global τ) | Shows that ignoring censoring hurts |
| P3 | **Newsvendor (demand recovered)** | Same model and features, but trained on (and fed) demand **recovered by R1** | The core contribution |
| P3cr | **P3 + per-SKU critical ratio** | τ = Cu / (Cu + Co) per store × SKU. Cu = margin + goodwill penalty × MRP; Co = cost × P(leftover expires) | Ablation step: right target per item |
| P4 | **P3cr + shelf life aware** | Projects the shelf forward (FEFO, median demand): stock that will die unsold isn't counted as cover, orders are capped at what can sell before expiry, and each order picks *round the case down or up* by expected cost | Cuts expiry waste further |
| P5 | **P4 + dynamic markdown** | Each night flags batches projected to expire unsold; next day they show 20% off (2 days left) / 40% off (last day). Extra demand = base × visibility × ((1−d)^−elasticity − 1). Fresh-from-supplier stock is never discounted | The lever only dark stores have |

All policies respect **MOQ, case pack, lead time and cold storage capacity**.

### Demand recovery approaches (try in order, keep what works)

1. **Interpolation from the hourly profile (R1) ✅ chosen:** if the item sold out at hour *h*, estimate the rest of the day from that SKU × store's typical share of daily demand after hour *h*. Days with no usable signal (empty all day) fall back to recent recovered demand, then to the long-run mean. **Result: bias −1.2%, 91.5% of the hidden demand recovered.**
2. **Tobit / censored regression (R2) ✅ built, rejected:** a censored Negative Binomial on daily totals, E[D | D ≥ sales]. **Result: bias +8.4%.** It over-corrects because daily data can't tell an early sell-out from a late one.
3. **Censored quantile loss in LightGBM:** deferred to the stretch goals. R1 already removes almost all of the bias, so the extra complexity isn't justified yet.

Because the true demand is known, each approach is scored on **how close it gets to the real number** (`python -m perishable_save train`).

---

## 7. Evaluation Framework

**Time split:** train on months 1–9, validate on month 10, backtest months 11–12 with a **rolling origin** (re-forecast every day using only past data).

| Metric | Formula / meaning |
|---|---|
| **Waste %** | units expired / units received |
| **Waste ₹** | value of written-off stock |
| **Fill rate** | units sold / true demand |
| **Stockout hours** | SKU × store hours with zero on-hand stock |
| **Gross profit** | revenue − COGS − waste ₹ |
| **Demand recovery error** | MAE(recovered, true) on stockout days *(possible only because the data is synthetic)* |
| **Forecast quality** | Pinball loss per quantile, quantile coverage |

**Deliverables:**
- The waste vs fill rate curve for P1–P5
- A breakdown by category and by store
- An ablation table showing how much of the gain comes from demand recovery, shelf-life awareness and markdowns
- Sensitivity checks: does the result still hold with ±50% noise, longer lead times or worse FEFO compliance?

---

## 8. Execution Plan (Phase by Phase)

Each phase ends with a **concrete artifact** you can show. Times assume about 10–12 hrs/week.

### Phase 0: Setup (Days 1–2) ✅
- [x] Init git repo, `pyproject.toml` / `requirements.txt`, `.gitignore`, pre-commit (ruff)
- [x] Folder skeleton (see §9)
- [x] `configs/sim.yaml` with stores, SKUs and the seed (validated with pydantic)
- **Done when:** `python -m perishable_save --help` runs

### Phase 1: Synthetic Data Generator (Week 1) ✅
- [x] SKU and store catalogue with realistic Indian prices and shelf lives (4 stores, 40 SKUs)
- [x] Calendar with festivals, rain (Markov chain), match days and salary weeks
- [x] True demand generator (§5.2): Negative Binomial, about 1.2M units/year, generated in under 1 s
- [x] Sanity plots: weekly pattern, hourly curve per store type, paneer year with festivals, rain effect, seasonal fruit (`reports/figures/p1_*.png`)
- **Done when:** `make data` produces `true_demand_hourly.parquet` and the plots look believable
- 📣 **Post #1:** "Built a simulator of a Bengaluru-style dark store network. Here's what a year of paneer demand looks like."

### Phase 2: Inventory Simulator (Week 2) ✅
- [x] Batch-level inventory (each receipt has its own expiry, held as vectorised freshness buckets)
- [x] Hourly loop: receive → sell (FEFO with compliance probability) → damage → expire → order
- [x] Supplier lead time, MOQ, case pack and cold storage cap, plus heavy-rain delivery delays
- [x] Run P0 (gut feel) to produce **censored sales** and a waste log (full year in about 2 s)
- [x] Unit tests: inventory is conserved, nothing sells past expiry, no negative stock, sales are cut short only when the shelf is empty, results are deterministic
- **Done when:** the P0 run produces realistic waste (8–15% for fresh items) and visible stockouts. **Result: 8.8% waste, 4.1% stock-out hours**
- 📣 **Post #2:** "A gut-feel ordering policy wastes X% of bread AND stocks out Y hours a week. Both at once. Here's why."

### Phase 3: Baselines + Evaluation Harness (Week 3) ✅
- [x] P1 (MA + safety stock): an order-up-to policy whose protection period runs to the *next* delivery
- [x] `eval` module: a shared held-out test window, KPIs over any window, sweeps of each policy's knob, and **matched-fill runs** (bracketed search on the knob until fill rates match within 0.05 pp)
- [x] First curve: P0 vs P1, plus waste by category at matched availability
- **Done when:** one command `make eval POLICY=p1` outputs the metrics table and plot. **Result: P1 has 54% less waste than P0 at the same fill rate.** (This was 59% before the go-live protocol below; P1 now takes over from P0 on 1 Nov instead of running all year.)

### Phase 4: Demand Recovery + Quantile Forecasting (Weeks 4–5) ✅
- [x] Feature engineering: lags, rolling statistics, same-weekday mean, calendar (festivals, salary week, match days), planned promos, observed weather (never future weather), store and SKU identity. All features are scaled by each item's recent level, so one model fits a 120/day milk and a 3/day kiwi
- [x] **Target = demand until the delivery after next** (protection period). Its τ-quantile *is* the order-up-to level
- [x] Global LightGBM quantile model with 9 quantiles (P50–P99) across all 160 store × SKUs, non-crossing, with interpolation for any τ
- [x] Recovery approaches scored against true demand: R1 chosen, R2 rejected, R3 deferred (§6)
- [x] P2 vs P3 newsvendor policies, **deployed on 1 Nov from P0's history** (`SwitchPolicy`), plus a **censoring stress test**
- **Done when:** P3 beats P2 on fill rate at equal waste. **Result: partly.** P3 gains +0.5 to +1.1 pp fill at equal waste when running lean, and is about even (±0.15 pp) near the 97.5% operating point, because the gut-feel history only hides 2.8% of demand. The stress test shows the gap widening fast with heavier censoring (P90 coverage 73% vs 87.5% at 15% hidden). **Both beat P1 by 32–33% at equal fill**
- 📣 **Post #3 (the insight post):** "Your sales data is lying to you. When an item sells out, demand ≠ sales."

### Phase 5: Smart Policies (Week 6) ✅
- [x] Per-SKU Cu / Co → critical ratio (`policy/costs.py`). The swept knob is now the goodwill penalty (× MRP), which moves every SKU's τ at once
- [x] P4: shelf-life-aware ordering (`policy/shelf.py`, `policy/p45_smart.py`): FEFO projection of stock on hand and on order by expiry date, a sell-by cap, and expected-cost case rounding
- [x] P5: markdown engine (20% off at 2 days left, 40% off on the last day, only on batches projected to expire), with elasticity-driven extra demand in the simulator. Fill rate counts only demand that existed without the discount
- [x] Full curve P0–P5 and the ablation table (`data/sim/eval/ablation.csv`, `reports/figures/p5_01_ablation.png`)
- **Done when:** the headline number is hit (≥ 25% waste reduction at the same fill rate), or the README says honestly what was achieved

### Phase 6: Dashboard (Week 7) ✅
- [x] Streamlit app with pages for **Overview** (KPIs, curve), **Store × SKU explorer** (inventory timeline, batch expiry, stockouts), **Policy playground** (sliders for service level, lead time, FEFO %, markdown depth) and **Waste breakdown**. Interactive Plotly charts with the same colour system as the report figures, checked at desktop and phone widths
- [x] Cache the simulation results so it loads fast (exported sweep results + `st.cache_resource` for the world, forecaster and replays)
- [x] Deployed to Streamlit Community Cloud: [perishable-save.streamlit.app](https://perishable-save.streamlit.app)
- **Done when:** a public URL works on mobile

### Phase 7: Polish + Launch (Week 8)
- [x] README rewrite: hero GIF, headline result, the curve, a "how it works" diagram and a limitations section
- [x] Blog post draft (Medium / Hashnode / Substack) with the full story: `docs/launch/blog.md`
- [ ] Record a 60–90 s walkthrough video (shot list: `docs/launch/video-script.md`)
- [x] Clean up the code: docstrings, tests passing, CI on GitHub Actions
- [x] Robustness: the full eval on 5 independent worlds (`seeds`), error bars in README, app and posts
- [x] LinkedIn carousel (`carousel` → `reports/figures/p7_02_carousel.pdf`) and launch copy (`docs/launch/`)
- 📣 **Launch post** (see §12)

---

## 9. Repo Structure

```
Perishable Save/
├── README.md
├── pyproject.toml
├── Makefile                     # make data | sim | train | eval | app
├── configs/
│   ├── sim.yaml                 # stores, SKUs, seed, noise levels
│   └── (policies + markdown rules live in sim.yaml)
├── data/
│   ├── raw/                     # generated CSV/Parquet (gitignored)
│   └── processed/               # features, recovered demand
├── src/perishable_save/
│   ├── data_gen/                # catalogue, calendar, demand generator
│   ├── sim/                     # inventory, batches, FEFO, suppliers
│   ├── demand/                  # demand recovery for stockout days
│   ├── forecast/                # features, LightGBM quantile models
│   ├── policy/                  # p0…p5
│   ├── eval/                    # backtest, metrics, curves
│   ├── reports/                 # figure generation
│   ├── dashboard/               # data layer, Plotly charts, Streamlit caches
│   ├── config.py                # pydantic-validated config
│   └── cli.py
├── .streamlit/config.toml       # light theme (charts are colour-checked on white)
├── app/
│   ├── streamlit_app.py         # entry point + navigation
│   ├── views/                   # overview, explorer, playground, waste
│   └── data/                    # exported eval results (committed)
├── notebooks/                   # exploration only, never the source of truth
├── reports/figures/             # charts for README + posts
└── tests/
```

---

## 10. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Ecosystem |
| Data | **polars** (pandas fallback), Parquet | Fast on more than 1M rows |
| Simulation | Plain Python + NumPy, vectorised per hour | Transparent and testable |
| Forecasting | **LightGBM** (quantile objective) | Strong, fast, handles mixed features |
| Stats | statsmodels / scipy | Tobit, distributions |
| Config | YAML + pydantic | Validated, reproducible |
| Viz | Plotly | Interactive in Streamlit and exportable for posts |
| App | **Streamlit** | Fastest route to a live demo |
| Quality | pytest, ruff, GitHub Actions | Shows engineering maturity |

---

## 11. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data looks fake or too easy | Calibrate to public ranges (fresh-food waste of roughly 5–15%), add noise and supply shocks, and run sensitivity tests |
| "You designed the data to make your model win" | All policies run on the **same** simulator and seed. Publish the config and limitations, and optionally check on a public fresh-retail dataset (e.g. Favorita or FreshRetailNet-50K, after checking the licence) |
| Scope creep (RL, pricing, routing…) | Anything beyond P5 goes in §13 |
| Simulation too slow | Vectorise over SKUs, cache runs, and sweep service levels in parallel with joblib |
| Results miss the 25% target | Report the honest number. A smaller improvement that you understand well is still a strong post |

---

## 12. Launch Plan (LinkedIn / X)

**Build in public. Each post stands alone and links back to the repo.**

| # | When | Hook | Asset |
|---|---|---|---|
| 1 | End of Phase 1 | "I'm simulating a dark store network to tackle food waste" | Demand pattern charts |
| 2 | End of Phase 2 | "Gut-feel ordering wastes food AND runs out at the same time" | Inventory timeline chart |
| 3 | End of Phase 4 | "Your sales data is lying to you (censored demand)" | True vs observed demand plot |
| 4 | Launch | "Cut waste X% at the same availability" | Hero GIF + the curve |
| 5 | +1 week | "What I learned / what I'd do with real data" | Thread or carousel |

**Post rules:**
- Lead with the number or the insight, never with "I'm excited to share".
- One visual per post.
- Be upfront that the data is synthetic. That builds credibility.
- Tag supply chain and operations people as well as ML people.
- On X: a thread of 5–7 tweets. On LinkedIn: a carousel PDF (6–8 slides) plus a short caption.

---

## 13. Stretch Goals

- [ ] **Transfers between stores:** move near-expiry stock from DS-02 to DS-01 overnight
- [ ] **Shared ordering:** one supplier order split across stores to beat the MOQ
- [ ] **Reinforcement-learning ordering agent** compared with the newsvendor policy
- [ ] **Assortment pruning:** which long-tail perishables should a store simply not stock?
- [ ] **Validation on real data:** run the pipeline on a public fresh-retail dataset
- [ ] **Carbon / meals-saved estimate** to make the impact concrete for posts

---

*Built as a personal project. All data is synthetic, and the store and SKU names are generic.*
