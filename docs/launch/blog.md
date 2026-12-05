# Your dark store's sales data is lying to it

*How I cut simulated perishable waste by 81% in a network of quick-commerce dark stores, at the same availability, and what the last stretch of that number cost.*

---

Walk into a 10-minute-delivery dark store at closing time and look at the dairy fridge. Some days there's a crate of curd going out of date. Other days the paneer was gone by 6 pm. Often it's both, on the same night.

That isn't bad luck. It's what ordering by feel does to perishables. Running out feels expensive (the customer opens another app), binning stock feels like a rounding error, so the order gets padded: *today's sales plus 60%*. The padding lands on the wrong items on the wrong days. The store wastes food and still runs out.

I wanted to know how much of that waste is avoidable if you order properly, and what "properly" has to include. So I built a small dark-store world and tested ordering rules in it.

## Why I simulated the stores instead of using real data

The honest answer is that no public dataset has what I needed: hourly sales, stock on the shelf by batch and expiry date, supplier lead times and case sizes, for perishables, from a quick-commerce store.

But there's a better reason. The central problem in this space is that **sales are not demand**. When paneer sells out at 6 pm, the till says 40 were sold. It doesn't know 55 people wanted it. With real data you can never see that 55, so you can never prove a fix for it works. In a simulation, you generate the true demand first and let the store's stock-outs hide part of it, exactly as they would in reality. Then you can check every method against the truth.

The world: **4 dark stores × 40 perishable SKUs × one year**, hour by hour. Demand follows a Negative Binomial with weekly and hourly shapes that differ by store type, plus Diwali, Holi and other festivals, monsoon rain, cricket-league match nights, salary weeks and promos. The simulator tracks every delivery as its own batch with its own expiry date, sells oldest-first only as often as pickers actually do (FEFO compliance is a store parameter), and applies lead times, minimum orders, case packs, damage and rain-delayed deliveries.

Then I ran the store the way it's run today, with a gut-feel rule, for a year. It wasted **8.8%** of its stock and still had an empty shelf **4.1%** of the time. That's ₹29.8 lakh of write-offs a year across four stores.

## The rules: one rule, test it, add one idea, test again

Every rule goes live on 1 November in the same year, inheriting the shelf and the sales history the gut-feel store left behind, like a real rollout. Each has a safety dial, and I tune it until the rule serves exactly as much demand as gut feel did (97.6%). So every comparison is **at the same availability**. A rule can't win by quietly running out more.

| Rule | Waste | vs gut feel |
|---|---|---|
| P0 Gut feel: today's sales + 60% | 9.05% | |
| P1 Textbook: moving average + safety stock | 4.20% | −54% |
| P3 LightGBM quantile forecast + newsvendor | 2.81% | −69% |
| P4 + per-item costs + shelf-life aware | 2.22% | −75% |
| P5 + markdowns | **1.68%** | **−81%** |

The first surprise was how strong the textbook baseline is. A plain moving average with safety stock already halves the waste. Any "AI" result that only compares against gut feel deserves suspicion, so I hold the smart rules to beating P1. P5 does, by 60%.

**Is it a lucky seed?** I reran the entire evaluation on four more independently generated years, with seeds fixed before running any of them and fresh models trained for each. P5's cut against gut feel ranged from 81% to 87% (mean 85%), and against the textbook method from 58% to 64%. The run I'd already published was the least flattering of the five.

## Idea 1: rebuild demand on the days you ran out

On the days an item sold out under gut feel, raw sales were **14.4%** short of the true demand. The fix is simple once you think in hours. If paneer normally does 70% of its daily sales by 6 pm, and it sold 40 before running out at 6 pm, the full day was about 57. Using each item's own hourly profile, that rebuilt series lands within **1.2%** of the truth.

Here's the honest part: in my main test, this barely moved the result. The gut-feel store over-ordered so much that it rarely ran out, so only 2.8% of demand was hidden. Raw sales were nearly good enough.

So I stress-tested it. I trained the same forecaster on histories from leaner and leaner stores, which run out more often, and checked its "90% of days covered" forecast against true demand.

| Demand hidden by stock-outs | 2.8% | 6.5% | 15.2% |
|---|---|---|---|
| Trained on raw sales | 86% | 82% | **73%** |
| Trained on rebuilt demand | 88% | 88% | **88%** |

A model trained on raw sales thinks it's ordering for a 90% service level when it's really ordering for 73%. That runs the shelf out more, which hides more demand, which makes the next model order even less. This is the loop that makes managers distrust forecasts and go back to padding. Rebuilding demand breaks it. It matters most for exactly the stores that are trying to run lean.

## Idea 2: let each item's costs pick its own safety level

The newsvendor rule from operations research says: order up to the demand quantile Cu / (Cu + Co), where Cu is the cost of being one short and Co the cost of one too many.

For a dark store, Cu is the lost margin plus a penalty for the customer switching apps. Co is the purchase price times the chance the item expires before it sells. Thin-margin 2-day milk gets a lean target. Onions that keep for 30 days get a generous one. One forecast model (LightGBM, 9 quantiles, all 160 store × items at once) plus one formula gives each item its own safety stock.

On its own this barely moved waste, but it spent the safety stock better: **13% fewer empty-shelf hours** at the same waste.

## Idea 3: stop counting stock that's going to die

This was the biggest single step (−18%). The forecast says how much you'll sell. It doesn't say *which* units, and that matters when some of them expire tomorrow.

So the rule projects the shelf forward, oldest batch first. Stock that won't sell before it expires doesn't count as cover. The order is capped at what can sell before the new batch expires. And case rounding stops always rounding up. Coriander comes 20 to a case with a 2-day life, so "always round up" bins a lot of it. The rule works out the expected cost of the case count below and the one above, and picks the cheaper.

## Idea 4: mark down what's still at risk, and what that costs

Each night the rule flags batches projected to expire unsold. The next day they show 20% off at 2 days left and 40% off on the last day. That took waste from 2.22% to **1.68%**, another −24%.

But it isn't free. Over two months the discounts gave away ₹0.68 lakh, mostly to shoppers who'd have bought at full price anyway. Of 6,422 discounted units, only 1,641 were sales that wouldn't otherwise have happened. So the markdown rule ends up ₹0.3 lakh *less* profitable than the same rule without markdowns. If you care about profit, stop at P4. If waste matters for its own sake (ESG targets, food safety), P5 is how you buy the last chunk.

## What a store manager actually gets

None of this helps if the output is a CSV of quantiles. So the [live app](https://perishable-save.streamlit.app) opens on **Tonight's order**. Per store, it shows what to order in supplier cases and when it arrives, next to what's on the shelf and what expires tomorrow. Wherever a number isn't the obvious one, there's a plain reason: *"Skipped: a case of 6 would mostly expire"*, *"3 on the shelf likely to expire unsold, not counted as stock"*, *"Christmas on Thu 25 Dec"*. Below that is tomorrow's markdown list and a recap of today. The reasons are fixed rules tied to numbers in the plan, not generated text, and every number comes from the same run I scored.

## What this doesn't prove

- **It's synthetic.** The absolute numbers belong to my world. I calibrated gut-feel waste to the 5–15% range reported for fresh food, and every rule runs on the same world and seed, but real POS data is the real test.
- **Five worlds, one design.** The error bars cover randomness across five simulated years, not a wrong model of how stores work: they all share my catalogue, calendar and simulator.
- **More empty-shelf hours.** Averaged over the five worlds, P5's shelves are empty 4.5% of hours, more than P3 (3.4%) and slightly more than gut feel (4.2%), even though it serves the same share of demand. Slow, short-life items like mint sometimes sit empty in a quiet afternoon. A floor on empty hours per item would fix it, at some cost in waste.
- **About a third of the remaining waste is damage.** No ordering rule removes that; handling does.

## What I'd do next

Transfers of near-expiry stock between nearby stores, pooled supplier orders to beat minimum order sizes, and above all, running the pipeline on a real fresh-retail dataset.

The code, the simulator and every number above are in the repo: **github.com/Divijv8/Perishable-Save**. The dashboard is live at **perishable-save.streamlit.app**.
