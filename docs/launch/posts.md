# Launch posts

For LinkedIn, upload the carousel `reports/figures/p7_02_carousel.pdf` (8 slides) as a document post. Otherwise attach the hero GIF (`reports/figures/p7_00_hero.gif`) to the first post on each platform. If LinkedIn won't take a GIF, use the trade-off curve (`reports/figures/p3_01_tradeoff_curve.png`).

---

## LinkedIn

Dark stores bin food and run out of it, often on the same night.

I simulated 4 quick-commerce dark stores × 40 perishables for a year, hour by hour: every batch with its own expiry date, pickers who don't always take the oldest stock first, supplier case sizes, lead times, rain delays.

Ordering by feel (today's sales + 60%) wasted 9% of stock and still left shelves empty.

Same stores, same customers, same availability (97.6% of demand served):

→ Textbook moving average + safety stock: −54% waste
→ LightGBM demand forecast + newsvendor ordering: −69%
→ + don't count stock that will expire, round supplier cases by cost: −75%
→ + mark down batches at risk: −81%

That's ₹4.3 lakh less written off in two months, and +₹5.1 lakh gross profit.

Not a lucky seed: on 4 more independently generated years the cut was 84–87%. The published run was the weakest of the five.

Three things I didn't expect:

1. The textbook method is a strong baseline. It halves gut-feel waste on its own, so that's the bar I measured against (−60%).

2. Sales data lies. When an item sells out at 6 pm, the till never sees the evening's demand. Train on it and a "90% safe" forecast really covers 73% of days in a lean store. Rebuilding demand from the hours the item was in stock keeps it at 88%.

3. Markdowns cut waste but not profit. Most discounted units went to people who'd have paid full price.

The app opens on what a store manager needs at closing time: tonight's order in supplier cases, with a plain reason next to every unusual quantity.

The data is synthetic, and the write-up says exactly what that does and doesn't prove.

Live app: perishable-save.streamlit.app
Code + write-up: github.com/Divijv8/Perishable-Save

#SupplyChain #Operations #QuickCommerce #FoodWaste #DataScience

---

## X thread

**1/**
Dark stores bin food and run out of it on the same night.

I simulated 4 quick-commerce stores × 40 perishables for a year and tested ordering rules at the same availability.

Best rule: 81% less waste than gut feel. 🧵

[hero GIF]

**2/**
Gut feel = today's sales + 60%.

It wasted 9% of stock and still had empty shelves 4% of the time, because the padding lands on the wrong items on the wrong days.

**3/**
Every rule goes live on 1 Nov, inherits the same shelf, and is tuned to serve exactly as much demand as gut feel did (97.6%).

No rule can win by quietly running out more.

[trade-off curve]

**4/**
Textbook moving average + safety stock: −54%
LightGBM quantile forecast + newsvendor: −69%
+ shelf-life aware ordering: −75%
+ markdowns on at-risk batches: −81%

[ablation chart]

**5/**
Sales ≠ demand.

When paneer sells out at 6 pm, the till never sees the evening.

Train on raw sales in a lean store and your "90% safe" forecast covers 73% of days. Rebuild demand from the hours it was in stock: 88%.

[censoring stress chart]

**6/**
The biggest single step: stop counting stock that will expire as cover, and round supplier cases down when the extra case would mostly die.

Coriander comes 20 to a case with a 2-day life. "Always round up" bins it.

**7/**
Not a lucky seed: 4 more independently generated years, fresh models each time. −84% to −87%. The published −81% was the weakest.

[seeds chart]

**8/**
Caveats: synthetic data, slightly more empty-shelf hours on slow items, and markdowns cost more profit than they save.

Live app: perishable-save.streamlit.app
Code: github.com/Divijv8/Perishable-Save

---

## Follow-up post (+1 week)

Hook: *"What I'd do differently with real dark-store data"*. Cover the three things the simulation can't tell you: how often pickers really follow FEFO, how shoppers react to markdowns, and what a stock-out actually costs in lost customers.
