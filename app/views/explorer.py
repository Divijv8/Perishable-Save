import pandas as pd
import streamlit as st

from perishable_save.dashboard import charts, data
from perishable_save.dashboard.state import header, matched_run, rupees, window, world
from perishable_save.sim.metrics import window_kpis

header("Store x SKU explorer",
       "Follow one item on one store's shelf, hour by hour, under different ordering "
       "policies. Every policy goes live on 1 Nov from the same shelf; before that the store "
       "ran on gut feel.")

w = world()
start, end = window()
dates = w.calendar.dates

c1, c2, c3 = st.columns([1, 1.4, 1.6])
store_names = dict(zip(w.stores["store_id"], w.stores["store_name"], strict=True))
store = c1.selectbox("Store", list(store_names), format_func=lambda s: f"{s} {store_names[s]}")
sku_label = {r.sku_id: f"{r.name} ({charts.CATEGORY_LABEL.get(r.category, r.category)})"
             for r in w.skus.itertuples()}
sku = c2.selectbox("SKU", list(sku_label), format_func=sku_label.get,
                   index=list(sku_label).index("SKU-033") if "SKU-033" in sku_label else 0)
pols = c3.multiselect("Policies (up to 3)", list(data.DASH_POLICIES), default=["p0", "p5"],
                      max_selections=3, format_func=lambda p: charts.SHORT_LABEL[p])
if not pols:
    st.info("Pick at least one policy.")
    st.stop()

item = w.skus.set_index("sku_id").loc[sku]
st.caption(f"Shelf life **{item['shelf_life_days']} days**, case pack **{item['case_pack']}**, "
           f"MOQ {item['moq']}, lead time {item['lead_time_days']} day(s), "
           f"cost ₹{item['unit_cost']:.0f}, MRP ₹{item['mrp']:.0f}")

window_dates = list(dates[start:end].date)
lo, hi = st.select_slider("Days to show", options=window_dates,
                          value=(window_dates[0], window_dates[min(13, len(window_dates) - 1)]),
                          format_func=lambda d: d.strftime("%d %b"))
a = start + window_dates.index(lo)
b = start + window_dates.index(hi) + 1

runs = {p: matched_run(p) for p in pols}
p_idx = data.pair_index(runs[pols[0]].pairs, store, sku)

# Item scorecard over the whole test window.
mask = (runs[pols[0]].pairs["store_id"] == store).to_numpy() & \
       (runs[pols[0]].pairs["sku_id"] == sku).to_numpy()
rows = []
for p, r in runs.items():
    k = window_kpis(r, start, end, mask)
    rows.append({"Policy": charts.SHORT_LABEL[p], "Waste %": k["waste_pct"],
                 "Fill rate %": k["fill_rate_pct"], "Empty-shelf hours": k["stockout_hours"],
                 "Units binned": k["units_expired"] + k["units_damaged"],
                 "Write-offs": rupees(k["waste_value_inr"]),
                 "Sold on markdown": k["markdown_units"]})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("Scorecard covers the whole test window (1 Nov - 31 Dec); charts show the days picked.")

st.subheader("Stock on the shelf")
st.caption("Units on the shelf at the end of each hour, one panel per policy. Red bands are "
           "hours the shelf was empty. Deliveries land at 06:00.")
hourly = {p: data.hourly_frame(r, p_idx, a, b) for p, r in runs.items()}
st.plotly_chart(charts.on_hand(hourly), theme=None)

st.subheader("Units binned per day")
daily = {p: data.daily_frame(r, p_idx, a, b) for p, r in runs.items()}
st.plotly_chart(charts.daily_waste(daily), theme=None)

st.subheader("How fresh is the stock?")
age_pol = st.radio("Policy", pols, horizontal=True, format_func=lambda p: charts.SHORT_LABEL[p])
st.caption("Closing stock by sellable days left. The lightest band expires tonight unless sold; "
           "a tall light band means tomorrow's bin.")
st.plotly_chart(charts.stock_by_age(data.age_frame(runs[age_pol], p_idx, a, b)), theme=None)

with st.expander("Daily data"):
    st.dataframe(pd.concat([d.assign(policy=p) for p, d in daily.items()]), hide_index=True)
