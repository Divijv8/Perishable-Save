import streamlit as st

from perishable_save.dashboard import charts, data
from perishable_save.dashboard.state import header, matched_run, rupees, window, world
from perishable_save.sim.metrics import window_kpis

header("Waste breakdown",
       "Where the bin fills up, and how much of it a policy removes. Test window 1 Nov - 31 Dec, "
       "every policy at the same fill rate as gut feel.")

pol = st.selectbox("Compare gut feel with", [p for p in data.DASH_POLICIES if p != "p0"],
                   index=len(data.DASH_POLICIES) - 2, format_func=lambda p: charts.SHORT_LABEL[p])
start, end = window()
runs = {"p0": matched_run("p0"), pol: matched_run(pol)}

k0, k1 = (window_kpis(r, start, end) for r in runs.values())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Waste", f"{k1['waste_pct']:.2f}%", f"{k1['waste_pct'] - k0['waste_pct']:+.2f} pp",
          delta_color="inverse", border=True)
c2.metric("Units expired", f"{k1['units_expired']:,}",
          f"{k1['units_expired'] - k0['units_expired']:+,}", delta_color="inverse", border=True)
c3.metric("Units damaged", f"{k1['units_damaged']:,}",
          f"{k1['units_damaged'] - k0['units_damaged']:+,}", delta_color="inverse", border=True,
          help="Handling damage scales with stock held; no ordering policy removes it fully.")
c4.metric("Write-offs", rupees(k1["waste_value_inr"]),
          rupees(k1["waste_value_inr"] - k0["waste_value_inr"]), delta_color="inverse",
          border=True)

st.subheader("By category")
cats = {p: data.waste_by(r, "category", start, end) for p, r in runs.items()}
st.plotly_chart(charts.grouped_waste(cats, "category", charts.category_labels()),
                theme=None)

st.subheader("By store")
w = world()
names = {r.store_id: f"{r.store_name} ({r.profile.replace('_', ' ')})"
         for r in w.stores.itertuples()}
stores = {p: data.waste_by(r, "store_id", start, end) for p, r in runs.items()}
st.plotly_chart(charts.grouped_waste(stores, "store_id", names), theme=None)
st.caption("Stores differ in FEFO discipline (how often pickers take the oldest batch first) "
           "and in customer mix.")

st.subheader("The 15 costliest items")
top = data.waste_by_pair(runs[pol], start, end).head(15)
before = data.waste_by_pair(runs["p0"], start, end).set_index(["store_id", "sku_id"])
top["gut_feel_write_off_inr"] = [before.loc[(s, k), "write_off_inr"]
                                 for s, k in zip(top["store_id"], top["sku_id"], strict=True)]
st.dataframe(
    top[["store_name", "name", "category", "shelf_life_days", "case_pack", "expired", "damaged",
         "waste_pct", "write_off_inr", "gut_feel_write_off_inr"]],
    hide_index=True,
    column_config={
        "store_name": "Store", "name": "Item", "category": "Category",
        "shelf_life_days": "Shelf life (days)", "case_pack": "Case pack",
        "expired": "Expired", "damaged": "Damaged",
        "waste_pct": st.column_config.NumberColumn("Waste %", format="%.1f"),
        "write_off_inr": st.column_config.NumberColumn(
            f"Write-off ₹ ({pol.upper()})", format="localized"),
        "gut_feel_write_off_inr": st.column_config.NumberColumn(
            "Write-off ₹ (gut feel)", format="localized"),
    },
)
st.caption("Ranked by rupees written off under the chosen policy. What's left is dominated by "
           "milk (2-day shelf life, sold 12 to a case) and slow, pricey fruit like off-season "
           "mango. Cheap herbs waste many units but few rupees. Smaller packs or orders shared "
           "between stores are the next lever (see the stretch goals).")
