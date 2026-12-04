import streamlit as st

from perishable_save.dashboard import charts, data
from perishable_save.dashboard.state import header, results, rupees, scenario

header("Policy playground",
       "Change the store's world and the policies' dials, then re-run the two-month test. "
       "P0 (gut feel) and P1 (moving average) are the comparisons; P5 is the smart policy.")

h = results().headline
p1_default = float(data.matched_params(h, "p1").get("service_level", 0.90))
p5_default = float(data.matched_params(h, "p5").get("stockout_penalty", 1.0))

with st.form("scenario"):
    st.markdown("**The world**")
    c1, c2, c3 = st.columns(3)
    lead = c1.select_slider("Supplier lead time", options=[0, 1, 2], value=0,
                            format_func=lambda v: "as today" if v == 0 else f"+{v} day(s)",
                            help="Every supplier delivers this many days later.")
    own_fefo = c2.toggle("Each store's own FEFO discipline", value=True,
                         help="Stores pick the oldest stock first 70-90% of the time.")
    fefo = c2.slider("FEFO compliance (all stores)", 0.5, 1.0, 0.8, 0.05,
                     disabled=own_fefo, format="%.2f")
    depth = c3.slider("Markdown on the last day (P5)", 0.0, 0.6, 0.40, 0.05,
                      format="%.2f", help="Two days before expiry gets half this discount. "
                                          "0 turns markdowns off.")
    st.markdown("**The dials**")
    d1, d2 = st.columns(2)
    sl = d1.slider("P1 service level", 0.50, 0.999, round(p1_default, 3), 0.005, format="%.3f",
                   help="Higher = more safety stock.")
    pen = d2.slider("P5 goodwill penalty (x MRP per lost sale)", 0.0, 16.0,
                    round(p5_default, 2), 0.25,
                    help="How much a missing item hurts beyond its margin. Higher = more stock.")
    st.caption("Defaults reproduce the evaluated setting, where P1 and P5 serve the same share "
               "of demand as gut feel.")
    st.form_submit_button("Run the simulation", type="primary")

table = scenario(int(lead), None if own_fefo else float(fefo), float(depth), float(sl),
                 float(pen))
t = table.set_index("policy")
p0, p5 = t.loc["p0"], t.loc["p5"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("P5 waste", f"{p5['waste_pct']:.2f}%",
          f"{p5['waste_pct'] - p0['waste_pct']:+.2f} pp vs gut feel", delta_color="inverse",
          border=True)
m2.metric("P5 fill rate", f"{p5['fill_rate_pct']:.1f}%",
          f"{p5['fill_rate_pct'] - p0['fill_rate_pct']:+.2f} pp vs gut feel", border=True)
m3.metric("P5 empty-shelf hours", f"{p5['stockout_hours_pct']:.1f}%",
          f"{p5['stockout_hours_pct'] - p0['stockout_hours_pct']:+.2f} pp vs gut feel",
          delta_color="inverse", border=True)
m4.metric("P5 gross profit", rupees(p5["gross_profit_inr"]),
          f"{rupees(p5['gross_profit_inr'] - p0['gross_profit_inr'])} vs gut feel", border=True)

show = table.assign(policy=table["policy"].map(charts.SHORT_LABEL)).rename(columns={
    "policy": "Policy", "waste_pct": "Waste %", "fill_rate_pct": "Fill rate %",
    "stockout_hours_pct": "Empty-shelf hours %", "waste_value_inr": "Write-offs ₹",
    "markdown_value_inr": "Discounts given ₹", "gross_profit_inr": "Gross profit ₹"})
st.dataframe(show, hide_index=True,
             column_config={c: st.column_config.NumberColumn(format="localized")
                            for c in ("Write-offs ₹", "Discounts given ₹", "Gross profit ₹")})

st.caption("Things to try: slow suppliers by a day (more uncertainty to cover); drop FEFO "
           "to 0.5 (pickers grab fresh stock, old stock dies); set markdowns to 0 (P5 becomes P4). "
           "With a longer lead time the forecaster is *not* retrained: it reuses the model "
           "learned on the real store and only stretches its forecast horizon.")
