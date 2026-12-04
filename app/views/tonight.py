import pandas as pd
import streamlit as st

from perishable_save.dashboard import orders
from perishable_save.dashboard.state import order_desk, rupees, world
from perishable_save.reports.figures import CATEGORY_LABEL

SECTION = {"dairy": "Dairy", "bakery": "Bakery", "eggs_protein": "Eggs", "fruits": "Fruit",
           "vegetables": "Veg & herbs"}

w = world()
desk = order_desk()
nights = desk.nights
dates = [desk.date(d).date() for d in nights]

st.title("Tonight's order")

store_names = dict(zip(w.stores["store_id"], w.stores["store_name"], strict=True))
c1, c2 = st.columns([1.3, 1])
store = c1.selectbox("Store", list(store_names), format_func=lambda s: f"{s} {store_names[s]}")
# Open a week after go-live: by then the shelf reflects the new ordering, not the old one.
default = dates[min(8, len(dates) - 1)]
picked = c2.date_input("Closing time on", value=default, min_value=dates[0],
                       max_value=dates[-1], format="DD/MM/YYYY")
day = nights[dates.index(picked)] if picked in dates else nights[0]
when = desk.date(day)

st.markdown(f"**{store_names[store]}**, {when:%A %d %B %Y} at closing time. Deliveries "
            "arrive at 06:00; quantities are whole supplier cases.")

sheet = orders.order_sheet(desk, day, store)
md = orders.markdown_list(desk, day, store)
to_order = sheet[sheet["order_units"] > 0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Items to order", f"{len(to_order)} of {len(sheet)}", border=True)
m2.metric("Cases", f"{int(to_order['order_cases'].sum())}",
          help=f"{int(to_order['order_units'].sum()):,} units", border=True)
m3.metric("Order value", rupees(to_order["order_cost"].sum()), help="At purchase cost.",
          border=True)
m4.metric("Mark down tomorrow", f"{int(md['units'].sum()) if len(md) else 0} units",
          help="Batches likely to expire unsold. See the list below.", border=True)

gut = int(sheet["gut_feel_units"].sum())
ours = int(sheet["order_units"].sum())
if gut:
    diff = ours / gut - 1
    st.caption(f"The usual rule of thumb (today's sales plus 60%) would order {gut:,} units "
               f"tonight; this order is {abs(diff):.0%} {'smaller' if diff < 0 else 'larger'}.")

# ---------------------------------------------------------------- order list
st.subheader("Order list")
f1, f2 = st.columns([3, 1])
cats = f1.pills("Category", list(CATEGORY_LABEL), selection_mode="multi",
                format_func=CATEGORY_LABEL.get, label_visibility="collapsed")
show_all = f2.toggle("Show items not ordered", value=True)

view = sheet if show_all else to_order
if cats:
    view = view[view["category"].isin(cats)]
# Walk the store section by section; within a section, items to order come first.
view = view.assign(_sec=view["category"].map({c: i for i, c in enumerate(CATEGORY_LABEL)}),
                   _skip=view["order_units"] == 0)
view = view.sort_values(["_sec", "_skip", "name"])
# The decision first (fits a phone screen), the stock numbers behind it after.
table = pd.DataFrame({
    "Item": view["name"],
    "Cases": view["order_cases"].astype(int),
    "Units": view["order_units"].astype(int),
    "Arrives": [f"{d:%a %d %b}" for d in view["arrives"]],
    "On shelf": view["on_shelf"],
    "Expiring tmrw": view["expires_tomorrow"],
    "On order": view["on_the_way"],
    "Forecast": view["demand_expected"].astype(int),
    "Plan for": view["demand_plan_for"].astype(int),
    "Section": view["category"].map(SECTION),
})


def _grey_zero(row):
    zero = row["Cases"] == 0
    return ["color: #8a8a8a" if zero else ("font-weight: 600" if c == "Cases" else "")
            for c in row.index]


st.dataframe(
    table.style.apply(_grey_zero, axis=1),
    hide_index=True,
    height=min(36 * (len(table) + 1) + 4, 700),
    column_config={
        "Item": st.column_config.TextColumn(pinned=True),
        "On shelf": st.column_config.NumberColumn(
            help="Units on the shelf after tonight's expired stock is cleared."),
        "Expiring tmrw": st.column_config.NumberColumn(
            help="Of the stock on the shelf, units whose last sellable day is tomorrow."),
        "On order": st.column_config.NumberColumn(
            help="Ordered on earlier nights and not delivered yet."),
        "Forecast": st.column_config.NumberColumn(
            help="Expected sales from now until the delivery after this one. Counts demand "
                 "lost to empty shelves, not just past sales."),
        "Plan for": st.column_config.NumberColumn(
            help="The busy-day level this order covers. Set per item: higher for items with a "
                 "good margin and long shelf life, leaner for short-life ones."),
        "Cases": st.column_config.NumberColumn(help="Supplier cases to order tonight."),
    },
)

st.download_button(
    "Download order for suppliers (CSV)",
    orders.supplier_csv(sheet, store, when),
    file_name=f"order_{store}_{when:%Y-%m-%d}.csv",
    mime="text/csv",
)

# Only the lines that tell the manager something the table doesn't.
NO_ORDER = "Enough stock until the next delivery"
why = view[view["note"].ne("") & view["note"].ne(NO_ORDER)]
if not why.empty:
    st.markdown("**Why some quantities differ from the usual**")
    lines = [f"- **{name}**: {note.replace(NO_ORDER + '; e', 'Not ordered; e')}"
             for name, note in zip(why["name"], why["note"], strict=True)]
    st.markdown("\n".join(lines))

# ---------------------------------------------------------------- markdowns
st.subheader("Mark down tomorrow")
if md.empty:
    st.write("Nothing needs a discount tomorrow: everything on the shelf should sell in time.")
else:
    st.caption("Each of these batches is likely to have stock left when it expires. Tag the "
               "whole batch as expiring soon from opening: shoppers can't tell batches apart, "
               "and the discount brings in extra buyers.")
    st.dataframe(
        pd.DataFrame({
            "Item": md["name"],
            "Units": md["units"],
            "Sellable until": [f"{when + pd.Timedelta(days=int(k)):%a %d %b}"
                               for k in md["days_left"]],
            "Discount": [f"{v:.0%}" for v in md["discount"]],
            "Price now ₹": md["price_now"],
            "Marked-down price ₹": md["price_marked_down"],
        }),
        hide_index=True,
        column_config={"Price now ₹": st.column_config.NumberColumn(format="%.2f"),
                       "Marked-down price ₹": st.column_config.NumberColumn(format="%.2f")},
    )

# ---------------------------------------------------------------- today
st.subheader(f"Today at {store_names[store]}")
recap = orders.day_recap(desk, day, store)
r1, r2, r3 = st.columns(3)
r1.metric("Units sold", f"{int(recap['sold'].sum()):,}", border=True)
r2.metric("Units binned", f"{int(recap['binned'].sum()):,}",
          help="Expired or damaged at close.", border=True)
ran_out = recap[recap["empty_hours"] > 0]
r3.metric("Items that ran out", f"{len(ran_out)}", help="Shelf empty for at least an hour.",
          border=True)
issues = recap[(recap["binned"] > 0) | (recap["empty_hours"] > 0)]
if not issues.empty:
    st.dataframe(
        pd.DataFrame({
            "Item": issues["name"],
            "Sold": issues["sold"],
            "Binned": issues["binned"],
            "Hours empty": issues["empty_hours"],
            "Sold on markdown": issues["sold_on_markdown"],
        }).sort_values(["Binned", "Hours empty"], ascending=False),
        hide_index=True,
    )

st.caption("How these numbers are worked out, and how they compare with ordering by feel, is "
           "under Results. All store data is synthetic, produced by this project's simulator.")
