"""Perishable Save dashboard.

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Works without `pip install -e .` too (e.g. a bare clone on Streamlit Cloud).
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

st.set_page_config(page_title="Perishable Save", page_icon=":material/eco:", layout="wide")

VIEWS = Path(__file__).parent / "views"
pages = {
    "Store": [
        st.Page(VIEWS / "tonight.py", title="Tonight's order", icon=":material/receipt_long:",
                default=True),
    ],
    "Results": [
        st.Page(VIEWS / "overview.py", title="Overview", icon=":material/insights:"),
        st.Page(VIEWS / "explorer.py", title="Store x SKU explorer",
                icon=":material/inventory_2:"),
        st.Page(VIEWS / "playground.py", title="Policy playground", icon=":material/tune:"),
        st.Page(VIEWS / "waste.py", title="Waste breakdown", icon=":material/delete:"),
    ],
}
st.navigation(pages).run()
