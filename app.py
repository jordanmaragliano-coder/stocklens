"""StockLens: a stock research dashboard (Streamlit + yfinance + Claude).

Routing: no stock selected -> Home / Discover (views/home.py); otherwise the Stock page (views/stock.py).
"""

import os
import sys

import streamlit as st

# After a deploy, the running process may still hold OLD versions of our modules (see reload_guard.py).
# Drop them if their files changed, so the imports below load the current code. The guard itself is always
# re-imported fresh, so it can't go stale either.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.modules.pop("reload_guard", None)
import reload_guard  # noqa: E402

reload_guard.purge_stale_local_modules(_APP_DIR)

import ai  # noqa: E402
import universe  # noqa: E402
from views import home, stock  # noqa: E402
from views.common import current_ticker, go_home, init_state, render_search  # noqa: E402

reload_guard.stamp_local_modules(_APP_DIR)

st.set_page_config(page_title="StockLens", page_icon="📈", layout="wide")
init_state()
df = universe.load_universe()
ticker = current_ticker()

with st.sidebar:
    st.title("📈 StockLens")
    st.button("🏠 Home / Discover", on_click=go_home, disabled=ticker is None, width="stretch")
    level = st.radio(
        "Your experience level",
        ai.LEVELS,
        index=0,
        help="Changes how the AI research summary and chat are written.",
    )
    st.caption("Data from Yahoo Finance via yfinance. May be delayed. Educational use only, not financial advice.")

render_search(df)

if ticker is None:
    home.render(df)
else:
    stock.render(ticker, level, df)
