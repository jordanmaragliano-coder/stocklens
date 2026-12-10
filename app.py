"""StockLens: a stock research dashboard (Streamlit + yfinance + Claude).

Routing: no stock selected -> Home / Discover (views/home.py); otherwise the Stock page (views/stock.py).
"""

import streamlit as st

import ai
import universe
from views import home, stock
from views.common import current_ticker, go_home, init_state, render_search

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
