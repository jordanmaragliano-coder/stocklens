"""Navigation state + the search box shared by the Home and Stock pages.

The selected stock lives in st.session_state["ticker"] (None = Home) and is mirrored to the URL (?ticker=AAPL),
so a page can be bookmarked or refreshed.
"""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

import universe
from formatting import md_safe

DISCLAIMER = (
    "**Educational use only. Not financial advice.** StockLens summarizes public market data for learning purposes. "
    "It does not recommend buying, selling, or holding any security. AI-generated text can contain mistakes, "
    "so always check the numbers in the tabs below and do your own research."
)
SEARCH_KEY = "search_query"
_TICKER_RE = re.compile(r"^\^?[A-Za-z0-9][A-Za-z0-9.\-=]{0,14}$")


def init_state() -> None:
    if "ticker" not in st.session_state:
        qp = (st.query_params.get("ticker") or "").strip().upper()
        st.session_state["ticker"] = qp or None


def current_ticker() -> str | None:
    t = st.session_state.get("ticker")
    return t.strip().upper() if isinstance(t, str) and t.strip() else None


def open_stock(symbol: str) -> None:
    """Button callback: go to a stock's page and clear the search box."""
    symbol = symbol.strip().upper()
    st.session_state["ticker"] = symbol
    st.session_state[SEARCH_KEY] = ""
    st.query_params["ticker"] = symbol


def go_home() -> None:
    st.session_state["ticker"] = None
    st.session_state[SEARCH_KEY] = ""
    if "ticker" in st.query_params:
        del st.query_params["ticker"]


def looks_like_ticker(text: str) -> bool:
    return bool(_TICKER_RE.match(text.strip())) and " " not in text.strip()


def stock_button(symbol: str, label: str, key: str, container=None, **kwargs) -> None:
    (container or st).button(md_safe(label), key=key, on_click=open_stock, args=(symbol,), width="stretch", **kwargs)


def render_search(df: pd.DataFrame) -> None:
    """Company-name / ticker search with clickable suggestions. Used on both pages."""
    query = st.text_input(
        "Search stocks, ETFs and crypto",
        key=SEARCH_KEY,
        placeholder="🔍 Search a company or ticker, e.g. apple, royal bank, shopify, SHOP.TO, bitcoin",
        label_visibility="collapsed",
    ).strip()
    if not query:
        return
    results, source = universe.find(query, df)
    if source == "yahoo":
        st.caption("Not in StockLens's built-in list, so these suggestions come from Yahoo Finance search.")
    if results:
        cols = st.columns(4)
        for i, r in enumerate(results):
            extra = r.get("exchange") or (r.get("country") if r.get("country") == "Canada" else "")
            label = f"**{r['symbol']}** · {r['name']}" + (f" ({extra})" if extra else "")
            stock_button(r["symbol"], label, key=f"search_{r['symbol']}", container=cols[i % 4])
    # Offer the raw text as a ticker when nothing matched, or when it's clearly a symbol (has . - ^ =) we don't list.
    exact = any(r["symbol"] == query.upper() for r in results)
    if looks_like_ticker(query) and not exact and (not results or re.search(r"[.\-^=]", query)):
        st.button(f"Open **{query.upper()}** as a ticker symbol", key="search_raw", on_click=open_stock,
                  args=(query,))
    if not results:
        st.info(
            f"No matches for “{md_safe(query)}”. Try part of the company name (\"royal bank\") or the exact "
            "ticker. Canadian listings use `.TO` (e.g. `SHOP.TO`).",
            icon="🔍",
        )


def data_sources_line(company) -> None:
    """Captions: which source filled each group of data, and the status of every layer tried."""
    groups = {"key_stats": "Key stats", "company_profile": "Profile", "fundamentals": "Fundamentals",
              "analyst_views": "Analysts", "fund_stats": "Fund stats", "crypto_stats": "Crypto stats"}
    parts = [f"{groups[g]}: {src}" for g, src in company.data_sources().items()]
    if parts:
        st.caption("**Data sources** · " + " · ".join(parts))
    tried = [f"{layer['layer']}: {layer['status']}" for layer in company.layers]
    st.caption("Layers tried, in order · " + " · ".join(tried))
