"""Home / Discover page: market snapshot, weekly movers, browse by group."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import market
import universe
from formatting import fmt_num, fmt_pct
from views.common import stock_button


def _signed_pct(x) -> str:
    if x is None:
        return "N/A"
    color = "green" if x > 0 else "red" if x < 0 else "gray"
    return f":{color}[{fmt_pct(x, signed=True)}]"


def render_snapshot() -> None:
    st.subheader("Market snapshot")
    with st.spinner("Loading market snapshot..."):
        rows = market.load_snapshot()
    if all(r["price"] is None for r in rows):
        st.info("The market snapshot is unavailable right now (Yahoo Finance may be busy or rate-limiting). "
                "Try again in a minute. Search still works.", icon="📡")
        return
    cols = st.columns(len(rows))
    for col, r in zip(cols, rows):
        delta = (f"{r['change']:+,.2f} ({r['change_pct']:+.2f}%)" if r["change_pct"] is not None else None)
        col.metric(r["label"], fmt_num(r["price"]), delta=delta)
        col.caption(market.snapshot_date_note(r))          # each card has its own date: markets close on different days
        stock_button(r["symbol"], f"View {r['label']}", key=f"snap_{r['symbol']}", container=col, type="tertiary")
    st.caption(
        "Stock indexes: latest daily close vs the previous close, in points. Bitcoin trades 24/7, so its latest "
        "price is for the current UTC day (still in progress), in USD. Yahoo data may be delayed ~15 min."
    )


def render_movers(df: pd.DataFrame) -> None:
    st.subheader("Top movers this week")
    index_label = st.radio("Index", list(market.MOVER_INDEXES), horizontal=True, key="movers_index")
    full = True
    if market.MOVER_INDEXES[index_label][1]:
        full = st.toggle("Scan all ~500 S&P 500 stocks (slower)", key="movers_full")
        if not full:
            st.caption("To stay fast, this scans the **S&P 100** (the 100 largest S&P 500 companies). "
                       "Turn on the switch to scan the whole index.")
    symbols = market.mover_symbols(df, index_label, full)
    try:
        with st.spinner(f"Loading {len(symbols)} stocks..."):
            movers, stale = market.load_movers(tuple(symbols))
    except Exception:  # noqa: BLE001 - blocked/offline: friendly message, rest of the page still works
        st.info("Couldn't load this week's movers right now (Yahoo Finance may be busy or rate-limiting). "
                "Try again in a minute.", icon="📡")
        return
    if movers.empty:
        st.info("Not enough price history to compute this week's movers.", icon="📡")
        return

    names = dict(zip(df["symbol"], df["name"]))
    gainers, losers = market.top_movers(movers)
    left, right = st.columns(2)
    for col, title, rows, kind in [(left, "📈 Top gainers", gainers, "up"), (right, "📉 Top losers", losers, "down")]:
        col.markdown(f"**{title}**")
        if rows.empty:
            col.caption(f"No stocks {kind} this week in this list.")
        for r in rows.itertuples(index=False):
            label = f"**{r.symbol}** · {names.get(r.symbol, r.symbol)} · {_signed_pct(r.change_pct)}"
            stock_button(r.symbol, label, key=f"mover_{kind}_{r.symbol}", container=col)
    end = pd.Timestamp(movers["last_date"].mode().iloc[0])
    base = pd.Timestamp(movers["base_date"].mode().iloc[0])
    missing_count = len(symbols) - len(movers) - len(stale)
    notes = []
    if stale:
        examples = ", ".join(stale[:3]) + (", ..." if len(stale) > 3 else "")
        notes.append(f"skipped {len(stale)} with no recent prices ({examples})")
    if missing_count > 0:
        notes.append(f"{missing_count} didn't return data")
    st.caption(
        f"Change = close on {end:%b %d} vs the last close at least 7 days earlier ({base:%b %d}). "
        f"Loaded {len(movers)} of {len(symbols)} stocks" + (f"; {'; '.join(notes)}." if notes else ".")
        + " Prices in each stock's own currency. Refreshed every 30 min."
    )


def render_browse(df: pd.DataFrame) -> None:
    st.subheader("Browse by group")
    tabs = st.tabs(list(universe.BROWSE_GROUPS))
    for tab, (label, description) in zip(tabs, universe.BROWSE_GROUPS.items()):
        with tab:
            st.caption(description)
            rows = universe.browse_group(df, label)
            sectors = sorted(s for s in rows["sector"].unique() if s)
            if len(sectors) > 1:
                pick = st.selectbox("Filter", ["All"] + sectors, key=f"browse_filter_{label}",
                                    label_visibility="collapsed")
                if pick != "All":
                    rows = rows[rows["sector"] == pick]
            cols = st.columns(4)
            for i, r in enumerate(rows.itertuples(index=False)):
                stock_button(r.symbol, f"**{r.symbol}** · {r.name}", key=f"browse_{label}_{r.symbol}",
                             container=cols[i % 4])


def render(df: pd.DataFrame) -> None:
    st.title("Discover")
    st.caption("See what the market is doing, or search above for any company by name or ticker.")
    render_snapshot()
    st.divider()
    render_movers(df)
    st.divider()
    render_browse(df)
