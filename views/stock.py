"""Stock page: header + tabs (Overview, Fundamentals, Performance, News, AI Research, Ask StockLens)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai
import fundamentals
import market
import risk
import universe
from data import (
    DataUnavailable,
    base_symbol, company_name_variants, compute_metrics, load_history, load_info, load_metrics_history, load_news,
    load_next_earnings, load_recommendations, select_headlines,
)
from formatting import fmt_big, fmt_num, fmt_pct, fmt_price, fmt_quote_time, md_safe, missing
from views.common import DISCLAIMER, stock_button

PERIODS = ["1mo", "3mo", "6mo", "1y", "5y"]
LINE_COLOR = "#257de0"        # the stock (single-series blue)
BENCHMARK_COLOR = "#8a94a6"   # the benchmark: neutral gray, so the stock stays the focus
NON_COMPANY_TYPES = {"ETF": "an ETF", "CRYPTOCURRENCY": "a cryptocurrency", "INDEX": "a market index",
                     "MUTUALFUND": "a mutual fund", "CURRENCY": "a currency", "FUTURE": "a futures contract"}
TABS = ["Overview", "Fundamentals", "Performance", "News", "AI Research", "Ask StockLens"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _load_core(ticker: str):
    """recent (5d), ~13 months of history and info. Stops the page with a friendly message on failure."""
    try:
        with st.spinner(f"Loading {ticker}..."):
            recent = load_history(ticker, "5d")
            metrics_hist = load_metrics_history(ticker)  # ~13 months for metrics/performance, independent of the chart
            info = load_info(ticker)
    except DataUnavailable:
        st.warning("Couldn't load market data right now, try again in a minute.")
        st.stop()
    except Exception as e:  # noqa: BLE001 - want to catch everything yfinance throws
        st.error(f"Couldn't load data for **{ticker}**. Yahoo Finance may be down or rate-limiting. ({e})")
        st.stop()
    return recent, metrics_hist, info


def _not_found(ticker: str, df: pd.DataFrame) -> None:
    st.error(
        f"No data found for **{ticker}**. Check the symbol. "
        "Canadian stocks need the `.TO` suffix (e.g. `SHOP.TO`)."
    )
    suggestions = universe.search(ticker, df, limit=4)
    if suggestions:
        st.markdown("Did you mean:")
        cols = st.columns(4)
        for i, r in enumerate(suggestions):
            stock_button(r["symbol"], f"**{r['symbol']}** · {r['name']}", key=f"dym_{r['symbol']}", container=cols[i])
    st.stop()


def _benchmark_close(symbol: str) -> pd.Series | None:
    try:
        hist = load_metrics_history(symbol)
    except Exception:  # noqa: BLE001 - benchmark is optional
        return None
    return None if hist is None or hist.empty else hist["Close"]


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def _overview(ticker, info, currency, volume, next_earnings, metrics):
    period = st.radio("Chart period", PERIODS, index=PERIODS.index("6mo"), horizontal=True, key="period")
    try:
        hist = load_history(ticker, period)
    except Exception:  # noqa: BLE001
        hist = None
    if hist is None or hist.empty:
        st.info("Couldn't load the chart for this period right now. Try another period or again in a minute.",
                icon="📡")
    else:
        fig = go.Figure(go.Scatter(
            x=hist.index, y=hist["Close"], mode="lines", name="Close",
            line=dict(color=LINE_COLOR, width=2), hovertemplate=f"%{{y:,.2f}} {currency}<extra></extra>",
        ))
        fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), showlegend=False, hovermode="x unified",
                          yaxis_title=f"Price ({currency})" if currency else "Price")
        fig.update_xaxes(showgrid=False, showspikes=True, spikemode="across", spikethickness=1)
        fig.update_yaxes(gridwidth=1)
        st.plotly_chart(fig, width="stretch", theme="streamlit")
        with st.expander("Show data table"):
            table = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
            table.index = table.index.date
            st.dataframe(table.iloc[::-1], width="stretch")

    st.markdown("#### Key stats")
    stats = [
        ("Market cap", fmt_big(info.get("marketCap"), currency), "Total value of all shares."),
        ("P/E (trailing)", fmt_num(info.get("trailingPE")), "Price ÷ last 12 months of earnings per share."),
        ("52-week high", fmt_price(info.get("fiftyTwoWeekHigh"), currency), "Highest price in the past year."),
        ("52-week low", fmt_price(info.get("fiftyTwoWeekLow"), currency), "Lowest price in the past year."),
        ("Dividend yield", fmt_pct(info.get("dividendYield")), "Yearly dividends as a % of the price."),
        ("Beta", fmt_num(info.get("beta")), "How much it tends to move vs the market (1 = same)."),
        ("Volume", fmt_big(volume), "Shares traded in the latest session."),
        ("Next earnings", f"{next_earnings:%b %d, %Y}" if next_earnings else "N/A", "Next scheduled results."),
    ]
    cols = st.columns(4)
    for i, (label, value, help_text) in enumerate(stats):
        cols[i % 4].metric(label, value, help=help_text, border=True)

    st.markdown("#### Returns")
    returns = [("1 month", "return_1mo_pct"), ("3 months", "return_3mo_pct"), ("6 months", "return_6mo_pct"),
               ("1 year", "return_1y_pct")]
    cols = st.columns(4)
    for col, (label, key) in zip(cols, returns):
        col.metric(f"Return, {label}", fmt_pct(metrics.get(key), signed=True), border=True)


def _fundamentals(info, currency, analyst):
    quote_type = (info.get("quoteType") or "").upper()
    if quote_type in NON_COMPANY_TYPES:
        st.info(f"This is {NON_COMPANY_TYPES[quote_type]} rather than a company, so most company fundamentals "
                "don't apply and show as N/A.", icon="ℹ️")
    money_ccy = info.get("financialCurrency") or currency
    if money_ccy and currency and money_ccy != currency:
        st.caption(f"Note: this company reports its financial statements in {money_ccy}, while the share price is "
                   f"in {currency}. Debt and cash below are in {money_ccy}.")
    for section, rows in fundamentals.display_rows(info, money_ccy).items():
        st.markdown(f"#### {section}")
        cols = st.columns(4)
        for i, row in enumerate(rows):
            with cols[i % 4].container(border=True):
                st.metric(row["label"], row["value"])
                st.caption(row["meaning"] + (" *Not reported for this symbol.*" if row["missing"] else ""))
    st.caption("Source: Yahoo Finance (trailing 12 months / most recent quarter, as reported by Yahoo). "
               "Margins and growth come from Yahoo's latest figures and can lag the latest earnings report.")

    st.markdown("#### What analysts say")
    if not fundamentals.has_analyst_data(analyst):
        st.info("No analyst coverage data available for this symbol.", icon="ℹ️")
        return
    st.caption("Third-party opinions collected by Yahoo Finance. StockLens doesn't make or endorse price targets "
               "or ratings, and none of this is advice.")
    targets = analyst["price_targets_and_consensus"]
    breakdown = analyst["rating_breakdown_latest_month"]
    n = targets["number_of_analysts_with_price_targets"]
    total = breakdown["total_ratings"]

    st.markdown("**Price targets & consensus**")
    if fundamentals.has_price_targets(analyst):
        rating = targets["consensus_rating"]
        cols = st.columns(4)
        cols[0].metric("Analysts with price targets", n if n is not None else "N/A", border=True)
        cols[1].metric("Consensus rating", rating.replace("_", " ").title() if rating else "N/A", border=True)
        ccy = targets["currency_of_price_targets"]
        suffix = f" ({ccy})" if ccy else ""
        # Prices without the currency code (it's in the label) so the cards don't get cut off
        cols[2].metric(f"Mean price target{suffix}", fmt_num(targets["target_mean_price"]), border=True)
        lo, hi = fmt_num(targets["target_low_price"]), fmt_num(targets["target_high_price"])
        with cols[3].container(border=True):           # two short lines instead of one long "low – high" value
            st.markdown(f"<small>Target range{suffix}</small>  \n**Low** {lo}  \n**High** {hi}",
                        unsafe_allow_html=True)
    else:
        st.caption("No price targets available for this symbol.")

    st.markdown("**Rating breakdown this month**")
    if fundamentals.has_rating_breakdown(analyst):
        labels = {"strongBuy": "Strong buy", "buy": "Buy", "hold": "Hold", "sell": "Sell", "strongSell": "Strong sell"}
        st.caption(f"{total} ratings: " + " · ".join(f"{labels[k]}: {v}" for k, v in breakdown["counts"].items()))
    else:
        st.caption("No rating breakdown available for this symbol.")
    if n is not None and total is not None and n != total:
        st.caption(f"ℹ️ The counts differ ({n} vs {total}) because Yahoo collects price targets and the monthly "
                   "rating breakdown in separate datasets that cover different sets of analysts. They aren't the "
                   "same group, so don't add them up.")


def _performance(ticker, bench_symbol, bench_name, perf_rows, metrics):
    st.markdown(f"#### {ticker} vs the {bench_name}")
    st.caption(f"Benchmark: {bench_name} (`{bench_symbol}`). "
               + ("TSX listings are compared with the Canadian market." if ticker.endswith(".TO")
                  else "Everything except TSX listings is compared with the S&P 500."))
    if all(r["benchmark_return_pct"] is None for r in perf_rows):
        st.info(f"Couldn't load {bench_name} data right now, so only {ticker}'s returns are shown.", icon="📡")

    table = pd.DataFrame({
        "Period": [r["period"] for r in perf_rows],
        ticker: [fmt_pct(r["stock_return_pct"], signed=True) for r in perf_rows],
        bench_name: [fmt_pct(r["benchmark_return_pct"], signed=True) for r in perf_rows],
        "Difference": [("N/A" if r["difference_pct_points"] is None else f"{r['difference_pct_points']:+.2f} pts")
                       for r in perf_rows],
    }).set_index("Period")

    periods = [r["period"] for r in perf_rows]
    fig = go.Figure()
    for name, key, color in [(ticker, "stock_return_pct", LINE_COLOR), (bench_name, "benchmark_return_pct",
                                                                        BENCHMARK_COLOR)]:
        fig.add_bar(x=periods, y=[r[key] for r in perf_rows], name=name, marker_color=color,
                    hovertemplate=f"{name}: %{{y:+.2f}}%<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08, height=320, margin=dict(l=0, r=0, t=10, b=0),
                      yaxis_title="Return (%)", legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
    fig.update_yaxes(zeroline=True, zerolinewidth=1, ticksuffix="%")
    fig.update_xaxes(showgrid=False)
    left, right = st.columns([3, 2])
    left.plotly_chart(fig, width="stretch", theme="streamlit")
    right.dataframe(table, width="stretch")
    through = perf_rows[0].get("through_date") if perf_rows else None
    right.caption((f"Through the close of {pd.Timestamp(through):%b %d, %Y}. " if through else "")
                  + "Return from the last close on/before the start of each period to the latest close. "
                  "1W = 7 days, YTD = since last year's final close. "
                  "Difference is in percentage points (positive = beat the index).")

    st.markdown("#### Risk & range (past year)")
    cols = st.columns(4)
    cols[0].metric("Annualized volatility", fmt_pct(metrics.get("annualized_volatility_pct")), border=True,
                   help="How much the daily price swings, scaled to a year. Higher = bumpier ride.")
    cols[1].metric("Max drawdown, 1y", fmt_pct(metrics.get("max_drawdown_1y_pct")), border=True,
                   help="Biggest peak-to-trough fall in the past year.")
    cols[2].metric("Below 52-week high", fmt_pct(metrics.get("pct_below_52w_high")), border=True,
                   help="How far the price is under its highest price of the past year.")
    cols[3].metric("Position in 52-week range", fmt_pct(metrics.get("position_in_52w_range_pct")), border=True,
                   help="0% = at the 52-week low, 100% = at the 52-week high.")


def _news(ticker, name, news, headlines, news_is_general):
    short_name = (company_name_variants(name) or [ticker])[0]
    if not headlines:
        st.info("No recent headlines found for this ticker.", icon="📰")
    elif news_is_general:
        st.info(
            f"**General market news.** None of the recent headlines clearly mention {short_name} or "
            f"{base_symbol(ticker)}, so these are the latest general market headlines. They may not be about this company.",
            icon="📰",
        )
    else:
        st.info(
            f"**{len(headlines)} recent headline(s) about {short_name}** "
            f"(filtered from {len(news)}: kept only headlines that mention the company or ticker).",
            icon="📰",
        )
    for n in headlines:
        meta = " · ".join(
            p for p in [n.get("publisher"), n["published"].strftime("%b %d, %Y %H:%M UTC") if n.get("published") else None]
            if p
        )
        title = md_safe(n["title"]).replace("[", "\\[").replace("]", "\\]")
        line = f"[{title}]({n['url']})" if n.get("url") else title
        st.markdown(f"- {line}" + (f"  \n  <small>{meta}</small>" if meta else ""), unsafe_allow_html=True)


STATUS_UI = {
    risk.WARNING: (st.warning, "⚠️", "WARNING"),
    risk.OK: (st.success, "✅", "OK"),
    risk.UNKNOWN: (st.info, "❔", "NO DATA"),
}


def _ai_research(ticker, level, payload, flags, api_key):
    st.info(DISCLAIMER, icon="ℹ️")  # neutral style: yellow is reserved for risk flags

    st.markdown(f"#### AI research summary · {level}")
    system = ai.system_prompt(level)
    message = ai.user_message(payload)
    summary_key = ("summary", ticker, level, hash(system + message))
    if not api_key:
        st.info(
            "🔑 **Add your Anthropic API key to enable AI summaries.** Either set the `ANTHROPIC_API_KEY` "
            "environment variable before starting the app, or put `ANTHROPIC_API_KEY = \"...\"` in "
            "`.streamlit/secrets.toml`. The rest of the dashboard works without it."
        )
    else:
        if st.button(f"Generate {level.lower()} summary for {ticker}", type="primary"):
            with st.spinner(f"Asking {ai.MODEL}..."):
                try:
                    st.session_state[summary_key] = ai.generate_summary(system, message, api_key)
                except ai.SummaryError as e:
                    st.error(str(e))
        if summary_key in st.session_state:
            with st.container(border=True):
                st.markdown(md_safe(st.session_state[summary_key]))
            st.caption(f"Generated by {ai.MODEL} using only the data in the panel below. "
                       "Check it against the numbers on the other tabs.")
    with st.expander("Data sent to the AI (for fact-checking)"):
        st.json(payload)

    st.markdown("#### Risk flags")
    st.caption(
        f"Rule-based checks. Thresholds: earnings within {risk.EARNINGS_WARN_DAYS} days · "
        f"volatility > {risk.HIGH_VOLATILITY_PCT:.0f}% · beta > {risk.HIGH_BETA} · "
        f"≥ {risk.DRAWDOWN_WARN_PCT:.0f}% below 52-week high."
    )
    for flag in flags:
        box, icon, label = STATUS_UI[flag.status]
        box(f"**{label}: {flag.name}.** {flag.reason}", icon=icon)


def _chat(ticker, level, payload, api_key):
    # History lives in session_state and is reset whenever the ticker changes.
    if st.session_state.get("chat_ticker") != ticker:
        st.session_state["chat_ticker"] = ticker
        st.session_state["chat_messages"] = []
    chat = st.session_state["chat_messages"]

    left, right = st.columns([4, 1])
    left.caption(
        f"Answers use only the data StockLens loaded for {ticker} (see the AI Research tab), written for a "
        f"{level.lower()} reader. No buy/sell/hold advice or price predictions. "
        f"Only the last {ai.CHAT_HISTORY_LIMIT} messages are sent to the AI."
    )
    if right.button("Clear chat"):
        chat.clear()
        st.rerun()

    messages = st.container()
    with messages:
        for m in chat:
            with st.chat_message(m["role"]):
                st.markdown(md_safe(m["content"]))

    if not api_key:
        st.info(
            "🔑 **Add your Anthropic API key to use the chat assistant.** Set `ANTHROPIC_API_KEY` as an environment "
            "variable or in `.streamlit/secrets.toml` (see the README)."
        )

    question = st.chat_input(
        f"Ask about {ticker}, e.g. 'How does it compare to the index?' or 'What does P/E mean?'",
        disabled=not api_key,
    )
    if question and api_key:
        chat.append({"role": "user", "content": question})
        with messages:
            with st.chat_message("user"):
                st.markdown(md_safe(question))
            with st.chat_message("assistant"):
                if ai.is_advice_request(question):
                    # Safety net: obvious advice/prediction questions never reach the API.
                    reply = ai.advice_refusal(ticker)
                else:
                    with st.spinner("Thinking..."):
                        try:
                            reply = ai.chat_reply(level, payload, chat, api_key)
                        except ai.SummaryError as e:
                            reply = None
                            chat.pop()  # drop the unanswered question so history stays user/assistant pairs
                            st.error(str(e))
                if reply:
                    st.markdown(md_safe(reply))
                    chat.append({"role": "assistant", "content": reply})


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def render(ticker: str, level: str, df: pd.DataFrame) -> None:
    recent, metrics_hist, info = _load_core(ticker)
    # yfinance doesn't raise on unknown tickers; it just returns empty data.
    if recent is None or recent.empty:
        _not_found(ticker, df)

    news = load_news(ticker)                  # optional extras: these never raise
    next_earnings = load_next_earnings(ticker)
    rec_counts = fundamentals.recommendation_counts(load_recommendations(ticker))

    listing = universe.lookup(df, ticker) or {}
    currency = info.get("currency") or ""
    name = info.get("longName") or info.get("shortName") or listing.get("name") or ticker
    exchange = info.get("fullExchangeName") or info.get("exchange") or ""

    price = info.get("regularMarketPrice") or info.get("currentPrice")
    prev_close = info.get("regularMarketPreviousClose") or info.get("previousClose")
    if missing(price):
        price = float(recent["Close"].iloc[-1])
    if missing(price):  # should not happen (history is validated), but never show N/A / nan as if it were data
        st.warning("Couldn't load market data right now, try again in a minute.")
        st.stop()
    if missing(prev_close) and len(recent) >= 2:
        prev_close = float(recent["Close"].iloc[-2])
    change = change_pct = None
    if not missing(prev_close) and prev_close:
        change = price - prev_close
        change_pct = change / prev_close * 100

    volume = info.get("volume") or info.get("regularMarketVolume")
    if missing(volume):
        volume = float(recent["Volume"].iloc[-1])

    metrics = compute_metrics(metrics_hist, info, price)
    quote_time = fmt_quote_time(info, recent)
    delay_min = info.get("exchangeDataDelayedBy") or 15
    # Only headlines about this company (or, if none, a few labelled as general market news).
    # The same list is shown on the News tab and sent to the AI.
    headlines, news_is_general = select_headlines(news, ticker, info.get("longName") or info.get("shortName"))

    bench_symbol, bench_name = market.benchmark_for(ticker)
    bench_close = _benchmark_close(bench_symbol)
    perf_rows = market.performance_vs_benchmark(metrics_hist["Close"] if not metrics_hist.empty else None,
                                                bench_close)
    bench_valuation = market.load_benchmark_valuation(bench_symbol)
    analyst = fundamentals.analyst_views(info, rec_counts, currency)
    flags = risk.all_flags(next_earnings=next_earnings, metrics=metrics, beta=info.get("beta"))

    payload = ai.build_payload(
        ticker=ticker, name=name, currency=currency, exchange=exchange, price=price, prev_close=prev_close,
        change_pct=change_pct, info=info, metrics=metrics, news=headlines, news_is_general=news_is_general,
        next_earnings=next_earnings, as_of=dt.date.today().isoformat(), quote_time=quote_time, risk_flags=flags,
        performance=perf_rows, benchmark=(bench_symbol, bench_name), benchmark_valuation=bench_valuation,
        recommendation_counts=rec_counts,
    )
    api_key = ai.get_api_key()

    # --- Header ---------------------------------------------------------------
    st.header(name)
    sector = info.get("sector") or listing.get("sector")
    st.caption(" · ".join(p for p in [ticker, exchange, currency, sector] if p))
    delta = f"{change:+,.2f} ({change_pct:+.2f}%) today" if change is not None else None
    st.metric("Latest price", fmt_price(price, currency), delta=delta)
    st.caption(f"🕒 Data as of {quote_time} (Yahoo Finance). Quotes may be delayed ~{delay_min} min.")

    tabs = st.tabs(TABS)
    with tabs[0]:
        _overview(ticker, info, currency, volume, next_earnings, metrics)
    with tabs[1]:
        _fundamentals(info, currency, analyst)
    with tabs[2]:
        _performance(ticker, bench_symbol, bench_name, perf_rows, metrics)
    with tabs[3]:
        _news(ticker, name, news, headlines, news_is_general)
    with tabs[4]:
        _ai_research(ticker, level, payload, flags, api_key)
    with tabs[5]:
        _chat(ticker, level, payload, api_key)
