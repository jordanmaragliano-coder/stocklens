"""StockLens: a stock research dashboard (Streamlit + yfinance + Claude)."""

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai
import risk
from data import (
    DataUnavailable,
    base_symbol, company_name_variants, compute_metrics, load_history, load_info, load_metrics_history, load_news, load_next_earnings,
    select_headlines,
)

PERIODS = ["1mo", "3mo", "6mo", "1y", "5y"]
LINE_COLOR = "#257de0"  # single-series blue

DISCLAIMER = (
    "**Educational use only. Not financial advice.** StockLens summarizes public market data for learning purposes. "
    "It does not recommend buying, selling, or holding any security. AI-generated text can contain mistakes, "
    "so always check the numbers above and do your own research."
)


# ---------------------------------------------------------------------------
# Formatting helpers: every one returns "N/A" for missing values
# ---------------------------------------------------------------------------
def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and pd.isna(x))


def fmt_big(x, currency: str = "") -> str:
    """1234567890 -> '1.23B'"""
    if _missing(x):
        return "N/A"
    for div, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= div:
            return f"{x / div:,.2f}{suffix} {currency}".strip()
    return f"{x:,.0f} {currency}".strip()


def fmt_num(x, decimals: int = 2) -> str:
    return "N/A" if _missing(x) else f"{x:,.{decimals}f}"


def fmt_price(x, currency: str) -> str:
    return "N/A" if _missing(x) else f"{x:,.2f} {currency}".strip()


def md_safe(text: str) -> str:
    """Escape `$` so Streamlit doesn't render dollar amounts as LaTeX math."""
    return text.replace("$", "\\$")


def fmt_quote_time(info: dict, recent: pd.DataFrame) -> str:
    """Time of the last quote in the exchange's timezone, e.g. 'Dec 09, 2026 4:00 PM EST'."""
    tz = info.get("exchangeTimezoneName") or "America/New_York"
    try:
        ts = pd.Timestamp(info["regularMarketTime"], unit="s", tz="UTC").tz_convert(tz)
        hour = ts.strftime("%I").lstrip("0")  # portable "4" instead of "04" (%-I fails on Windows)
        return ts.strftime(f"%b %d, %Y {hour}:%M %p %Z")
    except Exception:  # noqa: BLE001 - missing/odd field: fall back to the last daily bar's date
        return f"{recent.index[-1]:%b %d, %Y} (last close)"


def fmt_pct(x) -> str:
    # yfinance's `dividendYield` is already a percentage (0.41 means 0.41%)
    return "N/A" if _missing(x) else f"{x:.2f}%"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.set_page_config(page_title="StockLens", page_icon="📈", layout="wide")

with st.sidebar:
    st.title("📈 StockLens")
    ticker = st.text_input(
        "Ticker",
        value="AAPL",
        help="US tickers like AAPL, or TSX tickers with .TO (e.g. SHOP.TO)",
    ).strip().upper()
    period = st.selectbox("Chart period", PERIODS, index=PERIODS.index("6mo"))
    level = st.radio(
        "Your experience level",
        ai.LEVELS,
        index=0,
        help="Changes how the AI research summary is written.",
    )
    st.caption("Data from Yahoo Finance via yfinance. May be delayed.")

if not ticker:
    st.info("Enter a ticker in the sidebar to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
try:
    with st.spinner(f"Loading {ticker}..."):
        hist = load_history(ticker, period)
        recent = load_history(ticker, "5d")
        metrics_hist = load_metrics_history(ticker)  # ~13 months for metrics/flags, independent of the chart
        info = load_info(ticker)
except DataUnavailable:
    st.warning("Couldn't load market data right now, try again in a minute.")
    st.stop()
except Exception as e:  # noqa: BLE001 - want to catch everything yfinance throws
    st.error(f"Couldn't load data for **{ticker}**. Yahoo Finance may be down or rate-limiting. ({e})")
    st.stop()

# yfinance doesn't raise on unknown tickers; it just returns empty data.
if hist is None or hist.empty or recent is None or recent.empty:
    st.error(
        f"No data found for **{ticker}**. Check the symbol. "
        "Canadian stocks need the `.TO` suffix (e.g. `SHOP.TO`)."
    )
    st.stop()

# Optional extras: these never raise, they return [] / None instead
news = load_news(ticker)
next_earnings = load_next_earnings(ticker)

currency = info.get("currency") or ""
name = info.get("longName") or info.get("shortName") or ticker
exchange = info.get("fullExchangeName") or info.get("exchange") or ""

price = info.get("regularMarketPrice") or info.get("currentPrice")
prev_close = info.get("regularMarketPreviousClose") or info.get("previousClose")
if _missing(price):
    price = float(recent["Close"].iloc[-1])
if _missing(price):  # should not happen (history is validated), but never show N/A / nan as if it were data
    st.warning("Couldn't load market data right now, try again in a minute.")
    st.stop()
if _missing(prev_close) and len(recent) >= 2:
    prev_close = float(recent["Close"].iloc[-2])

change = change_pct = None
if not _missing(prev_close) and prev_close:
    change = price - prev_close
    change_pct = change / prev_close * 100

volume = info.get("volume") or info.get("regularMarketVolume")
if _missing(volume):
    volume = float(recent["Volume"].iloc[-1])

metrics = compute_metrics(metrics_hist, info, price)
quote_time = fmt_quote_time(info, recent)
delay_min = info.get("exchangeDataDelayedBy") or 15

# Only headlines about this company (or, if none, a few labelled as general market news).
# The same list is shown on the page and sent to the AI.
headlines, news_is_general = select_headlines(news, ticker, info.get("longName") or info.get("shortName"))

# ---------------------------------------------------------------------------
# Header + price
# ---------------------------------------------------------------------------
st.header(name)
st.caption(" · ".join(p for p in [ticker, exchange, currency] if p))

delta = f"{change:+,.2f} ({change_pct:+.2f}%) today" if change is not None else None
st.metric("Latest price", fmt_price(price, currency), delta=delta)
st.caption(f"🕒 Data as of {quote_time} (Yahoo Finance). Quotes may be delayed ~{delay_min} min.")

# --- Price chart ------------------------------------------------------------
st.subheader(f"Closing price, {period}")
fig = go.Figure(
    go.Scatter(
        x=hist.index,
        y=hist["Close"],
        mode="lines",
        name="Close",
        line=dict(color=LINE_COLOR, width=2),
        hovertemplate=f"%{{y:,.2f}} {currency}<extra></extra>",
    )
)
fig.update_layout(
    height=420,
    margin=dict(l=0, r=0, t=10, b=0),
    showlegend=False,
    hovermode="x unified",
    yaxis_title=f"Price ({currency})" if currency else "Price",
)
fig.update_xaxes(showgrid=False, showspikes=True, spikemode="across", spikethickness=1)
fig.update_yaxes(gridwidth=1)
st.plotly_chart(fig, width="stretch", theme="streamlit")

with st.expander("Show data table"):
    table = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
    table.index = table.index.date
    st.dataframe(table.iloc[::-1], width="stretch")

# --- Key stats --------------------------------------------------------------
st.subheader("Key stats")
stats = [
    ("Market cap", fmt_big(info.get("marketCap"), currency)),
    ("P/E (trailing)", fmt_num(info.get("trailingPE"))),
    ("52-week high", fmt_price(info.get("fiftyTwoWeekHigh"), currency)),
    ("52-week low", fmt_price(info.get("fiftyTwoWeekLow"), currency)),
    ("Dividend yield", fmt_pct(info.get("dividendYield"))),
    ("Beta", fmt_num(info.get("beta"))),
    ("Volume", fmt_big(volume)),
    ("Next earnings", f"{next_earnings:%b %d, %Y}" if next_earnings else "N/A"),
]
cols = st.columns(4)
for i, (label, value) in enumerate(stats):
    cols[i % 4].metric(label, value)

# ---------------------------------------------------------------------------
# Risk flags
# ---------------------------------------------------------------------------
st.subheader("Risk flags")
st.caption(
    f"Rule-based checks. Thresholds: earnings within {risk.EARNINGS_WARN_DAYS} days · "
    f"volatility > {risk.HIGH_VOLATILITY_PCT:.0f}% · beta > {risk.HIGH_BETA} · "
    f"≥ {risk.DRAWDOWN_WARN_PCT:.0f}% below 52-week high."
)
flags = risk.all_flags(next_earnings=next_earnings, metrics=metrics, beta=info.get("beta"))
STATUS_UI = {
    risk.WARNING: (st.warning, "⚠️", "WARNING"),
    risk.OK: (st.success, "✅", "OK"),
    risk.UNKNOWN: (st.info, "❔", "NO DATA"),
}
for flag in flags:
    box, icon, label = STATUS_UI[flag.status]
    box(f"**{label}: {flag.name}.** {flag.reason}", icon=icon)

# --- Recent headlines (informational, not a risk flag) ----------------------
st.subheader("Recent headlines")
short_name = (company_name_variants(name) or [ticker])[0]
if not headlines:
    st.info("No recent headlines found for this ticker.", icon="📰")
elif news_is_general:
    st.info(
        f"**General market news.** None of the recent headlines clearly mention {short_name} or {base_symbol(ticker)}, "
        "so these are the latest general market headlines. They may not be about this company.",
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
        p for p in [n.get("publisher"), n["published"].strftime("%b %d, %Y %H:%M UTC") if n.get("published") else None] if p
    )
    title = md_safe(n["title"]).replace("[", "\\[").replace("]", "\\]")
    line = f"[{title}]({n['url']})" if n.get("url") else title
    st.markdown(f"- {line}" + (f"  \n  <small>{meta}</small>" if meta else ""), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# AI research summary
# ---------------------------------------------------------------------------
st.subheader(f"AI research summary · {level}")
st.info(DISCLAIMER, icon="ℹ️")  # neutral style: yellow is reserved for risk flags

payload = ai.build_payload(
    ticker=ticker, name=name, currency=currency, exchange=exchange, price=price, prev_close=prev_close,
    change_pct=change_pct, info=info, metrics=metrics, news=headlines, news_is_general=news_is_general,
    next_earnings=next_earnings,
    as_of=dt.date.today().isoformat(), quote_time=quote_time, risk_flags=flags,
)
system = ai.system_prompt(level)
message = ai.user_message(payload)

api_key = ai.get_api_key()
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
        st.caption(f"Generated by {ai.MODEL} using only the data shown below. Check it against the numbers above.")

with st.expander("Data sent to the AI (for fact-checking)"):
    st.json(payload)

# ---------------------------------------------------------------------------
# Chat assistant
# ---------------------------------------------------------------------------
st.divider()
st.subheader(f"💬 Ask StockLens about {ticker}")

# History lives in session_state and is reset whenever the ticker changes.
if st.session_state.get("chat_ticker") != ticker:
    st.session_state["chat_ticker"] = ticker
    st.session_state["chat_messages"] = []
chat = st.session_state["chat_messages"]

left, right = st.columns([4, 1])
left.caption(
    f"Answers use only the data above for {ticker}, written for a {level.lower()} reader. "
    f"No buy/sell/hold advice or price predictions. Only the last {ai.CHAT_HISTORY_LIMIT} messages are sent to the AI."
)
if right.button("Clear chat"):
    chat.clear()
    st.rerun()

for m in chat:
    with st.chat_message(m["role"]):
        st.markdown(md_safe(m["content"]))

if not api_key:
    st.info(
        "🔑 **Add your Anthropic API key to use the chat assistant.** Set `ANTHROPIC_API_KEY` as an environment "
        "variable or in `.streamlit/secrets.toml` (see the README)."
    )

question = st.chat_input(
    f"Ask about {ticker}, e.g. 'How volatile is it?' or 'What does P/E mean?'",
    disabled=not api_key,
)
if question and api_key:
    chat.append({"role": "user", "content": question})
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
