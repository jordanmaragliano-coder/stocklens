"""Data fetching and derived metrics for StockLens (yfinance)."""

from __future__ import annotations

import datetime as dt
import math
import re

import pandas as pd
import streamlit as st
import yfinance as yf

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Raw fetches (cached for 5 minutes)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_info(ticker: str) -> dict:
    return yf.Ticker(ticker).info or {}


@st.cache_data(ttl=300, show_spinner=False)
def load_history(ticker: str, period: str) -> pd.DataFrame:
    return yf.Ticker(ticker).history(period=period, auto_adjust=False)


NEWS_FETCH_COUNT = 25      # raw headlines requested from Yahoo (before filtering)
NEWS_SHOW_MAX = 8          # max relevant headlines shown / sent to the AI
NEWS_FALLBACK_COUNT = 3    # if nothing is relevant, show this many general headlines (labelled as such)


@st.cache_data(ttl=900, show_spinner=False)
def load_news(ticker: str) -> list[dict]:
    """All recent headlines (unfiltered), normalized to {title, url, publisher, published, tickers}.

    Never raises: news is optional, so any failure just means "no news".
    """
    try:
        t = yf.Ticker(ticker)
        raw = t.get_news(count=NEWS_FETCH_COUNT) if hasattr(t, "get_news") else t.news
    except Exception:  # noqa: BLE001
        return []
    items = [parse_news_item(item) for item in (raw or []) if isinstance(item, dict)]
    unique, seen = [], set()
    for i in items:  # drop empty titles and exact duplicates (Yahoo sometimes repeats a story)
        key = i["title"].lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(i)
    items = unique
    # Newest first (items without a date go last)
    items.sort(key=lambda i: i["published"] or dt.datetime.min.replace(tzinfo=dt.timezone.utc), reverse=True)
    return items


# ---------------------------------------------------------------------------
# News relevance filter
# ---------------------------------------------------------------------------
_NAME_SUFFIXES = re.compile(
    r"[,.]?\s+\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|sa|ag|nv|se|"
    r"holdings?|group|the)\b\.?$",
    re.IGNORECASE,
)
# Words too generic to identify a company on their own (used for the first-word shortcut only)
_GENERIC_WORDS = {
    "the", "american", "general", "first", "united", "national", "international", "global", "canadian",
    "royal", "bank", "advanced", "new", "great", "western", "eastern", "north", "south", "pacific", "atlantic",
    "energy", "financial", "capital", "health", "digital", "tech", "technologies", "systems", "resources",
}


def base_symbol(ticker: str) -> str:
    """'SHOP.TO' -> 'SHOP', 'BRK-B' -> 'BRK-B', 'aapl' -> 'AAPL'."""
    return ticker.upper().split(".")[0]


def company_name_variants(name: str | None) -> list[str]:
    """'Tesla, Inc.' -> ['Tesla']; 'Royal Bank of Canada' -> ['Royal Bank of Canada', 'Royal Bank']."""
    if not name:
        return []
    clean = name.strip()
    while True:  # strip trailing legal suffixes repeatedly ("Alphabet Inc. Class A" stays, "X Holdings Inc." -> "X")
        stripped = _NAME_SUFFIXES.sub("", clean).strip(" ,.")
        if stripped == clean or not stripped:
            break
        clean = stripped
    variants = [clean]
    if " of " in clean:                                   # "Royal Bank of Canada" -> "Royal Bank"
        variants.append(clean.split(" of ")[0])
    first = clean.split()[0].strip(",.") if clean.split() else ""
    if len(clean.split()) > 1 and len(first) >= 4 and first.lower() not in _GENERIC_WORDS:
        variants.append(first)                            # "Shopify Something" -> "Shopify"
    return [v for v in dict.fromkeys(variants) if len(v) >= 3]


def headline_is_relevant(item: dict, ticker: str, company_name: str | None) -> bool:
    """The filter rule (see README):
    1. the headline title mentions the company name (case-insensitive, whole words), or
    2. the title mentions the ticker symbol (whole word, exact uppercase; 1-letter symbols only as "(F)"), or
    3. Yahoo tags the article with this ticker and NO other ticker.
    Being one of several tagged tickers is NOT enough: Yahoo tags many tickers on roundup stories.
    """
    title = item.get("title") or ""
    sym = base_symbol(ticker)

    for variant in company_name_variants(company_name):
        if re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", title, re.IGNORECASE):
            return True

    sym_re = rf"\({re.escape(sym)}\)" if len(sym) < 2 else rf"(?<![\w$.-]){re.escape(sym)}(?![\w-])"
    if re.search(sym_re, title):
        return True

    tagged = {base_symbol(t) for t in item.get("tickers") or [] if isinstance(t, str)}
    return tagged == {sym}


def select_headlines(news: list[dict], ticker: str, company_name: str | None) -> tuple[list[dict], bool]:
    """Returns (headlines, is_general).

    is_general=False: only headlines that pass `headline_is_relevant` (up to NEWS_SHOW_MAX).
    is_general=True: nothing passed, so the newest NEWS_FALLBACK_COUNT unfiltered headlines, to be labelled
                     as general market news.
    """
    relevant = [n for n in news if headline_is_relevant(n, ticker, company_name)]
    if relevant:
        return relevant[:NEWS_SHOW_MAX], False
    return news[:NEWS_FALLBACK_COUNT], True


@st.cache_data(ttl=3600, show_spinner=False)
def load_next_earnings(ticker: str) -> dt.date | None:
    """Next upcoming earnings date, or None if unknown. Never raises."""
    today = dt.date.today()
    candidates: list[dt.date] = []

    # 1) ticker.calendar: a dict with "Earnings Date" -> [date, ...] (older yfinance: DataFrame)
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            cal = {"Earnings Date": list(cal.loc["Earnings Date"].values)}
        if isinstance(cal, dict):
            value = cal.get("Earnings Date")
            values = value if isinstance(value, (list, tuple)) else [value]
            candidates += [d for d in (_to_date(v) for v in values) if d]
    except Exception:  # noqa: BLE001
        pass

    # 2) Fallback: get_earnings_dates (index of timestamps, includes future ones)
    if not any(d >= today for d in candidates):
        try:
            df = yf.Ticker(ticker).get_earnings_dates(limit=8)
            if df is not None and not df.empty:
                candidates += [d for d in (_to_date(v) for v in df.index) if d]
        except Exception:  # noqa: BLE001
            pass

    upcoming = sorted(d for d in candidates if d >= today)
    return upcoming[0] if upcoming else None


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _to_date(value) -> dt.date | None:
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    return None if pd.isna(ts) else ts.date()


def _dig(d, *keys):
    """Safe nested get: _dig(item, "content", "canonicalUrl", "url")."""
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _parse_time(value) -> dt.datetime | None:
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):  # old format: unix seconds
            return dt.datetime.fromtimestamp(value, tz=dt.timezone.utc)
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        return (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")).to_pydatetime()
    except (ValueError, TypeError, OverflowError):
        return None


def parse_news_item(item: dict) -> dict:
    """Handle both yfinance news formats.

    New (nested): {"id", "content": {"title", "pubDate", "provider": {"displayName"},
                   "canonicalUrl": {"url"}, "clickThroughUrl": {"url"}, "finance": {"stockTickers": [{"symbol"}]}}}
    Old (flat):   {"title", "link", "publisher", "providerPublishTime", "relatedTickers": [str]}
    """
    c = item.get("content") if isinstance(item.get("content"), dict) else {}
    title = c.get("title") or item.get("title") or ""
    url = (
        _dig(c, "canonicalUrl", "url")
        or _dig(c, "clickThroughUrl", "url")
        or item.get("link")
        or item.get("url")
    )
    publisher = _dig(c, "provider", "displayName") or item.get("publisher")
    published = _parse_time(c.get("pubDate") or c.get("displayTime") or item.get("providerPublishTime"))
    # Tickers Yahoo tagged on the article: new format content.finance.stockTickers, old format relatedTickers
    tagged = _dig(c, "finance", "stockTickers") or item.get("relatedTickers") or []
    tickers = [t.get("symbol") if isinstance(t, dict) else t for t in tagged if isinstance(t, (dict, str))]
    return {
        "title": str(title).strip(),
        "url": url if isinstance(url, str) and url.startswith("http") else None,
        "publisher": publisher,
        "published": published,
        "tickers": [t for t in tickers if isinstance(t, str) and t],
    }


# ---------------------------------------------------------------------------
# Derived metrics (all computed from data we fetched, nothing invented)
# ---------------------------------------------------------------------------
def _num(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def compute_metrics(hist_1y: pd.DataFrame, info: dict, price: float | None) -> dict:
    """Performance/risk metrics from ~1 year of daily closes. Missing -> None."""
    m: dict = {
        "return_1mo_pct": None, "return_3mo_pct": None, "return_6mo_pct": None, "return_1y_pct": None,
        "annualized_volatility_pct": None, "max_drawdown_1y_pct": None,
        "pct_below_52w_high": None, "position_in_52w_range_pct": None,
        "history_start": None, "history_end": None,
    }
    if hist_1y is None or hist_1y.empty or "Close" not in hist_1y:
        return m
    close = hist_1y["Close"].dropna()
    if close.empty:
        return m

    m["history_start"] = str(close.index[0].date())
    m["history_end"] = str(close.index[-1].date())
    last = close.iloc[-1]
    end = close.index[-1]
    for key, offset in [("return_1mo_pct", pd.DateOffset(months=1)), ("return_3mo_pct", pd.DateOffset(months=3)),
                        ("return_6mo_pct", pd.DateOffset(months=6)), ("return_1y_pct", pd.DateOffset(years=1))]:
        past = close[close.index <= end - offset]
        if not past.empty:  # only if we really have data that far back
            m[key] = round((last / past.iloc[-1] - 1) * 100, 2)

    returns = close.pct_change().dropna()
    if len(returns) >= 20:
        m["annualized_volatility_pct"] = round(returns.std() * math.sqrt(TRADING_DAYS_PER_YEAR) * 100, 2)

    drawdown = close / close.cummax() - 1
    m["max_drawdown_1y_pct"] = round(drawdown.min() * 100, 2)

    price = _num(price) or _num(last)
    hi = _num(info.get("fiftyTwoWeekHigh")) or _num(hist_1y["High"].max() if "High" in hist_1y else close.max())
    lo = _num(info.get("fiftyTwoWeekLow")) or _num(hist_1y["Low"].min() if "Low" in hist_1y else close.min())
    if price and hi:
        m["pct_below_52w_high"] = round((1 - price / hi) * 100, 2)
    if price and hi and lo and hi > lo:
        m["position_in_52w_range_pct"] = round((price - lo) / (hi - lo) * 100, 1)
    return m
