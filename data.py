"""Data fetching and derived metrics for StockLens (yfinance)."""

from __future__ import annotations

import datetime as dt
import math
import re
import time

import pandas as pd
import streamlit as st
import yfinance as yf

TRADING_DAYS_PER_YEAR = 252
# Metrics use ~13 months of history: yfinance's period="1y" starts the day AFTER exactly one year ago,
# so there is no close on/before that date and the 1-year return would be missing.
METRICS_LOOKBACK_DAYS = 400


# ---------------------------------------------------------------------------
# Raw fetches (cached for 5 minutes)
#
# Yahoo often blocks / rate-limits the shared IPs of cloud hosts, and then yfinance quietly returns empty or
# all-NaN frames instead of raising. So every price fetch is validated and goes through a fallback chain:
#   1. yf.Ticker().history   2. yf.download   3. Yahoo's public chart endpoint called directly with curl_cffi
#      (browser impersonation; query1 then query2), with a retry + backoff round in between.
# If everything fails we raise DataUnavailable (st.cache_data does not cache exceptions, so the next rerun
# tries again instead of serving a cached empty result for 5 minutes) and the app shows a friendly warning.
# ---------------------------------------------------------------------------
class DataUnavailable(Exception):
    """Market data could not be loaded from any source (blocked, rate-limited or offline)."""


class SymbolNotFound(Exception):
    """Yahoo answered definitively that this symbol doesn't exist."""


FETCH_ROUNDS = 2                  # full passes over the fallback chain
RETRY_BACKOFF_SECONDS = 1.0       # sleep before round n+1 is BACKOFF * n
CHART_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
CHART_TIMEOUT_SECONDS = 10
_PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
_sleep = time.sleep               # indirection so tests don't really sleep


def clean_history(df) -> pd.DataFrame:
    """A usable price frame (Open/High/Low/Close/Volume, rows with a real Close only), or an empty frame.

    Handles the cloud failure modes: None, empty, missing Close column, all-NaN rows, MultiIndex columns.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):  # yf.download can return (field, ticker) columns
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns:
        return pd.DataFrame()
    df = df[df["Close"].notna()]
    for col in _PRICE_COLUMNS:  # Volume etc. may be missing; keep the app's column access safe
        if col not in df.columns:
            df = df.assign(**{col: float("nan")})
    return df


def fill_unfinalized_close(df: pd.DataFrame, meta: dict | None) -> pd.DataFrame:
    """Fill in the latest session's close when Yahoo hasn't finalized the daily bar yet.

    For a while after the US close, Yahoo's daily chart returns today's bar with Open/High/Low/Volume but
    Close = null; the official close is only in the response metadata (regularMarketPrice at regularMarketTime).
    Without this, clean_history drops that row and everything (chart, returns, movers) is a day behind.
    Only the LAST row is touched, only if its Close is missing and its date is the quote's trading date
    (in the exchange's time zone). An existing Close is never overwritten.
    """
    if not isinstance(df, pd.DataFrame) or df.empty or "Close" not in df.columns or not meta:
        return df
    price = _num(meta.get("regularMarketPrice"))
    when = meta.get("regularMarketTime")
    if price is None or when is None or not pd.isna(df["Close"].iloc[-1]):
        return df
    try:
        ts = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        tz = meta.get("exchangeTimezoneName") or getattr(df.index, "tz", None) or "UTC"
        session = ts.tz_convert(tz).date()
        last = pd.Timestamp(df.index[-1])
        last_date = (last.tz_convert(tz) if last.tzinfo else last).date()
    except Exception:  # noqa: BLE001 - odd metadata: leave the frame alone
        return df
    if last_date != session:
        return df
    df = df.copy()
    df.iloc[-1, df.columns.get_loc("Close")] = price
    return df


def _history_via_ticker(ticker: str, period: str | None, start: str | None) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    df = t.history(start=start, auto_adjust=False) if start else t.history(period=period, auto_adjust=False)
    try:
        meta = t.get_history_metadata()  # from the same chart response: no extra request
    except Exception:  # noqa: BLE001
        meta = None
    return fill_unfinalized_close(df, meta)


def _history_via_download(ticker: str, period: str | None, start: str | None) -> pd.DataFrame:
    kwargs = {"start": start} if start else {"period": period}
    return yf.download(ticker, auto_adjust=False, progress=False, threads=False, **kwargs)


def _chart_json(ticker: str, params: dict) -> dict | None:
    """Raw JSON from Yahoo's chart endpoint (no API key), via curl_cffi with browser impersonation.

    Returns the parsed "chart" object. A 404 "Not Found" is returned as such (the symbol really doesn't exist).
    Raises on network errors / blocks / non-JSON, so callers can try the next host.
    """
    from curl_cffi import requests as curl_requests  # installed with yfinance; imported lazily

    last_error: Exception | None = None
    for host in CHART_HOSTS:
        try:
            resp = curl_requests.get(
                f"https://{host}/v8/finance/chart/{ticker}", params=params,
                impersonate="chrome", timeout=CHART_TIMEOUT_SECONDS,
            )
            chart = (resp.json() or {}).get("chart") or {}
            if chart.get("result"):
                return chart
            if (chart.get("error") or {}).get("code") == "Not Found":
                return chart
            last_error = RuntimeError(f"HTTP {resp.status_code}: {chart.get('error') or 'empty chart result'}")
        except Exception as e:  # noqa: BLE001
            last_error = e
    raise DataUnavailable(f"Yahoo chart endpoint unavailable ({last_error})")


def _chart_params(period: str | None, start: str | None) -> dict:
    if start:
        p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
        return {"period1": p1, "period2": int(time.time()) + 86400, "interval": "1d"}
    return {"range": period or "1mo", "interval": "1d"}


def parse_chart_history(chart: dict) -> pd.DataFrame:
    """Chart JSON -> a yfinance-shaped frame (tz-aware daily index, Open/High/Low/Close/Volume)."""
    result = ((chart or {}).get("result") or [None])[0]
    if not result or not result.get("timestamp"):
        return pd.DataFrame()
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    tz = (result.get("meta") or {}).get("exchangeTimezoneName") or "UTC"
    index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(tz).normalize()
    columns = {}
    for col in _PRICE_COLUMNS:
        values = quote.get(col.lower())
        ok = isinstance(values, list) and len(values) == len(index)
        columns[col] = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce").to_numpy() if ok else float("nan")
    df = pd.DataFrame(columns, index=index)
    df = fill_unfinalized_close(df[~df.index.duplicated(keep="last")], result.get("meta"))
    return clean_history(df)


def _history_via_chart(ticker: str, period: str | None, start: str | None) -> pd.DataFrame:
    chart = _chart_json(ticker, _chart_params(period, start))
    if not chart.get("result") and (chart.get("error") or {}).get("code") == "Not Found":
        raise SymbolNotFound(ticker)
    return parse_chart_history(chart)


def fetch_history(ticker: str, period: str | None = None, start: str | None = None) -> pd.DataFrame:
    """Daily price history with retries and fallbacks. Returns an empty frame only if Yahoo's chart endpoint
    says the symbol doesn't exist; raises DataUnavailable if no source could answer."""
    for attempt in range(FETCH_ROUNDS):
        if attempt:
            _sleep(RETRY_BACKOFF_SECONDS * attempt)
        for source in (_history_via_ticker, _history_via_download, _history_via_chart):
            try:
                df = clean_history(source(ticker, period, start))
            except SymbolNotFound:
                return pd.DataFrame()  # genuine unknown ticker: the app shows "No data found"
            except Exception:  # noqa: BLE001 - any other failure just moves us to the next source
                continue
            if not df.empty:
                return df
    raise DataUnavailable(f"No price data for {ticker} from Yahoo Finance")


def info_from_chart(ticker: str) -> dict:
    """Minimal 'info' (price, currency, name, 52-week range...) from the chart endpoint's meta block. {} on failure."""
    try:
        chart = _chart_json(ticker, {"range": "5d", "interval": "1d"})
        meta = ((chart or {}).get("result") or [{}])[0].get("meta") or {}
    except Exception:  # noqa: BLE001
        return {}
    keep = ("currency", "longName", "shortName", "fullExchangeName", "exchangeName", "regularMarketPrice",
            "regularMarketTime", "exchangeTimezoneName", "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
            "regularMarketVolume", "instrumentType")
    info = {k: meta[k] for k in keep if meta.get(k) is not None}
    # Previous close = last daily close BEFORE the quote's trading day (meta's chartPreviousClose is the close
    # before the whole 5-day range, which would give a wrong "today" change).
    try:
        bars = parse_chart_history(chart)["Close"]
        day = pd.Timestamp(meta["regularMarketTime"], unit="s", tz="UTC").tz_convert(bars.index.tz).normalize()
        earlier = bars[bars.index < day]
        if not earlier.empty:
            info["regularMarketPreviousClose"] = float(earlier.iloc[-1])
    except Exception:  # noqa: BLE001 - optional extra
        pass
    if "exchangeName" in info:
        info["exchange"] = info.pop("exchangeName")
    return info


INFO_COOLDOWN_SECONDS = 120     # after .info failed, use the chart quote for this long instead of retrying
_info_failed_at: dict[str, float] = {}


class _PartialInfo(Exception):
    """Carries a partial .info result out of the cached function so it is NOT cached."""

    def __init__(self, info: dict):
        super().__init__("partial info")
        self.info = info


@st.cache_data(ttl=300, show_spinner=False)
def _full_info(ticker: str) -> dict:
    """yfinance .info, cached only when it really has a quote (blocked/empty results raise and aren't cached)."""
    info: dict = {}
    for attempt in range(FETCH_ROUNDS):
        if attempt:
            _sleep(RETRY_BACKOFF_SECONDS * attempt)
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:  # noqa: BLE001
            info = {}
        if info.get("regularMarketPrice") or info.get("currentPrice"):
            return info
    raise _PartialInfo(info)


def load_info(ticker: str) -> dict:
    """Quote/fundamentals dict (layer 1 of company_data). Never raises.

    If yfinance's .info is empty/blocked, the quote comes from the chart meta instead (not cached, so the next run
    tries .info again after a short cooldown). `stocklensChartFields` lists the keys that came from the chart.
    """
    failed = _info_failed_at.get(ticker)
    info: dict = {}
    if failed is None or time.monotonic() - failed >= INFO_COOLDOWN_SECONDS:
        try:
            return _full_info(ticker)
        except _PartialInfo as e:
            info = e.info
        except Exception:  # noqa: BLE001
            info = {}
        _info_failed_at[ticker] = time.monotonic()
    chart = info_from_chart(ticker)
    merged = {**chart, **{k: v for k, v in info.items() if v is not None}}
    if chart:
        merged["stocklensChartFields"] = [k for k in chart if info.get(k) is None]
    return merged


@st.cache_data(ttl=300, show_spinner=False)
def load_history(ticker: str, period: str) -> pd.DataFrame:
    return fetch_history(ticker, period=period)


@st.cache_data(ttl=300, show_spinner=False)
def load_metrics_history(ticker: str) -> pd.DataFrame:
    """~13 months of daily prices for the metrics (independent of the chart period)."""
    start = dt.date.today() - dt.timedelta(days=METRICS_LOOKBACK_DAYS)
    return fetch_history(ticker, start=start.isoformat())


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


@st.cache_data(ttl=3600, show_spinner=False)
def load_recommendations(ticker: str) -> pd.DataFrame | None:
    """Analyst rating counts by month (yfinance `Ticker.recommendations`), or None. Never raises."""
    try:
        recs = yf.Ticker(ticker).recommendations
    except Exception:  # noqa: BLE001
        return None
    return recs if isinstance(recs, pd.DataFrame) and not recs.empty else None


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


def compute_metrics(hist: pd.DataFrame, info: dict, price: float | None) -> dict:
    """Performance/risk metrics from daily closes (pass ~13 months, see load_metrics_history). Missing -> None.

    Returns use the last close on/before exactly N months/years ago. Volatility, max drawdown and the
    fallback 52-week high/low use only the last 1 year, even if more history is passed in.
    """
    m: dict = {
        "return_1mo_pct": None, "return_3mo_pct": None, "return_6mo_pct": None, "return_1y_pct": None,
        "return_1y_base_date": None,
        "annualized_volatility_pct": None, "max_drawdown_1y_pct": None,
        "pct_below_52w_high": None, "position_in_52w_range_pct": None,
        "history_start": None, "history_end": None,
    }
    if hist is None or hist.empty or "Close" not in hist:
        return m
    close = hist["Close"].dropna()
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
            if key == "return_1y_pct":
                m["return_1y_base_date"] = str(past.index[-1].date())

    year = hist[hist.index > end - pd.DateOffset(years=1)]
    close_1y = close[close.index > end - pd.DateOffset(years=1)]

    returns = close_1y.pct_change().dropna()
    if len(returns) >= 20:
        m["annualized_volatility_pct"] = round(returns.std() * math.sqrt(TRADING_DAYS_PER_YEAR) * 100, 2)

    drawdown = close_1y / close_1y.cummax() - 1
    m["max_drawdown_1y_pct"] = round(drawdown.min() * 100, 2)

    price = _num(price) or _num(last)
    hi = _num(info.get("fiftyTwoWeekHigh")) or _num(year["High"].max() if "High" in year else close_1y.max())
    lo = _num(info.get("fiftyTwoWeekLow")) or _num(year["Low"].min() if "Low" in year else close_1y.min())
    if price and hi:
        m["pct_below_52w_high"] = round((1 - price / hi) * 100, 2)
    if price and hi and lo and hi > lo:
        m["position_in_52w_range_pct"] = round((price - lo) / (hi - lo) * 100, 1)
    return m
