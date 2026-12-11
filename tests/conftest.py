"""Shared fixtures: fake yfinance (offline, deterministic) and a fake Anthropic client."""

from __future__ import annotations

import datetime as dt
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP_PATH = str(ROOT / "app.py")

import anthropic  # noqa: E402
import httpx2  # noqa: E402  (anthropic>=1.0 is built on httpx2)
import streamlit as st  # noqa: E402
import yfinance  # noqa: E402

import ai  # noqa: E402
import summary  # noqa: E402

# ---------------------------------------------------------------------------
# Fake yfinance
# ---------------------------------------------------------------------------
TODAY = dt.date.today()
QUOTE_TS = int(dt.datetime(2026, 12, 9, 21, 0, tzinfo=dt.timezone.utc).timestamp())  # 4:00 PM EST
NOW = dt.datetime.now(dt.timezone.utc)

FAKE_INFO = {
    "AAPL": {
        "currency": "USD", "longName": "Apple Inc.", "fullExchangeName": "NasdaqGS",
        "regularMarketPrice": 200.0, "regularMarketPreviousClose": 196.0,
        "marketCap": 3_000_000_000_000, "trailingPE": 30.5, "fiftyTwoWeekHigh": 210.0, "fiftyTwoWeekLow": 150.0,
        "dividendYield": 0.45, "beta": 1.1, "volume": 50_000_000,
        "regularMarketTime": QUOTE_TS, "exchangeTimezoneName": "America/New_York", "exchangeDataDelayedBy": 15,
        # fundamentals in yfinance's units: margins/growth are fractions, debtToEquity is a percentage
        "quoteType": "EQUITY", "sector": "Technology", "industry": "Consumer Electronics", "country": "United States",
        "longBusinessSummary": "Apple Inc. designs, manufactures, and markets smartphones and computers.",
        "forwardPE": 27.0, "priceToSalesTrailing12Months": 7.5, "priceToBook": 45.0,
        "grossMargins": 0.462, "operatingMargins": 0.31, "profitMargins": 0.24, "returnOnEquity": 1.5,
        "revenueGrowth": 0.08, "earningsGrowth": 0.12, "totalDebt": 100_000_000_000, "totalCash": 60_000_000_000,
        "debtToEquity": 150.0, "currentRatio": 0.9,
        "targetMeanPrice": 230.0, "targetHighPrice": 280.0, "targetLowPrice": 180.0, "targetMedianPrice": 232.0,
        "numberOfAnalystOpinions": 40, "recommendationKey": "buy", "recommendationMean": 2.0,
        "financialCurrency": "USD",
    },
    "SHOP.TO": {  # deliberately risky: high beta, far below 52w high, earnings soon
        "currency": "CAD", "longName": "Shopify Inc.", "fullExchangeName": "Toronto",
        "regularMarketPrice": 100.0, "regularMarketPreviousClose": 104.0,
        "marketCap": 130_000_000_000, "trailingPE": 95.0, "fiftyTwoWeekHigh": 160.0, "fiftyTwoWeekLow": 90.0,
        "dividendYield": None, "beta": 2.7, "volume": 1_500_000,
        "regularMarketTime": QUOTE_TS, "exchangeTimezoneName": "America/Toronto", "exchangeDataDelayedBy": 15,
    },
}
FAKE_INFO["SPY"] = {"currency": "USD", "longName": "SPDR S&P 500 ETF Trust", "regularMarketPrice": 600.0,
                   "quoteType": "ETF", "trailingPE": 27.5}

# Price series for symbols that only need history (indices, crypto, a few index members for movers):
# symbol -> (last close, trend). trend > 0 means the price rose into the last close.
FAKE_PRICES = {
    "AAPL": (200.0, 0.0), "SHOP.TO": (100.0, 0.0), "SPY": (600.0, 0.0),
    "^GSPC": (6000.0, 0.05), "^IXIC": (20000.0, 0.08), "^DJI": (44000.0, 0.02), "^GSPTSE": (25000.0, -0.04),
    "BTC-USD": (90000.0, 0.2),
    "MSFT": (450.0, 0.3), "NVDA": (150.0, 0.6), "AMZN": (220.0, -0.3), "TSLA": (350.0, -0.7), "JPM": (240.0, 0.1),
    "RY.TO": (170.0, 0.15), "TD.TO": (80.0, -0.2), "ENB.TO": (60.0, 0.05),
}
FAKE_RECOMMENDATIONS = {
    "AAPL": pd.DataFrame({"period": ["0m", "-1m"], "strongBuy": [10, 9], "buy": [20, 21], "hold": [8, 8],
                          "sell": [1, 1], "strongSell": [1, 1]}),
}
FAKE_SEARCH: dict[str, list[dict]] = {}   # query -> Yahoo search quotes (tests add entries)
# Symbols whose latest daily bar comes back like Yahoo's right after the US close: Open/High/Low/Volume present,
# Close = NaN. The official close is only in the history metadata (regularMarketPrice). Tests add entries.
FAKE_UNFINALIZED: set[str] = set()

FAKE_EARNINGS = {"AAPL": TODAY + dt.timedelta(days=50), "SHOP.TO": TODAY + dt.timedelta(days=5)}
def _nested(title, hours_ago, tickers, url):
    return {"id": url, "content": {
        "title": title, "pubDate": (NOW - dt.timedelta(hours=hours_ago)).isoformat(),
        "provider": {"displayName": "Reuters"}, "canonicalUrl": {"url": url},
        "finance": {"stockTickers": [{"symbol": t} for t in tickers]},
    }}


FAKE_NEWS = {
    "AAPL": [
        # relevant: title mentions the company name ($ signs test markdown escaping)
        _nested("Apple headline costs $5 and $6", 5, ["AAPL"], "https://example.com/a1"),
        # NOT relevant: market roundup that Yahoo tags with AAPL among many tickers
        _nested("HSBC Sees Major Stock Market Shift Heading Into 2027", 6, ["HSBC", "NVDA", "^GSPC", "MSFT", "AAPL"],
                "https://example.com/noise1"),
        # relevant: no name in title, but Yahoo tags ONLY this ticker
        _nested("Insiders trim stakes as iPhone season ends", 30, ["AAPL"], "https://example.com/a2"),
        # NOT relevant: other company, AAPL just one of the tags
        _nested("Meta Faces U.K. Antitrust Scrutiny Over AI Agents", 40, ["META", "AAPL"], "https://example.com/noise2"),
        # duplicate of the first headline -> shown once
        _nested("Apple headline costs $5 and $6", 50, ["AAPL"], "https://example.com/a1-dup"),
        # relevant via ticker symbol in title (old flat format)
        {"title": "Why AAPL slipped on Tuesday", "link": "https://example.com/a3", "publisher": "Globe",
         "providerPublishTime": int((NOW - dt.timedelta(days=9)).timestamp()), "relatedTickers": ["AAPL", "MSFT"]},
    ],
    "SHOP.TO": [  # nothing about Shopify -> page/AI fall back to general market news
        _nested("Cathie Wood makes a surprising shift from Nvidia to AMD", 2, ["AMD", "NVDA", "TSLA", "SHOP", "ARKK"],
                "https://example.com/g1"),
        _nested("Fed holds rates steady", 3, ["^GSPC"], "https://example.com/g2"),
        _nested("Oil climbs on supply worries", 4, [], "https://example.com/g3"),
        _nested("Bitcoin developers unveil new plan", 5, ["BTC-USD", "SHOP", "AMZN"], "https://example.com/g4"),
    ],
}
PERIOD_OFFSETS = {"5d": pd.DateOffset(days=7), "1mo": pd.DateOffset(months=1), "3mo": pd.DateOffset(months=3),
                  "6mo": pd.DateOffset(months=6), "1y": pd.DateOffset(years=1), "5y": pd.DateOffset(years=5)}


def fake_history(ticker: str, period: str | None = None, start: str | None = None) -> pd.DataFrame:
    """Like yfinance: period="1y" starts the day AFTER exactly one year ago (so a strict 1y return is impossible);
    start="YYYY-MM-DD" starts on that date."""
    if ticker not in FAKE_PRICES:
        return pd.DataFrame()
    end = pd.Timestamp(TODAY)
    first = pd.Timestamp(start) if start else end - PERIOD_OFFSETS[period] + pd.Timedelta(days=1)
    idx = pd.bdate_range(first, end, tz="America/New_York")
    t = np.arange(len(idx))
    base, trend = FAKE_PRICES[ticker]
    wiggle = 0.03 if ticker == "AAPL" else 0.08
    days_back = (idx[-1] - idx).days.to_numpy() if len(idx) else np.array([])
    # ends exactly at `base`; with a trend, the price was (1 - trend * days/365) lower/higher in the past
    close = base * (1 + wiggle * np.sin((t - len(t) + 1) / 3.0)) * (1 - trend * days_back / 365)
    df = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1_000_000},
        index=idx,
    )
    if ticker in FAKE_UNFINALIZED and len(df):
        df.iloc[-1, df.columns.get_loc("Close")] = np.nan
    return df


def fake_history_metadata(ticker: str) -> dict:
    """Like yfinance's get_history_metadata(): the quote at today's 4:00 PM close in the exchange time zone."""
    if ticker not in FAKE_PRICES:
        return {}
    tz = "UTC" if ticker.endswith("-USD") else "America/New_York"
    close_time = pd.Timestamp(TODAY).tz_localize(tz) + pd.Timedelta(hours=16)
    return {"regularMarketPrice": FAKE_PRICES[ticker][0], "regularMarketTime": close_time,
            "exchangeTimezoneName": tz}


class FakeTicker:
    def __init__(self, ticker):
        self.ticker = ticker

    @property
    def info(self):
        return dict(FAKE_INFO.get(self.ticker, {"trailingPegRatio": None}))

    def history(self, period="1mo", start=None, **kwargs):
        return fake_history(self.ticker, None if start else period, start)

    @property
    def news(self):
        return list(FAKE_NEWS.get(self.ticker, []))

    def get_news(self, count=10, tab="news"):
        return list(FAKE_NEWS.get(self.ticker, []))[:count]

    @property
    def calendar(self):
        d = FAKE_EARNINGS.get(self.ticker)
        return {"Earnings Date": [d]} if d else {}

    def get_earnings_dates(self, limit=12):
        return None

    def get_history_metadata(self):
        return fake_history_metadata(self.ticker)

    @property
    def recommendations(self):
        return FAKE_RECOMMENDATIONS.get(self.ticker)


class FakeSearch:
    def __init__(self, query, **kwargs):
        if query == "boom":
            raise ConnectionError("simulated search failure")
        self.quotes = list(FAKE_SEARCH.get(query, []))


class BrokenTicker:
    """Simulates yfinance/network failure."""

    def __init__(self, ticker):
        raise ConnectionError("simulated network failure")


def fake_download(tickers, period=None, start=None, **kwargs):
    """Stands in for yf.download: same data as the (possibly patched) yfinance.Ticker, so tests never hit the net.

    A single symbol string returns a flat frame; a list returns (field, ticker) MultiIndex columns like yfinance,
    with unknown symbols left out (yfinance would give all-NaN columns)."""
    if isinstance(tickers, str):
        return yfinance.Ticker(tickers).history(period=period, start=start)
    frames = {t: yfinance.Ticker(t).history(period=period, start=start) for t in tickers}
    frames = {t: f for t, f in frames.items() if f is not None and not f.empty}
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, axis=1)                    # (ticker, field)
    return df.swaplevel(0, 1, axis=1).sort_index(axis=1)


NOT_FOUND_CHART = {"result": None, "error": {"code": "Not Found", "description": "No data found, symbol may be delisted"}}


@pytest.fixture(autouse=True)
def fake_yf(monkeypatch):
    import data  # noqa: PLC0415

    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    monkeypatch.setattr(yfinance, "download", fake_download)
    monkeypatch.setattr(yfinance, "Search", FakeSearch)
    # Offline by default: Yahoo's chart endpoint "doesn't know" any symbol the fake yfinance doesn't know, and no sleeping.
    monkeypatch.setattr(data, "_chart_json", lambda ticker, params: NOT_FOUND_CHART)
    monkeypatch.setattr(data, "_sleep", lambda seconds: None)
    # The extra company-data layers are offline too: each raw network call fails like a blocked request.
    # Tests that exercise a layer patch the matching function with a fake response.
    import company_data  # noqa: PLC0415

    def offline(*args, **kwargs):
        raise ConnectionError("offline (test)")

    for name in ("_yahoo_quote_summary_json", "_yahoo_timeseries_json", "_sec_json"):
        monkeypatch.setattr(company_data, name, offline)
    company_data.reset_cooldowns()
    data._info_failed_at.clear()
    # The modules the tests import (and patch) are the current code: stamp them so app.py's reload guard never
    # purges them. Otherwise a file saved within ~1s before the test run (/proc's boot time is whole seconds)
    # could look "newer" than the process, get re-imported, and silently lose the patches above.
    import reload_guard  # noqa: PLC0415

    reload_guard.stamp_local_modules(str(ROOT))
    st.cache_data.clear()
    yield
    st.cache_data.clear()
    company_data.reset_cooldowns()
    data._info_failed_at.clear()


# ---------------------------------------------------------------------------
# Fake Anthropic client
# ---------------------------------------------------------------------------
def summary_json(**sections) -> str:
    """A complete, valid summary reply; keyword args replace sections (or `verdict`)."""
    verdict = sections.pop("verdict", "Trades at 200.00 USD, ahead of the S&P 500 over the past year.")
    body = {key: [f"{key} point {i}: **12.3%**" for i in (1, 2, 3)] for key in summary.WRITE_ORDER}
    return json.dumps({"verdict": verdict, "sections": {**body, **sections}})


class FakeClaude:
    """Records every messages.create call. Set .mode to simulate errors.

    Summary requests (data in the user message) get .summary_reply, the chat gets .reply."""

    def __init__(self):
        self.calls: list[dict] = []
        self.mode = "ok"
        self.rejected_params: tuple = ()          # the API answers 400 while the request has one of these
        self.summary_reply = summary_json(company=["Price is $200 and costs $5.", "Sells **phones**."])
        self.reply = "**Snapshot** Price is $200 and costs $5. P/E: not available in the data."

    def create(self, **kwargs):
        self.calls.append(kwargs)
        req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        if self.mode == "auth":
            raise anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=req), body=None)
        if self.mode == "ratelimit":
            raise anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=req), body=None)
        if self.mode == "credit":  # the exact error the API returns when the account has no credits
            msg = "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."
            raise anthropic.BadRequestError(msg, response=httpx2.Response(400, request=req),
                                            body={"type": "error", "error": {"type": "invalid_request_error", "message": msg}})
        if self.mode == "bad_request":
            raise anthropic.BadRequestError("bad", response=httpx2.Response(400, request=req),
                                            body={"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: too large"}})
        for param in self.rejected_params:
            if param in kwargs:
                raise anthropic.BadRequestError("bad", response=httpx2.Response(400, request=req),
                                                body={"error": {"message": f"{param}: not supported"}})
        if self.mode == "conn":
            raise anthropic.APIConnectionError(request=req)
        if self.mode == "refusal":
            return types.SimpleNamespace(stop_reason="refusal", content=[])
        if self.mode == "max_tokens":
            text = self.summary_reply if "output_config" in kwargs else "partial"
            return types.SimpleNamespace(stop_reason="max_tokens", content=[types.SimpleNamespace(type="text", text=text)])
        return types.SimpleNamespace(stop_reason="end_turn", content=[
            types.SimpleNamespace(type="thinking", thinking=""),  # thinking blocks must be skipped
            types.SimpleNamespace(type="text", text=self.summary_reply if "<data>" in str(kwargs["messages"])
                                  else self.reply),
        ])


@pytest.fixture
def fake_claude(monkeypatch):
    fake = FakeClaude()

    class FakeAnthropic:
        def __init__(self, api_key=None, **kwargs):
            assert api_key == "sk-test-fake"
            self.messages = types.SimpleNamespace(create=fake.create)

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    return fake


@pytest.fixture
def with_key(monkeypatch, fake_claude):
    monkeypatch.setattr(ai, "get_api_key", lambda: "sk-test-fake")
    return fake_claude


@pytest.fixture
def no_key(monkeypatch):
    # Patch the lookup so a developer's real env var or secrets.toml can't leak into tests.
    monkeypatch.setattr(ai, "get_api_key", lambda: None)
