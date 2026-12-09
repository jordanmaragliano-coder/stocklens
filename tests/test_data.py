import datetime as dt

import pandas as pd
import pytest
import yfinance

import data
from conftest import TODAY, fake_history


def test_parse_news_nested_format():
    item = {"id": "x", "content": {"title": "New fmt", "pubDate": "2026-12-09T20:42:04Z",
                                   "provider": {"displayName": "Pub"}, "canonicalUrl": {"url": "https://a.com/n"}}}
    n = data.parse_news_item(item)
    assert n["title"] == "New fmt"
    assert n["url"] == "https://a.com/n"
    assert n["publisher"] == "Pub"
    assert n["published"] == dt.datetime(2026, 12, 9, 20, 42, 4, tzinfo=dt.timezone.utc)


def test_parse_news_flat_format():
    n = data.parse_news_item({"title": "Old", "link": "https://b.com/o", "publisher": "P", "providerPublishTime": 1765300000})
    assert (n["title"], n["url"], n["publisher"]) == ("Old", "https://b.com/o", "P")
    assert n["published"].tzinfo is not None


@pytest.mark.parametrize("item", [
    {},
    {"content": None},
    {"content": {"title": "No url", "canonicalUrl": None, "provider": "notadict", "pubDate": "garbage"}},
    {"title": "bad link", "link": "javascript:alert(1)"},
])
def test_parse_news_malformed_does_not_crash(item):
    n = data.parse_news_item(item)
    assert set(n) == {"title", "url", "publisher", "published", "tickers"}
    assert n["url"] is None


def test_parse_news_tagged_tickers_both_formats():
    nested = {"content": {"title": "t", "finance": {"stockTickers": [{"symbol": "TSLA"}, {"symbol": "RIVN"}, {}]}}}
    assert data.parse_news_item(nested)["tickers"] == ["TSLA", "RIVN"]
    assert data.parse_news_item({"title": "t", "relatedTickers": ["RY", "TD"]})["tickers"] == ["RY", "TD"]
    assert data.parse_news_item({"title": "t"})["tickers"] == []


def test_load_news_sorted_and_deduplicated():
    titles = [n["title"] for n in data.load_news("AAPL")]
    assert titles.count("Apple headline costs $5 and $6") == 1
    assert titles[0] == "Apple headline costs $5 and $6"          # newest first
    assert titles[-1] == "Why AAPL slipped on Tuesday"


def test_load_news_empty_and_errors(monkeypatch):
    assert data.load_news("NOPE") == []

    class Boom:
        def __init__(self, t): pass
        def get_news(self, count=10): raise RuntimeError("yahoo down")

    monkeypatch.setattr(yfinance, "Ticker", Boom)
    assert data.load_news("AAPL2") == []


# --- relevance filter ----------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("Tesla, Inc.", ["Tesla"]),
    ("Apple Inc.", ["Apple"]),
    ("Microsoft Corporation", ["Microsoft"]),
    ("Shopify Inc.", ["Shopify"]),
    ("Royal Bank of Canada", ["Royal Bank of Canada", "Royal Bank"]),
    ("Advanced Micro Devices, Inc.", ["Advanced Micro Devices"]),   # "Advanced" alone is too generic
    ("Toronto-Dominion Bank (The)", ["Toronto-Dominion Bank (The)", "Toronto-Dominion"]),
    (None, []),
])
def test_company_name_variants(name, expected):
    assert data.company_name_variants(name) == expected


def _item(title, tickers=()):
    return {"title": title, "tickers": list(tickers)}


# Real headlines seen under TSLA / SHOP.TO / RY.TO in Yahoo's feed (Dec 2026)
@pytest.mark.parametrize("ticker,name,title,tickers,keep", [
    # Yahoo tags TSLA on these, but they aren't about Tesla -> dropped
    ("TSLA", "Tesla, Inc.", "Cathie Wood makes a surprising shift from Nvidia to AMD", ["AMD", "NVDA", "RKLB", "TSLA"], False),
    ("TSLA", "Tesla, Inc.", "Rivian Just Lost Nearly $800 Million in Market Value in a Day", ["RIVN", "UBER", "TSLA"], False),
    ("TSLA", "Tesla, Inc.", "Opinion: Musk Sees Universal Epic Income in 5 to 10 Years", ["TSLA", "ANT"], False),
    # mention the company or ticker -> kept
    ("TSLA", "Tesla, Inc.", "Tesla Stock (TSLA) May Have Become Too Expensive Even for Elon Musk", ["TSLA", "SPCX"], True),
    ("TSLA", "Tesla, Inc.", "tesla's robotaxi expands", [], True),                               # case-insensitive name
    ("TSLA", "Tesla, Inc.", "Teslas everywhere", [], False),                                     # whole words only
    ("SHOP.TO", "Shopify Inc.", "SPT or SHOP: Which Is the Better Value Stock Right Now?", ["SPT", "SHOP"], True),
    ("SHOP.TO", "Shopify Inc.", "Shop smarter this holiday season", [], False),                  # symbol is case-sensitive
    ("RY.TO", "Royal Bank of Canada", "Royal Bank Lifts Dividend by 7%", ["RY", "BMO", "TD"], True),
    ("RY.TO", "Royal Bank of Canada", "Royal Bank Of Canada (TSX:RY) Stock Price Faces Credit Risk", ["RY"], True),
    ("RY.TO", "Royal Bank of Canada", "Rayonier (RYN) Stock Looks Cheap", ["RYN"], False),        # RYN != RY
    ("RY.TO", "Royal Bank of Canada", "DB Partners With AlphaSense", ["DB", "C", "RY"], False),
    # only tagged ticker is this one -> kept even without a name match
    ("RY.TO", "Royal Bank of Canada", "RBC earnings rise despite quarterly miss", ["RY"], True),
    ("RY.TO", "Royal Bank of Canada", "Canada's top bank names 3 chip stocks", ["RY.TO"], True),
    # one-letter symbols only count in parentheses
    ("F", "Ford Motor Company", "Plan F for the economy", [], False),
    ("F", "Ford Motor Company", "Automaker (F) recalls trucks", [], True),
])
def test_headline_is_relevant(ticker, name, title, tickers, keep):
    assert data.headline_is_relevant(_item(title, tickers), ticker, name) is keep


def test_select_headlines_relevant_only():
    news = data.load_news("AAPL")
    picked, general = data.select_headlines(news, "AAPL", "Apple Inc.")
    assert general is False
    assert [n["title"] for n in picked] == [
        "Apple headline costs $5 and $6", "Insiders trim stakes as iPhone season ends", "Why AAPL slipped on Tuesday",
    ]


def test_select_headlines_caps_relevant():
    news = [_item(f"Apple story {i}", ["AAPL"]) for i in range(20)]
    picked, general = data.select_headlines(news, "AAPL", "Apple Inc.")
    assert len(picked) == data.NEWS_SHOW_MAX and not general


def test_select_headlines_falls_back_to_general():
    news = data.load_news("SHOP.TO")
    picked, general = data.select_headlines(news, "SHOP.TO", "Shopify Inc.")
    assert general is True
    assert len(picked) == data.NEWS_FALLBACK_COUNT
    assert picked == news[:data.NEWS_FALLBACK_COUNT]            # newest unfiltered, not hidden


def test_select_headlines_empty():
    assert data.select_headlines([], "AAPL", "Apple Inc.") == ([], True)


def test_next_earnings_from_calendar():
    assert data.load_next_earnings("AAPL") == TODAY + dt.timedelta(days=50)
    assert data.load_next_earnings("NOPE") is None


def test_next_earnings_falls_back_to_get_earnings_dates(monkeypatch):
    future = pd.Timestamp(TODAY + dt.timedelta(days=30), tz="America/New_York")
    past = pd.Timestamp(TODAY - dt.timedelta(days=60), tz="America/New_York")

    class T:
        def __init__(self, t): pass
        calendar = {}
        def get_earnings_dates(self, limit=8):
            return pd.DataFrame({"EPS Estimate": [1, 2]}, index=[future, past])

    monkeypatch.setattr(yfinance, "Ticker", T)
    assert data.load_next_earnings("FALLBACK") == future.date()


def test_compute_metrics():
    hist = data.load_metrics_history("SHOP.TO")
    info = {"fiftyTwoWeekHigh": 160.0, "fiftyTwoWeekLow": 90.0}
    m = data.compute_metrics(hist, info, 100.0)
    assert m["pct_below_52w_high"] == 37.5            # 1 - 100/160
    assert m["position_in_52w_range_pct"] == pytest.approx(14.3, abs=0.1)  # (100-90)/(160-90)
    assert m["annualized_volatility_pct"] > 0
    assert m["max_drawdown_1y_pct"] < 0
    for k in ("return_1mo_pct", "return_3mo_pct", "return_6mo_pct", "return_1y_pct"):
        assert m[k] is not None


def test_1y_return_needs_more_than_period_1y():
    """Regression: yfinance's period="1y" starts the day AFTER exactly one year ago, so there is no close
    on/before that date and the 1-year return came out null (AAPL, TSLA). The metrics history fixes it."""
    yf_1y = fake_history("AAPL", "1y")
    assert yf_1y.index[0].date() > TODAY - dt.timedelta(days=365)                 # one day short
    assert data.compute_metrics(yf_1y, {}, None)["return_1y_pct"] is None         # the bug

    hist = data.load_metrics_history("AAPL")
    assert hist.index[0].date() <= TODAY - dt.timedelta(days=data.METRICS_LOOKBACK_DAYS - 7)
    m = data.compute_metrics(hist, {}, None)
    assert m["return_1y_pct"] is not None                                          # fixed
    one_year_ago = (pd.Timestamp(TODAY) - pd.DateOffset(years=1)).date()
    base = dt.date.fromisoformat(m["return_1y_base_date"])
    assert one_year_ago - dt.timedelta(days=4) <= base <= one_year_ago             # last close on/before 1y ago
    close = hist["Close"]
    expected = round((close.iloc[-1] / close[close.index.date <= one_year_ago].iloc[-1] - 1) * 100, 2)
    assert m["return_1y_pct"] == expected


def test_risk_metrics_only_use_last_year():
    """Extra history is only for the 1y return: volatility/drawdown/52w fallback stay 1-year metrics."""
    hist = data.load_metrics_history("AAPL").copy()
    crash_day = hist.index[3]                             # ~13 months ago, outside the last year
    hist.loc[crash_day, ["Close", "Low"]] = 1.0
    m_with = data.compute_metrics(hist, {}, None)
    m_without = data.compute_metrics(hist.drop(index=hist.index[:10]), {}, None)
    assert m_with["max_drawdown_1y_pct"] == m_without["max_drawdown_1y_pct"]
    assert m_with["annualized_volatility_pct"] == m_without["annualized_volatility_pct"]
    assert m_with["position_in_52w_range_pct"] == m_without["position_in_52w_range_pct"]


def test_compute_metrics_short_or_empty_history():
    assert all(v is None for v in data.compute_metrics(pd.DataFrame(), {}, None).values())
    short = fake_history("AAPL", "1mo")
    m = data.compute_metrics(short, {}, None)
    assert m["return_1y_pct"] is None      # no data that far back -> None, not a made-up number
    assert m["return_6mo_pct"] is None
