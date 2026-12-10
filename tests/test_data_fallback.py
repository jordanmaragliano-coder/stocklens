"""Fallback path for market data: yfinance empty/NaN/blocked -> yf.download -> Yahoo chart endpoint (all mocked)."""

import curl_cffi.requests as curl_requests
import numpy as np
import pandas as pd
import pytest
import yfinance
from streamlit.testing.v1 import AppTest

import data
from conftest import APP_PATH, NOT_FOUND_CHART, FakeTicker, fake_history

REAL_CHART_JSON = data._chart_json  # captured before the autouse fixture swaps in an offline stub


# --- helpers ------------------------------------------------------------------
def chart_json(n=30, price=200.0, tz="America/New_York"):
    """A realistic Yahoo v8 chart response (the chart object) with n daily bars ending at price."""
    ts = [1_760_000_000 + i * 86400 for i in range(n)]
    close = [price - (n - 1 - i) * 0.5 for i in range(n)]
    return {
        "result": [{
            "meta": {"currency": "USD", "symbol": "AAPL", "exchangeName": "NMS", "fullExchangeName": "NasdaqGS",
                     "exchangeTimezoneName": tz, "regularMarketPrice": price, "regularMarketTime": ts[-1],
                     "fiftyTwoWeekHigh": price + 10, "fiftyTwoWeekLow": price - 50, "longName": "Apple Inc.",
                     "regularMarketVolume": 123456},
            "timestamp": ts,
            "indicators": {"quote": [{"open": close, "high": [c + 1 for c in close], "low": [c - 1 for c in close],
                                      "close": close, "volume": [1000] * n}]},
        }],
        "error": None,
    }


class NanTicker(FakeTicker):
    """What a blocked cloud IP can look like: rows exist but every price is NaN, and info is empty."""

    def history(self, period="1mo", start=None, **kwargs):
        df = fake_history(self.ticker, None if start else period, start)
        return df.assign(Open=np.nan, High=np.nan, Low=np.nan, Close=np.nan)

    @property
    def info(self):
        return {}


class EmptyTicker(NanTicker):
    def history(self, period="1mo", start=None, **kwargs):
        return pd.DataFrame()


def block_yfinance(monkeypatch, ticker_cls=EmptyTicker):
    monkeypatch.setattr(yfinance, "Ticker", ticker_cls)
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())


def _blocked_chart(ticker, params):
    raise data.DataUnavailable("blocked")


def run_app():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["ticker"] = "AAPL"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# --- clean_history ------------------------------------------------------------
def test_clean_history_rejects_unusable_frames():
    assert data.clean_history(None).empty
    assert data.clean_history(pd.DataFrame()).empty
    assert data.clean_history(pd.DataFrame({"Open": [1.0]})).empty  # no Close column
    assert data.clean_history(NanTicker("AAPL").history(period="1mo")).empty  # all-NaN rows


def test_clean_history_drops_nan_rows_and_flattens_multiindex():
    df = fake_history("AAPL", "1mo")
    df.iloc[2, df.columns.get_loc("Close")] = np.nan
    cleaned = data.clean_history(df)
    assert len(cleaned) == len(df) - 1 and cleaned["Close"].notna().all()
    multi = df.copy()
    multi.columns = pd.MultiIndex.from_product([df.columns, ["AAPL"]])
    assert list(data.clean_history(multi).columns[:4]) == ["Open", "High", "Low", "Close"]


# --- parse_chart_history --------------------------------------------------------
def test_parse_chart_history_shape():
    df = data.parse_chart_history(chart_json(n=10))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(df) == 10 and df["Close"].iloc[-1] == 200.0
    assert str(df.index.tz) == "America/New_York"
    assert (df.index == df.index.normalize()).all()


def test_parse_chart_history_skips_null_bars_and_handles_empty():
    chart = chart_json(n=5)
    chart["result"][0]["indicators"]["quote"][0]["close"][1] = None
    assert len(data.parse_chart_history(chart)) == 4
    assert data.parse_chart_history(NOT_FOUND_CHART).empty
    assert data.parse_chart_history({"result": [{"meta": {}, "indicators": {}}]}).empty


# --- fetch_history fallback chain ---------------------------------------------------
def test_nan_history_falls_back_to_download(monkeypatch):
    monkeypatch.setattr(yfinance, "Ticker", NanTicker)
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: fake_history("AAPL", "6mo"))
    df = data.fetch_history("AAPL", period="6mo")
    assert not df.empty and df["Close"].notna().all()


def test_download_with_multiindex_columns_is_flattened(monkeypatch):
    block_yfinance(monkeypatch)
    multi = fake_history("AAPL", "1mo")
    multi.columns = pd.MultiIndex.from_product([multi.columns, ["AAPL"]])
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: multi)
    assert data.fetch_history("AAPL", period="1mo")["Close"].iloc[-1] == 200.0


def test_yfinance_blocked_falls_back_to_chart_endpoint(monkeypatch):
    block_yfinance(monkeypatch)
    seen = []
    monkeypatch.setattr(data, "_chart_json", lambda t, params: seen.append((t, params)) or chart_json())
    df = data.fetch_history("AAPL", period="6mo")
    assert df["Close"].iloc[-1] == 200.0
    assert seen == [("AAPL", {"range": "6mo", "interval": "1d"})]


def test_chart_fallback_with_start_date_uses_period1(monkeypatch):
    block_yfinance(monkeypatch)
    seen = []
    monkeypatch.setattr(data, "_chart_json", lambda t, params: seen.append(params) or chart_json())
    data.fetch_history("AAPL", start="2026-01-02")
    assert seen[0]["period1"] == int(pd.Timestamp("2026-01-02", tz="UTC").timestamp())
    assert seen[0]["period2"] > seen[0]["period1"] and seen[0]["interval"] == "1d"


def test_retry_round_after_backoff(monkeypatch):
    sleeps, calls = [], {"n": 0}
    monkeypatch.setattr(data, "_sleep", sleeps.append)

    class Flaky(FakeTicker):
        def history(self, period="1mo", start=None, **kwargs):
            calls["n"] += 1
            return pd.DataFrame() if calls["n"] == 1 else super().history(period=period, start=start)

    monkeypatch.setattr(yfinance, "Ticker", Flaky)
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(data, "_chart_json", _blocked_chart)
    assert not data.fetch_history("AAPL", period="1mo").empty
    assert sleeps == [data.RETRY_BACKOFF_SECONDS]


def test_all_sources_fail_raises_data_unavailable(monkeypatch):
    block_yfinance(monkeypatch)
    monkeypatch.setattr(data, "_chart_json", _blocked_chart)
    with pytest.raises(data.DataUnavailable):
        data.fetch_history("AAPL", period="6mo")


def test_unknown_symbol_returns_empty_not_error(monkeypatch):
    block_yfinance(monkeypatch)  # chart endpoint (default test double) answers "Not Found"
    assert data.fetch_history("ZZZZNOTREAL", period="1mo").empty


def test_failures_are_not_cached_but_successes_are(monkeypatch):
    block_yfinance(monkeypatch)
    state = {"up": False, "calls": 0}

    def chart(ticker, params):
        state["calls"] += 1
        if not state["up"]:
            raise data.DataUnavailable("blocked")
        return chart_json()

    monkeypatch.setattr(data, "_chart_json", chart)
    with pytest.raises(data.DataUnavailable):
        data.load_history("AAPL", "6mo")
    state["up"] = True  # Yahoo recovers: the very next call works (no cached failure)
    assert not data.load_history("AAPL", "6mo").empty
    calls = state["calls"]
    data.load_history("AAPL", "6mo")
    assert state["calls"] == calls  # served from cache


# --- _chart_json: browser impersonation, query1 -> query2 ------------------------------
class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


def test_chart_json_impersonates_chrome_and_falls_back_to_query2(monkeypatch):
    calls = []

    def fake_get(url, params=None, impersonate=None, timeout=None):
        calls.append((url, impersonate, params))
        if "query1" in url:
            return FakeResp(429, {"finance": {"error": "Too Many Requests"}})
        return FakeResp(200, {"chart": chart_json(n=3)})

    monkeypatch.setattr(curl_requests, "get", fake_get)
    chart = REAL_CHART_JSON("AAPL", {"range": "6mo", "interval": "1d"})
    assert chart["result"][0]["meta"]["symbol"] == "AAPL"
    assert [c[0].split("/")[2] for c in calls] == ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
    assert all(c[1] == "chrome" and c[0].endswith("/v8/finance/chart/AAPL") for c in calls)
    assert calls[0][2] == {"range": "6mo", "interval": "1d"}


def test_chart_json_both_hosts_blocked_raises(monkeypatch):
    def fake_get(url, **kwargs):
        raise ConnectionError("tls eof")

    monkeypatch.setattr(curl_requests, "get", fake_get)
    with pytest.raises(data.DataUnavailable):
        REAL_CHART_JSON("AAPL", {"range": "5d", "interval": "1d"})


def test_chart_json_not_found_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(curl_requests, "get", lambda url, **kw: FakeResp(404, {"chart": NOT_FOUND_CHART}))
    chart = REAL_CHART_JSON("ZZZZ", {"range": "5d", "interval": "1d"})
    assert chart["error"]["code"] == "Not Found"


# --- info fallback ---------------------------------------------------------------
def test_info_falls_back_to_chart_meta(monkeypatch):
    block_yfinance(monkeypatch)
    monkeypatch.setattr(data, "_chart_json", lambda t, params: chart_json(price=123.45))
    info = data.load_info("AAPL")
    assert info["regularMarketPrice"] == 123.45 and info["currency"] == "USD" and info["longName"] == "Apple Inc."
    # chart_json: bars end at the quote's day, so the previous close is the bar before the last one
    assert info["regularMarketPreviousClose"] == pytest.approx(123.45 - 0.5)


def test_info_never_raises_when_everything_is_blocked(monkeypatch):
    block_yfinance(monkeypatch)
    monkeypatch.setattr(data, "_chart_json", _blocked_chart)
    assert data.load_info("AAPL") == {}


# --- the page ----------------------------------------------------------------------
def test_app_shows_warning_not_nan_when_all_sources_fail(no_key, monkeypatch):
    block_yfinance(monkeypatch)
    monkeypatch.setattr(data, "_chart_json", _blocked_chart)
    at = run_app()
    assert any("Couldn't load market data right now, try again in a minute" in w.value for w in at.warning)
    assert not at.metric and not at.error


def test_app_renders_real_numbers_via_chart_fallback_when_yfinance_returns_nan(no_key, monkeypatch):
    block_yfinance(monkeypatch, NanTicker)
    monkeypatch.setattr(data, "_chart_json", lambda t, params: chart_json(price=200.0))
    at = run_app()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Latest price"] == "200.00 USD"
    assert "nan" not in " ".join(m.value for m in at.metric).lower() and "N/A" not in metrics["Latest price"]
    assert at.metric[0].delta and "nan" not in at.metric[0].delta.lower()


# --- unfinalized latest daily bar (cause of "US data a day behind") -------------------------
def _bars(dates, closes, tz="America/New_York"):
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(tz)
    return pd.DataFrame({"Open": [1.0] * len(dates), "High": 1.0, "Low": 1.0, "Close": closes, "Volume": 10},
                        index=idx)


META = {"regularMarketPrice": 352.27, "exchangeTimezoneName": "America/New_York",
        "regularMarketTime": int(pd.Timestamp("2026-12-09 16:00:01", tz="America/New_York").timestamp())}


def test_fill_unfinalized_close_fills_only_the_quote_session():
    df = _bars(["2026-12-08", "2026-12-09"], [354.05, np.nan])
    out = data.fill_unfinalized_close(df, META)
    assert out["Close"].tolist() == [354.05, 352.27]
    assert np.isnan(df["Close"].iloc[-1])                                      # input not mutated
    # also accepts yfinance's Timestamp form of regularMarketTime
    meta_ts = {**META, "regularMarketTime": pd.Timestamp("2026-12-09 16:00:01", tz="America/New_York")}
    assert data.fill_unfinalized_close(df, meta_ts)["Close"].iloc[-1] == 352.27


@pytest.mark.parametrize("df,meta", [
    (_bars(["2026-12-08", "2026-12-09"], [354.05, 350.0]), META),             # already final: never overwritten
    (_bars(["2026-12-07", "2026-12-08"], [349.0, np.nan]), META),             # NaN bar isn't the quote's session
    (_bars(["2026-12-08", "2026-12-09"], [354.05, np.nan]), {}),              # no metadata
    (_bars(["2026-12-08", "2026-12-09"], [354.05, np.nan]), {**META, "regularMarketPrice": None}),
    (_bars(["2026-12-08", "2026-12-09"], [354.05, np.nan]), {**META, "regularMarketTime": "garbage"}),
    (pd.DataFrame(), META),
])
def test_fill_unfinalized_close_leaves_other_cases_alone(df, meta):
    out = data.fill_unfinalized_close(df, meta)
    assert out.equals(df) or (out.empty and df.empty)


def test_fill_uses_exchange_date_not_utc_date():
    # 4:00 PM New York on Dec 9 is already Dec 9 21:00 UTC; a late quote at 8 PM NY is Dec 10 in UTC
    late = {**META, "regularMarketTime": int(pd.Timestamp("2026-12-09 20:00", tz="America/New_York").timestamp())}
    out = data.fill_unfinalized_close(_bars(["2026-12-08", "2026-12-09"], [354.05, np.nan]), late)
    assert out["Close"].iloc[-1] == 352.27


def test_fetch_history_keeps_latest_session_with_unfinalized_bar(monkeypatch):
    import conftest
    monkeypatch.setattr(conftest, "FAKE_UNFINALIZED", {"AAPL"})
    raw = FakeTicker("AAPL").history(period="1mo")
    assert np.isnan(raw["Close"].iloc[-1])                                     # what Yahoo sends
    df = data.fetch_history("AAPL", period="1mo")
    assert df.index[-1] == raw.index[-1] and df["Close"].iloc[-1] == 200.0      # not dropped, filled from metadata


def test_chart_endpoint_path_also_fills_unfinalized_bar():
    chart = chart_json(n=5, price=200.0)
    result = chart["result"][0]
    result["indicators"]["quote"][0]["close"][-1] = None
    result["meta"]["regularMarketTime"] = result["timestamp"][-1] + 6 * 3600   # later the same exchange day
    df = data.parse_chart_history(chart)
    assert len(df) == 5 and df["Close"].iloc[-1] == 200.0
