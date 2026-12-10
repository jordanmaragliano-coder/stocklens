"""Market snapshot, weekly movers and performance vs benchmark (pure calcs with fake data + mocked loaders)."""

import numpy as np
import pandas as pd
import pytest
import yfinance

import data
import market
import universe


def series(values, start="2026-01-05", freq="B", tz=None):
    idx = pd.date_range(start, periods=len(values), freq=freq, tz=tz)
    return pd.Series(values, index=idx, dtype=float)


# --- batched closes ----------------------------------------------------------------------
def test_download_closes_aligns_exchanges_by_calendar_date():
    out = market.download_closes(["AAPL", "RY.TO", "BTC-USD", "NOPE"], "1mo")
    assert set(out.columns) == {"AAPL", "RY.TO", "BTC-USD"}           # unknown symbol just missing
    assert out.index.tz is None and out.index.equals(out.index.normalize())
    assert out["AAPL"].last_valid_index() == out["RY.TO"].last_valid_index()


def test_download_closes_uses_latest_session_when_yahoo_bar_is_unfinalized(monkeypatch):
    """The cause of the 'US a day behind' bug: Yahoo's latest US daily bar had Close = null (only the metadata
    had the official close), while the TSX bar was already final. yf.download dropped that metadata."""
    import conftest
    monkeypatch.setattr(conftest, "FAKE_UNFINALIZED", {"AAPL", "NVDA"})
    out = market.download_closes(["AAPL", "NVDA", "RY.TO"], "1mo")
    latest = out.index.max()
    assert latest == pd.Timestamp(conftest.TODAY)
    assert out.loc[latest, "AAPL"] == 200.0 and out.loc[latest, "NVDA"] == 150.0   # official close from metadata
    assert out[["AAPL", "NVDA", "RY.TO"]].loc[latest].notna().all()                # same latest date for all


def test_download_closes_failure_of_one_symbol_keeps_the_rest(monkeypatch):
    from conftest import FakeTicker

    class Flaky(FakeTicker):
        def history(self, *a, **k):
            if self.ticker == "NVDA":
                raise ConnectionError("one symbol failed")
            return super().history(*a, **k)

    monkeypatch.setattr(yfinance, "Ticker", Flaky)
    out = market.download_closes(["MSFT", "NVDA", "AMZN"], "1mo")
    assert sorted(out.columns) == ["AMZN", "MSFT"]


def test_download_closes_empty():
    assert market.download_closes([], "1mo").empty
    assert market.download_closes(["NOPE"], "1mo").empty


# --- movers ---------------------------------------------------------------------------
def test_compute_movers_week_change_and_order():
    idx = pd.bdate_range("2026-11-23", "2026-12-09")          # Mon Nov 23 .. Wed Dec 9
    n = len(idx)
    closes = pd.DataFrame({
        "UP": np.linspace(100, 120, n),
        "DOWN": np.linspace(100, 80, n),
        "FLAT": [50.0] * n,
        "SHORT": [np.nan] * (n - 2) + [10, 11],               # only 2 days of data: no base 7 days back
    }, index=idx)
    movers = market.compute_movers(closes)
    assert movers["symbol"].tolist() == ["UP", "FLAT", "DOWN"]
    up = movers.iloc[0]
    # base = last close on/before Dec 2 (7 calendar days before Dec 9)
    assert up["base_date"] == pd.Timestamp("2026-12-02")
    expected = (closes.loc["2026-12-09", "UP"] / closes.loc["2026-12-02", "UP"] - 1) * 100
    assert up["change_pct"] == pytest.approx(expected)
    assert movers.set_index("symbol").loc["FLAT", "change_pct"] == 0


def test_compute_movers_handles_weekend_gap_and_missing_values():
    idx = pd.date_range("2026-12-01", "2026-12-09")           # daily incl. weekend (crypto-like)
    s = pd.Series(range(100, 100 + len(idx)), index=idx, dtype=float)
    s.iloc[1] = np.nan
    movers = market.compute_movers(s.to_frame("BTC"))
    assert movers.iloc[0]["base_date"] == pd.Timestamp("2026-12-01")   # Dec 2 is missing -> the close before it
    assert movers.iloc[0]["change_pct"] == pytest.approx((s.iloc[-1] / s.iloc[0] - 1) * 100)


def test_compute_movers_empty():
    assert market.compute_movers(pd.DataFrame()).empty


def test_top_movers_splits_gainers_and_losers():
    m = pd.DataFrame({"symbol": list("ABCDEFG"), "change_pct": [9, 5, 1, 0, -2, -4, -8]})
    gainers, losers = market.top_movers(m, n=2)
    assert gainers["symbol"].tolist() == ["A", "B"]
    assert losers["symbol"].tolist() == ["G", "F"]            # worst first
    g, losers = market.top_movers(m[m["change_pct"] >= 0], n=5)
    assert losers.empty and "D" not in g["symbol"].tolist()   # 0% is neither a gainer nor a loser


def test_mover_symbols_quick_subset_vs_full():
    df = universe.load_universe()
    quick = market.mover_symbols(df, "S&P 500", full=False)
    full = market.mover_symbols(df, "S&P 500", full=True)
    assert 98 <= len(quick) <= 104 and len(full) > 490 and set(quick) <= set(full) | {"GOOG"}
    assert all(s.endswith(".TO") for s in market.mover_symbols(df, "TSX 60", full=False))


def test_load_movers_with_fake_data():
    movers, stale = market.load_movers(("MSFT", "NVDA", "AMZN", "TSLA", "NOPE"))
    assert set(movers["symbol"]) == {"MSFT", "NVDA", "AMZN", "TSLA"} and stale == []  # unknown symbol just missing
    assert movers["symbol"].tolist() == ["NVDA", "MSFT", "AMZN", "TSLA"]  # fake trends: +0.6, +0.3, -0.3, -0.7


def test_load_movers_blocked_raises_and_is_not_cached(monkeypatch):
    from conftest import BrokenTicker, FakeTicker
    monkeypatch.setattr(yfinance, "Ticker", BrokenTicker)
    with pytest.raises(data.DataUnavailable):
        market.load_movers(("MSFT",))
    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    movers, _ = market.load_movers(("MSFT",))
    assert not movers.empty                                    # recovered on the next call


# --- stale symbols ---------------------------------------------------------------------
def _stale_batch():
    """BIP-UN.TO case: one symbol stopped updating on Nov 30 while the rest run to Dec 9."""
    idx = pd.date_range("2026-11-16", "2026-12-09", freq="B")
    closes = pd.DataFrame({"RY.TO": np.linspace(100, 105, len(idx)), "TD.TO": np.linspace(80, 78, len(idx)),
                           "BIP-UN.TO": np.linspace(40, 60, len(idx))}, index=idx)
    closes.loc[closes.index > "2026-11-30", "BIP-UN.TO"] = np.nan
    return closes


def test_drop_stale_removes_symbols_far_behind_the_batch():
    fresh, stale = market.drop_stale(_stale_batch())
    assert stale == ["BIP-UN.TO"] and list(fresh.columns) == ["RY.TO", "TD.TO"]


def test_drop_stale_tolerates_a_short_lag():
    closes = _stale_batch()[["RY.TO", "TD.TO"]]
    closes.loc["2026-12-09", "TD.TO"] = np.nan                 # one day behind (e.g. halted today): kept
    fresh, stale = market.drop_stale(closes)
    assert stale == [] and list(fresh.columns) == ["RY.TO", "TD.TO"]
    assert market.drop_stale(pd.DataFrame())[1] == []


def test_stale_symbol_never_becomes_a_mover():
    fresh, stale = market.drop_stale(_stale_batch())
    movers = market.compute_movers(fresh)
    assert "BIP-UN.TO" not in set(movers["symbol"])
    assert set(movers["last_date"]) == {pd.Timestamp("2026-12-09")}
    assert set(movers["base_date"]) == {pd.Timestamp("2026-12-02")}   # not Nov 23 any more


def test_load_movers_reports_stale(monkeypatch):
    monkeypatch.setattr(market, "load_closes", lambda symbols, period: _stale_batch())
    movers, stale = market.load_movers.__wrapped__(("RY.TO", "TD.TO", "BIP-UN.TO"))
    assert stale == ["BIP-UN.TO"] and set(movers["symbol"]) == {"RY.TO", "TD.TO"}


# --- snapshot -------------------------------------------------------------------------
def test_last_change():
    r = market.last_change(series([100, np.nan, 110]))
    assert r["price"] == 110 and r["change"] == 10 and r["change_pct"] == pytest.approx(10)
    assert r["as_of"] == pd.Timestamp("2026-01-07") and r["prev_as_of"] == pd.Timestamp("2026-01-05")  # gap visible
    assert market.last_change(series([5]))["change_pct"] is None
    assert market.last_change(pd.Series(dtype=float))["price"] is None


def test_snapshot_rows_marks_missing():
    closes = pd.DataFrame({"^GSPC": [100.0, 101.0]}, index=pd.date_range("2026-12-08", periods=2))
    rows = market.snapshot_rows(closes)
    assert [r["label"] for r in rows] == ["S&P 500", "Nasdaq", "Dow Jones", "S&P/TSX", "Bitcoin"]
    assert rows[0]["change_pct"] == pytest.approx(1.0) and rows[1]["price"] is None


def test_load_snapshot_with_fake_data():
    rows = market.load_snapshot()
    assert all(r["price"] is not None for r in rows)
    assert {r["symbol"]: r["price"] for r in rows}["BTC-USD"] == pytest.approx(90000.0)


def test_load_snapshot_falls_back_per_symbol_and_never_raises(monkeypatch):
    from conftest import BrokenTicker
    monkeypatch.setattr(yfinance, "Ticker", BrokenTicker)                         # batch blocked
    monkeypatch.setattr(market.data, "_history_via_chart",
                        lambda sym, period, start: pd.DataFrame({"Close": [10.0, 11.0]},
                                                                index=pd.date_range("2026-12-08", periods=2)))
    rows = {r["symbol"]: r for r in market.load_snapshot()}
    assert rows["^GSPC"]["price"] == 11.0 and rows["^GSPC"]["change_pct"] == pytest.approx(10.0)

    def blocked(*a):
        raise data.DataUnavailable("blocked")
    monkeypatch.setattr(market.data, "_history_via_chart", blocked)
    market._snapshot_fallback.clear()
    assert all(r["price"] is None for r in market.load_snapshot())


# --- performance vs benchmark ----------------------------------------------------------------
@pytest.mark.parametrize("ticker,expected", [("AAPL", "^GSPC"), ("SHOP.TO", "^GSPTSE"), ("ry.to", "^GSPTSE"),
                                             ("BTC-USD", "^GSPC")])
def test_benchmark_for(ticker, expected):
    assert market.benchmark_for(ticker)[0] == expected


def test_period_return_definitions():
    # one close per calendar day, Dec 31 2025 .. Dec 9 2026, price = 100 + day number
    idx = pd.date_range("2025-12-01", "2026-12-09")
    s = pd.Series(np.arange(len(idx), dtype=float) + 100, index=idx)
    last = s.iloc[-1]
    assert market.period_return(s, "1W") == round((last / s["2026-12-02"] - 1) * 100, 2)
    assert market.period_return(s, "1M") == round((last / s["2026-11-09"] - 1) * 100, 2)
    assert market.period_return(s, "YTD") == round((last / s["2025-12-31"] - 1) * 100, 2)
    assert market.period_return(s, "1Y") == round((last / s["2025-12-09"] - 1) * 100, 2)
    assert market.period_return(s["2025-12-10":], "1Y") is None   # not a full year of history: no number


def test_period_return_ytd_uses_previous_year_last_close_across_weekend():
    s = series([90, 100, 110], start="2026-12-30", freq="B")  # Wed Dec 30, Thu Dec 31, Fri Jan 1 2027
    assert market.period_return(s, "YTD") == pytest.approx(10.0)


@pytest.mark.parametrize("value", [None, pd.Series(dtype=float), series([1.0])])
def test_period_return_missing(value):
    assert market.period_return(value, "1W") is None


def test_performance_vs_benchmark_rows():
    idx = pd.date_range("2025-11-01", "2026-12-09")
    stock = pd.Series(np.linspace(100, 150, len(idx)), index=idx)
    bench = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    rows = market.performance_vs_benchmark(stock, bench)
    assert [r["period"] for r in rows] == ["1W", "1M", "YTD", "1Y"]
    for r in rows:
        assert r["stock_return_pct"] > r["benchmark_return_pct"] > 0
        assert r["difference_pct_points"] == round(r["stock_return_pct"] - r["benchmark_return_pct"], 2)


def test_performance_vs_benchmark_missing_benchmark():
    idx = pd.date_range("2025-11-01", "2026-12-09")
    rows = market.performance_vs_benchmark(pd.Series(np.linspace(1, 2, len(idx)), index=idx), None)
    assert all(r["benchmark_return_pct"] is None and r["difference_pct_points"] is None for r in rows)
    assert all(r["stock_return_pct"] is not None for r in rows)


def test_benchmark_valuation_from_etf_proxy():
    assert market.load_benchmark_valuation("^GSPC") == {"proxy_etf": "SPY", "trailing_pe": 27.5}
    assert market.load_benchmark_valuation("^GSPTSE") == {"proxy_etf": "XIU.TO", "trailing_pe": None}  # no data
    assert market.load_benchmark_valuation("^XYZ") == {"proxy_etf": None, "trailing_pe": None}


def test_performance_vs_benchmark_aligns_end_dates_across_timezones():
    """Stock's last bar is a day older than the index's: both returns must use the same window."""
    idx = pd.bdate_range("2025-11-03", "2026-12-09", tz="America/New_York")
    bench = pd.Series(np.linspace(100, 120, len(idx)), index=idx)
    stock = bench.iloc[:-1].copy()                        # identical prices, missing the last day
    stock.index = stock.index.tz_convert("America/Toronto")
    rows = market.performance_vs_benchmark(stock, bench)
    for r in rows:
        assert r["stock_return_pct"] == r["benchmark_return_pct"] and r["difference_pct_points"] == 0
        assert r["through_date"] == "2026-12-08"


# --- snapshot dates (each card has its own date) ---------------------------------------------
def test_snapshot_dates_per_card_index_vs_crypto():
    idx = pd.date_range("2026-12-06", "2026-12-10")                    # Sun..Thu
    closes = pd.DataFrame({"^GSPC": [np.nan, 100, 101, 102, np.nan],   # stocks: last close Wed Dec 9
                           "BTC-USD": [50, 51, 52, np.nan, 54]}, index=idx)  # crypto: Dec 10 UTC, Dec 9 missing
    rows = {r["symbol"]: r for r in market.snapshot_rows(closes)}
    assert market.snapshot_date_note(rows["^GSPC"]) == "Dec 09 close · vs Dec 08"
    assert market.snapshot_date_note(rows["BTC-USD"]) == "Dec 10 UTC (24/7, day in progress) · vs Dec 08"
    assert market.snapshot_date_note(rows["^IXIC"]) == "No data"
    assert rows["^GSPC"]["kind"] == "index" and rows["BTC-USD"]["kind"] == "crypto"


def test_load_snapshot_index_date_not_taken_from_crypto():
    rows = {r["symbol"]: r for r in market.load_snapshot()}
    import conftest
    assert rows["^GSPC"]["as_of"] == pd.Timestamp(conftest.TODAY)
    assert market.snapshot_date_note(rows["^GSPC"]).endswith("close · vs " + f"{rows['^GSPC']['prev_as_of']:%b %d}")
