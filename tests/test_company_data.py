"""Layered company data (company_data.py): each layer offline with fake HTTP responses."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest
import yfinance

import ai
import company_data as cd
import data
import fundamentals as f
from company_fixtures import (
    NI_CUR, NI_PREV, QS_BTC, QS_SHOP, QS_SPY, REV_CUR, REV_PREV, SEC_SUBMISSIONS, SEC_TICKERS, STATEMENT_ROWS,
    quarter_ends, sec_companyfacts, timeseries_result,
)
from conftest import FAKE_INFO, FakeTicker
from test_app import run_app, values

TODAY = dt.date.today()
LAST_Q = TODAY - dt.timedelta(days=60)            # latest reported quarter ended ~2 months ago

# What data.load_info returns on a cloud host where .info is blocked: only the chart quote.
CHART_ONLY_SHOP = {"currency": "CAD", "longName": "Shopify Inc.", "regularMarketPrice": 220.12,
                   "instrumentType": "EQUITY", "stocklensChartFields": ["currency", "longName", "regularMarketPrice",
                                                                         "instrumentType"]}
CHART_ONLY_AAPL = {"currency": "USD", "longName": "Apple Inc.", "regularMarketPrice": 200.0,
                   "instrumentType": "EQUITY", "stocklensChartFields": ["currency", "longName", "regularMarketPrice",
                                                                         "instrumentType"]}


def fake_qs(responses: dict, calls: list | None = None):
    def fn(ticker, modules=cd.QS_MODULES):
        if calls is not None:
            calls.append(ticker)
        if ticker not in responses:
            raise RuntimeError("HTTP 404")
        return responses[ticker]
    return fn


def fake_fx(rates: dict):
    """data._chart_json stand-in that knows FX pairs like 'USDCAD=X' (and nothing else)."""
    def fn(ticker, params):
        if ticker in rates:
            return {"result": [{"meta": {"regularMarketPrice": rates[ticker]}}]}
        return {"result": None, "error": {"code": "Not Found"}}
    return fn


# --- Layer 2: direct quoteSummary ----------------------------------------------------------------------------
def test_parse_quote_summary_normalises_units_to_info_units():
    info, counts, dates = cd.parse_quote_summary(QS_SHOP)
    assert info["financialCurrency"] == "USD" and info["currency"] == "CAD"
    assert info["trailingPE"] == pytest.approx(94.87931) and info["totalDebt"] == 188000000
    assert info["debtToEquity"] == 1.475            # already a percentage in both sources
    assert info["dividendYield"] == 0.0            # quoteSummary fraction -> .info percentage
    assert "regularMarketPrice" not in info        # the quote must come from the fresh (5-min) source
    assert counts == {"strongBuy": 11, "buy": 31, "hold": 12, "sell": 1, "strongSell": 0}
    assert dates == [dt.date(2099, 2, 10)]
    spy, _, _ = cd.parse_quote_summary(QS_SPY)
    assert spy["netExpenseRatio"] == pytest.approx(0.0945)   # 0.000945 fraction -> 0.0945 (%), like .info
    assert spy["yield"] == pytest.approx(0.0103) and spy["category"] == "Large Blend"
    aapl_like, _, _ = cd.parse_quote_summary({"summaryDetail": {"dividendYield": {"raw": 0.0031}}})
    assert aapl_like["dividendYield"] == pytest.approx(0.31)


def test_empty_info_is_filled_by_direct_quote_summary(monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"SHOP.TO": QS_SHOP}))
    c = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    assert c.quote_type == "EQUITY"
    assert c.info["trailingPE"] == pytest.approx(94.87931) and c.info["sector"] == "Technology"
    assert c.source("trailingPE") == cd.SRC_QS and c.source("totalDebt") == cd.SRC_QS
    assert c.source("regularMarketPrice") == cd.SRC_CHART
    assert c.data_sources()["fundamentals"] == cd.SRC_QS
    assert c.source_note("trailingPE") is None          # Yahoo's own figure: no "computed" label on the card
    layers = {layer["layer"]: layer["status"] for layer in c.layers}
    assert layers[cd.SRC_INFO].startswith("no data") and layers[cd.SRC_QS] == "ok"
    assert layers[cd.SRC_STATEMENTS] == "not needed"         # nothing left for the later layers
    assert c.rec_counts["buy"] == 31


def test_quote_summary_not_called_when_info_is_complete(monkeypatch):
    calls = []
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({}, calls))
    base = {**FAKE_INFO["AAPL"], "fullTimeEmployees": 1, "country": "US"}
    c = cd.load_company_data("AAPL", base)
    assert calls == [] and c.data_sources()["fundamentals"] == cd.SRC_INFO
    assert {layer["layer"]: layer["status"] for layer in c.layers}[cd.SRC_QS] == "not needed"


# --- caching: successes cached, failures not ---------------------------------------------------------------------
def test_failed_layer_is_not_cached_and_retried_after_cooldown(monkeypatch):
    state = {"fail": True, "calls": 0}

    def flaky(ticker, modules=cd.QS_MODULES):
        state["calls"] += 1
        if state["fail"]:
            raise ConnectionError("blocked")
        return QS_SHOP

    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", flaky)
    first = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    assert "trailingPE" not in first.info and state["calls"] == 1
    cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)            # within the cooldown: not re-hit every rerun
    assert state["calls"] == 1
    cd.reset_cooldowns()                                         # cooldown over
    state["fail"] = False
    second = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    assert second.info["trailingPE"] == pytest.approx(94.87931) and state["calls"] == 2  # failure wasn't cached
    cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    assert state["calls"] == 2                                   # the success IS cached


def test_partial_info_is_not_cached(monkeypatch):
    """.info without a quote (blocked) -> chart fallback, not cached: once .info works again it's used."""
    class Blocked(FakeTicker):
        @property
        def info(self):
            return {"trailingPegRatio": None}

    monkeypatch.setattr(yfinance, "Ticker", Blocked)
    monkeypatch.setattr(data, "_chart_json", lambda t, p: {"result": [{"meta": {
        "regularMarketPrice": 1.0, "currency": "USD", "regularMarketTime": 1}, "timestamp": []}]})
    first = data.load_info("AAPL")
    assert first["regularMarketPrice"] == 1.0 and "regularMarketPrice" in first["stocklensChartFields"]
    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    data._info_failed_at.clear()                                 # cooldown over
    assert data.load_info("AAPL")["regularMarketPrice"] == 200.0


# --- Layer 3: statements -------------------------------------------------------------------------------------------
def test_ttm_and_yoy_helpers():
    ends = quarter_ends(5, LAST_Q)
    pts = list(zip(ends, [1, 2, 3, 4, 5]))
    assert cd.ttm(pts)[0] == 2 + 3 + 4 + 5
    assert cd.yoy(pts)[0] == pytest.approx(5 / 1 - 1)
    gap = [p for i, p in enumerate(pts) if i != 3]               # a missing quarter -> no TTM
    assert cd.ttm(gap) == (None, "the last 4 reported quarters aren't consecutive")
    old = list(zip(quarter_ends(4, TODAY - dt.timedelta(days=400)), [1, 2, 3, 4]))
    assert cd.ttm(old)[0] is None and "too old" in cd.ttm(old)[1]
    assert cd.yoy(list(zip(ends, [-1, 2, 3, 4, 5])))[0] is None  # from a loss: % change isn't meaningful
    assert cd.ttm(pts[:3])[1] == "fewer than 4 quarters reported"


def test_compute_fundamentals_from_quarterly_statements():
    ends = quarter_ends(5, LAST_Q)
    series, ccy = cd.parse_timeseries(timeseries_result(STATEMENT_ROWS, ends))
    assert ccy == "USD" and "revenue" in series                  # OperatingRevenue used when TotalRevenue is empty
    v, details, reasons = cd.compute_fundamentals(series, price=200.0, fin_currency="USD", fx=1.0)
    rev = sum(STATEMENT_ROWS["OperatingRevenue"][1:])            # last 4 quarters
    ni = sum(STATEMENT_ROWS["NetIncome"][1:])
    shares = STATEMENT_ROWS["OrdinarySharesNumber"][-1]
    assert v["grossMargins"] == pytest.approx(sum(STATEMENT_ROWS["GrossProfit"][1:]) / rev)
    assert v["profitMargins"] == pytest.approx(ni / rev)
    assert v["returnOnEquity"] == pytest.approx(ni / 12.75e9)
    assert v["revenueGrowth"] == pytest.approx(3.7 / 2.8 - 1)    # latest quarter vs a year earlier
    assert v["earningsGrowth"] == pytest.approx(0.45 / 0.3 - 1)
    assert v["marketCap"] == pytest.approx(200.0 * shares)
    assert v["trailingPE"] == pytest.approx(200.0 / (ni / shares))
    assert v["priceToSalesTrailing12Months"] == pytest.approx(200.0 * shares / rev)
    assert v["priceToBook"] == pytest.approx(200.0 * shares / 12.75e9)
    assert v["debtToEquity"] == pytest.approx(0.188e9 / 12.75e9 * 100)   # .info units: a percentage
    assert v["currentRatio"] == pytest.approx(7.786e9 / 1.602e9)
    assert v["totalDebt"] == 0.188e9 and v["totalCash"] == 4.727e9
    assert "4 quarters to" in details["trailingPE"]
    assert "forwardPE" not in v and "analysts" in reasons["forwardPE"]


def test_price_ratios_need_the_statement_currency():
    ends = quarter_ends(5, LAST_Q)
    series, _ = cd.parse_timeseries(timeseries_result(STATEMENT_ROWS, ends, currency=None))
    v, _, reasons = cd.compute_fundamentals(series, price=200.0, fin_currency=None, fx=None)
    assert "grossMargins" in v and "debtToEquity" in v           # pure statement ratios are fine
    for key in ("trailingPE", "priceToSalesTrailing12Months", "priceToBook"):
        assert key not in v and "currency" in reasons[key]       # never assume the listing currency
    assert "financialCurrency" not in v


def test_loss_making_company_has_no_pe():
    ends = quarter_ends(5, LAST_Q)
    rows = {**STATEMENT_ROWS, "NetIncome": [-1e9] * 5}
    series, _ = cd.parse_timeseries(timeseries_result(rows, ends))
    v, _, reasons = cd.compute_fundamentals(series, price=10.0, fin_currency="USD", fx=1.0)
    assert "trailingPE" not in v and "zero or negative" in reasons["trailingPE"]
    assert v["profitMargins"] < 0


def test_quote_summary_and_info_empty_then_statements_fill_with_fx(monkeypatch):
    """SHOP.TO on a blocked host: quoteSummary fails, the timeseries endpoint works (USD statements, CAD price)."""
    ends = quarter_ends(5, LAST_Q)
    monkeypatch.setattr(cd, "_yahoo_timeseries_json", lambda *a: timeseries_result(STATEMENT_ROWS, ends))
    monkeypatch.setattr(data, "_chart_json", fake_fx({"USDCAD=X": 1.4}))
    c = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    ni = sum(STATEMENT_ROWS["NetIncome"][1:])
    shares = STATEMENT_ROWS["OrdinarySharesNumber"][-1]
    assert c.info["financialCurrency"] == "USD" and c.source("financialCurrency") == cd.SRC_STATEMENTS
    assert c.info["trailingPE"] == pytest.approx(220.12 / (ni / shares * 1.4))   # converted to CAD
    assert "converted from USD at 1.4000" in c.details["trailingPE"]
    assert c.info["marketCap"] == pytest.approx(220.12 * shares)                 # in CAD (the price currency)
    assert c.source("trailingPE") == cd.SRC_STATEMENTS
    assert c.source_note("grossMargins").startswith("Source: computed from Yahoo statements (gross profit")
    summary = c.data_sources()["fundamentals"]
    assert summary.startswith(f"{cd.SRC_STATEMENTS} (13)") and "missing (1)" in summary   # forward P/E only
    assert c.reasons["forwardPE"].startswith("needs analysts' earnings estimates")


def test_yfinance_statements_fallback_when_timeseries_is_blocked(monkeypatch):
    ends = quarter_ends(5, LAST_Q)
    cols = [pd.Timestamp(e) for e in reversed(ends)]             # yfinance: newest column first
    income = pd.DataFrame({c: {r: STATEMENT_ROWS[r][4 - i] for r in ("OperatingRevenue", "NetIncome", "GrossProfit",
                                                                       "OperatingIncome")}
                           for i, c in enumerate(cols)})
    balance = pd.DataFrame({c: {r: STATEMENT_ROWS[r][4 - i] for r in ("StockholdersEquity", "TotalDebt",
                                                                        "CurrentAssets", "CurrentLiabilities")}
                            for i, c in enumerate(cols)})

    class WithStatements(FakeTicker):
        def get_income_stmt(self, freq="yearly"):
            return income

        def get_balance_sheet(self, freq="yearly"):
            return balance

        @property
        def fast_info(self):
            return {"shares": 1.29e9}

    monkeypatch.setattr(yfinance, "Ticker", WithStatements)
    c = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    status = {layer["layer"]: layer["status"] for layer in c.layers}[cd.SRC_STATEMENTS]
    assert "Yahoo timeseries: failed" in status and "yfinance statements: ok" in status
    assert c.info["grossMargins"] == pytest.approx(sum(STATEMENT_ROWS["GrossProfit"][1:]) /
                                                   sum(STATEMENT_ROWS["OperatingRevenue"][1:]))
    assert c.info["marketCap"] == pytest.approx(220.12 * 1.29e9)              # shares from fast_info
    # yfinance doesn't say which currency its statements are in: no guessing
    assert "financialCurrency" not in c.info and "trailingPE" not in c.info
    assert "currency" in c.reasons["trailingPE"]
    assert c.source("totalCash") == cd.MISSING                    # no cash row in this fake balance sheet


# --- Layer 3b: price history ------------------------------------------------------------------------------------
def test_dividend_yield_and_beta_from_price_history():
    today = dt.date(2026, 12, 1)
    divs = [(dt.date(2025, 11, 1), 9.0), (dt.date(2026, 2, 1), 0.25), (dt.date(2026, 5, 1), 0.25),
            (dt.date(2026, 8, 1), 0.25), (dt.date(2026, 11, 1), 0.25)]
    assert cd.dividend_yield_pct(divs, 200.0, today) == pytest.approx(0.5)   # 1.00 / 200 = 0.5 %
    assert cd.dividend_yield_pct([], 200.0, today) == 0.0

    idx = pd.date_range("2024-12-06", periods=104, freq="W-FRI")
    rng = pd.Series(range(104), index=idx)
    bench = 100 * (1 + 0.01 * ((rng % 5) - 2)).cumprod()
    stock = 100 * (1 + 2 * bench.pct_change().fillna(0)).cumprod()           # moves exactly 2x the index
    assert cd.beta_from_closes(stock, bench) == pytest.approx(2.0, abs=1e-6)
    assert cd.beta_from_closes(stock.iloc[:20], bench.iloc[:20]) is None     # < 52 weeks


def test_dividend_and_beta_layer_fill_missing_key_stats(monkeypatch):
    idx = pd.date_range(end=pd.Timestamp(TODAY), periods=104, freq="W-FRI")
    rng = pd.Series(range(104), index=idx)
    bench = 100 * (1 + 0.01 * ((rng % 5) - 2)).cumprod()
    stock = 100 * (1 + 1.5 * bench.pct_change().fillna(0)).cumprod()
    paid = int(pd.Timestamp(TODAY - dt.timedelta(days=30)).timestamp())

    def chart(ticker, params):
        s = {"AAPL": stock, "^GSPC": bench}.get(ticker)
        if s is None or params.get("interval") != "1wk":
            return {"result": None, "error": {"code": "Not Found"}}
        return {"result": [{"meta": {}, "timestamp": [int(t.timestamp()) for t in s.index],
                            "indicators": {"quote": [{"close": list(s.values)}]},
                            "events": {"dividends": {str(paid): {"amount": 1.0, "date": paid}}
                                       if ticker == "AAPL" else {}}}]}

    monkeypatch.setattr(data, "_chart_json", chart)
    base = {k: v for k, v in FAKE_INFO["AAPL"].items() if k not in ("dividendYield", "beta")}
    c = cd.load_company_data("AAPL", base, benchmark_symbol="^GSPC")
    assert c.info["dividendYield"] == pytest.approx(0.5)          # 1.00 / 200
    assert c.info["beta"] == pytest.approx(1.5, abs=1e-3)
    assert c.source("beta") == cd.SRC_PRICES and "weekly returns vs ^GSPC" in c.details["beta"]
    assert c.data_sources()["key_stats"] == f"{cd.SRC_INFO} (2), {cd.SRC_PRICES} (2)"


# --- Layer 4: SEC EDGAR ------------------------------------------------------------------------------------------
def test_sec_symbol_mapping_is_conservative():
    assert cd.sec_symbol("AAPL", None) == "AAPL" and cd.sec_symbol("BRK-B", None) == "BRK-B"
    assert cd.sec_symbol("SHOP.TO", "Nasdaq 100;US-listed Canadian") == "SHOP"
    assert cd.sec_symbol("T.TO", "S&P 500;S&P 100") is None        # T.TO is Telus, T is AT&T
    assert cd.sec_symbol("T.TO", None) is None and cd.sec_symbol("^GSPC", None) is None


def test_parse_sec_companyfacts_quarters_ttm_and_balance_sheet():
    fy_end = LAST_Q
    series, ccy, extra = cd.parse_sec_facts(sec_companyfacts(fy_end))
    assert ccy == "USD" and extra["name"] == "Apple Inc."
    rev = dict(series["revenue"])
    assert rev[fy_end] == pytest.approx(130e9)                     # Q4 derived: FY - 9 months year-to-date
    assert len(series["revenue"]) == 8                             # 2 fiscal years of quarters
    assert 999e9 not in rev.values()                               # the older filing's value lost to the newer one
    assert cd.ttm(series["revenue"])[0] == pytest.approx(sum(REV_CUR) * 1e9)
    assert cd.yoy(series["revenue"])[0] == pytest.approx(REV_CUR[3] / REV_PREV[3] - 1)
    assert cd.yoy(series["net_income"])[0] == pytest.approx(NI_CUR[3] / NI_PREV[3] - 1)
    assert dict(series["cash"])[fy_end] == pytest.approx(50e9)     # cash + marketable securities, same date
    assert dict(series["total_debt"])[fy_end] == pytest.approx(95e9)   # long-term debt + commercial paper
    assert series["shares"][-1][1] == pytest.approx(15e9)          # two share classes in one filing, summed


def test_statements_empty_then_sec_fills_fundamentals(monkeypatch):
    facts = sec_companyfacts(LAST_Q)
    urls = []

    def sec(url):
        urls.append(url)
        if url.endswith("company_tickers.json"):
            return SEC_TICKERS
        if "companyfacts/CIK0000320193.json" in url:
            return facts
        if "submissions/CIK0000320193.json" in url:
            return SEC_SUBMISSIONS
        raise RuntimeError("SEC HTTP 404")

    monkeypatch.setattr(cd, "_sec_json", sec)
    c = cd.load_company_data("AAPL", CHART_ONLY_AAPL)              # .info, quoteSummary and statements all fail
    ttm_ni = sum(NI_CUR) * 1e9
    assert c.info["trailingPE"] == pytest.approx(200.0 / (ttm_ni / 15e9))
    assert c.info["priceToSalesTrailing12Months"] == pytest.approx(200.0 * 15e9 / (sum(REV_CUR) * 1e9))
    assert c.info["priceToBook"] == pytest.approx(200.0 * 15e9 / 80e9)
    assert c.info["grossMargins"] == pytest.approx((45 + 50 + 54 + 59) / sum(REV_CUR))
    assert c.info["debtToEquity"] == pytest.approx(95 / 80 * 100)
    assert c.info["currentRatio"] == pytest.approx(150 / 125)
    assert c.info["financialCurrency"] == "USD" and c.source("trailingPE") == cd.SRC_SEC
    assert c.source_note("trailingPE").startswith("Source: computed from SEC filings")
    assert c.info["industry"] == "Electronic Computers" and c.source("industry") == cd.SRC_SEC_SIC
    assert all("User-Agent" not in u for u in urls) and any("companyfacts" in u for u in urls)
    layers = {layer["layer"]: layer["status"] for layer in c.layers}
    assert layers["SEC EDGAR"] == "ok" and layers[cd.SRC_QS].startswith("failed")


def test_sec_uses_the_project_user_agent(monkeypatch):
    seen = {}

    class Resp:
        status_code = 200

        def json(self):
            return {"ok": True}

    def get(url, headers=None, timeout=None):
        seen.update(headers or {})
        return Resp()

    import curl_cffi.requests as cr
    monkeypatch.setattr(cr, "get", get)
    assert cd._sec_http_json("https://data.sec.gov/x") == {"ok": True}      # the real function (not the offline stub)
    assert seen["User-Agent"] == "StockLens student project jordanmaragliano-coder@users.noreply.github.com"


def test_tsx_listing_not_on_us_list_never_uses_sec(monkeypatch):
    calls = []
    monkeypatch.setattr(cd, "_sec_json", lambda url: calls.append(url) or SEC_TICKERS)
    c = cd.load_company_data("T.TO", {**CHART_ONLY_SHOP, "longName": "Telus"}, base_groups="S&P 500")
    assert calls == [] and "not a US SEC filer" in {l["layer"]: l["status"] for l in c.layers}["SEC EDGAR"]


# --- ETFs and crypto: not applicable --------------------------------------------------------------------------------
def test_quote_type_from_any_source():
    assert cd.detect_quote_type(None, "ETF") == "ETF"
    assert cd.detect_quote_type("", None, groups="Crypto") == "CRYPTOCURRENCY"
    assert cd.detect_quote_type(None, None, groups="S&P 500;ETF") == "ETF"
    assert cd.detect_quote_type(None, None, groups="S&P 500") == ""


def test_etf_gets_fund_stats_and_skips_company_layers(monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"SPY": QS_SPY}))
    c = cd.load_company_data("SPY", {"currency": "USD", "regularMarketPrice": 600.0, "stocklensChartFields": []},
                             universe_groups="ETF")
    assert c.quote_type == "ETF" and not c.is_company
    assert c.info["netExpenseRatio"] == pytest.approx(0.0945) and c.info["trailingPE"] == pytest.approx(21.99, 0.01)
    layers = {l["layer"]: l["status"] for l in c.layers}
    assert layers[cd.SRC_STATEMENTS] == "not applicable" and layers["SEC EDGAR"] == "not applicable"
    assert set(c.data_sources()) == {"fund_stats"}
    rows = {r["label"]: r["value"] for r in f.type_rows(c, "USD")}
    assert rows["Expense ratio"] == "0.09%" and rows["Yield"] == "1.03%" and rows["Total assets (USD)"] == "784B"
    p = f.type_payload(c, "USD")
    assert p["total_assets"] == "784B USD" and p["expense_ratio_pct"] == 0.09 and p["yield_pct"] == 1.03


def test_crypto_stats_and_payload_know_the_type(monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"BTC-USD": QS_BTC}))
    c = cd.load_company_data("BTC-USD", {"currency": "USD", "regularMarketPrice": 90000.0,
                                         "stocklensChartFields": []}, universe_groups="Crypto")
    assert c.quote_type == "CRYPTOCURRENCY"
    p = ai.build_payload(ticker="BTC-USD", name="Bitcoin USD", currency="USD", exchange="CCC", price=90000.0,
                         prev_close=89000.0, change_pct=1.1, info=c.info, metrics={}, news=[], next_earnings=None,
                         as_of="2026-12-09", company=c)
    assert p["security_type"] == "CRYPTOCURRENCY"
    assert "trailing_pe_ratio" not in p["key_stats"] and "dividend_yield_pct" not in p["key_stats"]
    assert p["fundamentals"] == {"not_applicable": "Company fundamentals don't apply to a cryptocurrency."}
    assert p["analyst_views"] is None
    assert p["type_specific_stats"]["market_cap"] == "983B USD"
    assert p["type_specific_stats"]["circulating_supply_coins"] == 20119924
    assert p["data_sources"]["crypto_stats"] == cd.SRC_QS
    assert "Never write that they are \"not available\"" in ai.system_prompt("Beginner")


# --- money strings and currency labelling ---------------------------------------------------------------------------
@pytest.mark.parametrize("value, ccy, expected", [
    (94_478_999_552, "USD", "94.5B USD"), (188_000_000, "CAD", "188M CAD"), (5_119_251_841_024, "USD", "5.12T USD"),
    (188_000_000, None, "188M (currency not reported)"), (None, "USD", None), (float("nan"), "USD", None),
])
def test_money_str(value, ccy, expected):
    assert f.money_str(value, ccy) == expected


def test_payload_money_strings_and_data_sources(monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"SHOP.TO": QS_SHOP}))
    c = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)
    p = ai.build_payload(ticker="SHOP.TO", name="Shopify Inc.", currency="CAD", exchange="Toronto", price=220.12,
                         prev_close=215.0, change_pct=2.4, info=c.info, metrics={}, news=[], next_earnings=None,
                         as_of="2026-12-09", company=c)
    assert p["key_stats"]["market_cap"] == "283B CAD"             # market cap: quote currency
    assert p["fundamentals"]["balance_sheet"]["total_debt"] == "188M USD"     # statements: financial currency
    assert p["fundamentals"]["balance_sheet"]["total_cash"] == "4.73B USD"
    assert p["fundamentals"]["currency_of_money_values"] == "USD"
    assert p["data_sources"]["fundamentals"] == cd.SRC_QS and p["data_sources"]["key_stats"] == cd.SRC_QS
    assert p["fundamentals"]["computed_values"] == {}            # all Yahoo figures, nothing computed


def test_display_rows_currency_and_source_notes(monkeypatch):
    ends = quarter_ends(5, LAST_Q)
    monkeypatch.setattr(cd, "_yahoo_timeseries_json", lambda *a: timeseries_result(STATEMENT_ROWS, ends, None))
    c = cd.load_company_data("SHOP.TO", CHART_ONLY_SHOP)           # statements without a currency code
    rows = {r["label"]: r for rows in f.display_rows(c.info, c.financial_currency, c).values() for r in rows}
    assert "Total debt" in rows and "Total debt (CAD)" not in rows   # never borrow the quote currency
    assert "Currency not reported." in rows["Total debt"]["meaning"]
    assert rows["Gross margin"]["source"].startswith("Source: computed from Yahoo statements")
    assert rows["P/E (trailing)"]["missing"] and "currency" in rows["P/E (trailing)"]["reason"]


# --- the page ------------------------------------------------------------------------------------------------------
def test_page_shows_quote_summary_values_and_data_sources_when_info_is_blocked(no_key, monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"SHOP.TO": QS_SHOP}))
    at = run_app("SHOP.TO")                                        # the fake .info for SHOP.TO has no fundamentals
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total debt (USD)"] == "188M" and metrics["Gross margin"] == "47.49%"
    assert metrics["P/E (forward)"] == "63.61x"
    captions = " ".join(values(at.caption))
    # trailing P/E came from the (fake) .info, the other 13 fundamentals from the direct quoteSummary call
    assert f"Fundamentals: {cd.SRC_QS} (13), {cd.SRC_INFO} (1)" in captions
    assert "Data sources" in captions and "Layers tried, in order" in captions
    assert "reports its financial statements in USD" in captions


def test_page_crypto_overview_and_fundamentals_not_applicable(no_key, monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"BTC-USD": QS_BTC}))
    at = run_app("BTC-USD")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["P/E"] == "n/a for a cryptocurrency" and metrics["Beta"] == "n/a for a cryptocurrency"
    assert metrics["Circulating supply"] == "20.1M" and metrics["Max supply"] == "21.0M"
    assert "P/E (trailing)" not in metrics and "Gross margin" not in metrics           # no nonsense cards
    assert any("Fundamentals don't apply to a cryptocurrency" in i for i in values(at.info))
    flags = " ".join(values(at.success) + values(at.warning) + values(at.info))
    assert "Upcoming earnings" not in flags                                             # no "no data" earnings flag


def test_page_etf_fund_facts(no_key, monkeypatch):
    monkeypatch.setattr(cd, "_yahoo_quote_summary_json", fake_qs({"SPY": QS_SPY}))
    at = run_app("SPY")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Expense ratio"] == "0.09%" and metrics["P/E of holdings"] == "27.50x"   # .info P/E wins
    assert metrics["Next earnings"] == "n/a for an ETF"
    assert any("Fundamentals don't apply to an ETF" in i for i in values(at.info))
