"""Headless tests of the full Streamlit page (streamlit.testing.AppTest) with fake yfinance + fake Claude."""

import json
import re

import pytest
import yfinance
from streamlit.testing.v1 import AppTest

import ai
from conftest import APP_PATH, BrokenTicker


def run_app(ticker="AAPL"):
    """Open the app on a stock page (ticker=None -> Home)."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    if ticker:
        at.session_state["ticker"] = ticker
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def switch_ticker(at, ticker):
    at.session_state["ticker"] = ticker
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def values(elems):
    return [e.value for e in elems]


def all_text(at):
    return " ".join(values(at.markdown) + values(at.warning) + values(at.success) + values(at.info) + values(at.error))


def chat_texts(at):
    return [(m.name, " ".join(md.value for md in m.markdown)) for m in at.chat_message]


# --- dashboard basics ---------------------------------------------------------
def test_dashboard_renders(no_key):
    at = run_app()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Latest price"] == "200.00 USD"
    assert metrics["Market cap"] == "3.00T USD"
    assert metrics["Dividend yield"] == "0.45%"
    assert at.sidebar.radio[0].options == ["Beginner", "Intermediate", "Advanced"]
    assert [t.label for t in at.tabs] == ["Overview", "Fundamentals", "Performance", "News", "AI Research",
                                          "Ask StockLens"]
    assert any("Not financial advice" in i for i in values(at.info))       # neutral style now
    assert not any("Not financial advice" in w for w in values(at.warning))
    assert "Current price" not in metrics


def test_data_as_of_stamp(no_key):
    at = run_app()
    captions = " ".join(c.value for c in at.caption)
    assert "Data as of Dec 09, 2026 4:00 PM EST (Yahoo Finance)" in captions
    assert "delayed ~15 min" in captions
    at = run_app("SHOP.TO")
    assert "4:00 PM EST" in " ".join(c.value for c in at.caption)          # America/Toronto


def test_data_as_of_falls_back_to_last_close(no_key, monkeypatch):
    import conftest
    info = {k: v for k, v in conftest.FAKE_INFO["AAPL"].items() if k != "regularMarketTime"}
    monkeypatch.setitem(conftest.FAKE_INFO, "AAPL", info)
    at = run_app()
    assert "(last close)" in " ".join(c.value for c in at.caption)


def test_tsx_ticker_in_cad(no_key):
    at = run_app("SHOP.TO")
    assert {m.label: m.value for m in at.metric}["Latest price"] == "100.00 CAD"


def test_bad_ticker_shows_error(no_key):
    at = run_app("ZZZZNOTREAL")
    assert any("No data found" in e for e in values(at.error))
    assert not at.metric and not at.tabs


def test_yfinance_failure_shows_warning(no_key, monkeypatch):
    import data

    def blocked(ticker, params):
        raise data.DataUnavailable("blocked")

    monkeypatch.setattr(yfinance, "Ticker", BrokenTicker)
    monkeypatch.setattr(data, "_chart_json", blocked)
    at = run_app()
    assert any("Couldn't load market data right now" in w for w in values(at.warning))
    assert not at.metric and not at.tabs


# --- risk flags + headlines ---------------------------------------------------
def test_risk_flags_ok_case_has_no_yellow_flags(no_key):
    at = run_app()
    ok = " ".join(values(at.success))
    for name in ["Upcoming earnings", "Volatility", "Beta", "Drawdown"]:
        assert name in ok
    # fresh news exists, but news is not a risk, and the disclaimer is neutral: no yellow boxes at all
    assert values(at.warning) == []


def test_risk_flags_warning_case(no_key):
    at = run_app("SHOP.TO")
    warn = " ".join(values(at.warning))
    assert "Upcoming earnings" in warn and "5 days away" in warn
    assert "Beta is 2.70" in warn
    assert "37.5% below its 52-week high" in warn
    assert "news" not in warn.lower()


def test_headlines_filtered_and_informational(no_key):
    at = run_app()
    info = " ".join(values(at.info))
    assert "3 recent headline(s) about Apple" in info and "filtered from 5" in info
    text = all_text(at)
    assert "[Apple headline costs \\$5 and \\$6](https://example.com/a1)" in text   # link + $ escaped
    assert "https://example.com/a2" in text and "https://example.com/a3" in text
    assert "HSBC Sees Major" not in text and "Meta Faces" not in text               # noise removed
    assert "a1-dup" not in text                                                    # duplicate removed


def test_headlines_general_fallback_labelled(no_key):
    at = run_app("SHOP.TO")
    info = " ".join(values(at.info))
    assert "General market news" in info and "may not be about this company" in info
    text = all_text(at)
    assert "Cathie Wood makes a surprising shift" in text                           # shown, not hidden
    assert "Bitcoin developers" not in text                                        # only the top 3


def test_no_headlines_at_all(no_key, monkeypatch):
    import conftest
    monkeypatch.setitem(conftest.FAKE_NEWS, "AAPL", [])
    at = run_app()
    assert any("No recent headlines found" in i for i in values(at.info))


# --- no API key -------------------------------------------------------------------
def test_no_key_friendly_messages_and_no_crash(no_key, fake_claude):
    at = run_app()
    info = " ".join(values(at.info))
    assert "Add your Anthropic API key to enable AI summaries" in info
    assert "Add your Anthropic API key to use the chat assistant" in info
    assert not [b for b in at.button if "Generate" in b.label]
    assert at.chat_input[0].disabled
    assert fake_claude.calls == []


# --- AI summary -------------------------------------------------------------------
def test_summary_button_gated_and_cached(with_key):
    at = run_app()
    assert with_key.calls == []                                 # nothing on page load
    gen = lambda: next(b for b in at.button if "Generate" in b.label)  # noqa: E731
    gen().click().run()
    assert len(with_key.calls) == 1
    call = with_key.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert "complete beginner" in call["system"]
    msg = call["messages"][0]["content"]
    assert msg.startswith("<data>")
    # the AI gets exactly the filtered headlines, nothing else
    assert '"news_scope": "company"' in msg
    assert "Apple headline costs" in msg and "Insiders trim stakes" in msg and "Why AAPL slipped" in msg
    assert "HSBC Sees Major" not in msg and "Meta Faces" not in msg
    payload = json.loads(msg[len("<data>"):msg.index("</data>")])
    assert payload["price_performance_past_year"]["return_1y_pct"] is not None      # 1y return fixed
    assert payload["price"]["currency"] == "USD" and payload["price"]["quote_time"].endswith("PM EST")
    assert [f["name"] for f in payload["risk_flags"]] == ["Upcoming earnings", "Volatility (1y)", "Beta",
                                                          "Drawdown from 52-week high"]
    assert "Price is \\$200 and costs \\$5" in all_text(at)
    at.run()
    gen().click().run()
    assert len(with_key.calls) == 1                             # rerun + same click served from cache
    at.sidebar.radio[0].set_value("Advanced").run()
    gen().click().run()
    assert len(with_key.calls) == 2 and "experienced investor" in with_key.calls[1]["system"]


def test_summary_general_news_labelled_for_ai(with_key):
    at = run_app("SHOP.TO")
    next(b for b in at.button if "Generate" in b.label).click().run()
    msg = with_key.calls[0]["messages"][0]["content"]
    assert '"news_scope": "general_market"' in msg
    assert "may not be about this company" in msg
    assert "Cathie Wood makes a surprising shift" in msg and "Bitcoin developers" not in msg


def test_chat_gets_same_filtered_headlines(with_key):
    at = run_app()
    at.chat_input[0].set_value("Any news?").run()
    system = with_key.calls[-1]["system"]
    assert '"news_scope": "company"' in system and "Apple headline costs" in system and "HSBC Sees Major" not in system


def test_billing_error_message(with_key):
    with_key.mode = "credit"
    at = run_app()
    next(b for b in at.button if "Generate" in b.label).click().run()
    err = " ".join(values(at.error))
    assert "Billing problem" in err and "out of API credits" in err and "Try again later" not in err


def test_summary_error_friendly(with_key):
    with_key.mode = "auth"
    at = run_app()
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception
    assert any("API key was rejected" in e for e in values(at.error))
    assert len(at.metric) >= 8                                  # rest of the page still there


# --- chat --------------------------------------------------------------------------
def test_chat_answers_with_data_in_system_prompt(with_key):
    at = run_app()
    with_key.reply = "Beta is 1.1, which means..."
    at.chat_input[0].set_value("What does beta mean?").run()
    assert chat_texts(at) == [("user", "What does beta mean?"), ("assistant", "Beta is 1.1, which means...")]
    call = with_key.calls[-1]
    assert call["messages"] == [{"role": "user", "content": "What does beta mean?"}]
    assert '"ticker": "AAPL"' in call["system"] and "complete beginner" in call["system"]
    assert "Never give buy, sell, or hold" in call["system"]


@pytest.mark.parametrize("q", ["Should I buy AAPL?", "will it go up next month?", "what's the price target"])
def test_chat_advice_refused_without_api_call(with_key, q):
    at = run_app()
    at.chat_input[0].set_value(q).run()
    assert with_key.calls == []
    role, text = chat_texts(at)[-1]
    assert role == "assistant" and "can't give buy, sell, or hold" in text and "AAPL" in text


def test_chat_history_trimmed_and_sent(with_key):
    at = run_app()
    for i in range(7):
        at.chat_input[0].set_value(f"question {i}").run()
    assert len(at.session_state["chat_messages"]) == 14
    last = with_key.calls[-1]["messages"]
    assert len(last) <= ai.CHAT_HISTORY_LIMIT and last[0]["role"] == "user"
    assert last[-1] == {"role": "user", "content": "question 6"}
    assert {"role": "user", "content": "question 0"} not in last   # old turns dropped


def test_chat_resets_when_ticker_changes(with_key):
    at = run_app()
    at.chat_input[0].set_value("What is P/E?").run()
    assert len(at.session_state["chat_messages"]) == 2
    switch_ticker(at, "SHOP.TO")
    assert at.session_state["chat_messages"] == []
    assert not at.chat_message
    at.chat_input[0].set_value("What is P/E?").run()
    assert '"ticker": "SHOP.TO"' in with_key.calls[-1]["system"]


def test_chat_level_follows_sidebar(with_key):
    at = run_app()
    at.sidebar.radio[0].set_value("Intermediate").run()
    at.chat_input[0].set_value("Explain the valuation").run()
    assert "knows the basics" in with_key.calls[-1]["system"]


def test_chat_api_error_friendly_and_history_clean(with_key):
    with_key.mode = "conn"
    at = run_app()
    at.chat_input[0].set_value("What is P/E?").run()
    assert any("Couldn't reach" in e for e in values(at.error))
    assert at.session_state["chat_messages"] == []              # unanswered question removed


def test_clear_chat_button(with_key):
    at = run_app()
    at.chat_input[0].set_value("What is P/E?").run()
    next(b for b in at.button if b.label == "Clear chat").click().run()
    assert at.session_state["chat_messages"] == []


# --- Home / Discover ------------------------------------------------------------------
def labels(at):
    return [b.label for b in at.button]


def test_home_is_default_with_snapshot_movers_and_browse(no_key):
    at = run_app(None)
    assert "Discover" in [t.value for t in at.title]
    metrics = {m.label: m.value for m in at.metric}
    for label in ["S&P 500", "Nasdaq", "Dow Jones", "S&P/TSX", "Bitcoin"]:
        assert label in metrics and metrics[label] != "N/A"
    assert metrics["Bitcoin"] == "90,000.00"
    assert "Latest price" not in metrics and not at.chat_input           # no stock page
    assert at.radio(key="movers_index").options == ["S&P 500", "Nasdaq 100", "TSX 60"]
    assert any("S&P 100" in c.value for c in at.caption)                  # subset is disclosed in the UI
    tab_labels = [t.label for t in at.tabs]
    for group in ["US large caps", "Canada (TSX)", "Tech", "ETFs", "Crypto"]:
        assert group in tab_labels
    assert any("BTC-USD" in b for b in labels(at)) and any("XIU.TO" in b for b in labels(at))
    assert at.sidebar.button[0].disabled                                  # already home


def movers_loaded(at):
    m = next(re.search(r"Loaded (\d+) of (\d+) stocks", c.value) for c in at.caption if "Loaded" in c.value)
    return int(m.group(1)), int(m.group(2))


def test_home_movers_from_fake_prices(no_key):
    at = run_app(None)
    gainers = [b for b in labels(at) if b.startswith("**NVDA**")]
    losers = [b for b in labels(at) if b.startswith("**TSLA**")]
    assert gainers or losers                                              # fake members loaded
    loaded = movers_loaded(at)
    assert loaded[0] == 6 and 98 <= loaded[1] <= 104                     # partial load (S&P 100): AAPL MSFT NVDA AMZN TSLA JPM
    at.radio(key="movers_index").set_value("TSX 60").run()
    assert not at.exception
    assert any(b.startswith("**RY.TO**") or b.startswith("**TD.TO**") for b in labels(at))


def test_home_movers_full_sp500_toggle(no_key):
    at = run_app(None)
    at.toggle(key="movers_full").set_value(True).run()
    assert not at.exception
    assert movers_loaded(at)[1] > 490                                     # whole S&P 500 requested


def test_home_blocked_shows_friendly_messages(no_key, monkeypatch):
    import data
    import pandas as pd

    def blocked(ticker, params):
        raise data.DataUnavailable("blocked")

    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(yfinance, "Ticker", BrokenTicker)                 # batch fetches go through Ticker.history
    monkeypatch.setattr(data, "_chart_json", blocked)
    at = run_app(None)
    info = " ".join(values(at.info))
    assert "market snapshot is unavailable right now" in info
    assert "Couldn't load this week's movers right now" in info
    assert not at.error and any("AAPL" in b for b in labels(at))         # browse + search still work


def test_click_browse_button_opens_stock(no_key):
    at = run_app(None)
    at.button(key="browse_US large caps_AAPL").click().run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Latest price"] == "200.00 USD"
    assert at.query_params["ticker"] == ["AAPL"] or at.query_params["ticker"] == "AAPL"
    at.sidebar.button[0].click().run()                                    # Home button
    assert at.session_state["ticker"] is None and "Discover" in [t.value for t in at.title]


def test_deep_link_query_param_opens_stock(no_key):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.query_params["ticker"] = "shop.to"
    at.run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Latest price"] == "100.00 CAD"


# --- search ---------------------------------------------------------------------------------
def search(at, text):
    at.text_input(key="search_query").set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return [b for b in at.button if b.key and b.key.startswith("search_")]


@pytest.mark.parametrize("page", [None, "SHOP.TO"])
def test_search_by_company_name_from_both_pages(no_key, page):
    at = run_app(page)
    results = search(at, "apple")
    assert [b.key for b in results] == ["search_AAPL"]
    results[0].click().run()
    assert {m.label: m.value for m in at.metric}["Latest price"] == "200.00 USD"
    assert at.text_input(key="search_query").value == ""                  # box cleared after picking


def test_search_suggests_both_listings(no_key):
    at = run_app(None)
    assert {b.key for b in search(at, "shopify")} >= {"search_SHOP", "search_SHOP.TO"}
    assert {b.key for b in search(at, "royal bank")} >= {"search_RY", "search_RY.TO"}


def test_search_yahoo_fallback_and_no_match(no_key, monkeypatch):
    import conftest
    monkeypatch.setitem(conftest.FAKE_SEARCH, "lightspeed", [
        {"symbol": "LSPD.TO", "longname": "Lightspeed Commerce Inc.", "quoteType": "EQUITY", "exchDisp": "Toronto"}])
    at = run_app(None)
    assert [b.key for b in search(at, "lightspeed")] == ["search_LSPD.TO"]
    assert any("Yahoo Finance search" in c.value for c in at.caption)
    search(at, "no such company anywhere")
    assert any("No matches" in i for i in values(at.info))


def test_search_raw_ticker_and_yahoo_failure_do_not_crash(no_key):
    at = run_app(None)
    results = search(at, "boom")                                          # FakeSearch raises for "boom"
    assert [b.key for b in results] == ["search_raw"]
    results[0].click().run()
    assert at.session_state["ticker"] == "BOOM"
    assert any("No data found for **BOOM**" in e for e in values(at.error))


# --- stock tabs --------------------------------------------------------------------------
def test_fundamentals_tab_values_meanings_and_analysts(no_key):
    at = run_app()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["P/E (forward)"] == "27.00x"
    assert metrics["Gross margin"] == "46.20%"
    assert metrics["Debt / Equity"] == "1.50x"
    assert metrics["Total debt (USD)"] == "100B"                          # short value, currency in the label
    assert metrics["Mean price target (USD)"] == "230.00" and metrics["Analysts with price targets"] == "40"
    assert not any(m.label.startswith("Target range") for m in at.metric)  # two-line card instead of a metric
    assert any("Target range (USD)" in v and "**Low** 180.00" in v and "**High** 280.00" in v
               for v in values(at.markdown))
    captions = " ".join(c.value for c in at.caption)
    assert "Price ÷ the last 12 months of earnings per share" in captions
    assert "40 ratings: Strong buy: 10" in captions and "none of this is advice" in captions
    assert "The counts differ" not in captions                            # 40 targets, 40 ratings: same count


def test_fundamentals_tab_missing_values_show_na(no_key):
    at = run_app("SHOP.TO")                                               # fake has no fundamentals
    metrics = {m.label: m.value for m in at.metric}
    for label in ["P/E (forward)", "Gross margin", "Revenue growth (YoY)", "Debt / Equity", "Total cash"]:
        assert metrics[label] == "N/A"
    assert "Total cash (CAD)" not in metrics            # statement currency unknown: never assume the quote's CAD
    captions = " ".join(c.value for c in at.caption)
    assert "Not available: not reported by any source" in captions
    assert "currency of this company's financial statements isn't reported" in captions
    assert any("No analyst coverage data" in i for i in values(at.info))


def test_performance_tab_vs_index(no_key):
    at = run_app()
    table = at.dataframe[-1].value
    assert list(table.columns) == ["AAPL", "S&P 500", "Difference"]
    assert list(table.index) == ["1W", "1M", "YTD", "1Y"]
    assert all(v != "N/A" for v in table["S&P 500"])
    at = run_app("SHOP.TO")
    assert list(at.dataframe[-1].value.columns) == ["SHOP.TO", "S&P/TSX Composite", "Difference"]


def test_performance_tab_benchmark_unavailable(no_key, monkeypatch):
    import conftest
    monkeypatch.delitem(conftest.FAKE_PRICES, "^GSPC")
    at = run_app()
    assert any("Couldn't load S&P 500 data right now" in i for i in values(at.info))
    assert all(v == "N/A" for v in at.dataframe[-1].value["S&P 500"])


def test_summary_payload_has_new_fields(with_key):
    at = run_app()
    next(b for b in at.button if "Generate" in b.label).click().run()
    call = with_key.calls[0]
    assert call["max_tokens"] == ai.SUMMARY_MAX_TOKENS
    assert "**What the company does**" in call["system"] and "**Bear points**" in call["system"]
    msg = call["messages"][0]["content"]
    payload = json.loads(msg[len("<data>"):msg.index("</data>")])
    assert payload["performance_vs_benchmark"]["benchmark"] == "S&P 500"
    assert payload["performance_vs_benchmark"]["periods"][0]["benchmark_return_pct"] is not None
    assert payload["fundamentals"]["valuation"]["forward_pe_ratio"] == 27.0
    assert payload["benchmark_valuation"]["benchmark_trailing_pe_ratio"] == 27.5
    assert payload["analyst_views"]["rating_breakdown_latest_month"]["counts"]["strongBuy"] == 10
    assert payload["analyst_views"]["price_targets_and_consensus"]["number_of_analysts_with_price_targets"] == 40
    assert payload["company_profile"]["industry"] == "Consumer Electronics"


def test_analyst_counts_from_different_sources_labelled(no_key, monkeypatch):
    import conftest
    import pandas as pd
    info = {**conftest.FAKE_INFO["SHOP.TO"], "numberOfAnalystOpinions": 3, "targetMeanPrice": 226.26,
            "recommendationKey": "buy"}
    monkeypatch.setitem(conftest.FAKE_INFO, "SHOP.TO", info)
    monkeypatch.setitem(conftest.FAKE_RECOMMENDATIONS, "SHOP.TO", pd.DataFrame(
        {"period": ["0m"], "strongBuy": [11], "buy": [31], "hold": [12], "sell": [1], "strongSell": [0]}))
    at = run_app("SHOP.TO")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Analysts with price targets"] == "3" and "Analysts covering" not in metrics
    captions = " ".join(c.value for c in at.caption)
    assert "55 ratings: Strong buy: 11" in captions
    assert "The counts differ (3 vs 55)" in captions and "separate datasets" in captions


# --- data freshness fixes --------------------------------------------------------------------
def test_unfinalized_us_bar_does_not_put_the_page_a_day_behind(no_key, monkeypatch):
    import conftest
    monkeypatch.setattr(conftest, "FAKE_UNFINALIZED", {"AAPL", "^GSPC"})
    at = run_app("AAPL")
    captions = " ".join(c.value for c in at.caption)
    assert f"Through the close of {conftest.TODAY:%b %d, %Y}" in captions
    table = at.dataframe[-1].value
    assert table.loc["1W", "AAPL"] != "N/A" and table.loc["1W", "S&P 500"] != "N/A"


def test_snapshot_shows_a_date_per_card(no_key):
    import conftest
    at = run_app(None)
    captions = [c.value for c in at.caption]
    day = f"{conftest.TODAY:%b %d}"
    assert sum(c.startswith(f"{day} close · vs ") for c in captions) == 4                # 4 stock indexes
    assert any(c.startswith(f"{day} UTC (24/7, day in progress)") for c in captions)    # Bitcoin, labelled
    assert not any("(as of" in c for c in captions)                                     # old single date gone


def test_movers_caption_reports_skipped_stale_symbols(no_key, monkeypatch):
    import market
    import numpy as np
    import pandas as pd
    idx = pd.date_range("2026-11-16", "2026-12-09", freq="B")
    closes = pd.DataFrame({"RY.TO": np.linspace(100, 110, len(idx)), "TD.TO": np.linspace(80, 70, len(idx)),
                           "BIP-UN.TO": np.linspace(40, 60, len(idx))}, index=idx)
    closes.loc[closes.index > "2026-11-30", "BIP-UN.TO"] = np.nan
    monkeypatch.setattr(market, "load_closes", lambda symbols, period: closes)
    at = run_app(None)
    at.radio(key="movers_index").set_value("TSX 60").run()
    assert not at.exception
    assert not any(b.startswith("**BIP-UN.TO**") for b in labels(at) if "·" in b and "%" in b)
    caption = next(c.value for c in at.caption if "Loaded" in c.value)
    assert "close on Dec 09 vs the last close at least 7 days earlier (Dec 02)" in caption
    assert "skipped 1 with no recent prices (BIP-UN.TO)" in caption
