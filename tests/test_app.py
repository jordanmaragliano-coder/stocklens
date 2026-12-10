"""Headless tests of the full Streamlit page (streamlit.testing.AppTest) with fake yfinance + fake Claude."""

import json

import pytest
import yfinance
from streamlit.testing.v1 import AppTest

import ai
from conftest import APP_PATH, BrokenTicker


def run_app(ticker=None):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    if ticker:
        at.sidebar.text_input[0].set_value(ticker).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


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
    assert not at.metric


def test_yfinance_failure_shows_warning(no_key, monkeypatch):
    import data

    def blocked(ticker, params):
        raise data.DataUnavailable("blocked")

    monkeypatch.setattr(yfinance, "Ticker", BrokenTicker)
    monkeypatch.setattr(data, "_chart_json", blocked)
    at = run_app()
    assert any("Couldn't load market data right now" in w for w in values(at.warning))
    assert not at.metric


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
    at.sidebar.text_input[0].set_value("SHOP.TO").run()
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
