import datetime as dt
import json

import pytest

import ai


def _payload():
    return ai.build_payload(
        ticker="AAPL", name="Apple Inc.", currency="USD", exchange="NasdaqGS", price=200.0, prev_close=196.0,
        change_pct=2.0408, info={"marketCap": 3e12, "trailingPE": float("nan"), "beta": 1.1, "dividendYield": 0.45},
        metrics={"return_1y_pct": 12.3}, news=[{"title": "H1", "publisher": "R", "published": None}],
        next_earnings=dt.date(2027, 1, 28), as_of="2026-12-09",
    )


# --- prompts ----------------------------------------------------------------
def test_payload_has_only_fetched_data_and_nulls_for_missing():
    p = _payload()
    assert p["key_stats"]["trailing_pe"] is None              # NaN -> null, never invented
    assert p["key_stats"]["fifty_two_week_high"] is None      # missing -> null
    assert p["price"]["daily_change_pct"] == 2.04
    assert p["next_earnings_date"] == "2027-01-28"
    assert p["recent_news_headlines"] == [{"title": "H1", "publisher": "R", "published": None}]
    assert p["news_scope"] == "company"
    json.dumps(p)  # must be serializable


def _payload_news(news, general):
    return ai.build_payload(
        ticker="AAPL", name="Apple Inc.", currency="USD", exchange=None, price=1.0, prev_close=1.0, change_pct=0.0,
        info={}, metrics={}, news=news, news_is_general=general, next_earnings=None, as_of="2026-12-09",
    )


def test_payload_news_scope_general_and_none():
    general = _payload_news([{"title": "Fed holds", "publisher": None, "published": None}], True)
    assert general["news_scope"] == "general_market"
    assert "may not be about this company" in general["news_note"]
    none = _payload_news([], True)
    assert none["news_scope"] == "none" and none["recent_news_headlines"] == []


@pytest.mark.parametrize("level", ai.LEVELS)
def test_summary_system_prompt_rules(level):
    s = ai.system_prompt(level)
    assert "ONLY" in s and ai.NOT_AVAILABLE in s
    assert "Never give buy, sell, or hold" in s and "price targets" in s
    assert ai.LEVEL_INSTRUCTIONS[level] in s
    assert '"general_market"' in s and "do not present them as news about the company" in s


@pytest.mark.parametrize("level", ai.LEVELS)
def test_chat_system_prompt_rules_and_data(level):
    s = ai.chat_system_prompt(level, _payload())
    assert ai.NOT_AVAILABLE in s
    assert "Never give buy, sell, or hold" in s
    assert "Never predict future prices" in s
    assert "general finance concepts" in s                     # concepts allowed, facts from memory not
    assert "from memory" in s
    assert "offer to" in s and "walk through the data" in s    # polite redirect
    assert ai.LEVEL_INSTRUCTIONS[level] in s
    assert '"ticker": "AAPL"' in s and s.rstrip().endswith("</data>")
    assert '"general_market"' in s and "never present them as news about the company" in s


# --- advice safety net -------------------------------------------------------
@pytest.mark.parametrize("q", [
    "Should I buy TSLA?", "should i sell now", "Should we hold AAPL", "Is it a good time to buy?",
    "is AAPL a good investment", "buy or hold?", "Buy/sell?", "whats the price target", "Will SHOP.TO go up next week?",
    "will the stock go down", "where will the stock be in a year", "can you predict the stock price",
    "how high can it go", "is this worth buying", "whats its fair value", "good idea to invest now?",
])
def test_advice_requests_detected(q):
    assert ai.is_advice_request(q)


@pytest.mark.parametrize("q", [
    "What is P/E?", "what does beta mean", "why did the stock go up today", "when is the next earnings date",
    "what are the latest headlines", "what is a buy rating", "How volatile is it?", "what is the 52 week high",
    "explain drawdown", "what does fair value mean", "summarize the risks", "",
])
def test_normal_questions_not_flagged(q):
    assert not ai.is_advice_request(q)


def test_advice_refusal_text():
    r = ai.advice_refusal("TSLA")
    assert "can't give buy, sell, or hold" in r and "TSLA" in r and "walk you through" in r


# --- history trimming --------------------------------------------------------
def test_trim_history_limits_and_starts_with_user():
    hist = []
    for i in range(10):
        hist += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    hist.append({"role": "user", "content": "latest"})
    t = ai.trim_history(hist, limit=8)
    assert len(t) <= 8 and t[0]["role"] == "user" and t[-1]["content"] == "latest"
    assert all(set(m) == {"role", "content"} for m in t)


def test_trim_history_empty():
    assert ai.trim_history([]) == []


# --- API call wrapper ----------------------------------------------------------
def test_chat_reply_calls_model_with_trimmed_history(fake_claude):
    hist = [{"role": "assistant", "content": "x"}] + [{"role": "user", "content": "What is beta?"}]
    out = ai.chat_reply("Beginner", _payload(), hist, "sk-test-fake")
    assert out == fake_claude.reply  # thinking block skipped, text returned
    call = fake_claude.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["messages"] == [{"role": "user", "content": "What is beta?"}]
    assert "<data>" in call["system"]


@pytest.mark.parametrize("mode,expected", [
    ("auth", "API key was rejected"), ("ratelimit", "Rate limited"), ("conn", "Couldn't reach"), ("refusal", "declined"),
])
def test_api_errors_become_friendly(fake_claude, mode, expected):
    fake_claude.mode = mode
    with pytest.raises(ai.SummaryError, match=expected):
        ai.chat_reply("Beginner", _payload(), [{"role": "user", "content": "hi"}], "sk-test-fake")


def test_max_tokens_marks_cut_off(fake_claude):
    fake_claude.mode = "max_tokens"
    assert "cut off" in ai.chat_reply("Beginner", _payload(), [{"role": "user", "content": "hi"}], "sk-test-fake")


def test_get_api_key_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-from-env  ")
    assert ai.get_api_key() == "sk-from-env"
