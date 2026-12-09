import datetime as dt
import json
import re

import pytest

import ai


import risk


def _payload(currency="USD"):
    return ai.build_payload(
        ticker="AAPL", name="Apple Inc.", currency=currency, exchange="NasdaqGS", price=200.0, prev_close=196.0,
        change_pct=2.0408, info={"marketCap": 3e12, "trailingPE": float("nan"), "beta": 1.1, "dividendYield": 0.45},
        metrics={"return_1y_pct": 12.3}, news=[{"title": "H1", "publisher": "R", "published": None}],
        next_earnings=dt.date(2027, 1, 28), as_of="2026-12-09", quote_time="Dec 09, 2026 4:00 PM EST",
        risk_flags=[risk.beta_flag(2.7)],
    )


# --- prompts ----------------------------------------------------------------
def test_payload_has_only_fetched_data_and_nulls_for_missing():
    p = _payload()
    assert p["key_stats"]["trailing_pe_ratio"] is None        # NaN -> null, never invented
    assert p["key_stats"]["fifty_two_week_high"] is None      # missing -> null
    assert p["price"]["daily_change_pct"] == 2.04
    assert p["next_earnings_date"] == "2027-01-28"
    assert p["recent_news_headlines"] == [{"title": "H1", "publisher": "R", "published": None}]
    assert p["news_scope"] == "company"
    json.dumps(p)  # must be serializable


def test_payload_currency_next_to_money_values():
    p = _payload("CAD")
    assert p["currency"] == "CAD"
    assert p["price"]["currency"] == "CAD" and p["price"]["latest_price"] == 200.0
    assert p["key_stats"]["currency_of_money_values"] == "CAD"
    assert p["price"]["quote_time"] == "Dec 09, 2026 4:00 PM EST"
    assert "current_price" not in p["price"]                    # renamed: data isn't real-time


def test_payload_includes_risk_flags_for_grounded_comparisons():
    flags = _payload()["risk_flags"]
    assert flags == [{"name": "Beta", "status": "warning", "reason": "Beta is 2.70, above 1.5: tends to swing more than the market."}]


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
    assert '"general_market"' in s and "never present them as news about the company" in s


@pytest.mark.parametrize("level", ai.LEVELS)
def test_chat_system_prompt_rules_and_data(level):
    s = ai.chat_system_prompt(level, _payload())
    assert ai.NOT_AVAILABLE in s
    assert "Never give buy, sell, or hold" in s
    assert "Never predict future prices" in s
    assert "general finance concepts" in s                     # concepts allowed, facts from memory not
    assert "outside knowledge" in s and "even if you think you know them" in s
    assert 'no "the market average P/E is about 20"' in s         # concepts, but no outside benchmarks
    assert "offer to" in s and "walk through the data" in s    # polite redirect
    assert ai.LEVEL_INSTRUCTIONS[level] in s
    assert '"ticker": "AAPL"' in s and s.rstrip().endswith("</data>")
    assert '"general_market"' in s and "never present them as news about the company" in s


@pytest.mark.parametrize("prompt", [ai.system_prompt(l) for l in ai.LEVELS] + [ai.CHAT_SYSTEM_PROMPT])
def test_prompts_have_units_headline_benchmark_and_no_disclaimer_rules(prompt):
    assert ai.UNITS_RULES in prompt and 'Never use the "$" sign' in prompt
    assert "P/E, beta, percentages, and volume" in prompt and "are NOT money" in prompt
    assert ai.HEADLINE_RULES in prompt and "Paraphrase them closely" in prompt
    assert "No outside benchmarks" in prompt and "market averages" in prompt
    assert ai.NO_DISCLAIMER_RULE in prompt
    # the old prompt told the model to suggest "do your own research / talk to an advisor", which caused disclaimers
    assert "licensed financial advisor" not in prompt


@pytest.mark.parametrize("prompt", [ai.system_prompt(l) for l in ai.LEVELS] + [ai.CHAT_SYSTEM_PROMPT])
def test_prompt_examples_use_no_real_ticker_numbers(prompt):
    # examples must be obvious placeholders so they can't leak into another stock's summary
    assert set(re.findall(r"\d+\.\d+", prompt)) <= {"123.45", "25.0"}
    assert "each $1" not in prompt                               # old P/E example read like dollars


# --- disclaimer stripping -------------------------------------------------------
@pytest.mark.parametrize("tail", [
    "This summary is for educational purposes. For investment decisions, do your own research.",
    "*This is not financial advice. Consult a financial advisor before investing.*",
    "---\n\n_Disclaimer: for informational purposes only._",
    "**Note:** Please do your own research before making any investment decisions.",
])
def test_strip_trailing_disclaimer(tail):
    body = "**Snapshot** Apple trades at 200.00 USD.\n\n**Key numbers** Beta 1.1."
    assert ai.strip_trailing_disclaimer(f"{body}\n\n{tail}") == body


def test_strip_keeps_real_content():
    single = "I can't give buy, sell, or hold recommendations. Consult a financial advisor."
    assert ai.strip_trailing_disclaimer(single) == single            # never strips the only paragraph
    text = "**Things to watch** Earnings on Jan 28.\n\nA headline says Apple rose nearly 30% in 2026."
    assert ai.strip_trailing_disclaimer(text) == text
    middle = "Do your own research on beta.\n\nBeta is 1.1."
    assert ai.strip_trailing_disclaimer(middle) == middle            # only trailing paragraphs are removed


def test_call_strips_disclaimer(fake_claude):
    fake_claude.reply = "Beta is 1.1.\n\n*This is for educational purposes only and not financial advice.*"
    out = ai.chat_reply("Beginner", _payload(), [{"role": "user", "content": "beta?"}], "sk-test-fake")
    assert out == "Beta is 1.1."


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
    ("credit", "Billing problem: your Anthropic account is out of API credits"),
    ("bad_request", "rejected the request (400): max_tokens: too large"),
])
def test_api_errors_become_friendly(fake_claude, mode, expected):
    fake_claude.mode = mode
    with pytest.raises(ai.SummaryError, match=re.escape(expected)):
        ai.chat_reply("Beginner", _payload(), [{"role": "user", "content": "hi"}], "sk-test-fake")


def test_max_tokens_marks_cut_off(fake_claude):
    fake_claude.mode = "max_tokens"
    assert "cut off" in ai.chat_reply("Beginner", _payload(), [{"role": "user", "content": "hi"}], "sk-test-fake")


def test_get_api_key_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-from-env  ")
    assert ai.get_api_key() == "sk-from-env"
