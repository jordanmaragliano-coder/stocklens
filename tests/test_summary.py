"""The AI-first part of the stock page: reply parser, tiles, cards, starter questions, chat, bank rule (offline)."""

import datetime as dt
import json

import pytest

import ai
import company_data as cd
import fundamentals as f
import summary
from company_fixtures import STATEMENT_ROWS, quarter_ends, timeseries_result
from conftest import FAKE_INFO, TODAY, summary_json
from test_app import all_text, chat_texts, run_app, switch_ticker, values
FULL = summary_json()


# --- parser -----------------------------------------------------------------------------------------------------------
def test_parse_valid_json():
    s = summary.parse(FULL)
    assert s.complete and s.missing == []
    assert s.verdict.startswith("Trades at 200.00 USD")
    assert list(s.sections) == summary.SECTION_KEYS
    assert s.sections["strengths"][0] == "strengths point 1: **12.3%**"


@pytest.mark.parametrize("wrapped", [
    f"```json\n{FULL}\n```", f"```\n{FULL}\n```", f"Here is the summary:\n\n{FULL}\n\nHope that helps {{x}}!",
    json.dumps(json.loads(FULL), indent=4), FULL.replace('"]', '",]'), f"Sure {{here}}: {FULL}",
])
def test_parse_fences_prose_whitespace_and_trailing_commas(wrapped):
    assert summary.parse(wrapped) == summary.parse(FULL)


def test_parse_partial_keeps_what_is_there():
    s = summary.parse('{"verdict": "V.", "sections": {"valuation": ["P/E **30**"], "news": [], "risks": null}}')
    assert s.usable and not s.complete and s.sections == {"valuation": ["P/E **30**"]}
    assert "Strengths" in s.missing and "What the news says" in s.missing and "Valuation" not in s.missing
    assert summary.parse('{"sections": {"valuation": ["x"]}}').missing[0] == "Quick takeaway"


def test_parse_every_truncation_point_is_safe_and_never_invents():
    full = summary.parse(FULL)
    for n in range(len(FULL)):
        s = summary.parse(FULL[:n] + "\n\n*(Response was cut off because it hit the length limit.)*")
        assert not s.complete                                               # so it's never cached
        for key, bullets in s.sections.items():
            assert bullets == full.sections[key][:len(bullets)]             # only whole bullets survive
    half = summary.parse(FULL[:len(FULL) // 2])
    assert half.verdict == full.verdict and {"strengths", "risks", "watch_next"} <= set(half.sections)


@pytest.mark.parametrize("text", ["", None, "   ", "**Valuation** The P/E is 30.", "{", "}{", "[1, 2]", "{}", "null",
                                  '{"error": "x"}', '{"sections": 5, "verdict": 3}', '{"sections": ["a", 1]}',
                                  '{"a":' * 5000])
def test_parse_unusable_never_raises(text):
    s = summary.parse(text)
    assert not s.usable and s.sections == {} and s.verdict == ""


def test_parse_accepts_heading_lists_and_old_names():
    s = summary.parse(json.dumps({"verdict": "v", "sections": [
        {"heading": "Bull points", "bullets": ["a", "b"]}, {"title": "**What to Watch Next**", "points": "- x\n- y"},
        {"heading": "Unknown", "bullets": ["z"]}]}))
    assert s.sections == {"strengths": ["a", "b"], "watch_next": ["x", "y"]}
    assert summary.parse('{"verdict": "v", "Risks": ["r"]}').sections == {"risks": ["r"]}


def test_bullets_are_cleaned_and_capped():
    body = {"company": ["- dash", "2. two", "unclosed **bold", "a\nb", "", 7],
            "performance": ["This is not financial advice.", "-5.2% is kept"], "news": list("abcde"),
            "watch_next": list("abcde"),
            "valuation": [str(i) for i in range(9)], "strengths": list("abcde"), "risks": list("abcde")}
    s = summary.parse(json.dumps({"verdict": " **Bold**\nverdict ", "sections": body}))
    assert s.verdict == "Bold verdict"
    assert s.sections["company"] == ["dash", "two", "unclosed bold", "a b"]
    assert s.sections["performance"] == ["-5.2% is kept"]
    assert len(s.sections["news"]) == len(s.sections["watch_next"]) == 3
    assert len(s.sections["valuation"]) == 4 and len(s.sections["strengths"]) == len(s.sections["risks"]) == 3


def test_schema_requires_every_section():
    sections = summary.SCHEMA["properties"]["sections"]
    assert sections["required"] == summary.WRITE_ORDER == list(sections["properties"])
    assert sorted(summary.WRITE_ORDER) == sorted(summary.SECTION_KEYS)
    assert summary.WRITE_ORDER[:3] == ["strengths", "risks", "watch_next"]        # a cut-off loses these last
    assert list(summary.SCHEMA["properties"])[0] == "verdict"
    assert sections["additionalProperties"] is False and summary.SCHEMA["additionalProperties"] is False


# --- caching / API call -------------------------------------------------------------------------------------------------
def test_complete_summary_is_cached_incomplete_is_not(fake_claude):
    ai.generate_summary("s", "<data>", "sk-test-fake")
    ai.generate_summary("s", "<data>", "sk-test-fake")
    assert len(fake_claude.calls) == 1
    fake_claude.summary_reply = "plain words, no JSON"
    assert ai.generate_summary("s", "<data>2", "sk-test-fake") == "plain words, no JSON"
    ai.generate_summary("s", "<data>2", "sk-test-fake")
    assert len(fake_claude.calls) == 3


def test_summary_falls_back_to_plain_request_if_schema_is_rejected(fake_claude):
    fake_claude.rejected_params = ("output_config",)
    assert summary.parse(ai.generate_summary("s", "<data>", "sk-test-fake")).complete
    assert ["output_config" in c for c in fake_claude.calls] == [True, False]


def test_thinking_is_disabled_for_summary_and_chat(fake_claude):
    ai.generate_summary("s", "<data>", "sk-test-fake")
    ai.chat_reply("Beginner", {}, [{"role": "user", "content": "hi"}], "sk-test-fake")
    assert [c["thinking"] for c in fake_claude.calls] == [{"type": "disabled"}] * 2


@pytest.mark.parametrize("rejected", [("thinking",), ("thinking", "output_config"), ("output_config", "thinking")])
def test_retries_without_thinking_if_the_api_rejects_it(fake_claude, rejected):
    fake_claude.rejected_params = rejected
    assert summary.parse(ai.generate_summary("s", "<data>", "sk-test-fake")).complete
    assert len(fake_claude.calls) == 1 + len(rejected)
    last = fake_claude.calls[-1]
    assert not set(rejected) & set(last) and ("output_config" in last) == ("output_config" not in rejected)
    fake_claude.calls.clear()
    assert ai.chat_reply("Beginner", {}, [{"role": "user", "content": "hi"}], "sk-test-fake") == fake_claude.reply
    assert ["thinking" in c for c in fake_claude.calls] == [True, False]


def test_other_bad_requests_are_not_retried(fake_claude):
    fake_claude.mode = "credit"
    with pytest.raises(ai.SummaryError, match="Billing"):
        ai.generate_summary("s", "<data>", "sk-test-fake")
    assert len(fake_claude.calls) == 1


# --- prompt --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", ai.LEVELS)
def test_prompt_keeps_all_rules_and_adds_format(level):
    p = ai.system_prompt(level)
    for rules in (ai.GROUNDING_RULES, ai.UNITS_RULES, ai.TYPE_RULES, ai.HEADLINE_RULES, ai.ANALYST_RULES,
                  ai.NO_DISCLAIMER_RULE, ai.FINANCIALS_RULE, ai.BULLET_LEVEL_INSTRUCTIONS[level]):
        assert rules in p
    assert "{{" not in p and '{"verdict": "one sentence", "sections": {"strengths"' in p
    chat = ai.chat_system_prompt(level, {})
    assert ai.FINANCIALS_RULE in chat and "ONE JSON object" not in chat       # the chat still answers in Markdown
    assert "in brackets" in ai.system_prompt("Beginner")


# --- tiles ---------------------------------------------------------------------------------------------------------------
def make_tiles(quote_type="EQUITY", info=None, metrics=None, analyst=None, **kw):
    c = cd.CompanyData("X", quote_type=quote_type, info=info or {}, **kw)
    return {t["label"]: t for t in summary.tiles(company=c, info=c.info, currency="USD", price=200.0,
                                                 metrics=metrics or {}, analyst=analyst)}


def shown(tiles):
    return {k: t["value"] for k, t in tiles.items()}


def test_tiles_stock():
    info = FAKE_INFO["AAPL"]
    t = make_tiles(info=info, metrics={"return_1y_pct": 12.5}, analyst=f.analyst_views(info, None, "USD"))
    assert shown(t) == {"Price (USD)": "200.00", "1-year return": "+12.50%", "P/E (trailing)": "30.50",
                        "Analyst consensus": "Buy"}
    assert "40 analysts" in t["Analyst consensus"]["help"] and "not advice" in t["Analyst consensus"]["help"]


def test_tiles_na_is_graceful_with_a_reason():
    t = make_tiles(reasons={"trailingPE": "net income was negative"}, metrics={"return_1y_pct": float("nan")})
    assert shown(t) == {"Price (USD)": "200.00", "1-year return": "N/A", "P/E (trailing)": "N/A",
                        "Analyst consensus": "N/A"}
    assert "net income was negative" in t["P/E (trailing)"]["help"]


def test_tiles_etf_crypto_and_index():
    etf = make_tiles("ETF", {"netExpenseRatio": 0.0945, "yield": 0.0123})
    assert shown(etf)["Expense ratio"] == "0.09%" and shown(etf)["Yield"] == "1.23%" and len(etf) == 4
    assert shown(make_tiles("ETF"))["Yield"] == "N/A"
    coin = make_tiles("CRYPTOCURRENCY", {"marketCap": 1.8e12, "volume24Hr": 4e10})
    assert shown(coin)["Market cap (USD)"] == "1.80T" and shown(coin)["24h volume (USD)"] == "40.0B"
    index = make_tiles("INDEX", metrics={"position_in_52w_range_pct": 50.0})
    assert shown(index)["Position in 52-week range"] == "50.00%"
    for t in (etf, coin, index):
        assert "P/E (trailing)" not in t and "Analyst consensus" not in t


# --- starter questions ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("qt", ["EQUITY", "", "ETF", "CRYPTOCURRENCY", "INDEX"])
def test_starters_are_three_and_never_advice(qt):
    qs = summary.starter_questions(cd.CompanyData("X", quote_type=qt), "S&P 500")
    assert len(set(qs)) == 3 and not any(ai.is_advice_request(q) for q in qs)
    assert ("Explain the valuation in simple terms" in qs) == (qt in ("EQUITY", ""))


# --- page: order, cards, fallback ------------------------------------------------------------------------------------------
def main_order(at):
    """Document order of the main area, as (type, label or text) pairs."""
    out = []

    def walk(node):
        out.append((node.type, getattr(node, "label", None) or getattr(node, "value", None)))
        for child in getattr(node, "children", {}).values():
            walk(child)
    walk(at.main)
    return out


def first(order, pred):
    return next(i for i, (t, v) in enumerate(order) if pred(t, str(v)))


def generate(at):
    at.button(key="generate_summary").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_order_summary_then_chat_then_tabs(with_key):
    order = main_order(generate(run_app()))
    spots = [first(order, p) for p in (
        lambda t, v: t == "metric" and v == "Latest price",
        lambda t, v: "AI summary" in v,
        lambda t, v: v.startswith("**Trades at 200.00 USD"),
        lambda t, v: t == "metric" and v == "Analyst consensus",
        lambda t, v: "Not financial advice" in v,
        lambda t, v: v.endswith("What the company does"),
        lambda t, v: v.endswith("Strengths"),
        lambda t, v: v.endswith("What to watch next"),
        lambda t, v: "Risk flags" in v,
        lambda t, v: v.startswith("Data sent to the AI"),
        lambda t, v: "Ask the AI about AAPL" in v,
        lambda t, v: t == "chat_input",
        lambda t, v: t == "tab" and v == "Overview",
    )]
    assert spots == sorted(spots)


def test_summary_renders_one_card_per_section(with_key):
    at = generate(run_app())
    heads = [m.value for m in at.markdown if m.value.startswith("##### ")]
    assert [h.split(" ", 2)[2] for h in heads] == [h for _, h in summary.SECTIONS]
    assert "- strengths point 1: **12.3%**\n- strengths point 2" in all_text(at)
    captions = " ".join(values(at.caption))
    assert "Generated by claude-haiku-5-5 from the data as of Dec 09, 2026" in captions and "incomplete" not in captions
    assert at.button(key="generate_summary").label == "🔄 Regenerate summary"


def test_tiles_show_without_generating_and_without_key(no_key):
    at = run_app()
    labels = [m.label for m in at.metric]
    assert labels[:5] == ["Latest price", "Price (USD)", "1-year return", "P/E (trailing)", "Analyst consensus"]
    assert not any(m.value.startswith("##### ") for m in at.markdown)


def test_summary_survives_a_quote_refresh_and_tab_reruns(with_key, monkeypatch):
    import streamlit as st
    at = generate(run_app())
    monkeypatch.setitem(FAKE_INFO, "AAPL", {**FAKE_INFO["AAPL"], "regularMarketPrice": 201.0,
                                            "regularMarketTime": FAKE_INFO["AAPL"]["regularMarketTime"] - 3600})
    st.cache_data.clear()                                           # the quote cache expires
    at.run()
    assert not at.exception and "strengths point 1" in all_text(at) and len(with_key.calls) == 1
    captions = " ".join(values(at.caption))
    assert "The page now has newer data" in captions
    assert "This is what the summary above was written from" in captions


def test_summary_is_per_ticker(with_key):
    at = generate(run_app())
    switch_ticker(at, "SHOP.TO")
    assert "strengths point 1" not in all_text(at)
    switch_ticker(at, "AAPL")
    assert "strengths point 1" in all_text(at) and len(with_key.calls) == 1


def test_unparseable_reply_is_shown_as_markdown(with_key):
    with_key.summary_reply = "**Valuation** costs $5 today"
    at = generate(run_app())
    assert "**Valuation** costs \\$5 today" in values(at.markdown)
    assert not any(m.value.startswith("##### ") for m in at.markdown)
    at.run()
    assert len(with_key.calls) == 1                                  # shown from the session, not asked again


def test_truncated_reply_shows_usable_cards_and_a_note(with_key):
    with_key.mode, with_key.summary_reply = "max_tokens", FULL[:FULL.index('"company"')]
    at = generate(run_app())
    heads = [m.value.split(" ", 2)[2] for m in at.markdown if m.value.startswith("##### ")]
    assert heads == ["Recent performance vs market", "Valuation", "Financial health", "Strengths", "Risks",
                     "What to watch next"]                           # page order, not the order it was written in
    assert "The AI's reply hit the length limit (missing: What the company does, What the news says). " \
           "Regenerate to try again." in values(at.caption)


def test_incomplete_for_another_reason_doesnt_blame_the_length_limit(with_key):
    with_key.summary_reply = '{"verdict": "V.", "sections": {"risks": ["r"]}}'
    captions = " ".join(values(generate(run_app()).caption))
    assert "The AI's reply was incomplete (missing: What the company does" in captions and "limit" not in captions


def test_error_while_regenerating_keeps_the_old_summary(with_key):
    at = generate(run_app())
    import streamlit as st
    st.cache_data.clear()
    with_key.mode = "conn"
    at.button(key="generate_summary").click().run()
    assert any("Couldn't reach" in e for e in values(at.error)) and "strengths point 1" in all_text(at)


# --- page: chat starters -------------------------------------------------------------------------------------------------
def test_starter_button_asks_the_question(with_key):
    at = run_app()
    assert at.button(key="starter_0").label == "How does it compare with the S&P 500 this year?"
    with_key.reply = "It beat the index."
    at.button(key="starter_0").click().run()
    assert not at.exception
    assert chat_texts(at) == [("user", "How does it compare with the S&P 500 this year?"),
                              ("assistant", "It beat the index.")]
    assert with_key.calls[-1]["messages"][-1]["content"] == "How does it compare with the S&P 500 this year?"
    at.run()
    assert len(with_key.calls) == 1                                  # a rerun doesn't ask again
    at.button(key="starter_2").click().run()
    at.chat_input[0].set_value("What is beta?").run()                # long chat: scroll box
    assert not at.exception and len(chat_texts(at)) == 6


def test_starters_disabled_without_key(no_key):
    at = run_app()
    assert all(at.button(key=f"starter_{i}").disabled for i in range(3))


def test_starters_follow_the_market(with_key):
    at = run_app("SHOP.TO")
    assert "S&P/TSX Composite" in at.button(key="starter_0").label


# --- banks ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sector,industry,expected", [
    ("Financial Services", "Banks - Diversified", True), ("Financials", None, True),
    (None, "National Commercial Banks", True), (None, "Insurance - Life", True), (None, "Capital Markets", True),
    ("Technology", "Consumer Electronics", False), ("Real Estate", "REIT - Office", False), (None, None, False),
    ("Consumer Cyclical", "Riverbank Furnishings", False),
])
def test_is_financial(sector, industry, expected):
    assert cd.is_financial(sector, industry) is expected


BANK = {"regularMarketPrice": 100.0, "currency": "USD", "quoteType": "EQUITY", "longName": "Big Bank",
        "sector": "Financial Services", "industry": "Banks - Diversified"}


@pytest.fixture
def statements(monkeypatch):
    ends = quarter_ends(5, TODAY - dt.timedelta(days=40))
    monkeypatch.setattr(cd, "_yahoo_timeseries_json", lambda *a: timeseries_result(STATEMENT_ROWS, ends))


def test_bank_computed_leverage_is_hidden(statements):
    c = cd.load_company_data("BANK.TO", BANK)
    assert "debtToEquity" not in c.info and "currentRatio" not in c.info
    assert c.not_meaningful == {"debtToEquity": "not meaningful for banks", "currentRatio": "not meaningful for banks"}
    assert c.info["totalDebt"] and "debtToEquity" not in c.reasons
    rows = {r["label"]: r for rs in f.display_rows(c.info, "USD", c).values() for r in rs}
    assert rows["Debt / Equity"]["value"] == rows["Current ratio"]["value"] == "Not meaningful for banks"
    assert not rows["Debt / Equity"]["missing"] and rows["Debt / Equity"]["source"] is None
    p = f.payload_section(c.info, c)
    assert p["balance_sheet"]["debt_to_equity_ratio"] == "not meaningful for banks"
    assert "not meaningful" in p["leverage_note"]
    assert "debt_to_equity_ratio" not in {**p["computed_values"], **p["missing_reasons"]}
    assert "not meaningful for banks (2)" in c.data_sources()["fundamentals"]


def test_bank_keeps_yahoos_own_value(statements):
    c = cd.load_company_data("BANK.TO", {**BANK, "debtToEquity": 120.0})
    assert c.info["debtToEquity"] == 120.0 and list(c.not_meaningful) == ["currentRatio"]
    p = f.payload_section(c.info, c)
    assert p["balance_sheet"]["debt_to_equity_ratio"] == 1.2 and "leverage_note" in p


def test_non_bank_financial_and_universe_sector(statements):
    base = {k: v for k, v in BANK.items() if k not in ("sector", "industry")}
    c = cd.load_company_data("INS.TO", base, universe_sector="Financials")
    assert c.not_meaningful["debtToEquity"] == "not meaningful for financial companies"


def test_ordinary_company_keeps_computed_leverage(statements):
    c = cd.load_company_data("X.TO", {**BANK, "sector": "Technology", "industry": "Software"})
    assert c.info["debtToEquity"] and not c.not_meaningful
    assert "leverage_note" not in f.payload_section(c.info, c)


def test_bank_page_says_not_meaningful(with_key, statements, monkeypatch):
    info = {k: v for k, v in FAKE_INFO["AAPL"].items() if k not in ("debtToEquity", "currentRatio")}
    monkeypatch.setitem(FAKE_INFO, "AAPL", {**info, "sector": BANK["sector"], "industry": BANK["industry"]})
    at = generate(run_app())
    assert sum("**Not meaningful for banks**" in m for m in values(at.markdown)) == 2
    assert "Debt / Equity" not in [m.label for m in at.metric]
    assert "not meaningful for banks" in with_key.calls[0]["messages"][0]["content"]
