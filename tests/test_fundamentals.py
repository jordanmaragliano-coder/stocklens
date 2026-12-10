"""Fundamentals extraction/formatting (units + missing values) and analyst views."""

import numpy as np
import pandas as pd
import pytest

import fundamentals as f
from conftest import FAKE_INFO

FULL = FAKE_INFO["AAPL"]


def test_extract_converts_units():
    v = f.extract(FULL)
    assert v["Valuation"] == {"trailing_pe_ratio": 30.5, "forward_pe_ratio": 27.0, "price_to_sales_ratio": 7.5,
                              "price_to_book_ratio": 45.0}
    assert v["Profitability"]["gross_margin_pct"] == 46.2           # fraction -> %
    assert v["Profitability"]["return_on_equity_pct"] == 150.0
    assert v["Growth"] == {"revenue_growth_last_quarter_yoy_pct": 8.0, "earnings_growth_last_quarter_yoy_pct": 12.0}
    assert v["Balance sheet"]["debt_to_equity_ratio"] == 1.5         # Yahoo's 150 (%) -> 1.5x
    assert v["Balance sheet"]["total_debt"] == 100_000_000_000
    assert v["Balance sheet"]["current_ratio"] == 0.9


@pytest.mark.parametrize("info", [{}, None, {"trailingPE": None, "grossMargins": float("nan"), "totalDebt": "n/a",
                                              "forwardPE": float("inf"), "debtToEquity": np.nan}])
def test_extract_missing_values_are_none(info):
    for section in f.extract(info).values():
        assert all(v is None for v in section.values())


def test_display_rows_show_na_and_meanings():
    rows = f.display_rows({"trailingPE": 25.0, "totalCash": 2.5e9}, "USD")
    assert list(rows) == ["Valuation", "Profitability", "Growth", "Balance sheet"]
    pe = rows["Valuation"][0]
    assert (pe["label"], pe["value"], pe["missing"]) == ("P/E (trailing)", "25.00x", False)
    fwd = rows["Valuation"][1]
    assert fwd["value"] == "N/A" and fwd["missing"] is True and fwd["meaning"]
    cash = next(r for r in rows["Balance sheet"] if r["label"] == "Total cash (USD)")
    assert cash["value"] == "2.50B"                                 # short value, currency in the label
    for section in rows.values():
        for r in section:
            assert r["meaning"] and "\n" not in r["meaning"]       # exactly one plain-English line each


def test_display_rows_all_missing():
    rows = f.display_rows({}, "CAD")
    assert all(r["value"] == "N/A" and r["missing"] for section in rows.values() for r in section)


@pytest.mark.parametrize("value,kind,expected", [
    (12.345, f.PCT, "12.35%"), (-3.0, f.PCT, "-3.00%"), (1.5, f.RATIO, "1.50x"),
    (1.2e12, f.MONEY, "1.20T CAD"), (None, f.PCT, "N/A"), (float("nan"), f.RATIO, "N/A"), (None, f.MONEY, "N/A"),
])
def test_format_value(value, kind, expected):
    assert f.format_value(value, kind, "CAD") == expected


def test_payload_section_shape_and_currency():
    p = f.payload_section(FULL)
    assert set(p) == {"currency_of_money_values", "units_note", "growth_note", "valuation", "profitability",
                      "growth", "balance_sheet"}
    assert p["currency_of_money_values"] == "USD"
    assert p["balance_sheet"]["debt_to_equity_ratio"] == 1.5
    assert p["balance_sheet"]["total_debt"] == "100B USD"              # money as a string with its currency
    # financial statements in another currency (e.g. a TSX listing that reports in USD)
    assert f.payload_section({"financialCurrency": "USD"})["currency_of_money_values"] == "USD"
    # unknown statement currency: say so, never borrow the quote currency
    unknown = f.payload_section({"totalDebt": 188_000_000})
    assert unknown["currency_of_money_values"] == "not reported"
    assert unknown["balance_sheet"]["total_debt"] == "188M (currency not reported)"


# --- analyst views ------------------------------------------------------------------
def test_recommendation_counts_latest_month():
    recs = pd.DataFrame({"period": ["-1m", "0m"], "strongBuy": [1, 10], "buy": [2, 20], "hold": [3, 8],
                         "sell": [0, 1], "strongSell": [0, 1]})
    assert f.recommendation_counts(recs) == {"strongBuy": 10, "buy": 20, "hold": 8, "sell": 1, "strongSell": 1}


@pytest.mark.parametrize("recs", [None, pd.DataFrame(), pd.DataFrame({"period": ["0m"], "other": [1]}), "garbage"])
def test_recommendation_counts_missing(recs):
    assert f.recommendation_counts(recs) is None


def test_analyst_views_full_and_empty():
    v = f.analyst_views(FULL, {"buy": 3}, "USD")
    t = v["price_targets_and_consensus"]
    assert t["number_of_analysts_with_price_targets"] == 40 and t["target_mean_price"] == 230.0
    assert t["target_low_price"] == 180.0 and t["target_high_price"] == 280.0
    assert t["consensus_rating"] == "buy" and t["currency_of_price_targets"] == "USD"
    assert v["rating_breakdown_latest_month"]["counts"] == {"buy": 3}
    assert f.has_analyst_data(v) and f.has_price_targets(v) and f.has_rating_breakdown(v)
    empty = f.analyst_views({"recommendationKey": "none", "targetMeanPrice": float("nan")}, None, "CAD")
    assert empty["price_targets_and_consensus"]["consensus_rating"] is None
    assert empty["price_targets_and_consensus"]["target_mean_price"] is None
    assert empty["rating_breakdown_latest_month"] == {"source": f.SOURCE_TREND, "total_ratings": None, "counts": None}
    assert not f.has_analyst_data(empty)
    assert f.format_target(empty, "target_mean_price") == "N/A"
    assert f.format_target(v, "target_mean_price") == "230.00 USD"


def test_analyst_counts_from_different_sources_are_kept_apart():
    """SHOP.TO on Yahoo: 3 analysts with price targets, but 55 ratings in the recommendation trend."""
    counts = {"strongBuy": 11, "buy": 31, "hold": 12, "sell": 1, "strongSell": 0}
    v = f.analyst_views({"numberOfAnalystOpinions": 3, "targetMeanPrice": 226.26}, counts, "CAD")
    assert v["price_targets_and_consensus"]["number_of_analysts_with_price_targets"] == 3
    assert v["rating_breakdown_latest_month"]["total_ratings"] == 55
    assert "number_of_analysts" not in v and "number_of_analysts" not in v["rating_breakdown_latest_month"]
    assert v["price_targets_and_consensus"]["source"] != v["rating_breakdown_latest_month"]["source"]
    only_breakdown = f.analyst_views({}, counts, "CAD")
    assert f.has_rating_breakdown(only_breakdown) and not f.has_price_targets(only_breakdown)


# --- growth is past data, ratios are readable, cards fit ------------------------------------------
def test_growth_is_labelled_as_past_yoy_change_not_forecast():
    p = f.payload_section(FULL)
    assert set(p["growth"]) == {"revenue_growth_last_quarter_yoy_pct", "earnings_growth_last_quarter_yoy_pct"}
    assert "PAST" in p["growth_note"] and "same quarter a year earlier" in p["growth_note"]
    assert "not expected, projected or forecast" in p["growth_note"]
    for row in f.display_rows(FULL, "USD")["Growth"]:
        assert "(YoY)" in row["label"] and "latest reported quarter" in row["meaning"] and "Not a forecast" in row["meaning"]


def test_ratios_rounded_to_two_decimals():
    v = f.extract({"debtToEquity": 84.2913, "currentRatio": 1.23456, "trailingPE": 38.7123, "grossMargins": 0.461234})
    assert v["Balance sheet"]["debt_to_equity_ratio"] == 0.84          # Yahoo's 84.29 (%) -> 0.84x, not 0.8429
    assert v["Balance sheet"]["current_ratio"] == 1.23
    assert v["Valuation"]["trailing_pe_ratio"] == 38.71
    assert v["Profitability"]["gross_margin_pct"] == 46.12


@pytest.mark.parametrize("value,expected", [
    (188_000_000, "188M"), (1_234_567_890, "1.23B"), (60_400_000_000, "60.4B"), (100e9, "100B"),
    (3.1234e12, "3.12T"), (12_345, "12.3K"), (999, "999"), (-2.5e9, "-2.50B"), (None, "N/A"),
])
def test_compact_money_fits_a_card(value, expected):
    from formatting import fmt_compact
    assert fmt_compact(value) == expected
    assert len(fmt_compact(value)) <= 6


def test_money_cards_put_currency_in_label():
    rows = f.display_rows({"totalDebt": 188_000_000}, "USD")["Balance sheet"]
    debt = next(r for r in rows if r["label"].startswith("Total debt"))
    assert (debt["label"], debt["value"]) == ("Total debt (USD)", "188M")
    assert next(r for r in rows if r["label"].startswith("Total cash"))["value"] == "N/A"
    assert f.display_rows({}, "")["Balance sheet"][0]["label"] == "Total debt"   # no currency known: plain label
