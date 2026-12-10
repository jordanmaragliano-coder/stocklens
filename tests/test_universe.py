"""Bundled symbol list + company-name search."""

import pandas as pd
import pytest

import universe
from conftest import FAKE_SEARCH


@pytest.fixture(scope="module")
def df():
    return universe.load_universe()


def syms(results):
    return [r["symbol"] for r in results]


# --- the CSV itself -------------------------------------------------------------
def test_csv_has_required_columns_and_unique_symbols(df):
    for col in ["symbol", "name", "groups", "sector", "country", "aliases"]:
        assert col in df.columns
    assert df["symbol"].is_unique
    assert (df["name"].str.len() > 0).all()


@pytest.mark.parametrize("group,low,high", [
    (universe.SP500, 495, 510), (universe.SP100, 98, 104), (universe.NDX, 98, 104), (universe.TSX60, 58, 62),
])
def test_index_membership_sizes(df, group, low, high):
    assert low <= len(universe.members(df, group)) <= high


@pytest.mark.parametrize("sym", ["SPY", "QQQ", "VTI", "XIU.TO", "BTC-USD", "ETH-USD", "SOL-USD", "^GSPC", "^GSPTSE",
                                 "RY.TO", "SHOP.TO", "SHOP", "BRK-B", "NA.TO"])
def test_expected_symbols_present_in_yahoo_format(df, sym):
    assert universe.lookup(df, sym) is not None


def test_groups_are_assigned(df):
    assert universe.has_group(universe.lookup(df, "AAPL")["groups"], universe.NDX)
    assert universe.has_group(universe.lookup(df, "XIU.TO")["groups"], universe.ETF)
    assert universe.has_group(universe.lookup(df, "BTC-USD")["groups"], universe.CRYPTO)
    assert universe.lookup(df, "RY.TO")["country"] == "Canada"


# --- search ----------------------------------------------------------------------
@pytest.mark.parametrize("query,expected_first", [
    ("apple", ["AAPL"]),
    ("Apple", ["AAPL"]),
    ("APPLE INC", ["AAPL"]),
    ("aapl", ["AAPL"]),
    ("royal bank", ["RY", "RY.TO"]),
    ("Royal Bank of Canada", ["RY", "RY.TO"]),
    ("shopify", ["SHOP", "SHOP.TO"]),
    ("shop", ["SHOP", "SHOP.TO"]),
    ("shop.to", ["SHOP.TO"]),
    ("brk.b", ["BRK-B"]),
    ("BRK-B", ["BRK-B"]),
    ("google", ["GOOG", "GOOGL"]),
    ("bitcoin", ["BTC-USD"]),
])
def test_search_ranks_expected_matches_first(df, query, expected_first):
    got = syms(universe.search(query, df))
    assert sorted(got[: len(expected_first)]) == sorted(expected_first), got


def test_search_name_prefix_finds_all_candidates(df):
    assert {"MSFT", "MU", "MCHP"} <= set(syms(universe.search("micro", df)))


def test_search_partial_name_anywhere(df):
    assert "BNS.TO" in syms(universe.search("nova scotia", df))      # every word starts a word in the name
    assert "TD.TO" in syms(universe.search("toronto-dominion", df))  # punctuation ignored


def test_search_royal_bank_excludes_other_royals(df):
    assert "RCL" not in syms(universe.search("royal bank", df))     # Royal Caribbean: "bank" doesn't match


@pytest.mark.parametrize("query", ["", "   ", "!!!"])
def test_search_empty_query(df, query):
    assert universe.search(query, df) == []


def test_search_no_match(df):
    assert universe.search("zzqqxx", df) == []


def test_search_limit_and_shape(df):
    r = universe.search("bank", df, limit=3)
    assert len(r) == 3
    assert set(r[0]) == {"symbol", "name", "groups", "sector", "country"}


def test_search_on_small_custom_frame():
    small = universe.prepare(pd.DataFrame({
        "symbol": ["ABC", "ABC.TO", "XABC"], "name": ["Alpha Beta Corp", "Alpha Beta Corp", "Zeta Alpha Holdings"],
        "groups": ["S&P 500", "TSX 60", ""],
    }))
    assert syms(universe.search("abc", small)) == ["ABC", "ABC.TO"]   # exact ticker, then same ticker on the TSX
    assert syms(universe.search("alpha", small))[:2] == ["ABC", "ABC.TO"]     # name prefix beats word match
    assert syms(universe.search("alpha", small))[2] == "XABC"


# --- Yahoo fallback ------------------------------------------------------------------
def test_find_uses_local_first(df, monkeypatch):
    monkeypatch.setitem(FAKE_SEARCH, "apple", [{"symbol": "WRONG", "quoteType": "EQUITY"}])
    results, source = universe.find("apple", df)
    assert source == "local" and syms(results) == ["AAPL"]


def test_find_falls_back_to_yahoo(df, monkeypatch):
    monkeypatch.setitem(FAKE_SEARCH, "lightspeed", [
        {"symbol": "LSPD.TO", "longname": "Lightspeed Commerce Inc.", "quoteType": "EQUITY", "exchDisp": "Toronto"},
        {"symbol": "LSPD-OPT", "quoteType": "OPTION"},                       # filtered out
        {"shortname": "no symbol"},                                         # malformed, skipped
    ])
    results, source = universe.find("lightspeed", df)
    assert source == "yahoo"
    assert results == [{"symbol": "LSPD.TO", "name": "Lightspeed Commerce Inc.", "groups": "", "sector": "",
                        "country": "", "exchange": "Toronto"}]


def test_yahoo_search_failure_never_raises(df):
    assert universe.yahoo_search("boom") == []                 # FakeSearch raises for "boom"
    assert universe.find("boom", df) == ([], "none")


def test_yahoo_search_ignores_tiny_queries():
    assert universe.yahoo_search("a") == []


# --- browse groups ------------------------------------------------------------------
@pytest.mark.parametrize("label", list(universe.BROWSE_GROUPS))
def test_browse_groups_non_empty_and_sorted(df, label):
    rows = universe.browse_group(df, label)
    assert len(rows) > 0
    names = list(rows["name"].str.lower())
    assert names == sorted(names)


def test_browse_tech_contains_tech_only(df):
    rows = universe.browse_group(df, "Tech")
    assert {"AAPL", "MSFT", "SHOP.TO"} <= set(rows["symbol"])
    assert set(rows["sector"]) <= universe.TECH_SECTORS
