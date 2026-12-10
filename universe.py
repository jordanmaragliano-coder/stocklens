"""The searchable symbol list (assets/universe.csv) and company-name search.

The CSV is built by scripts/build_universe.py from the S&P 500, S&P 100, Nasdaq-100 and S&P/TSX 60 constituent
lists, plus hand-picked ETFs, crypto, indices and US listings of big Canadian companies.
Columns: symbol, name, groups (";"-separated), sector, country, aliases (other names people search for, e.g.
"Google" for GOOGL).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

UNIVERSE_PATH = Path(__file__).resolve().parent / "assets" / "universe.csv"

# Index membership values used in the "groups" column
SP500, SP100, NDX, TSX60 = "S&P 500", "S&P 100", "Nasdaq 100", "TSX 60"
ETF, CRYPTO, INDEX, US_LISTED_CA = "ETF", "Crypto", "Index", "US-listed Canadian"

TECH_SECTORS = {"Information Technology", "Technology"}

# Browse tabs on the Home page: label -> (description, filter)
BROWSE_GROUPS: dict[str, str] = {
    "US large caps": "The S&P 100: the biggest US companies.",
    "Canada (TSX)": "The S&P/TSX 60: the biggest companies on the Toronto Stock Exchange (prices in CAD).",
    "Tech": "Technology companies from the S&P 500, Nasdaq-100 and TSX 60.",
    "ETFs": "Popular exchange-traded funds: one ticker that holds a whole basket of stocks or bonds.",
    "Crypto": "Major cryptocurrencies, priced in USD. They trade 24/7 and can be very volatile.",
}


@st.cache_data(show_spinner=False)
def load_universe(path: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or UNIVERSE_PATH, dtype=str, keep_default_na=False)
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the helper columns search needs (works on any frame with symbol/name/groups)."""
    df = df.copy()
    for col in ("symbol", "name", "groups", "sector", "country", "aliases"):
        if col not in df.columns:
            df[col] = ""
    df["symbol"] = df["symbol"].str.strip().str.upper()
    df["k_name"] = df["name"].map(_norm)
    df["k_alias"] = df["aliases"].map(_norm)
    df["k_sym"] = df["symbol"].map(_sym_key)
    df["k_base"] = df["symbol"].map(lambda s: _sym_key(s.split(".")[0]) if not s.startswith("^") else _sym_key(s))
    df["k_ngroups"] = df["groups"].map(lambda g: len([x for x in g.split(";") if x]))
    return df


def _norm(text: str) -> str:
    """Lowercase, punctuation -> spaces (keeps '&'), single spaces. 'Alphabet Inc. (Class A)' -> 'alphabet inc class a'."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w&]+", " ", str(text).lower())).strip()


def _sym_key(sym: str) -> str:
    """'brk.b' / 'BRK-B' -> 'BRKB'; '^gspc' -> 'GSPC'. Lets users type a symbol with either separator."""
    return re.sub(r"[^A-Z0-9]", "", str(sym).upper())


def has_group(groups: str, group: str) -> bool:
    return group in str(groups).split(";")


def members(df: pd.DataFrame, group: str) -> pd.DataFrame:
    return df[df["groups"].map(lambda g: has_group(g, group))]


def browse_group(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Rows for a Home-page browse tab, sorted by name."""
    if label == "US large caps":
        out = members(df, SP100)
    elif label == "Canada (TSX)":
        out = members(df, TSX60)
    elif label == "Tech":
        listed = df["groups"].map(lambda g: any(has_group(g, x) for x in (SP500, NDX, TSX60)))
        out = df[listed & df["sector"].isin(TECH_SECTORS)]
    elif label == "ETFs":
        out = members(df, ETF)
    elif label == "Crypto":
        out = members(df, CRYPTO)
    else:
        raise KeyError(label)
    return out.sort_values("name", key=lambda s: s.str.lower())


def lookup(df: pd.DataFrame, symbol: str) -> dict | None:
    row = df[df["symbol"] == str(symbol).upper()]
    return None if row.empty else _public(row.iloc[0])


def _public(row) -> dict:
    return {"symbol": row["symbol"], "name": row["name"], "groups": row["groups"], "sector": row["sector"],
            "country": row["country"]}


def search(query: str, df: pd.DataFrame, limit: int = 8) -> list[dict]:
    """Case-insensitive name/ticker search over the universe, best matches first.

    Ranking (lower is better):
      0 exact ticker ("aapl"), or exact ticker ignoring the exchange suffix ("shop" -> SHOP and SHOP.TO)
      1 company name (or an alias like "Google") starts with the query ("apple", "royal bank")
      2 ticker starts with the query
      3 every query word starts a word in the name ("bank montreal", "nova scotia")
      4 the query appears anywhere in the name
    Ties: listings in more indexes first (a rough popularity proxy), then shorter ticker.
    """
    q = _norm(query)
    qsym = _sym_key(query)
    if not q and not qsym:
        return []
    words = q.split()
    scored = []
    for row in df.itertuples(index=False):
        if qsym and (row.k_sym == qsym or row.k_base == qsym):
            score = 0
        elif q and (row.k_name.startswith(q) or (row.k_alias and row.k_alias.startswith(q))):
            score = 1
        elif qsym and len(qsym) >= 2 and row.k_sym.startswith(qsym):
            score = 2
        elif words and all(re.search(rf"(?<!\w){re.escape(w)}", row.k_name) for w in words):
            score = 3
        elif len(q) >= 3 and q in row.k_name:
            score = 4
        else:
            continue
        scored.append((score, -row.k_ngroups, len(row.symbol), row.symbol, row))
    scored.sort(key=lambda t: t[:4])
    return [_public(t[4]._asdict()) for t in scored[:limit]]


# ---------------------------------------------------------------------------
# Fallback: Yahoo's own search (only when the bundled list has no match)
# ---------------------------------------------------------------------------
_YAHOO_TYPES = {"EQUITY", "ETF", "INDEX", "CRYPTOCURRENCY", "MUTUALFUND"}


def parse_yahoo_quotes(quotes) -> list[dict]:
    out = []
    for q in quotes or []:
        if not isinstance(q, dict) or not q.get("symbol"):
            continue
        if q.get("quoteType") and q["quoteType"] not in _YAHOO_TYPES:
            continue
        out.append({
            "symbol": str(q["symbol"]).upper(),
            "name": q.get("longname") or q.get("shortname") or q["symbol"],
            "groups": "",
            "sector": q.get("sector") or q.get("sectorDisp") or "",
            "country": "",
            "exchange": q.get("exchDisp") or q.get("exchange") or "",
        })
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def yahoo_search(query: str, limit: int = 8) -> list[dict]:
    """Yahoo Finance search via yfinance. Never raises: any failure (blocked, offline, odd response) -> []."""
    query = (query or "").strip()
    if len(query) < 2:
        return []
    try:
        s = yf.Search(query, max_results=limit, news_count=0, lists_count=0, include_cb=False,
                      recommended=0, timeout=10, raise_errors=False)
        return parse_yahoo_quotes(getattr(s, "quotes", None))[:limit]
    except Exception:  # noqa: BLE001
        return []


def find(query: str, df: pd.DataFrame, limit: int = 8) -> tuple[list[dict], str]:
    """Search results and where they came from: ('local' | 'yahoo' | 'none')."""
    local = search(query, df, limit)
    if local:
        return local, "local"
    remote = yahoo_search(query, limit)
    return (remote, "yahoo") if remote else ([], "none")
