"""Rebuild assets/universe.csv (the searchable list of symbols) from Wikipedia's index constituent tables.

Usage:
    python scripts/build_universe.py                 # download the pages from Wikipedia
    python scripts/build_universe.py --html-dir DIR  # use saved pages: sp500.html, sp100.html, ndx.html, tsx60.html

Index membership changes a few times a year; re-run this to refresh the CSV and commit the result.
ETFs, crypto, indices and US listings of big Canadian companies are maintained by hand below.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "assets" / "universe.csv"
PAGES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp100": "https://en.wikipedia.org/wiki/S%26P_100",
    "ndx": "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
    "tsx60": "https://en.wikipedia.org/wiki/S%26P/TSX_60",
}

# (symbol, name, groups, sector, country)
ETFS = [
    ("SPY", "SPDR S&P 500 ETF Trust", "US broad market"), ("VOO", "Vanguard S&P 500 ETF", "US broad market"),
    ("IVV", "iShares Core S&P 500 ETF", "US broad market"), ("VTI", "Vanguard Total Stock Market ETF", "US broad market"),
    ("QQQ", "Invesco QQQ Trust (Nasdaq-100)", "US growth / tech"), ("DIA", "SPDR Dow Jones Industrial Average ETF", "US broad market"),
    ("IWM", "iShares Russell 2000 ETF", "US small caps"), ("SCHD", "Schwab US Dividend Equity ETF", "US dividends"),
    ("VYM", "Vanguard High Dividend Yield ETF", "US dividends"), ("VEA", "Vanguard FTSE Developed Markets ETF", "International"),
    ("VWO", "Vanguard FTSE Emerging Markets ETF", "International"), ("VXUS", "Vanguard Total International Stock ETF", "International"),
    ("BND", "Vanguard Total Bond Market ETF", "Bonds"), ("AGG", "iShares Core US Aggregate Bond ETF", "Bonds"),
    ("TLT", "iShares 20+ Year Treasury Bond ETF", "Bonds"), ("GLD", "SPDR Gold Shares", "Commodities"),
    ("SLV", "iShares Silver Trust", "Commodities"), ("VNQ", "Vanguard Real Estate ETF", "Real estate"),
    ("XLK", "Technology Select Sector SPDR Fund", "US sector"), ("XLF", "Financial Select Sector SPDR Fund", "US sector"),
    ("XLE", "Energy Select Sector SPDR Fund", "US sector"), ("XLV", "Health Care Select Sector SPDR Fund", "US sector"),
    ("SMH", "VanEck Semiconductor ETF", "US sector"), ("ARKK", "ARK Innovation ETF", "US growth / tech"),
    ("XIU.TO", "iShares S&P/TSX 60 Index ETF", "Canada broad market"), ("XIC.TO", "iShares Core S&P/TSX Capped Composite Index ETF", "Canada broad market"),
    ("VCN.TO", "Vanguard FTSE Canada All Cap Index ETF", "Canada broad market"), ("ZCN.TO", "BMO S&P/TSX Capped Composite Index ETF", "Canada broad market"),
    ("VFV.TO", "Vanguard S&P 500 Index ETF (CAD)", "US broad market"), ("ZSP.TO", "BMO S&P 500 Index ETF (CAD)", "US broad market"),
    ("XQQ.TO", "iShares Nasdaq 100 Index ETF (CAD-Hedged)", "US growth / tech"), ("XEQT.TO", "iShares Core Equity ETF Portfolio", "All-in-one"),
    ("VEQT.TO", "Vanguard All-Equity ETF Portfolio", "All-in-one"), ("VGRO.TO", "Vanguard Growth ETF Portfolio", "All-in-one"),
    ("VBAL.TO", "Vanguard Balanced ETF Portfolio", "All-in-one"), ("ZEB.TO", "BMO Equal Weight Banks Index ETF", "Canada sector"),
    ("XEI.TO", "iShares S&P/TSX Composite High Dividend Index ETF", "Canada dividends"), ("ZAG.TO", "BMO Aggregate Bond Index ETF", "Bonds"),
    ("XBB.TO", "iShares Core Canadian Universe Bond Index ETF", "Bonds"),
]
CRYPTO = [
    ("BTC-USD", "Bitcoin USD"), ("ETH-USD", "Ethereum USD"), ("SOL-USD", "Solana USD"), ("XRP-USD", "XRP USD"),
    ("DOGE-USD", "Dogecoin USD"), ("ADA-USD", "Cardano USD"),
]
INDICES = [
    ("^GSPC", "S&P 500 Index", "US"), ("^IXIC", "Nasdaq Composite Index", "US"), ("^NDX", "Nasdaq-100 Index", "US"),
    ("^DJI", "Dow Jones Industrial Average", "US"), ("^RUT", "Russell 2000 Index", "US"),
    ("^VIX", "CBOE Volatility Index (VIX)", "US"), ("^GSPTSE", "S&P/TSX Composite Index", "Canada"),
]
# US listings of large Canadian companies, so "shopify" finds both SHOP and SHOP.TO
US_LISTED_CANADIAN = ["SHOP", "RY", "TD", "BMO", "BNS", "CM", "ENB", "CNQ", "CP", "CNI", "SU", "TRI", "BN", "MFC",
                      "NTR", "SLF", "CVE", "TRP", "CCO", "AEM", "WPM", "FNV", "QSR", "CLS", "OTEX", "MG", "TECK"]

# Common names people search for that aren't in the official company name
ALIASES = {
    "GOOGL": "Google", "GOOG": "Google", "META": "Facebook", "BRK-B": "Berkshire", "RY": "RBC", "RY.TO": "RBC",
    "TD": "TD Bank", "TD.TO": "TD Bank", "BMO": "BMO", "BMO.TO": "BMO", "BNS": "Scotiabank", "BNS.TO": "Scotiabank",
    "CM": "CIBC", "CM.TO": "CIBC", "CNI": "CN Rail", "CNR.TO": "CN Rail", "CP": "CPKC", "CP.TO": "CPKC",
    "BTC-USD": "BTC", "ETH-USD": "ETH", "SOL-USD": "SOL", "KO": "Coke", "XOM": "Exxon", "WMT": "Walmart",
    "^GSPC": "SPX", "^GSPTSE": "TSX", "^DJI": "Dow", "^IXIC": "Nasdaq", "ATD.TO": "Couche-Tard Circle K",
    "QSR.TO": "Tim Hortons Burger King", "QSR": "Tim Hortons Burger King", "L.TO": "Loblaws", "DOL.TO": "Dollarama",
}


def _read(name: str, html_dir: Path | None) -> list[pd.DataFrame]:
    if html_dir:
        html = (html_dir / f"{name}.html").read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(PAGES[name], headers={"User-Agent": "Mozilla/5.0 (StockLens universe builder)"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    return pd.read_html(io.StringIO(html), keep_default_na=False)  # keep National Bank's "NA" as a string


def _table(tables: list[pd.DataFrame], *cols: str) -> pd.DataFrame:
    for t in tables:
        if all(c in t.columns for c in cols) and len(t) > 40:
            return t
    raise ValueError(f"no table with columns {cols}")


def yahoo_us(sym: str) -> str:
    return sym.strip().replace(".", "-")           # BRK.B -> BRK-B


def yahoo_tsx(sym: str) -> str:
    return sym.strip().replace(".UN", "-UN").replace(".", "-") + ".TO"   # CTC.A -> CTC-A.TO, BIP.UN -> BIP-UN.TO


def build(html_dir: Path | None) -> pd.DataFrame:
    rows: dict[str, dict] = {}

    def add(symbol, name, group, sector="", country=""):
        r = rows.setdefault(symbol, {"symbol": symbol, "name": name, "groups": [], "sector": sector, "country": country})
        if group not in r["groups"]:
            r["groups"].append(group)
        r["sector"] = r["sector"] or sector
        r["country"] = r["country"] or country

    sp = _table(_read("sp500", html_dir), "Symbol", "Security", "GICS Sector")
    for _, r in sp.iterrows():
        add(yahoo_us(r["Symbol"]), r["Security"], "S&P 500", r["GICS Sector"], "US")
    sp100 = _table(_read("sp100", html_dir), "Symbol", "Name")
    for _, r in sp100.iterrows():
        add(yahoo_us(r["Symbol"]), r["Name"], "S&P 100", r.get("Sector", ""), "US")
    ndx = _table(_read("ndx", html_dir), "Ticker", "Company")
    sector_col = next((c for c in ndx.columns if str(c).startswith("ICB Industry")), None)
    for _, r in ndx.iterrows():
        add(yahoo_us(r["Ticker"]), r["Company"], "Nasdaq 100", r[sector_col] if sector_col else "", "US")
    tsx = _table(_read("tsx60", html_dir), "Symbol", "Company", "Sector")
    for _, r in tsx.iterrows():
        if str(r["Symbol"]).strip():
            add(yahoo_tsx(r["Symbol"]), r["Company"], "TSX 60", r["Sector"], "Canada")

    tsx_names = {s.removesuffix(".TO"): rows[s]["name"] for s in rows if s.endswith(".TO")}
    for sym in US_LISTED_CANADIAN:
        tsx_sym = sym if sym in tsx_names else {"CNI": "CNR", "TECK": "TECK-B", "AEM": "AEM", "MG": "MG"}.get(sym, sym)
        name = tsx_names.get(tsx_sym)
        if name:
            add(sym, name, "US-listed Canadian", rows[f"{tsx_sym}.TO"]["sector"], "Canada")
    for sym, name, category in ETFS:
        add(sym, name, "ETF", category, "Canada" if sym.endswith(".TO") else "US")
    for sym, name in CRYPTO:
        add(sym, name, "Crypto", "Cryptocurrency", "")
    for sym, name, country in INDICES:
        add(sym, name, "Index", "Index", country)

    df = pd.DataFrame(rows.values())
    df["groups"] = df["groups"].map(";".join)
    df["aliases"] = df["symbol"].map(ALIASES).fillna("")
    return df.sort_values("symbol").reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-dir", type=Path, default=None)
    args = ap.parse_args()
    out = build(args.html_dir)
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out)} rows to {OUT}")
    print(out["groups"].str.split(";").explode().value_counts().to_string())
