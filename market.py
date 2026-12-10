"""Market-wide data for the Home page (snapshot, weekly movers) and the stock-vs-index performance table.

Prices for many symbols are fetched in one batch (a thread pool of per-symbol history requests, which is what
yf.download does internally) and cached for 30 minutes. If Yahoo blocks the batch, the snapshot falls back to the
per-symbol chart endpoint (data.py); movers just show a friendly message.

Why not yf.download: it throws away each symbol's chart metadata, and that metadata holds the official close of the
latest session while Yahoo's daily bar still has Close = null (see data.fill_unfinalized_close). With yf.download,
US stocks were a day behind for hours after the close.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

import data
import universe

# (symbol, label, kind): kind "index" closes daily on its exchange; "crypto" trades 24/7 on UTC days
SNAPSHOT = [("^GSPC", "S&P 500", "index"), ("^IXIC", "Nasdaq", "index"), ("^DJI", "Dow Jones", "index"),
            ("^GSPTSE", "S&P/TSX", "index"), ("BTC-USD", "Bitcoin", "crypto")]
MARKET_TTL = 1800                     # 30 minutes
MOVERS_LOOKBACK_DAYS = 7              # "last week" = last close vs the last close on/before 7 calendar days earlier
MOVERS_STALE_DAYS = 3                 # skip symbols whose last close is > 3 days older than the batch's latest close
MOVERS_COUNT = 5
FETCH_WORKERS = 16                    # parallel history requests in a batch

# Movers universes: label -> (group in universe.csv, quick subset group or None)
MOVER_INDEXES = {
    "S&P 500": (universe.SP500, universe.SP100),   # full 500 is slow on Streamlit Cloud: default to the S&P 100
    "Nasdaq 100": (universe.NDX, None),
    "TSX 60": (universe.TSX60, None),
}

BENCHMARKS = {"US": ("^GSPC", "S&P 500"), "CA": ("^GSPTSE", "S&P/TSX Composite")}
# ETF used as a stand-in for the index's valuation (indices themselves have no P/E on Yahoo)
BENCHMARK_PE_PROXY = {"^GSPC": "SPY", "^GSPTSE": "XIU.TO"}


# ---------------------------------------------------------------------------
# Batched closes
# ---------------------------------------------------------------------------
def _daily(close: pd.Series | None) -> pd.Series | None:
    """Closes indexed by plain calendar date in the exchange's own time zone (so US, TSX and crypto line up by
    date, like yf.download's ignore_tz). NaN closes dropped."""
    if close is None:
        return None
    s = pd.to_numeric(close, errors="coerce").dropna()
    if s.empty:
        return None
    s = s.copy()
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index).date)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _symbol_closes(symbol: str, period: str) -> pd.Series | None:
    """One symbol's daily closes (latest session filled in from the quote metadata). None on any failure."""
    try:
        df = data.clean_history(data._history_via_ticker(symbol, period, None))
    except Exception:  # noqa: BLE001 - a failed symbol is just missing from the batch
        return None
    return None if df.empty else _daily(df["Close"])


def download_closes(symbols: list[str], period: str) -> pd.DataFrame:
    """One Close column per symbol that loaded, indexed by calendar date."""
    if not symbols:
        return pd.DataFrame()
    with ThreadPoolExecutor(max_workers=min(FETCH_WORKERS, len(symbols))) as pool:
        results = dict(zip(symbols, pool.map(lambda sym: _symbol_closes(sym, period), symbols)))
    series = {sym: s for sym, s in results.items() if s is not None}
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).sort_index()


@st.cache_data(ttl=MARKET_TTL, show_spinner=False)
def load_closes(symbols: tuple[str, ...], period: str) -> pd.DataFrame:
    """Batched daily closes. Raises DataUnavailable when nothing loaded, so an empty result is never cached."""
    closes = download_closes(list(symbols), period)
    if closes.empty:
        raise data.DataUnavailable("batched download returned nothing")
    return closes


# ---------------------------------------------------------------------------
# Snapshot strip
# ---------------------------------------------------------------------------
def last_change(series: pd.Series) -> dict:
    """Latest close and its change vs the previous close, with both dates (so a gap is visible)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    out = {"price": None, "change": None, "change_pct": None, "as_of": None, "prev_as_of": None}
    if s.empty:
        return out
    out.update(price=float(s.iloc[-1]), as_of=pd.Timestamp(s.index[-1]))
    if len(s) >= 2 and s.iloc[-2]:
        prev = float(s.iloc[-2])
        out.update(change=out["price"] - prev, change_pct=(out["price"] / prev - 1) * 100,
                   prev_as_of=pd.Timestamp(s.index[-2]))
    return out


def snapshot_rows(closes: pd.DataFrame, items=SNAPSHOT) -> list[dict]:
    rows = []
    for sym, label, kind in items:
        series = closes[sym] if sym in closes.columns else pd.Series(dtype=float)
        rows.append({"symbol": sym, "label": label, "kind": kind, **last_change(series)})
    return rows


def snapshot_date_note(row: dict) -> str:
    """Per-card date line, e.g. 'Dec 09 close · vs Dec 08' or 'Dec 10 UTC (24/7, day in progress) · vs Dec 08'."""
    if row.get("as_of") is None:
        return "No data"
    when = f"{row['as_of']:%b %d}"
    head = f"{when} UTC (24/7, day in progress)" if row.get("kind") == "crypto" else f"{when} close"
    return head + (f" · vs {row['prev_as_of']:%b %d}" if row.get("prev_as_of") is not None else "")


@st.cache_data(ttl=MARKET_TTL, show_spinner=False)
def _snapshot_fallback(symbol: str) -> pd.Series:
    """One symbol via the chart endpoint (single attempt). Raises if blocked, so failures aren't cached."""
    df = data.clean_history(data._history_via_chart(symbol, "5d", None))
    if df.empty:
        raise data.DataUnavailable(symbol)
    return _daily(df["Close"])


def load_snapshot() -> list[dict]:
    """Snapshot rows; price None for any symbol that couldn't be loaded. Never raises."""
    symbols = tuple(s for s, _, _ in SNAPSHOT)
    try:
        closes = load_closes(symbols, "5d")
    except Exception:  # noqa: BLE001
        closes = pd.DataFrame()
    rows = snapshot_rows(closes)
    for row in rows:
        if row["price"] is None:
            try:
                row.update(last_change(_snapshot_fallback(row["symbol"])))
            except Exception:  # noqa: BLE001
                pass
    return rows


# ---------------------------------------------------------------------------
# Weekly movers
# ---------------------------------------------------------------------------
def drop_stale(closes: pd.DataFrame, max_lag_days: int = MOVERS_STALE_DAYS) -> tuple[pd.DataFrame, list[str]]:
    """Remove symbols whose last close is more than `max_lag_days` calendar days older than the newest last close in
    the batch (halted, delisted or no longer updated on Yahoo). Their "week" would be a different week.
    Returns (fresh closes, skipped symbols)."""
    last_dates = {c: closes[c].dropna().index.max() for c in closes.columns if closes[c].notna().any()}
    if not last_dates:
        return closes, []
    latest = max(last_dates.values())
    stale = sorted(c for c, d in last_dates.items() if (latest - d) > pd.Timedelta(days=max_lag_days))
    return closes.drop(columns=stale), stale


def compute_movers(closes: pd.DataFrame, lookback_days: int = MOVERS_LOOKBACK_DAYS) -> pd.DataFrame:
    """Return over the last `lookback_days` calendar days for every column, sorted best first.

    Base price = last close on/before (latest date - lookback_days). Symbols without enough history are skipped.
    Columns: symbol, last, last_date, base, base_date, change_pct.
    """
    rows = []
    for sym in closes.columns:
        s = pd.to_numeric(closes[sym], errors="coerce").dropna()
        if len(s) < 2:
            continue
        end = s.index[-1]
        past = s[s.index <= end - pd.Timedelta(days=lookback_days)]
        if past.empty or not past.iloc[-1]:
            continue
        rows.append({"symbol": sym, "last": float(s.iloc[-1]), "last_date": end, "base": float(past.iloc[-1]),
                     "base_date": past.index[-1], "change_pct": (s.iloc[-1] / past.iloc[-1] - 1) * 100})
    out = pd.DataFrame(rows, columns=["symbol", "last", "last_date", "base", "base_date", "change_pct"])
    return out.sort_values("change_pct", ascending=False, ignore_index=True)


def top_movers(movers: pd.DataFrame, n: int = MOVERS_COUNT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(gainers, losers): up to n each, gainers > 0 only and losers < 0 only, so a flat week shows no fake movers."""
    gainers = movers[movers["change_pct"] > 0].head(n)
    losers = movers[movers["change_pct"] < 0].sort_values("change_pct").head(n)
    return gainers.reset_index(drop=True), losers.reset_index(drop=True)


def mover_symbols(df: pd.DataFrame, index_label: str, full: bool) -> list[str]:
    group, quick = MOVER_INDEXES[index_label]
    rows = universe.members(df, quick if (quick and not full) else group)
    return sorted(rows["symbol"])


@st.cache_data(ttl=MARKET_TTL, show_spinner=False)
def load_movers(symbols: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """(movers, stale symbols skipped) over ~1 month of batched closes.
    Raises DataUnavailable if nothing loaded (not cached)."""
    fresh, stale = drop_stale(load_closes(symbols, "1mo"))
    return compute_movers(fresh), stale


# ---------------------------------------------------------------------------
# Performance vs benchmark index
# ---------------------------------------------------------------------------
PERF_PERIODS = ["1W", "1M", "YTD", "1Y"]


def benchmark_for(ticker: str) -> tuple[str, str]:
    """TSX listings compare against the S&P/TSX Composite, everything else against the S&P 500."""
    return BENCHMARKS["CA"] if ticker.upper().endswith(".TO") else BENCHMARKS["US"]


def period_return(close: pd.Series | None, period: str) -> float | None:
    """% return from the base close to the last close. Base = last close on/before:
    1W: 7 days earlier · 1M: 1 month earlier · YTD: the previous year's last close · 1Y: 1 year earlier.
    None when there isn't enough history (never a partial-period number)."""
    if close is None:
        return None
    s = pd.to_numeric(close, errors="coerce").dropna()
    if len(s) < 2:
        return None
    end = s.index[-1]
    if period == "1W":
        past = s[s.index <= end - pd.Timedelta(days=7)]
    elif period == "1M":
        past = s[s.index <= end - pd.DateOffset(months=1)]
    elif period == "YTD":
        past = s[s.index.year < end.year]
    elif period == "1Y":
        past = s[s.index <= end - pd.DateOffset(years=1)]
    else:
        raise ValueError(period)
    if past.empty or not past.iloc[-1]:
        return None
    return round(float(s.iloc[-1] / past.iloc[-1] - 1) * 100, 2)


def performance_vs_benchmark(stock_close: pd.Series | None, bench_close: pd.Series | None) -> list[dict]:
    """One row per period: stock %, benchmark %, and the difference in percentage points (None if either missing).

    Both series are cut at their latest COMMON date first, so the two returns always cover the same window
    (e.g. if the index already has today's close but the stock's last bar is yesterday's).
    """
    stock, bench = _daily(stock_close), _daily(bench_close)
    through = None
    if stock is not None and bench is not None:
        end = min(stock.index[-1], bench.index[-1])
        stock, bench = stock[stock.index <= end], bench[bench.index <= end]
        through = end.date().isoformat()
    elif stock is not None:
        through = stock.index[-1].date().isoformat()
    rows = []
    for p in PERF_PERIODS:
        s, b = period_return(stock, p), period_return(bench, p)
        diff = round(s - b, 2) if s is not None and b is not None else None
        rows.append({"period": p, "stock_return_pct": s, "benchmark_return_pct": b, "difference_pct_points": diff,
                     "through_date": through})
    return rows


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_benchmark_valuation(benchmark_symbol: str) -> dict:
    """Trailing P/E of an ETF that tracks the benchmark (Yahoo has no P/E for the index itself). Never raises."""
    proxy = BENCHMARK_PE_PROXY.get(benchmark_symbol)
    pe = None
    if proxy:
        try:
            pe = data._num(data.load_info(proxy).get("trailingPE"))
            if pe is None:   # .info blocked (e.g. on cloud hosts): try Yahoo quoteSummary directly
                import company_data  # noqa: PLC0415 - optional layer, imported lazily

                result, _ = company_data._run_layer("quoteSummary", proxy, company_data._quote_summary, proxy)
                pe = data._num((result or ({},))[0].get("trailingPE"))
        except Exception:  # noqa: BLE001
            pe = None
    return {"proxy_etf": proxy, "trailing_pe": round(pe, 2) if pe else None}

