"""Layered company data: key stats, fundamentals, profile and analyst data from several independent sources.

Why: on Streamlit Cloud Yahoo blocks some requests from the shared IPs (yfinance's `.info` / quoteSummary need a
cookie + "crumb"), while the chart endpoint keeps working. So each field is filled by the first layer that has it:

  1. yfinance `.info`                          (data.load_info; the chart meta fills the quote if .info is blocked)
  2. Yahoo quoteSummary, called directly       (curl_cffi impersonating Chrome, cookie + crumb, query1 then query2)
  3. computed from Yahoo statements            (fundamentals-timeseries endpoint called directly, which needs no
                                                crumb and reports each value's currency; yfinance's statement
                                                methods as a fallback) and from Yahoo price history (dividend
                                                yield from dividend events, beta from 2y of weekly returns)
  4. computed from SEC EDGAR filings           (US filers only: companyfacts XBRL, CIK via company_tickers.json)

Every value in `CompanyData.info` is in yfinance `.info` units (margins/ROE/growth are fractions, dividendYield
and netExpenseRatio are percentages, debtToEquity is a percentage), so the rest of the app reads one shape.
`sources[field]` says which layer filled it; `reasons[field]` says why a needed field is still missing.
Nothing is ever guessed: a value no layer can produce stays missing.

Caching: every network layer caches only SUCCESSFUL responses (st.cache_data, 1 hour; exceptions aren't cached).
A failed layer is skipped for FAILURE_COOLDOWN_SECONDS so a blocked source isn't re-hit on every Streamlit rerun.
"""

from __future__ import annotations

import datetime as dt
import re
import threading
import time
from dataclasses import dataclass, field

import pandas as pd
import streamlit as st
import yfinance as yf

import data
from formatting import missing

# ---------------------------------------------------------------------------
# Source labels (shown in the UI and sent to the AI)
# ---------------------------------------------------------------------------
SRC_INFO = "yfinance info"
SRC_CHART = "Yahoo chart"
SRC_QS = "Yahoo quoteSummary (direct)"
SRC_STATEMENTS = "computed from Yahoo statements"
SRC_PRICES = "computed from Yahoo price history"
SRC_SEC = "computed from SEC filings"
SRC_SEC_SIC = "SEC EDGAR (SIC industry description)"
SRC_UNIVERSE = "StockLens symbol list"
MISSING = "missing"
NOT_REPORTED = "not reported by any source StockLens could reach (see Data sources)"
COMPUTED_SOURCES = {SRC_STATEMENTS, SRC_PRICES, SRC_SEC}

CACHE_TTL = 3600
SEC_TICKERS_TTL = 86400
FAILURE_COOLDOWN_SECONDS = 120
HTTP_TIMEOUT = 10
SEC_USER_AGENT = "StockLens student project jordanmaragliano-coder@users.noreply.github.com"
QS_MODULES = ("price", "summaryDetail", "defaultKeyStatistics", "financialData", "assetProfile", "calendarEvents",
              "recommendationTrend", "fundProfile")

EQUITY, ETF, CRYPTO, INDEX = "EQUITY", "ETF", "CRYPTOCURRENCY", "INDEX"
TYPE_NAMES = {EQUITY: "stock", ETF: "ETF", CRYPTO: "cryptocurrency", INDEX: "market index",
              "MUTUALFUND": "mutual fund", "CURRENCY": "currency", "FUTURE": "futures contract"}
_UNIVERSE_TYPES = {"ETF": ETF, "Crypto": CRYPTO, "Index": INDEX}

# Fields per group (yfinance .info keys)
FUNDAMENTAL_FIELDS = ["trailingPE", "forwardPE", "priceToSalesTrailing12Months", "priceToBook",
                      "grossMargins", "operatingMargins", "profitMargins", "returnOnEquity",
                      "revenueGrowth", "earningsGrowth", "totalDebt", "totalCash", "debtToEquity", "currentRatio"]
GROUP_FIELDS = {
    "key_stats": ["marketCap", "trailingPE", "dividendYield", "beta"],
    "company_profile": ["sector", "industry", "country", "fullTimeEmployees", "longBusinessSummary"],
    "fundamentals": FUNDAMENTAL_FIELDS,
    "analyst_views": ["numberOfAnalystOpinions", "targetMeanPrice", "targetMedianPrice", "targetHighPrice",
                      "targetLowPrice", "recommendationKey", "recommendationMean"],
    "fund_stats": ["netExpenseRatio", "yield", "totalAssets", "trailingPE", "category", "fundFamily",
                   "longBusinessSummary"],
    "crypto_stats": ["marketCap", "circulatingSupply", "maxSupply", "volume24Hr"],
}
GROUPS_BY_TYPE = {
    EQUITY: ["key_stats", "company_profile", "fundamentals", "analyst_views"],
    ETF: ["fund_stats"],
    CRYPTO: ["crypto_stats"],
}
# The fields whose absence makes us try the next layer (profile/analyst gaps alone only justify quoteSummary).
NEEDED = {
    EQUITY: GROUP_FIELDS["key_stats"] + FUNDAMENTAL_FIELDS + ["financialCurrency", "sector", "industry",
                                                              "longBusinessSummary", "numberOfAnalystOpinions",
                                                              "targetMeanPrice", "recommendationKey"],
    ETF: ["netExpenseRatio", "yield", "totalAssets", "trailingPE"],
    CRYPTO: ["marketCap", "circulatingSupply", "volume24Hr"],
}
STATEMENT_FIELDS = set(FUNDAMENTAL_FIELDS) | {"marketCap"}

# Banks, insurers, brokers...: borrowing is their business (deposits, policies), so these ratios say nothing useful.
# Yahoo's own value is kept if it has one; StockLens never computes one or reports it as missing.
LEVERAGE_FIELDS = ("debtToEquity", "currentRatio")
FINANCIAL_SECTORS = {"financial services", "financials", "financial"}
_BANK_RE = re.compile(r"\bbank(s|ing)?\b|\bsavings institution", re.IGNORECASE)
_FINANCIAL_RE = re.compile(
    r"\bbank(s|ing)?\b|\bsavings institution|\binsurance\b|\bcapital markets\b|\basset management\b|"
    r"\bcredit (services|institutions?)\b|\b(security|commodity) brokers\b|\bfinancial (services|conglomerates?)\b|"
    r"\bfinance services\b", re.IGNORECASE)


def is_financial(sector: str | None, industry: str | None) -> bool:
    """A bank, insurer, broker or other financial company, by sector or by industry name."""
    return (sector or "").strip().lower() in FINANCIAL_SECTORS or bool(_FINANCIAL_RE.search(industry or ""))


def not_meaningful_text(industry: str | None) -> str:
    return "not meaningful for " + ("banks" if _BANK_RE.search(industry or "") else "financial companies")

# Currencies quoted in a sub-unit (London pence etc.): (major currency, units per major)
SUBUNITS = {"GBp": ("GBP", 100), "GBX": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100)}


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
@dataclass
class CompanyData:
    ticker: str
    quote_type: str = ""                                   # EQUITY / ETF / CRYPTOCURRENCY / INDEX / ... or ""
    info: dict = field(default_factory=dict)                # merged values, yfinance .info units
    sources: dict = field(default_factory=dict)             # field -> source label
    details: dict = field(default_factory=dict)             # field -> how it was computed (computed fields only)
    reasons: dict = field(default_factory=dict)             # field -> why it is missing
    not_meaningful: dict = field(default_factory=dict)      # field -> "not meaningful for banks" (instead of a value)
    layers: list = field(default_factory=list)              # [{"layer", "status", "detail"}]
    rec_counts: dict | None = None                          # analyst rating counts from quoteSummary
    earnings_dates: list = field(default_factory=list)      # from quoteSummary calendarEvents

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.quote_type, "security")

    @property
    def is_company(self) -> bool:
        return self.quote_type in (EQUITY, "")

    @property
    def is_financial(self) -> bool:
        return self.is_company and is_financial(self.info.get("sector"), self.info.get("industry"))

    @property
    def financial_currency(self) -> str | None:
        return self.info.get("financialCurrency") or None

    def source(self, key: str) -> str:
        return self.sources.get(key, MISSING)

    def source_note(self, key: str) -> str | None:
        """'Source: computed from SEC filings (…)' for values StockLens computed or took from a non-Yahoo source.

        None for Yahoo's own figures (yfinance info, the chart, or the same summary data fetched directly): those
        are shown in the per-group "Data sources" line instead of on every card.
        """
        src = self.sources.get(key)
        if src in (None, MISSING, SRC_INFO, SRC_CHART, SRC_QS):
            return None
        detail = self.details.get(key)
        return f"Source: {src}" + (f" ({detail})" if detail else "")

    def group_summary(self, group: str) -> str:
        """'yfinance info' or 'computed from Yahoo statements (10), Yahoo quoteSummary (direct) (2), missing (2)'."""
        counts: dict[str, int] = {}
        for key in GROUP_FIELDS[group]:
            src = (self.not_meaningful.get(key) or MISSING) if missing(self.info.get(key)) \
                else self.sources.get(key, MISSING)
            counts[src] = counts.get(src, 0) + 1
        if len(counts) == 1:
            return next(iter(counts))
        return ", ".join(f"{src} ({n})" for src, n in sorted(counts.items(), key=lambda kv: (kv[0] == MISSING, kv[0].startswith("not meaningful"), -kv[1])))

    def data_sources(self) -> dict:
        """Per group: where the values came from (for the AI payload and the 'Data sources' line)."""
        groups = GROUPS_BY_TYPE.get(self.quote_type, [])
        return {g: self.group_summary(g) for g in groups}


# ---------------------------------------------------------------------------
# Failure cooldown (failures are never cached; this only stops hammering a blocked source every rerun)
# ---------------------------------------------------------------------------
_failed_at: dict[tuple, float] = {}
_lock = threading.Lock()


def _in_cooldown(key: tuple) -> bool:
    with _lock:
        t = _failed_at.get(key)
    return t is not None and time.monotonic() - t < FAILURE_COOLDOWN_SECONDS


def _mark_failed(key: tuple) -> None:
    with _lock:
        _failed_at[key] = time.monotonic()


def _clear_failed(key: tuple) -> None:
    with _lock:
        _failed_at.pop(key, None)


def reset_cooldowns() -> None:
    with _lock:
        _failed_at.clear()


def _short_error(e: Exception) -> str:
    text = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return text[:80]


def _run_layer(name: str, key: str, fn, *args):
    """(result, status). Exceptions -> (None, 'failed: ...') and a cooldown; nothing is cached for failures."""
    ck = (name, key)
    if _in_cooldown(ck):
        return None, "skipped (failed a moment ago, will retry shortly)"
    try:
        result = fn(*args)
    except Exception as e:  # noqa: BLE001 - any failure just means "try the next layer"
        _mark_failed(ck)
        return None, f"failed ({_short_error(e)})"
    _clear_failed(ck)
    return result, "ok"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if missing(v) else v


def _raw(v):
    """quoteSummary values are {"raw": 1.2, "fmt": "1.20"} (or {} when empty)."""
    if isinstance(v, dict):
        return v.get("raw") if "raw" in v else None
    return v


def detect_quote_type(*candidates, groups: str = "") -> str:
    """First non-empty quote type from any source (info, quoteSummary, chart meta), else the universe group."""
    for c in candidates:
        if isinstance(c, str) and c.strip():
            c = c.strip().upper()
            return {"CRYPTO": CRYPTO, "MUTUAL_FUND": "MUTUALFUND"}.get(c, c)
    for group, qt in _UNIVERSE_TYPES.items():
        if group in [g.strip() for g in (groups or "").split(";")]:
            return qt
    return ""


# ---------------------------------------------------------------------------
# Layer 2: Yahoo quoteSummary, direct (cookie + crumb)
# ---------------------------------------------------------------------------
class _CrumbSession:
    """A curl_cffi session (Chrome impersonation) with Yahoo's A3 cookie and the matching crumb."""

    def __init__(self):
        self.session = None
        self.crumb = None
        self.lock = threading.Lock()

    def get(self, refresh: bool = False):
        with self.lock:
            if refresh or not self.crumb:
                from curl_cffi import requests as curl_requests  # noqa: PLC0415 - installed with yfinance

                s = curl_requests.Session(impersonate="chrome")
                s.get("https://fc.yahoo.com", timeout=HTTP_TIMEOUT, allow_redirects=True)  # 404 is fine: sets A3
                crumb = None
                for host in data.CHART_HOSTS:
                    r = s.get(f"https://{host}/v1/test/getcrumb", timeout=HTTP_TIMEOUT)
                    text = (r.text or "").strip()
                    if r.status_code == 200 and text and "<" not in text and " " not in text:
                        crumb = text
                        break
                if not crumb:
                    raise RuntimeError("no crumb from Yahoo")
                self.session, self.crumb = s, crumb
            return self.session, self.crumb


_crumbs = _CrumbSession()


def _yahoo_quote_summary_json(ticker: str, modules: tuple[str, ...] = QS_MODULES) -> dict:
    """Raw quoteSummary result for one symbol (query1, then query2). Raises on any failure."""
    last: Exception | None = None
    for refresh in (False, True):            # a stale crumb gives 401 "Invalid Crumb": get a new one once
        session, crumb = _crumbs.get(refresh=refresh)
        for host in data.CHART_HOSTS:
            try:
                r = session.get(f"https://{host}/v10/finance/quoteSummary/{ticker}",
                                params={"modules": ",".join(modules), "crumb": crumb}, timeout=HTTP_TIMEOUT)
                body = r.json() or {}
                qs = body.get("quoteSummary") or {}
                result = (qs.get("result") or [None])[0]
                if r.status_code == 200 and result:
                    return result
                last = RuntimeError(f"HTTP {r.status_code}: {(qs.get('error') or body.get('finance') or {})}")
                if r.status_code == 404:
                    raise last
            except Exception as e:  # noqa: BLE001
                last = e
    raise last or RuntimeError("quoteSummary failed")


def parse_quote_summary(result: dict) -> tuple[dict, dict | None, list]:
    """quoteSummary result -> (info in yfinance .info units, rating counts or None, earnings dates).

    Quote fields (price, volume, previous close) are deliberately NOT taken: this layer is cached for an hour and
    the quote must stay fresh (it comes from data.load_info / the chart endpoint).
    """
    result = result or {}
    price = result.get("price") or {}
    sd = result.get("summaryDetail") or {}
    ks = result.get("defaultKeyStatistics") or {}
    fd = result.get("financialData") or {}
    ap = result.get("assetProfile") or {}
    fp = result.get("fundProfile") or {}
    info: dict = {}

    def put(key, value):
        if value is not None and value != "" and key not in info:
            info[key] = value

    for k in ("quoteType", "longName", "shortName", "currency"):
        put(k, _raw(price.get(k)))
    for k in ("totalDebt", "totalCash", "debtToEquity", "currentRatio", "grossMargins", "operatingMargins",
              "profitMargins", "returnOnEquity", "revenueGrowth", "earningsGrowth", "financialCurrency",
              "targetMeanPrice", "targetMedianPrice", "targetHighPrice", "targetLowPrice", "recommendationKey",
              "recommendationMean", "numberOfAnalystOpinions"):
        put(k, _raw(fd.get(k)))
    for k in ("marketCap", "trailingPE", "forwardPE", "beta", "priceToSalesTrailing12Months", "yield",
              "totalAssets", "circulatingSupply", "maxSupply", "volume24Hr"):
        put(k, _raw(sd.get(k)))
    dy = _f(_raw(sd.get("dividendYield")))           # quoteSummary: fraction; .info: percentage
    put("dividendYield", round(dy * 100, 4) if dy is not None else None)
    for k in ("priceToBook", "forwardPE", "beta", "sharesOutstanding", "category", "fundFamily", "totalAssets",
              "yield"):
        put(k, _raw(ks.get(k)))
    put("marketCap", _raw(price.get("marketCap")))
    for k in ("sector", "industry", "country", "fullTimeEmployees", "longBusinessSummary"):
        put(k, _raw(ap.get(k)))
    put("category", _raw(fp.get("categoryName")))
    put("fundFamily", _raw(fp.get("family")))
    er = _f(_raw(((fp.get("feesExpensesInvestment") or {}).get("annualReportExpenseRatio"))))
    put("netExpenseRatio", round(er * 100, 4) if er is not None else None)   # .info: percentage
    if info.get("recommendationKey") == "none":
        info.pop("recommendationKey")

    counts = None
    trend = (result.get("recommendationTrend") or {}).get("trend") or []
    latest = next((t for t in trend if t.get("period") == "0m"), trend[0] if trend else None)
    if latest:
        counts = {k: int(latest[k]) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")
                  if isinstance(latest.get(k), (int, float))} or None

    dates = []
    for d in ((result.get("calendarEvents") or {}).get("earnings") or {}).get("earningsDate") or []:
        ts = _f(_raw(d))
        if ts:
            dates.append(dt.datetime.fromtimestamp(ts, dt.timezone.utc).date())
    return {k: v for k, v in info.items() if not missing(v)}, counts, dates


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _quote_summary(ticker: str) -> tuple[dict, dict | None, list]:
    info, counts, dates = parse_quote_summary(_yahoo_quote_summary_json(ticker))
    if not info:
        raise RuntimeError("empty quoteSummary")          # not cached
    return info, counts, dates


# ---------------------------------------------------------------------------
# Layer 3a: statements (Yahoo fundamentals-timeseries, direct; yfinance statements as a fallback)
# ---------------------------------------------------------------------------
# canonical name -> Yahoo statement rows, best first
STATEMENT_ROWS = {
    "revenue": ["TotalRevenue", "OperatingRevenue"],
    "net_income": ["NetIncomeCommonStockholders", "NetIncome"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncome"],
    "equity": ["StockholdersEquity"],
    "total_debt": ["TotalDebt"],
    "cash": ["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalents"],
    "current_assets": ["CurrentAssets"],
    "current_liabilities": ["CurrentLiabilities"],
    "shares": ["OrdinarySharesNumber", "ShareIssued"],
}
FLOW_ITEMS = {"revenue", "net_income", "gross_profit", "operating_income"}   # summed over quarters for TTM


def _yahoo_timeseries_json(ticker: str, types: list[str], period1: int, period2: int) -> list:
    from curl_cffi import requests as curl_requests  # noqa: PLC0415

    last: Exception | None = None
    for host in reversed(data.CHART_HOSTS):            # query2 is what yfinance uses for this endpoint
        try:
            r = curl_requests.get(
                f"https://{host}/ws/fundamentals-timeseries/v1/finance/timeseries/{ticker}",
                params={"symbol": ticker, "type": ",".join(types), "period1": period1, "period2": period2},
                impersonate="chrome", timeout=HTTP_TIMEOUT)
            result = ((r.json() or {}).get("timeseries") or {}).get("result")
            if r.status_code == 200 and result:
                return result
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            last = e
    raise last or RuntimeError("timeseries failed")


def parse_timeseries(result: list) -> tuple[dict, str | None]:
    """Timeseries result -> ({canonical: [(date, value), ...] oldest first}, currency or None)."""
    rows: dict[str, list] = {}
    currencies: set[str] = set()
    for item in result or []:
        name = ((item.get("meta") or {}).get("type") or [""])[0]
        row = name.removeprefix("quarterly")
        points = []
        for v in item.get(name) or []:
            if not v:
                continue
            val = _f(((v.get("reportedValue") or {}).get("raw")))
            try:
                day = dt.date.fromisoformat(v.get("asOfDate", ""))
            except ValueError:
                continue
            if val is not None:
                points.append((day, val))
                if v.get("currencyCode") and row not in STATEMENT_ROWS["shares"]:
                    currencies.add(v["currencyCode"])
        if points:
            rows[row] = sorted(points)
    series = {}
    for canon, candidates in STATEMENT_ROWS.items():
        for row in candidates:
            if rows.get(row):
                series[canon] = rows[row]
                break
    return series, (currencies.pop() if len(currencies) == 1 else None)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _statements_timeseries(ticker: str) -> tuple[dict, str | None]:
    now = int(time.time())
    types = [f"quarterly{row}" for rows in STATEMENT_ROWS.values() for row in rows]
    series, ccy = parse_timeseries(_yahoo_timeseries_json(ticker, types, now - 3 * 366 * 86400, now))
    if not series:
        raise RuntimeError("no statement data")
    return series, ccy


def series_from_frames(*frames) -> dict:
    """yfinance quarterly statement frames (rows = items, columns = period ends) -> {canonical: [(date, value)]}."""
    series: dict[str, list] = {}
    for canon, candidates in STATEMENT_ROWS.items():
        for frame in frames:
            if canon in series or not isinstance(frame, pd.DataFrame) or frame.empty:
                continue
            for row in candidates:
                if row in frame.index:
                    pts = [(pd.Timestamp(c).date(), _f(v)) for c, v in frame.loc[row].items()]
                    pts = sorted((d, v) for d, v in pts if v is not None)
                    if pts:
                        series[canon] = pts
                        break
    return series


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _statements_yfinance(ticker: str) -> tuple[dict, str | None]:
    t = yf.Ticker(ticker)
    series = series_from_frames(t.get_income_stmt(freq="quarterly"), t.get_balance_sheet(freq="quarterly"))
    if "shares" not in series:
        try:
            shares = _f(t.fast_info["shares"])
        except Exception:  # noqa: BLE001
            shares = None
        if shares:
            series["shares"] = [(dt.date.today(), shares)]
    if not series:
        raise RuntimeError("no statement data")
    return series, None          # yfinance doesn't say which currency its statements are in


# ---------------------------------------------------------------------------
# Computations from quarterly statements (shared by the Yahoo-statement and SEC layers)
# ---------------------------------------------------------------------------
QUARTER_DAYS = (70, 110)        # gap between consecutive quarter ends
YEAR_DAYS = (350, 380)          # gap between a quarter and the same quarter a year earlier
STALE_DAYS = 270                # latest quarter older than this -> too old to call "trailing 12 months"


def ttm(points: list, today: dt.date | None = None) -> tuple[float | None, str]:
    """Sum of the latest 4 consecutive quarters -> (value, note) or (None, reason)."""
    pts = sorted(points or [])[-4:]
    if len(pts) < 4:
        return None, "fewer than 4 quarters reported"
    for (a, _), (b, _) in zip(pts, pts[1:]):
        if not QUARTER_DAYS[0] <= (b - a).days <= QUARTER_DAYS[1]:
            return None, "the last 4 reported quarters aren't consecutive"
    if ((today or dt.date.today()) - pts[-1][0]).days > STALE_DAYS:
        return None, "the latest reported quarter is too old"
    return sum(v for _, v in pts), f"4 quarters to {pts[-1][0]:%b %d, %Y}"


def yoy(points: list) -> tuple[float | None, str]:
    """Latest quarter vs the same quarter a year earlier, as a fraction -> (value, note) or (None, reason)."""
    pts = sorted(points or [])
    if len(pts) < 2:
        return None, "no quarter from a year earlier to compare with"
    last_day, last = pts[-1]
    prior = [v for d, v in pts if YEAR_DAYS[0] <= (last_day - d).days <= YEAR_DAYS[1]]
    if not prior:
        return None, "no quarter from a year earlier to compare with"
    if prior[-1] <= 0:
        return None, "the year-earlier quarter was zero or negative, so a % change isn't meaningful"
    return last / prior[-1] - 1, f"quarter to {last_day:%b %d, %Y} vs a year earlier"


def latest(points: list) -> tuple[float | None, dt.date | None]:
    pts = sorted(points or [])
    return (pts[-1][1], pts[-1][0]) if pts else (None, None)


def compute_fundamentals(series: dict, *, price: float | None, fin_currency: str | None, fx: float | None,
                         fx_reason: str = "", shares_hint: float | None = None,
                         today: dt.date | None = None) -> tuple[dict, dict, dict]:
    """Quarterly statements -> (values in .info units, details, reasons for what couldn't be computed).

    `fx` converts statement money (fin_currency) into the share-price currency; None if unknown. Ratios that mix
    the share price with statement values (P/E, P/S, P/B) need it, pure statement ratios (margins, ROE, growth,
    debt/equity, current ratio) don't.
    """
    values, details, reasons = {}, {}, {}

    def put(key, value, detail):
        if value is not None and not missing(value):
            values[key] = value
            details[key] = detail

    rev, rev_note = ttm(series.get("revenue"), today)
    ni, ni_note = ttm(series.get("net_income"), today)
    gp, gp_note = ttm(series.get("gross_profit"), today)
    op, op_note = ttm(series.get("operating_income"), today)
    equity, eq_day = latest(series.get("equity"))
    debt, debt_day = latest(series.get("total_debt"))
    cash, cash_day = latest(series.get("cash"))
    ca, ca_day = latest(series.get("current_assets"))
    cl, _ = latest(series.get("current_liabilities"))
    shares, _ = latest(series.get("shares"))
    shares = shares_hint or shares

    def no(key, why):
        if key not in values:
            reasons[key] = why

    # margins (TTM)
    for key, num, note, label in (("grossMargins", gp, gp_note, "gross profit"),
                                  ("operatingMargins", op, op_note, "operating income"),
                                  ("profitMargins", ni, ni_note, "net income")):
        if num is not None and rev:
            put(key, num / rev, f"{label} ÷ revenue, {rev_note}")
        else:
            no(key, f"{label}: {note}" if num is None else f"revenue: {rev_note}")
    # ROE, balance sheet
    if ni is not None and equity and equity > 0:
        put("returnOnEquity", ni / equity, f"net income ({ni_note}) ÷ equity on {eq_day:%b %d, %Y}")
    else:
        no("returnOnEquity", "shareholders' equity is zero or negative" if equity is not None and equity <= 0
           else f"net income: {ni_note}" if ni is None else "equity not reported")
    if debt is not None:
        put("totalDebt", debt, f"on {debt_day:%b %d, %Y}")
    else:
        no("totalDebt", "debt not reported in the statements")
    if cash is not None:
        put("totalCash", cash, f"cash and short-term investments on {cash_day:%b %d, %Y}")
    else:
        no("totalCash", "cash not reported in the statements")
    if debt is not None and equity and equity > 0:
        put("debtToEquity", debt / equity * 100, f"total debt ÷ equity on {debt_day:%b %d, %Y}")
    else:
        no("debtToEquity", "shareholders' equity is zero or negative" if equity is not None and equity <= 0
           else "debt or equity not reported")
    if ca is not None and cl:
        put("currentRatio", ca / cl, f"current assets ÷ current liabilities on {ca_day:%b %d, %Y}")
    else:
        no("currentRatio", "current assets/liabilities not reported")
    # growth (latest quarter vs a year earlier)
    for key, canon, label in (("revenueGrowth", "revenue", "revenue"), ("earningsGrowth", "net_income",
                                                                         "net income")):
        g, note = yoy(series.get(canon))
        if g is not None:
            put(key, g, f"{label}, {note}")
        else:
            no(key, note)
    # price-based (share-price currency)
    if price is None:
        for key in ("marketCap", "trailingPE", "priceToSalesTrailing12Months", "priceToBook"):
            no(key, "no share price")
    elif not shares:
        for key in ("marketCap", "trailingPE", "priceToSalesTrailing12Months", "priceToBook"):
            no(key, "shares outstanding not reported")
    else:
        mcap = price * shares
        put("marketCap", mcap, "share price × shares outstanding")
        if fx is None:
            why = fx_reason or "the currency of the financial statements isn't reported, so they can't be " \
                               "compared with the share price"
            for key in ("trailingPE", "priceToSalesTrailing12Months", "priceToBook"):
                no(key, why)
        else:
            conv = "" if fx == 1 else f", statements converted from {fin_currency} at {fx:.4f}"
            if ni is not None and ni > 0:
                eps = ni / shares * fx
                put("trailingPE", price / eps, f"price ÷ (net income ÷ shares), {ni_note}{conv}")
            else:
                no("trailingPE", "net income over the last 12 months was zero or negative, so P/E isn't meaningful"
                   if ni is not None else f"net income: {ni_note}")
            if rev:
                put("priceToSalesTrailing12Months", mcap / (rev * fx), f"market cap ÷ revenue, {rev_note}{conv}")
            else:
                no("priceToSalesTrailing12Months", f"revenue: {rev_note}")
            if equity and equity > 0:
                put("priceToBook", mcap / (equity * fx), f"market cap ÷ equity on {eq_day:%b %d, %Y}{conv}")
            else:
                no("priceToBook", "shareholders' equity is zero or negative" if equity is not None
                   else "equity not reported")
    reasons["forwardPE"] = "needs analysts' earnings estimates, which only Yahoo's summary data has"
    if fin_currency:
        values["financialCurrency"] = fin_currency
    return values, details, reasons


# ---------------------------------------------------------------------------
# FX for statement currency != share-price currency
# ---------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _fx_from_chart(pair: str) -> float:
    chart = data._chart_json(pair, {"range": "5d", "interval": "1d"})
    rate = _f((((chart or {}).get("result") or [{}])[0].get("meta") or {}).get("regularMarketPrice"))
    if not rate:
        raise RuntimeError(f"no rate for {pair}")
    return rate


def fx_rate(from_ccy: str | None, to_ccy: str | None) -> tuple[float | None, str]:
    """Multiply money in from_ccy by this to get to_ccy (handles pence-style quote currencies)."""
    if not from_ccy:
        return None, ("the currency of the financial statements isn't reported, so they can't be compared with "
                      "the share price")
    if not to_ccy:
        return None, "the share price currency isn't known"
    major, factor = SUBUNITS.get(to_ccy, (to_ccy, 1))
    if from_ccy == major:
        return float(factor), ""
    rate, status = _run_layer("fx", f"{from_ccy}{major}", _fx_from_chart, f"{from_ccy}{major}=X")
    if rate is None:
        return None, f"couldn't load the {from_ccy}/{major} exchange rate"
    return rate * factor, ""


# ---------------------------------------------------------------------------
# Layer 3b: price history (dividend yield, beta) from the chart endpoint
# ---------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _weekly_chart(ticker: str) -> tuple[pd.Series, list]:
    """2 years of weekly closes and the dividend events (date, amount) from Yahoo's chart endpoint."""
    chart = data._chart_json(ticker, {"range": "2y", "interval": "1wk", "events": "div"})
    result = ((chart or {}).get("result") or [None])[0]
    if not result or not result.get("timestamp"):
        raise RuntimeError("no chart data")
    closes = ((result.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    idx = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    s = pd.Series(pd.to_numeric(pd.Series(closes, dtype="object"), errors="coerce").to_numpy(), index=idx[:len(closes)])
    s = s.dropna()
    divs = [(dt.datetime.fromtimestamp(int(v["date"]), dt.timezone.utc).date(), float(v["amount"]))
            for v in ((result.get("events") or {}).get("dividends") or {}).values()
            if isinstance(v, dict) and _f(v.get("amount")) is not None and v.get("date")]
    if s.empty:
        raise RuntimeError("no closes")
    return s, sorted(divs)


def dividend_yield_pct(dividends: list, price: float | None, today: dt.date | None = None) -> float | None:
    """Dividends paid in the past 365 days ÷ price, as a percentage (.info units). 0 if none were paid."""
    if not price:
        return None
    since = (today or dt.date.today()) - dt.timedelta(days=365)
    return round(sum(a for d, a in dividends if d > since) / price * 100, 4)


MIN_BETA_WEEKS = 52


def beta_from_closes(stock: pd.Series, bench: pd.Series) -> float | None:
    """Beta from weekly returns: cov(stock, index) / var(index). Needs >= 52 overlapping weeks."""
    def weekly(s):
        s = s.copy()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None) if getattr(s.index, "tz", None) else pd.DatetimeIndex(s.index)
        return s.resample("W-FRI").last().pct_change()
    both = pd.concat([weekly(stock), weekly(bench)], axis=1).dropna()
    if len(both) < MIN_BETA_WEEKS:
        return None
    var = both.iloc[:, 1].var()
    return None if not var else round(float(both.iloc[:, 0].cov(both.iloc[:, 1]) / var), 4)


# ---------------------------------------------------------------------------
# Layer 4: SEC EDGAR companyfacts (US filers)
# ---------------------------------------------------------------------------
def _sec_http_json(url: str):
    """GET a data.sec.gov / sec.gov JSON file with the declared User-Agent SEC requires. Raises on non-200."""
    from curl_cffi import requests as curl_requests  # noqa: PLC0415

    r = curl_requests.get(url, headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"},
                          timeout=HTTP_TIMEOUT * 2)
    if r.status_code != 200:
        raise RuntimeError(f"SEC HTTP {r.status_code}")
    return r.json()


_sec_json = _sec_http_json          # the seam tests replace with fake responses


@st.cache_data(ttl=SEC_TICKERS_TTL, show_spinner=False)
def _sec_ticker_map() -> dict:
    raw = _sec_json("https://www.sec.gov/files/company_tickers.json")
    out = {str(v["ticker"]).upper(): (int(v["cik_str"]), v.get("title")) for v in (raw or {}).values()
           if isinstance(v, dict) and v.get("ticker")}
    if not out:
        raise RuntimeError("empty SEC ticker list")
    return out


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _sec_companyfacts(cik: int) -> dict:
    facts = _sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    if not (facts or {}).get("facts"):
        raise RuntimeError("no XBRL facts")
    return facts


@st.cache_data(ttl=SEC_TICKERS_TTL, show_spinner=False)
def _sec_sic(cik: int) -> str | None:
    return (_sec_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json") or {}).get("sicDescription") or None


def sec_symbol(ticker: str, groups_of_base: str | None) -> str | None:
    """The symbol to look up on EDGAR, or None. Plain US symbols map directly ('BRK-B' stays). A TSX listing
    only maps when the StockLens list says the same company is also US-listed (SHOP.TO -> SHOP); otherwise the
    base symbol could be a different company (T.TO is Telus, T is AT&T)."""
    t = ticker.upper()
    if "." not in t and "^" not in t and "=" not in t:
        return t
    base, _, suffix = t.partition(".")
    if suffix == "TO" and groups_of_base and "US-listed Canadian" in groups_of_base:
        return base
    return None


SEC_CONCEPTS = {
    "us-gaap": {
        "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                    "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"],
        "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
        "gross_profit": ["GrossProfit"],
        "operating_income": ["OperatingIncomeLoss"],
        "equity": ["StockholdersEquity",
                   "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
        "current_assets": ["AssetsCurrent"],
        "current_liabilities": ["LiabilitiesCurrent"],
        "cash": ["CashAndCashEquivalentsAtCarryingValue"],
        "short_term_investments": ["MarketableSecuritiesCurrent", "ShortTermInvestments",
                                   "AvailableForSaleSecuritiesDebtSecuritiesCurrent"],
        "long_term_debt": ["LongTermDebt"],                           # includes the current portion
        "long_term_debt_noncurrent": ["LongTermDebtNoncurrent"],
        "long_term_debt_current": ["LongTermDebtCurrent", "DebtCurrent"],
        "short_term_debt": ["CommercialPaper", "ShortTermBorrowings"],
    },
    "ifrs-full": {
        "revenue": ["Revenue"],
        "net_income": ["ProfitLossAttributableToOwnersOfParent", "ProfitLoss"],
        "gross_profit": ["GrossProfit"],
        "operating_income": ["ProfitLossFromOperatingActivities"],
        "equity": ["EquityAttributableToOwnersOfParent", "Equity"],
        "current_assets": ["CurrentAssets"],
        "current_liabilities": ["CurrentLiabilities"],
        "cash": ["CashAndCashEquivalents"],
        "short_term_investments": ["CurrentInvestments"],
        "long_term_debt": [],
        "long_term_debt_noncurrent": ["NoncurrentBorrowings"],
        "long_term_debt_current": ["CurrentBorrowings"],
        "short_term_debt": [],
    },
}
SEC_FLOWS = {"revenue", "net_income", "gross_profit", "operating_income"}


def _money_unit(units: dict) -> str | None:
    """The ISO currency unit of a concept ('USD', 'CAD', ...), skipping per-share / share units."""
    for u in units or {}:
        if len(u) == 3 and u.isalpha() and u.isupper():
            return u
    return None


def _dedupe(entries: list, duration: bool) -> dict:
    """{(start, end) or end: (val, filed)} keeping the most recently filed value (restatements win)."""
    out: dict = {}
    for e in entries:
        try:
            end = dt.date.fromisoformat(e["end"])
            start = dt.date.fromisoformat(e["start"]) if duration else None
            val = float(e["val"])
        except (KeyError, TypeError, ValueError):
            continue
        if duration != ("start" in e):
            continue
        key = (start, end) if duration else end
        filed = e.get("filed") or ""
        if key not in out or filed >= out[key][1]:
            out[key] = (val, filed)
    return out


def sec_quarters(entries: list) -> list:
    """Duration facts -> [(quarter end, value)] oldest first. Uses reported ~3-month periods, and derives the
    fourth quarter as (fiscal year) - (9 months year-to-date) because 10-Ks only report the full year."""
    periods = _dedupe(entries, duration=True)
    quarters = {}
    for (start, end), (val, _) in periods.items():
        if QUARTER_DAYS[0] <= (end - start).days <= QUARTER_DAYS[1] + 5:
            quarters[end] = val
    for (start, end), (val, _) in periods.items():
        if not YEAR_DAYS[0] - 5 <= (end - start).days <= YEAR_DAYS[1] + 5 or end in quarters:
            continue
        nine = [(e9, v9) for (s9, e9), (v9, _) in periods.items()
                if s9 == start and 255 <= (e9 - s9).days <= 290]
        if nine:
            e9, v9 = max(nine)
            if QUARTER_DAYS[0] <= (end - e9).days <= QUARTER_DAYS[1]:
                quarters[end] = val - v9
    return sorted(quarters.items())


def _instants(entries: list) -> dict:
    return {end: val for end, (val, _) in _dedupe(entries, duration=False).items()}


def parse_sec_facts(facts: dict) -> tuple[dict, str | None, dict]:
    """companyfacts JSON -> ({canonical: [(date, value)]}, currency or None, extra {'shares', 'name'})."""
    all_facts = (facts or {}).get("facts") or {}
    taxonomy = next((t for t in ("us-gaap", "ifrs-full") if all_facts.get(t)), None)
    extra: dict = {"name": (facts or {}).get("entityName")}
    dei = all_facts.get("dei") or {}
    sh = ((dei.get("EntityCommonStockSharesOutstanding") or {}).get("units") or {}).get("shares") or []
    if sh:
        last_end = max(e["end"] for e in sh if e.get("end"))
        rows = [e for e in sh if e.get("end") == last_end]
        accn = max(rows, key=lambda e: e.get("filed") or "").get("accn")
        extra["shares"] = sum(float(e["val"]) for e in rows if e.get("accn") == accn)   # sums share classes
        extra["shares_date"] = last_end
    if not taxonomy:
        return {}, None, extra
    concepts = all_facts[taxonomy]
    currencies: set[str] = set()

    def pick(canon):
        """Best concept for a canonical item: the one with the most recent data."""
        best, best_end = None, None
        for name in SEC_CONCEPTS[taxonomy][canon]:
            units = (concepts.get(name) or {}).get("units") or {}
            unit = _money_unit(units)
            if not unit:
                continue
            entries = units[unit]
            pts = sec_quarters(entries) if canon in SEC_FLOWS else sorted(_instants(entries).items())
            if pts and (best_end is None or pts[-1][0] > best_end):
                best, best_end = (pts, unit), pts[-1][0]
        return best

    raw: dict[str, list] = {}
    for canon in SEC_CONCEPTS[taxonomy]:
        got = pick(canon)
        if got:
            raw[canon], unit = got
            currencies.add(unit)

    series = {k: raw[k] for k in ("revenue", "net_income", "gross_profit", "operating_income", "equity",
                                  "current_assets", "current_liabilities") if k in raw}
    if "cash" in raw:                                  # cash + short-term investments on the same date
        sti = dict(raw.get("short_term_investments") or [])
        series["cash"] = [(d, v + sti.get(d, 0.0)) for d, v in raw["cash"]]
    # total debt = long-term debt (incl. current portion) + commercial paper / short-term borrowings
    debt_dates = sorted({d for k in ("long_term_debt", "long_term_debt_noncurrent") for d, _ in raw.get(k) or []})
    debt = []
    for d in debt_dates:
        ltd = dict(raw.get("long_term_debt") or []).get(d)
        if ltd is None:
            ltd = dict(raw.get("long_term_debt_noncurrent") or []).get(d, 0.0) + \
                dict(raw.get("long_term_debt_current") or []).get(d, 0.0)
        debt.append((d, ltd + dict(raw.get("short_term_debt") or []).get(d, 0.0)))
    if debt:
        series["total_debt"] = debt
    if extra.get("shares"):
        series["shares"] = [(dt.date.fromisoformat(extra["shares_date"]), extra["shares"])]
    return series, (currencies.pop() if len(currencies) == 1 else None), extra


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _sec_series(symbol: str) -> tuple[dict, str | None, dict]:
    mapping = _sec_ticker_map()
    if symbol not in mapping:
        raise LookupError(f"{symbol} is not an SEC filer")
    cik, title = mapping[symbol]
    series, ccy, extra = parse_sec_facts(_sec_companyfacts(cik))
    if not series:
        raise RuntimeError("no usable figures in SEC filings")
    extra["cik"] = cik
    extra["title"] = title
    try:
        extra["sic"] = _sec_sic(cik)
    except Exception:  # noqa: BLE001 - optional
        extra["sic"] = None
    return series, ccy, extra


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _needed(quote_type: str) -> list[str]:
    return NEEDED.get(quote_type or EQUITY, [])


def _missing(info: dict, keys) -> list[str]:
    return [k for k in keys if missing(info.get(k)) or info.get(k) == ""]


def load_company_data(ticker: str, base_info: dict, *, universe_groups: str = "", universe_sector: str | None = None,
                      base_groups: str | None = None, benchmark_symbol: str | None = None) -> CompanyData:
    """Merge all layers for `ticker`. `base_info` is data.load_info(ticker) (layer 1 + the chart quote).

    Never raises. Later layers only run for fields the earlier ones didn't fill.
    """
    out = CompanyData(ticker=ticker)
    chart_fields = set(base_info.get("stocklensChartFields") or [])
    for k, v in base_info.items():
        if k.startswith("stocklens") or missing(v) or v == "":
            continue
        out.info[k] = v
        out.sources[k] = SRC_CHART if k in chart_fields else SRC_INFO
    has_info = any(src == SRC_INFO for src in out.sources.values())
    out.layers.append({"layer": SRC_INFO, "status": "ok" if has_info else "no data (blocked or empty)"})

    def fill(values: dict, source: str, details: dict | None = None):
        for k, v in values.items():
            if v is None or missing(v) or v == "" or not (missing(out.info.get(k)) or out.info.get(k) == ""):
                continue
            out.info[k] = v
            out.sources[k] = source
            if details and k in details:
                out.details[k] = details[k]

    def qt():
        return detect_quote_type(out.info.get("quoteType"), out.info.get("instrumentType"), groups=universe_groups)

    def wanted(fields):
        """`fields` minus the ratios that mean nothing for this company (so they never trigger more requests)."""
        financial = is_financial(out.info.get("sector") or universe_sector, out.info.get("industry"))
        return [k for k in fields if not (financial and k in LEVERAGE_FIELDS)]

    # ---- Layer 2: quoteSummary (direct) --------------------------------------
    if _missing(out.info, wanted(_needed(qt()))):          # unknown type counts as a stock; indices need nothing
        result, status = _run_layer("quoteSummary", ticker, _quote_summary, ticker)
        if result:
            qs_info, counts, dates = result
            fill(qs_info, SRC_QS)
            out.rec_counts = counts
            out.earnings_dates = dates
        out.layers.append({"layer": SRC_QS, "status": status})
    else:
        out.layers.append({"layer": SRC_QS, "status": "not needed"})
    out.quote_type = qt()
    if out.quote_type:
        out.info["quoteType"] = out.quote_type

    price = _f(out.info.get("regularMarketPrice")) or _f(out.info.get("currentPrice"))
    listing_ccy = out.info.get("currency") or None
    is_equity = out.quote_type in (EQUITY, "")

    # ---- Layer 3: statements ---------------------------------------------------
    def apply_statements(series, ccy, source, extra_shares=None):
        fin_ccy = out.info.get("financialCurrency") or ccy
        if ccy and out.info.get("financialCurrency") and ccy != out.info["financialCurrency"]:
            fin_ccy = None                                # sources disagree: don't guess
        rate, why = fx_rate(fin_ccy, listing_ccy)
        values, details, reasons = compute_fundamentals(
            series, price=price, fin_currency=fin_ccy, fx=rate, fx_reason=why,
            shares_hint=_f(out.info.get("sharesOutstanding")) or extra_shares)
        if "marketCap" in values and "sharesOutstanding" in out.info:
            details["marketCap"] = "share price × shares outstanding"
        fill(values, source, details)
        for k, r in reasons.items():
            if missing(out.info.get(k)):
                out.reasons.setdefault(k, r)

    if is_equity and _missing(out.info, wanted(STATEMENT_FIELDS)):
        result, status = _run_layer("timeseries", ticker, _statements_timeseries, ticker)
        source_status = f"Yahoo timeseries: {status}"
        if not result:
            result, status2 = _run_layer("yf_statements", ticker, _statements_yfinance, ticker)
            source_status += f"; yfinance statements: {status2}"
        if result:
            apply_statements(*result, SRC_STATEMENTS)
        out.layers.append({"layer": SRC_STATEMENTS, "status": source_status})
    else:
        out.layers.append({"layer": SRC_STATEMENTS, "status": "not needed" if is_equity else "not applicable"})

    # ---- Layer 4: SEC EDGAR ----------------------------------------------------
    sec_sym = sec_symbol(ticker, base_groups) if is_equity else None
    still = _missing(out.info, wanted(STATEMENT_FIELDS - {"forwardPE"})) if is_equity else []
    need_profile = is_equity and _missing(out.info, ["industry"])
    if is_equity and (still or need_profile) and sec_sym:
        result, status = _run_layer("sec", sec_sym, _sec_series, sec_sym)
        if result:
            series, ccy, extra = result
            apply_statements(series, ccy, SRC_SEC, extra.get("shares"))
            if extra.get("sic") and missing(out.info.get("industry")):
                out.info["industry"] = extra["sic"].title() if extra["sic"].isupper() else extra["sic"]
                out.sources["industry"] = SRC_SEC_SIC
        out.layers.append({"layer": "SEC EDGAR", "status": status})
    else:
        why = ("not needed" if is_equity and not (still or need_profile)
               else "not applicable (not a US SEC filer)" if is_equity else "not applicable")
        out.layers.append({"layer": "SEC EDGAR", "status": why})

    # ---- Layer 3b: price history (dividend yield, ETF yield, beta) --------------
    wants_div = (is_equity and missing(out.info.get("dividendYield"))) or \
        (out.quote_type == ETF and missing(out.info.get("yield")))
    wants_beta = is_equity and missing(out.info.get("beta"))
    if (wants_div or wants_beta) and price:
        weekly, status = _run_layer("weekly_chart", ticker, _weekly_chart, ticker)
        if weekly:
            closes, divs = weekly
            dy = dividend_yield_pct(divs, price)
            note = "dividends paid in the past 12 months ÷ price" + ("" if divs else " (none were paid)")
            if wants_div and dy is not None:
                if out.quote_type == ETF:
                    fill({"yield": dy / 100}, SRC_PRICES, {"yield": "distributions in the past 12 months ÷ price"})
                else:
                    fill({"dividendYield": dy}, SRC_PRICES, {"dividendYield": note})
            if wants_beta and benchmark_symbol:
                bench, bstatus = _run_layer("weekly_chart", benchmark_symbol, _weekly_chart, benchmark_symbol)
                b = beta_from_closes(closes, bench[0]) if bench else None
                if b is not None:
                    fill({"beta": b}, SRC_PRICES, {"beta": f"2 years of weekly returns vs {benchmark_symbol}"})
                else:
                    out.reasons.setdefault("beta", "not enough weekly price history to compute it"
                                           if bench else f"couldn't load {benchmark_symbol} history")
        out.layers.append({"layer": SRC_PRICES, "status": status})

    # ---- Last resorts with honest labels ----------------------------------------
    if out.quote_type == CRYPTO and missing(out.info.get("volume24Hr")) and "regularMarketVolume" in out.info:
        fill({"volume24Hr": out.info["regularMarketVolume"]}, SRC_CHART)
    if out.quote_type == CRYPTO and missing(out.info.get("marketCap")) and price and \
            _f(out.info.get("circulatingSupply")):
        fill({"marketCap": price * out.info["circulatingSupply"]}, "computed (price × circulating supply)")
    if is_equity and missing(out.info.get("sector")) and universe_sector:
        fill({"sector": universe_sector}, SRC_UNIVERSE)

    # ---- Ratios that mean nothing for banks & co: keep Yahoo's own, drop computed ones -------
    if out.is_financial:
        for k in LEVERAGE_FIELDS:
            if missing(out.info.get(k)) or out.sources.get(k) in COMPUTED_SOURCES:
                for d in (out.info, out.sources, out.details, out.reasons):
                    d.pop(k, None)
                out.not_meaningful[k] = not_meaningful_text(out.info.get("industry"))

    # ---- Reasons for whatever is still missing -------------------------------
    for group in GROUPS_BY_TYPE.get(out.quote_type or EQUITY, []):
        for k in GROUP_FIELDS[group]:
            if k in out.not_meaningful:
                continue
            if missing(out.info.get(k)):
                out.sources[k] = MISSING
                out.reasons.setdefault(k, NOT_REPORTED)
            else:
                out.reasons.pop(k, None)
    return out
