"""Company fundamentals and analyst views from yfinance's `info`, with plain-English meanings.

Unit notes (yfinance):
- grossMargins, operatingMargins, profitMargins, returnOnEquity, revenueGrowth, earningsGrowth are FRACTIONS
  (0.25 = 25%); we convert them to percentages.
- debtToEquity is reported as a PERCENTAGE (150.0 = debt is 1.5x equity); we convert it to a ratio (1.5x).
- totalDebt and totalCash are in the statement currency (`financialCurrency`), which can differ from the quote
  currency (SHOP.TO trades in CAD but reports in USD). If `financialCurrency` is unknown we say so and never
  assume the quote currency. Analyst price targets are in the quote currency.
- Values may come from several layers (see company_data.py); each card can carry a source note and, when
  missing, the reason.
"""

from __future__ import annotations

from dataclasses import dataclass

from formatting import NA, fmt_big, fmt_compact, fmt_num, fmt_pct, fmt_price, fmt_ratio, missing

PCT, RATIO, MONEY = "pct", "ratio", "money"


@dataclass(frozen=True)
class Metric:
    key: str            # payload key (unit is in the name: _pct, _ratio, or a money value)
    label: str
    info_key: str
    kind: str           # PCT | RATIO | MONEY
    meaning: str        # one plain-English line shown under the number
    scale: float = 1.0  # multiply the raw yfinance value by this


SECTIONS: dict[str, list[Metric]] = {
    "Valuation": [
        Metric("trailing_pe_ratio", "P/E (trailing)", "trailingPE", RATIO,
               "Price ÷ the last 12 months of earnings per share. Higher = paying more for each unit of today's profit."),
        Metric("forward_pe_ratio", "P/E (forward)", "forwardPE", RATIO,
               "Price ÷ analysts' expected earnings per share for the next year. Lower than trailing = profits expected to grow."),
        Metric("price_to_sales_ratio", "Price / Sales", "priceToSalesTrailing12Months", RATIO,
               "Market cap ÷ the last 12 months of revenue. Useful when a company has little or no profit."),
        Metric("price_to_book_ratio", "Price / Book", "priceToBook", RATIO,
               "Price ÷ accounting net worth per share. Around 1 means the market values it near its book value."),
    ],
    "Profitability": [
        Metric("gross_margin_pct", "Gross margin", "grossMargins", PCT,
               "Share of revenue left after the direct cost of making the product.", 100),
        Metric("operating_margin_pct", "Operating margin", "operatingMargins", PCT,
               "Share of revenue left after running the business (before interest and taxes).", 100),
        Metric("net_margin_pct", "Net margin", "profitMargins", PCT,
               "Share of revenue that ends up as profit after every expense.", 100),
        Metric("return_on_equity_pct", "Return on equity (ROE)", "returnOnEquity", PCT,
               "Yearly profit as a % of shareholders' equity: how much profit the owners' money generates.", 100),
    ],
    "Growth": [
        Metric("revenue_growth_last_quarter_yoy_pct", "Revenue growth (YoY)", "revenueGrowth", PCT,
               "Past change: latest reported quarter's revenue vs the same quarter a year earlier. Not a forecast.",
               100),
        Metric("earnings_growth_last_quarter_yoy_pct", "Earnings growth (YoY)", "earningsGrowth", PCT,
               "Past change: latest reported quarter's earnings vs the same quarter a year earlier. Not a forecast.",
               100),
    ],
    "Balance sheet": [
        Metric("total_debt", "Total debt", "totalDebt", MONEY,
               "Everything the company has borrowed (loans and bonds)."),
        Metric("total_cash", "Total cash", "totalCash", MONEY,
               "Cash and short-term investments on hand."),
        Metric("debt_to_equity_ratio", "Debt / Equity", "debtToEquity", RATIO,
               "Debt ÷ shareholders' equity. Above 1x means it's funded more by borrowing than by owners.", 0.01),
        Metric("current_ratio", "Current ratio", "currentRatio", RATIO,
               "Short-term assets ÷ bills due within a year. Below 1x can mean tight cash."),
    ],
}


GROWTH_NOTE = ("growth values are PAST, reported changes: the most recent reported quarter vs the same quarter a year "
               "earlier (year-over-year). They are not expected, projected or forecast growth.")


def _value(info: dict, m: Metric) -> float | None:
    raw = (info or {}).get(m.info_key)
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if missing(v):
        return None
    return round(v * m.scale, 2)  # 2 decimals everywhere (e.g. debt/equity 0.84, not 0.8429)


def extract(info: dict) -> dict[str, dict[str, float | None]]:
    """{section: {payload_key: value or None}} in display units (percentages, ratios, money)."""
    return {section: {m.key: _value(info, m) for m in metrics} for section, metrics in SECTIONS.items()}


def format_value(value, kind: str, currency: str = "") -> str:
    if missing(value):
        return NA
    if kind == PCT:
        return fmt_pct(value)
    if kind == MONEY:
        return fmt_big(value, currency)
    if kind == RATIO:
        return fmt_ratio(value)
    return fmt_num(value)


CURRENCY_NOT_REPORTED = "Currency not reported."


LEVERAGE_MEANING = ("Borrowing and lending is a financial company's business, so this ratio doesn't say what it does "
                    "for other companies.")
LEVERAGE_NOTE = ("This is a bank, insurer or other financial company: debt_to_equity_ratio and current_ratio are not "
                 "meaningful for it.")


def display_rows(info: dict, currency: str | None = "", company=None) -> dict[str, list[dict]]:
    """{section: [{label, value (formatted), meaning, missing, source, reason}]} for the Fundamentals tab.
    Rows with "text": True hold words instead of a number ("Not meaningful for banks").

    `currency` is the STATEMENT currency (financialCurrency) or empty if unknown: then money cards say the
    currency isn't reported instead of borrowing the quote currency. Money values are shown short ('188M') with
    the currency in the label ('Total debt (USD)') so they fit a card. `company` (company_data.CompanyData) adds
    the per-field source note and the reason a value is missing.
    """
    values = extract(info)
    out = {}
    for section, metrics in SECTIONS.items():
        rows = []
        for m in metrics:
            value = values[section][m.key]
            meaning = m.meaning
            unusable = company.not_meaningful.get(m.info_key) if company is not None and value is None else None
            if unusable:
                rows.append({"label": m.label, "value": unusable[0].upper() + unusable[1:],
                             "meaning": LEVERAGE_MEANING, "missing": False, "source": None, "reason": None,
                             "text": True})
                continue
            if m.kind == MONEY and not currency:
                meaning += " " + CURRENCY_NOT_REPORTED
            rows.append({
                "label": f"{m.label} ({currency})" if m.kind == MONEY and currency else m.label,
                "value": fmt_compact(value) if m.kind == MONEY else format_value(value, m.kind, currency or ""),
                "meaning": meaning, "missing": value is None,
                "source": company.source_note(m.info_key) if company is not None and value is not None else None,
                "reason": (company.reasons.get(m.info_key) if company is not None else None) if value is None
                else None,
            })
        out[section] = rows
    return out


def money_str(value, currency: str | None) -> str | None:
    """188000000, 'USD' -> '188M USD'; 94478999552 -> '94.5B USD'. Unknown currency -> '... (currency not reported)'."""
    if value is None or missing(value):
        return None
    return f"{fmt_compact(value)} {currency}" if currency else f"{fmt_compact(value)} (currency not reported)"


def payload_section(info: dict, company=None) -> dict:
    """Fundamentals for the AI: lower-case section keys, explicit units, null for missing.

    Money values are strings with their currency ('94.5B USD'). The currency is the statement currency
    (financialCurrency) only: never the quote currency as a guess.
    """
    ccy = (info or {}).get("financialCurrency") or None
    out = {
        "currency_of_money_values": ccy or "not reported",
        "units_note": "_pct values are percentages; _ratio values are multiples (x); total_debt/total_cash are "
                      "money strings that already include their currency.",
        "growth_note": GROWTH_NOTE,
    }
    for section, metrics in SECTIONS.items():
        vals = extract(info)[section]
        out[section.lower().replace(" ", "_")] = {
            m.key: money_str(vals[m.key], ccy) if m.kind == MONEY else vals[m.key] for m in metrics
        }
    if company is not None:
        for section, metrics in SECTIONS.items():
            for m in metrics:
                if m.info_key in company.not_meaningful:
                    out[section.lower().replace(" ", "_")][m.key] = company.not_meaningful[m.info_key]
        if company.is_financial:
            out["leverage_note"] = LEVERAGE_NOTE
        out["computed_values"] = {
            m.key: company.source_note(m.info_key).removeprefix("Source: ")
            for metrics in SECTIONS.values() for m in metrics
            if company.source_note(m.info_key) and not missing((info or {}).get(m.info_key))
        }
        out["missing_reasons"] = {
            m.key: company.reasons[m.info_key]
            for metrics in SECTIONS.values() for m in metrics
            if missing((info or {}).get(m.info_key)) and company.reasons.get(m.info_key)
        }
    return out


# ---------------------------------------------------------------------------
# ETFs and cryptocurrencies: company fundamentals don't apply; show what does
# ---------------------------------------------------------------------------
TEXT, COUNT, PCT_FRACTION = "text", "count", "pct_fraction"
TYPE_METRICS = {
    "ETF": [
        ("expense_ratio_pct", "Expense ratio", "netExpenseRatio", PCT,
         "Yearly fund fee as a % of the money invested."),
        ("yield_pct", "Yield", "yield", PCT_FRACTION, "Distributions paid over the past year as a % of the price."),
        ("total_assets", "Total assets", "totalAssets", MONEY, "Money invested in the fund."),
        ("holdings_trailing_pe_ratio", "P/E of holdings", "trailingPE", RATIO,
         "The fund's weighted price ÷ earnings of the stocks it holds (as reported by Yahoo)."),
        ("category", "Category", "category", TEXT, "The kind of fund."),
        ("fund_family", "Fund family", "fundFamily", TEXT, "The company that runs the fund."),
    ],
    "CRYPTOCURRENCY": [
        ("market_cap", "Market cap", "marketCap", MONEY, "Price × coins in circulation."),
        ("circulating_supply_coins", "Circulating supply", "circulatingSupply", COUNT, "Coins in circulation."),
        ("max_supply_coins", "Max supply", "maxSupply", COUNT, "The most coins that can ever exist."),
        ("volume_24h", "24h volume", "volume24Hr", MONEY, "Value traded in the past 24 hours."),
    ],
}


def _type_value(info: dict, key: str, kind: str):
    raw = (info or {}).get(key)
    if kind == TEXT:
        return raw or None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if missing(v):
        return None
    return round(v * 100, 2) if kind == PCT_FRACTION else round(v, 2) if kind in (PCT, RATIO) else v


def type_rows(company, currency: str | None) -> list[dict]:
    """Cards for an ETF / cryptocurrency (money in the quote currency)."""
    rows = []
    for key, label, info_key, kind, meaning in TYPE_METRICS.get(company.quote_type, []):
        v = _type_value(company.info, info_key, kind)
        if v is None:
            shown = NA
        elif kind == MONEY:
            shown = fmt_compact(v)
        elif kind == COUNT:
            shown = fmt_compact(v)
        elif kind in (PCT, PCT_FRACTION):
            shown = fmt_pct(v)
        elif kind == RATIO:
            shown = fmt_ratio(v)
        else:
            shown = str(v)
        rows.append({"label": f"{label} ({currency})" if kind == MONEY and currency else label, "value": shown,
                     "meaning": meaning, "missing": v is None,
                     "source": company.source_note(info_key) if v is not None else None,
                     "reason": company.reasons.get(info_key) if v is None else None})
    return rows


def type_payload(company, currency: str | None) -> dict:
    """ETF / crypto stats for the AI, with units in the key names and money as strings."""
    out = {}
    for key, _label, info_key, kind, _meaning in TYPE_METRICS.get(company.quote_type, []):
        v = _type_value(company.info, info_key, kind)
        out[key] = money_str(v, currency) if kind == MONEY else v
    return out


# ---------------------------------------------------------------------------
# Analyst views (third-party opinions, reported as such)
# ---------------------------------------------------------------------------
REC_COLUMNS = ["strongBuy", "buy", "hold", "sell", "strongSell"]


def recommendation_counts(recs) -> dict | None:
    """Latest month's analyst rating counts from yfinance `Ticker.recommendations` (a DataFrame with a 'period'
    column like '0m', '-1m'). None if unavailable."""
    try:
        if recs is None or len(recs) == 0:
            return None
        df = recs
        if "period" in df.columns and (df["period"] == "0m").any():
            row = df[df["period"] == "0m"].iloc[0]
        else:
            row = df.iloc[0]
        counts = {c: int(row[c]) for c in REC_COLUMNS if c in row and not missing(row[c])}
        return counts or None
    except Exception:  # noqa: BLE001
        return None


SOURCE_TARGETS = "Yahoo Finance analyst price targets (financialData)"
SOURCE_TREND = "Yahoo Finance recommendation trend (recommendationTrend)"


def analyst_views(info: dict, rec_counts: dict | None, currency: str | None) -> dict:
    """Analyst data as TWO separately-sourced groups.

    Yahoo collects price targets/consensus and the monthly rating breakdown in different datasets that cover
    different sets of analysts (e.g. SHOP.TO: 3 analysts with price targets, but 55 ratings in the trend data).
    So the groups each carry their own count and source and must never be added up or presented as one group.
    """
    info = info or {}

    def num(k):
        v = info.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return None if missing(v) else round(v, 2)

    n = info.get("numberOfAnalystOpinions")
    total = sum(rec_counts.values()) if rec_counts else None
    return {
        "price_targets_and_consensus": {
            "source": SOURCE_TARGETS,
            "number_of_analysts_with_price_targets": int(n) if isinstance(n, (int, float)) and not missing(n) else None,
            "currency_of_price_targets": currency or None,
            "target_mean_price": num("targetMeanPrice"),
            "target_median_price": num("targetMedianPrice"),
            "target_high_price": num("targetHighPrice"),
            "target_low_price": num("targetLowPrice"),
            "consensus_rating": (info.get("recommendationKey")
                                 if info.get("recommendationKey") not in (None, "none") else None),
            "consensus_rating_score_1_strong_buy_to_5_sell": num("recommendationMean"),
        },
        "rating_breakdown_latest_month": {
            "source": SOURCE_TREND,
            "total_ratings": total,
            "counts": rec_counts,
        },
        "note": ("These two groups come from different Yahoo datasets that cover different sets of analysts, so "
                 "their analyst counts can differ a lot. Report each with its own count; never add them up or "
                 "treat them as the same analysts."),
    }


def has_price_targets(views: dict) -> bool:
    t = views.get("price_targets_and_consensus") or {}
    return any(t.get(k) is not None for k in ("number_of_analysts_with_price_targets", "target_mean_price",
                                              "consensus_rating"))


def has_rating_breakdown(views: dict) -> bool:
    return bool((views.get("rating_breakdown_latest_month") or {}).get("counts"))


def has_analyst_data(views: dict) -> bool:
    return has_price_targets(views) or has_rating_breakdown(views)


def format_target(views: dict, key: str) -> str:
    t = views.get("price_targets_and_consensus") or {}
    return fmt_price(t.get(key), t.get("currency_of_price_targets") or "")
