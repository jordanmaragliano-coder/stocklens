"""Trimmed but realistic fixtures for the company-data layers (shapes copied from real responses)."""

from __future__ import annotations

import datetime as dt


def r(v, fmt=None):
    """quoteSummary value: {"raw": ..., "fmt": ...}."""
    return {"raw": v, "fmt": fmt or str(v)}


# --- Yahoo quoteSummary (direct) ----------------------------------------------------------------------------
QS_SHOP = {  # SHOP.TO: trades in CAD, reports in USD
    "price": {"quoteType": "EQUITY", "symbol": "SHOP.TO", "longName": "Shopify Inc.", "currency": "CAD",
              "regularMarketPrice": r(220.12), "marketCap": r(283189215232)},
    "summaryDetail": {"trailingPE": r(94.87931), "forwardPE": r(63.612732), "beta": r(2.678),
                      "dividendYield": r(0.0), "marketCap": r(283189215232),
                      "priceToSalesTrailing12Months": r(19.989357), "currency": "CAD"},
    "defaultKeyStatistics": {"priceToBook": r(15.815059), "sharesOutstanding": r(1208456928)},
    "financialData": {"totalCash": r(4727000064), "totalDebt": r(188000000), "debtToEquity": r(1.475),
                      "currentRatio": r(4.86), "returnOnEquity": r(0.16833), "grossMargins": r(0.47491002),
                      "operatingMargins": r(0.1807), "profitMargins": r(0.15007), "revenueGrowth": r(0.316),
                      "earningsGrowth": r(0.795), "financialCurrency": "USD", "targetMeanPrice": r(226.3136),
                      "targetMedianPrice": r(235.56602), "targetHighPrice": r(242.73555),
                      "targetLowPrice": r(200.63928), "recommendationKey": "buy", "recommendationMean": r(1.70909),
                      "numberOfAnalystOpinions": r(3)},
    "assetProfile": {"sector": "Technology", "industry": "Software - Application", "country": "Canada",
                     "fullTimeEmployees": 7600, "longBusinessSummary": "Shopify Inc., a commerce technology company."},
    "recommendationTrend": {"trend": [{"period": "0m", "strongBuy": 11, "buy": 31, "hold": 12, "sell": 1,
                                       "strongSell": 0}]},
    "calendarEvents": {"earnings": {"earningsDate": [r(int(dt.datetime(2099, 2, 10, tzinfo=dt.timezone.utc)
                                                           .timestamp()), "2099-02-10")]}},
}

QS_SPY = {
    "price": {"quoteType": "ETF", "symbol": "SPY", "longName": "State Street SPDR S&P 500 ETF Trust",
              "currency": "USD"},
    "summaryDetail": {"trailingPE": r(21.985872), "yield": r(0.010299999), "totalAssets": r(783604776960),
                      "fiftyTwoWeekLow": r(629.28), "fiftyTwoWeekHigh": r(781.62)},
    "defaultKeyStatistics": {"category": "Large Blend", "fundFamily": "State Street Investment Management",
                             "totalAssets": r(783604776960), "yield": r(0.010299999)},
    "fundProfile": {"categoryName": "Large Blend", "family": "State Street Investment Management",
                    "feesExpensesInvestment": {"annualReportExpenseRatio": r(0.000945, "0.09%"),
                                               "netExpRatio": {}}},
    "assetProfile": {},
}

QS_BTC = {
    "price": {"quoteType": "CRYPTOCURRENCY", "symbol": "BTC-USD", "longName": "Bitcoin USD", "currency": "USD",
              "marketCap": r(983301357568), "circulatingSupply": r(20119924)},
    "summaryDetail": {"marketCap": r(983301357568), "circulatingSupply": r(20119924), "maxSupply": r(21000000),
                      "volume24Hr": r(40307363840), "currency": "USD"},
    "assetProfile": {},
}


# --- Yahoo fundamentals-timeseries ----------------------------------------------------------------------------
def quarter_ends(n: int, last: dt.date) -> list[dt.date]:
    """n quarter ends, oldest first, ~91 days apart, ending at `last`."""
    return [last - dt.timedelta(days=91 * (n - 1 - i)) for i in range(n)]


def timeseries_result(rows: dict[str, list[float]], ends: list[dt.date], currency: str | None = "USD") -> list:
    """Yahoo timeseries 'result' list: one item per statement row, values oldest first (None = gap)."""
    out = []
    for row, vals in rows.items():
        key = f"quarterly{row}"
        out.append({
            "meta": {"symbol": ["X"], "type": [key]},
            "timestamp": [1] * len(vals),
            key: [None if v is None else {"asOfDate": d.isoformat(), "periodType": "3M",
                                          **({"currencyCode": currency} if currency else {}),
                                          "reportedValue": {"raw": v, "fmt": str(v)}}
                  for d, v in zip(ends, vals)],
        })
    out.append({"meta": {"symbol": ["X"], "type": ["quarterlyTotalRevenue"]}, "timestamp": []})  # empty row
    return out


# Five quarters (latest + the four before it), so TTM and YoY both work. Values in USD.
STATEMENT_ROWS = {
    "OperatingRevenue": [2.8e9, 2.9e9, 3.0e9, 3.5e9, 3.7e9],
    "NetIncome": [0.3e9, 0.4e9, 0.5e9, 0.6e9, 0.45e9],
    "GrossProfit": [1.4e9, 1.45e9, 1.5e9, 1.7e9, 1.8e9],
    "OperatingIncome": [0.5e9, 0.5e9, 0.55e9, 0.6e9, 0.7e9],
    "StockholdersEquity": [11e9, 11.5e9, 12e9, 12.5e9, 12.75e9],
    "TotalDebt": [0.2e9, 0.2e9, 0.19e9, 0.18e9, 0.188e9],
    "CashCashEquivalentsAndShortTermInvestments": [5e9, 5e9, 4.8e9, 4.9e9, 4.727e9],
    "CurrentAssets": [7e9, 7.2e9, 7.5e9, 7.8e9, 7.786e9],
    "CurrentLiabilities": [1.4e9, 1.4e9, 1.5e9, 1.46e9, 1.602e9],
    "OrdinarySharesNumber": [1.28e9, 1.28e9, 1.285e9, 1.289e9, 1.29e9],
}


# --- SEC EDGAR -------------------------------------------------------------------------------------------------
SEC_TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
               "1": {"cik_str": 1594805, "ticker": "SHOP", "title": "Shopify Inc."},
               "2": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"}}
SEC_SUBMISSIONS = {"cik": "320193", "name": "Apple Inc.", "sic": "3571", "sicDescription": "ELECTRONIC COMPUTERS"}

# Apple-shaped fiscal calendar: 4 quarters per fiscal year, the 10-K reports only the full year (no Q4 figure).
# Current FY quarters (Q1..Q4) and the prior FY, in billions.
REV_CUR, REV_PREV = [100, 110, 120, 130], [90, 95, 100, 115]
NI_CUR, NI_PREV = [20, 22, 24, 26], [18, 19, 20, 23]


def sec_companyfacts(fy_end: dt.date) -> dict:
    """companyfacts JSON for two fiscal years ending at `fy_end` (latest), like data.sec.gov returns."""
    ends = [fy_end - dt.timedelta(days=91 * k) for k in range(8, -1, -1)]   # E8 (oldest) .. E0 = fy_end
    d = lambda x: x.isoformat()  # noqa: E731
    day = dt.timedelta(days=1)

    def flows(cur, prev, tag):
        out = []
        for year, vals, base in (("prev", prev, 0), ("cur", cur, 4)):
            fy_start = ends[base] + day
            q_ends = ends[base + 1: base + 5]
            filed = d(q_ends[-1] + dt.timedelta(days=35))
            for i in range(3):                                   # 10-Q: 3-month quarters ...
                start = (ends[base + i] + day)
                out.append({"start": d(start), "end": d(q_ends[i]), "val": vals[i] * 1e9, "fy": 2025,
                            "fp": f"Q{i + 1}", "form": "10-Q", "filed": d(q_ends[i] + dt.timedelta(days=30)),
                            "accn": f"{tag}-{year}-q{i + 1}"})
            nine = sum(vals[:3])                                 # ... and 9-month year-to-date in the Q3 10-Q
            out.append({"start": d(fy_start), "end": d(q_ends[2]), "val": nine * 1e9, "fy": 2025, "fp": "Q3",
                        "form": "10-Q", "filed": d(q_ends[2] + dt.timedelta(days=30)), "accn": f"{tag}-{year}-q3"})
            out.append({"start": d(fy_start), "end": d(q_ends[3]), "val": sum(vals) * 1e9, "fy": 2025,
                        "fp": "FY", "form": "10-K", "filed": filed, "accn": f"{tag}-{year}-k"})
        # an older filing with a different value for the same period: the most recently filed value must win
        out.append({"start": d(ends[1] + day), "end": d(ends[2]), "val": 999e9, "fy": 2025, "fp": "Q2",
                    "form": "10-Q", "filed": "2000-01-01", "accn": "old"})
        return out

    def inst(val_by_end):
        return [{"end": d(e), "val": v, "fy": 2025, "fp": "FY", "form": "10-K",
                 "filed": d(e + dt.timedelta(days=35)), "accn": f"i-{e}"} for e, v in val_by_end]

    E0, E1 = ends[-1], ends[-2]
    usd = lambda entries: {"units": {"USD": entries}}  # noqa: E731
    return {
        "cik": 320193, "entityName": "Apple Inc.",
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
                {"end": d(E1), "val": 14.9e9, "accn": "a1", "fy": 2025, "fp": "Q3", "form": "10-Q",
                 "filed": d(E1 + dt.timedelta(days=30))},
                # two share classes reported on the same date in the same filing -> summed
                {"end": d(E0 + dt.timedelta(days=20)), "val": 10e9, "accn": "a2", "fy": 2025, "fp": "FY",
                 "form": "10-K", "filed": d(E0 + dt.timedelta(days=35))},
                {"end": d(E0 + dt.timedelta(days=20)), "val": 5e9, "accn": "a2", "fy": 2025, "fp": "FY",
                 "form": "10-K", "filed": d(E0 + dt.timedelta(days=35))},
            ]}}},
            "us-gaap": {
                # older concept with stale data: the newer concept below must win
                "Revenues": usd([{"start": "2015-09-27", "end": "2016-09-24", "val": 215.6e9, "fy": 2016,
                                  "fp": "FY", "form": "10-K", "filed": "2016-10-26", "accn": "x"}]),
                "RevenueFromContractWithCustomerExcludingAssessedTax": usd(flows(REV_CUR, REV_PREV, "rev")),
                "NetIncomeLoss": usd(flows(NI_CUR, NI_PREV, "ni")),
                "GrossProfit": usd(flows([45, 50, 54, 59], [40, 43, 45, 52], "gp")),
                "OperatingIncomeLoss": usd(flows([30, 33, 36, 39], [27, 28, 30, 34], "op")),
                "EarningsPerShareBasic": {"units": {"USD/shares": [
                    {"start": d(E1 + day), "end": d(E0), "val": 1.7, "fy": 2025, "fp": "FY", "form": "10-K",
                     "filed": d(E0), "accn": "eps"}]}},
                "StockholdersEquity": usd(inst([(E1, 75e9), (E0, 80e9)])),
                "LongTermDebt": usd(inst([(E1, 92e9), (E0, 90e9)])),
                "CommercialPaper": usd(inst([(E0, 5e9)])),
                "CashAndCashEquivalentsAtCarryingValue": usd(inst([(E1, 28e9), (E0, 30e9)])),
                "MarketableSecuritiesCurrent": usd(inst([(E0, 20e9)])),
                "AssetsCurrent": usd(inst([(E0, 150e9)])),
                "LiabilitiesCurrent": usd(inst([(E0, 125e9)])),
            },
        },
    }
