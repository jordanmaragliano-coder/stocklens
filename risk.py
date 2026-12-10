"""Rule-based risk flags. Thresholds are constants so they're easy to tune/justify."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

# --- Thresholds ------------------------------------------------------------
EARNINGS_WARN_DAYS = 14        # earnings report within this many days -> warning
HIGH_VOLATILITY_PCT = 40.0     # annualized volatility of daily returns (1y) above this -> warning
HIGH_BETA = 1.5                # beta above this -> warning (moves ~1.5x the market)
DRAWDOWN_WARN_PCT = 20.0       # price this many % (or more) below 52-week high -> warning

OK, WARNING, UNKNOWN = "ok", "warning", "unknown"


@dataclass
class Flag:
    name: str
    status: str          # OK | WARNING | UNKNOWN
    reason: str


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and x != x)


def earnings_flag(next_earnings: dt.date | None, today: dt.date | None = None) -> Flag:
    today = today or dt.date.today()
    if next_earnings is None:
        return Flag("Upcoming earnings", UNKNOWN, "No upcoming earnings date available.")
    days = (next_earnings - today).days
    when = f"{next_earnings:%b %d, %Y} ({days} day{'s' if days != 1 else ''} away)"
    if days <= EARNINGS_WARN_DAYS:
        return Flag("Upcoming earnings", WARNING,
                    f"Earnings on {when}, within {EARNINGS_WARN_DAYS} days. Prices often move sharply around earnings.")
    return Flag("Upcoming earnings", OK, f"Next earnings on {when}, more than {EARNINGS_WARN_DAYS} days out.")


def volatility_flag(vol_pct) -> Flag:
    if _missing(vol_pct):
        return Flag("Volatility (1y)", UNKNOWN, "Not enough price history to compute volatility.")
    if vol_pct > HIGH_VOLATILITY_PCT:
        return Flag("Volatility (1y)", WARNING,
                    f"Annualized volatility is {vol_pct:.1f}%, above the {HIGH_VOLATILITY_PCT:.0f}% threshold.")
    return Flag("Volatility (1y)", OK,
                f"Annualized volatility is {vol_pct:.1f}%, at or below the {HIGH_VOLATILITY_PCT:.0f}% threshold.")


def beta_flag(beta) -> Flag:
    if _missing(beta):
        return Flag("Beta", UNKNOWN, "Beta not available for this ticker.")
    if beta > HIGH_BETA:
        return Flag("Beta", WARNING, f"Beta is {beta:.2f}, above {HIGH_BETA}: tends to swing more than the market.")
    return Flag("Beta", OK, f"Beta is {beta:.2f}, at or below {HIGH_BETA}.")


def drawdown_flag(pct_below_high) -> Flag:
    if _missing(pct_below_high):
        return Flag("Drawdown from 52-week high", UNKNOWN, "52-week high not available.")
    if pct_below_high >= DRAWDOWN_WARN_PCT:
        return Flag("Drawdown from 52-week high", WARNING,
                    f"Price is {pct_below_high:.1f}% below its 52-week high (threshold {DRAWDOWN_WARN_PCT:.0f}%).")
    return Flag("Drawdown from 52-week high", OK,
                f"Price is {pct_below_high:.1f}% below its 52-week high (threshold {DRAWDOWN_WARN_PCT:.0f}%).")


def all_flags(*, next_earnings, metrics: dict, beta, company: bool = True) -> list[Flag]:
    """Risk flags only. News is shown separately as information, not as a risk.

    company=False (ETFs, crypto, indices): earnings dates and beta don't apply, so those flags are left out
    instead of showing "no data".
    """
    flags = [volatility_flag(metrics.get("annualized_volatility_pct")),
             drawdown_flag(metrics.get("pct_below_52w_high"))]
    if company:
        flags.insert(0, earnings_flag(next_earnings))
        flags.insert(2, beta_flag(beta))
    return flags
