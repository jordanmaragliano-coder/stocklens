"""Display formatting helpers. Every one returns "N/A" for missing values (None / NaN / inf)."""

from __future__ import annotations

import math

import pandas as pd

NA = "N/A"


def missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x)) or (isinstance(x, float) and math.isinf(x))
    except (TypeError, ValueError):
        return False


def fmt_big(x, currency: str = "") -> str:
    """1234567890 -> '1.23B'"""
    if missing(x):
        return NA
    for div, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= div:
            return f"{x / div:,.2f}{suffix} {currency}".strip()
    return f"{x:,.0f} {currency}".strip()


def fmt_compact(x) -> str:
    """Short money/count for narrow cards, 3 significant digits, no currency: 188000000 -> '188M',
    1234567890 -> '1.23B', 60400000000 -> '60.4B'. Put the currency in the label instead."""
    if missing(x):
        return NA
    for div, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= div:
            v = x / div
            return f"{v:.{max(0, 2 - len(str(int(abs(v)))) + 1)}f}{suffix}"
    return f"{x:,.0f}"


def fmt_num(x, decimals: int = 2) -> str:
    return NA if missing(x) else f"{x:,.{decimals}f}"


def fmt_price(x, currency: str) -> str:
    return NA if missing(x) else f"{x:,.2f} {currency}".strip()


def fmt_pct(x, signed: bool = False) -> str:
    """x is already a percentage (12.3 -> '12.30%')."""
    if missing(x):
        return NA
    return f"{x:+.2f}%" if signed else f"{x:.2f}%"


def fmt_ratio(x) -> str:
    """Multiples like P/E or debt/equity: 25.3 -> '25.30x'."""
    return NA if missing(x) else f"{x:,.2f}x"


def md_safe(text: str) -> str:
    """Escape `$` so Streamlit doesn't render dollar amounts as LaTeX math."""
    return text.replace("$", "\\$")


def fmt_quote_time(info: dict, recent: pd.DataFrame) -> str:
    """Time of the last quote in the exchange's timezone, e.g. 'Dec 09, 2026 4:00 PM EST'."""
    tz = info.get("exchangeTimezoneName") or "America/New_York"
    try:
        ts = pd.Timestamp(info["regularMarketTime"], unit="s", tz="UTC").tz_convert(tz)
        hour = ts.strftime("%I").lstrip("0")  # portable "4" instead of "04" (%-I fails on Windows)
        return ts.strftime(f"%b %d, %Y {hour}:%M %p %Z")
    except Exception:  # noqa: BLE001 - missing/odd field: fall back to the last daily bar's date
        return f"{recent.index[-1]:%b %d, %Y} (last close)"
