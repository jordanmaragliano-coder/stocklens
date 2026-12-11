"""The AI summary's structure: sections, JSON schema, a forgiving parser, and the code-built tiles / starter questions.

No Streamlit and no API calls here, so everything is easy to test. The model returns

    {"verdict": "one sentence", "sections": {"strengths": ["bullet", ...], "risks": [...], ...}}

(requested with structured outputs, see ai.py). parse() never raises: it takes whatever is usable out of a fenced,
wrapped, incomplete or truncated reply. If nothing is usable, the page shows the raw text instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from formatting import fmt_compact, fmt_num, fmt_pct, missing

# (JSON key, heading shown on the card). The order is the order on the page and in the prompt.
SECTIONS: list[tuple[str, str]] = [
    ("company", "What the company does"),
    ("performance", "Recent performance vs market"),
    ("valuation", "Valuation"),
    ("financial_health", "Financial health"),
    ("news", "What the news says"),
    ("strengths", "Strengths"),
    ("risks", "Risks"),
    ("watch_next", "What to watch next"),
]
SECTION_KEYS = [key for key, _ in SECTIONS]
HEADINGS = dict(SECTIONS)
# The order the model WRITES the sections in: the most useful short ones first, so a reply that hits the length limit
# loses descriptive text instead. The page always shows them in SECTIONS order.
WRITE_ORDER = ["strengths", "risks", "watch_next", "performance", "valuation", "financial_health", "company", "news"]
MAX_BULLETS = 4
MAX_BULLETS_BY_KEY = {"strengths": 3, "risks": 3, "watch_next": 3, "news": 3}
# Added by ai.py to a reply that stopped at max_tokens.
CUT_OFF_NOTE = "*(Response was cut off because it hit the length limit.)*"

# Structured-output schema. Every section is its own required key, so the model can't drop or rename one.
# (Array lengths can't be enforced by the API's schema support: the prompt asks for them, parse() caps them.)
SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string"},
        "sections": {
            "type": "object",
            "properties": {key: {"type": "array", "items": {"type": "string"}} for key in WRITE_ORDER},
            "required": WRITE_ORDER,
            "additionalProperties": False,
        },
    },
    "required": ["verdict", "sections"],
    "additionalProperties": False,
}

# Disclaimer-style text the model adds although it's told not to (the app shows its own disclaimer).
DISCLAIMER_RE = re.compile(
    r"educational purposes|informational purposes|not (financial|investment) advice|do your own research|"
    r"(financial|investment) advis[eo]r|consult (a|an|with)|before making (any )?investment decisions|"
    r"for investment decisions",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
@dataclass
class Summary:
    verdict: str = ""
    sections: dict[str, list[str]] = field(default_factory=dict)      # only sections with at least one bullet
    cut_off: bool = False                         # recovered from a truncated or broken reply
    hit_limit: bool = False                       # ...because the model ran out of max_tokens

    @property
    def usable(self) -> bool:
        return bool(self.verdict or self.sections)

    @property
    def missing(self) -> list[str]:
        """Headings of the parts the reply didn't have."""
        return ([] if self.verdict else ["Quick takeaway"]) + [h for k, h in SECTIONS if k not in self.sections]

    @property
    def complete(self) -> bool:
        return not self.missing and not self.cut_off


def _norm(name) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


_ALIASES = {
    **{_norm(k): k for k in SECTION_KEYS}, **{_norm(h): k for k, h in SECTIONS},
    "what it does": "company", "recent performance": "performance", "health": "financial_health",
    "bull points": "strengths", "bull": "strengths", "bear points": "risks", "bear": "risks",
    "what to watch": "watch_next", "watch": "watch_next",
}


def _one_line(text) -> str:
    return " ".join(str(text).split())


def _clean_bullet(value) -> str:
    if isinstance(value, dict):
        value = value.get("text") or value.get("bullet") or ""
    if not isinstance(value, str):
        return ""
    text = re.sub(r"^(?:[-*•–]|\d{1,2}[.)])\s+", "", _one_line(value))
    if text.count("**") % 2:                      # an unclosed ** would show up as literal asterisks
        text = text.replace("**", "")
    if len(text) <= 400 and DISCLAIMER_RE.search(text):
        return ""
    return text


def _bullets(value, key: str) -> list[str]:
    if isinstance(value, dict):
        value = next((value[k] for k in ("bullets", "points", "items", "content") if k in value), None)
    if isinstance(value, str):
        value = value.splitlines()
    if not isinstance(value, list):
        return []
    cleaned = [b for b in map(_clean_bullet, value) if b]
    return cleaned[:MAX_BULLETS_BY_KEY.get(key, MAX_BULLETS)]


def _from_object(obj) -> Summary:
    if not isinstance(obj, dict):
        return Summary()
    verdict = obj.get("verdict")
    verdict = _one_line(verdict).replace("**", "").strip() if isinstance(verdict, str) else ""
    raw = obj.get("sections", obj)                # sections at the top level are fine too
    pairs = []
    if isinstance(raw, dict):
        pairs = list(raw.items())
    elif isinstance(raw, list):                   # [{"heading": ..., "bullets": [...]}, ...]
        pairs = [(s.get("heading") or s.get("title") or s.get("key") or s.get("name"), s)
                 for s in raw if isinstance(s, dict)]
    found: dict[str, list[str]] = {}
    for name, value in pairs:
        key = _ALIASES.get(_norm(name))
        if key and key not in found:
            bullets = _bullets(value, key)
            if bullets:
                found[key] = bullets
    return Summary(verdict, {k: found[k] for k in SECTION_KEYS if k in found})


def _loads(text: str):
    """The JSON value at the start of `text` (anything after it is ignored), or None."""
    try:
        return json.JSONDecoder(strict=False).raw_decode(text)[0]      # strict=False: allow raw newlines in strings
    except (ValueError, RecursionError):
        return None


def _salvage(text: str):
    """Recover a truncated or broken JSON object: cut after the last complete value that gives valid JSON."""
    stack, cuts, in_string, escaped = [], [], False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
                cuts.append((i + 1, "".join(reversed(stack))))
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                break
            cuts.append((i + 1, "".join(reversed(stack))))
            if not stack:
                break
    for end, closers in reversed(cuts[-400:]):
        obj = _loads(text[:end] + closers)
        if obj is not None:
            return obj
    return None


def parse(text: str | None) -> Summary:
    """The model's reply -> Summary. Never raises; `usable` is False if there was nothing to take from it.

    Code fences and text around the JSON don't matter: parsing starts at a "{" and stops where the object ends.
    """
    text = text if isinstance(text, str) else ""
    starts = [m.start() for m in re.finditer(r"\{", text)][:5]
    for start in starts:
        body = text[start:]
        result = _from_object(_loads(body) or _loads(re.sub(r",(\s*[\]}])", r"\1", body)))
        if not result.usable:
            result = _from_object(_salvage(body))
            result.cut_off = True
            result.hit_limit = text.rstrip().endswith(CUT_OFF_NOTE)
        if result.usable:
            return result
    return Summary()


# ---------------------------------------------------------------------------
# Metric tiles: built from the data in code, never from the model's text
# ---------------------------------------------------------------------------
def tiles(*, company, info: dict, currency: str, price, metrics: dict, analyst: dict | None) -> list[dict]:
    """[{"label", "value", "help"}] for the row under the verdict. Missing values are "N/A" with the reason."""
    def tile(label, value, help_text, key=None):
        if key:
            extra = company.source_note(key) if value != "N/A" else (
                f"Not available: {company.reasons[key]}." if company.reasons.get(key) else None)
            help_text += f"\n\n{extra}" if extra else ""
        return {"label": label, "value": value, "help": help_text}

    ccy = f" ({currency})" if currency else ""        # in the label: "341.43 USD" gets cut off in a narrow tile
    out = [
        tile(f"Price{ccy}", fmt_num(price), "Latest price (may be delayed)."),
        tile("1-year return", fmt_pct(metrics.get("return_1y_pct"), signed=True),
             "Price change over the past year (dividends not included)." if not missing(metrics.get("return_1y_pct"))
             else "Not available: there isn't a full year of price history."),
    ]
    if company.quote_type == "ETF":
        y = info.get("yield")
        out += [
            tile("Expense ratio", fmt_pct(info.get("netExpenseRatio")), "Yearly fund fee as a % of the money invested.",
                 "netExpenseRatio"),
            tile("Yield", fmt_pct(None if missing(y) else y * 100),
                 "Distributions over the past year as a % of the price.", "yield"),
        ]
    elif company.quote_type == "CRYPTOCURRENCY":
        out += [
            tile(f"Market cap{ccy}", fmt_compact(info.get("marketCap")), "Price × coins in circulation.", "marketCap"),
            tile(f"24h volume{ccy}", fmt_compact(info.get("volume24Hr")), "Value traded in the past day.",
                 "volume24Hr"),
        ]
    elif company.is_company:
        consensus = (analyst or {}).get("price_targets_and_consensus") or {}
        rating, n = consensus.get("consensus_rating"), consensus.get("number_of_analysts_with_price_targets")
        out += [
            tile("P/E (trailing)", fmt_num(info.get("trailingPE")), "Price ÷ last 12 months of earnings per share.",
                 "trailingPE"),
            tile("Analyst consensus", rating.replace("_", " ").title() if rating else "N/A",
                 (f"The average rating from {n} analysts" if n else "The average analyst rating")
                 + " collected by Yahoo Finance. Their opinion, not StockLens's, and not advice." if rating
                 else "Not available: no analyst consensus for this symbol."),
        ]
    else:
        out.append(tile("Position in 52-week range", fmt_pct(metrics.get("position_in_52w_range_pct")),
                        "0% = at the 52-week low, 100% = at the 52-week high."))
    return out


# ---------------------------------------------------------------------------
# One-click chat questions (descriptive only: none may ask for advice or a prediction)
# ---------------------------------------------------------------------------
def starter_questions(company, benchmark: str) -> list[str]:
    compare = f"How does it compare with the {benchmark} this year?"
    risks = "What are the biggest risks in the data?"
    volatile = "How volatile has it been?"
    if company.quote_type == "ETF":
        return [compare, "What does this fund cost and pay out?", volatile]
    if company.quote_type == "CRYPTOCURRENCY":
        return [volatile, compare, risks]
    if company.is_company:
        return [compare, risks, "Explain the valuation in simple terms"]
    return [volatile, "Where is it in its 52-week range?", risks]
