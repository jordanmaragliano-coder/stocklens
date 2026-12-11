# StockLens 📈

StockLens is a stock research dashboard built with Streamlit. Start on the **Discover** page to see what the market is doing, or search for any company by name ("apple", "royal bank", "shopify") or ticker (`AAPL`, `SHOP.TO`). Each stock page opens with an AI summary (a one-sentence takeaway, key numbers and short cards) and a chat, both written for your experience level, followed by tabs with the chart, fundamentals, performance vs the market and news.

> ⚠️ **Disclaimer: educational use only, not financial advice.** StockLens summarizes public market data for learning purposes. It does not recommend buying, selling, or holding any security, and it does not predict prices. AI-generated text can contain mistakes. Always check the numbers and do your own research.

## Features

### Home / Discover (the default page)

- **Search by company name or ticker** (top of every page): case-insensitive, partial matches. "apple" finds `AAPL`, "royal bank" finds `RY` and `RY.TO`, "shopify" finds `SHOP` and `SHOP.TO`, "google" finds `GOOGL`/`GOOG`. Search uses the bundled list in `assets/universe.csv` (S&P 500, Nasdaq-100, S&P/TSX 60, major US and Canadian ETFs, crypto and the main indexes). If nothing there matches, it falls back to Yahoo Finance search; if that fails too, you just see "No matches" (it never crashes). You can always open an exact ticker that isn't in the list.
- **Market snapshot:** S&P 500, Nasdaq, Dow, S&P/TSX and Bitcoin with today's move. Each card shows its own date ("Dec 09 close · vs Dec 08"). Bitcoin trades 24/7, so its card is labelled as the current UTC day, still in progress.
- **Top movers this week:** top 5 gainers and losers for the S&P 500, Nasdaq 100 or TSX 60, fetched as one parallel batch (cached 30 min). For speed, the S&P 500 view scans the **S&P 100** by default (the UI says so). A switch scans all ~500, which takes about 5 seconds on the first load. Symbols whose last close is more than 3 days older than the rest of the batch (halted, delisted, or no longer updated on Yahoo) are skipped and listed in the caption, so they can't show up as "this week's" movers.
- **Browse by group:** US large caps (S&P 100), Canada (TSX 60), Tech, ETFs, Crypto, with a sector/category filter. Click anything to open its page.

The selected stock is kept in the URL (`?ticker=AAPL`), so you can bookmark or refresh a stock page. The sidebar has a **Home / Discover** button.

### Stock page

**AI first.** Right under the price header:

- **Quick takeaway:** a bold one-sentence description of where the stock stands (never advice), then a row of tiles: price, 1-year return, trailing P/E and analyst consensus. An ETF shows its expense ratio and yield instead of the last two, a coin its market cap and 24h volume. The tiles are built in code from the data (`summary.tiles`), never from the model's text, and show even before a summary is generated. Missing values say N/A, with the reason in the tooltip.
- **Cards:** *What the company does, Recent performance vs market, Valuation, Financial health, What the news says, Strengths* (green), *Risks* (red) and *What to watch next* (blue), each with 2-4 short bullets. The disclaimer stays visible above them.
- **Risk flags** and **Data sent to the AI** (with the **Data sources** lines), in expanders. The risk-flag label shows the number of warnings.
- **Ask the AI about …:** the chat, with three one-click starter questions that fit the type of security (none asks for advice).

Below that, the tabs:

- **Overview:** price, daily change, the "Data as of …" stamp, a chart with a period picker, key stat cards and 1/3/6/12-month returns.
- **Fundamentals:** valuation (P/E trailing and forward, price/sales, price/book), profitability (gross, operating and net margins, ROE), growth (revenue and earnings), and balance sheet (total debt, total cash, debt/equity, current ratio). For banks, insurers and other financial companies, StockLens doesn't compute debt/equity or the current ratio: the cards say "Not meaningful for banks" (Yahoo's own value is shown if it has one). Each metric has a one-line plain-English meaning. Values StockLens computed itself carry a small 🧮 source label (e.g. "computed from SEC filings (price ÷ (net income ÷ shares), 4 quarters to …)"), and a missing value says *why* it's missing. A **Data sources** line under the cards shows which layer filled each group (see [Where fundamentals come from](#where-fundamentals-come-from)). For ETFs and cryptocurrencies the tab says fundamentals don't apply and shows what does instead: expense ratio, yield, total assets, the P/E of the fund's holdings and the 52-week range for an ETF; market cap, circulating/max supply and 24h volume for a coin. There's also a "What analysts say" section, labelled as third-party opinions. It has two clearly separated parts because Yahoo collects them in different datasets that cover different analysts: **price targets & consensus** (with the number of analysts that have targets) and **this month's rating breakdown** (with its own total). If the two counts differ, a note explains why (e.g. SHOP.TO: 3 analysts with targets vs 55 ratings).
- **Performance:** 1W / 1M / YTD / 1Y returns vs the **S&P 500**, or vs the **S&P/TSX Composite** for `.TO` tickers. Shown as a table and a bar chart, with the difference in percentage points. Both series are cut at their latest common date, so the windows always match. Also shows volatility, max drawdown and the 52-week position.
- **News:** filtered headlines with dates and sources (see below).

### Details

- **Price and chart:** latest price, daily change, and a "Data as of …" timestamp (Yahoo quotes may be delayed ~15 min). There's also an interactive closing-price chart (1mo, 3mo, 6mo, 1y, 5y) with a data table.
- **Metrics:** 1-month, 3-month, 6-month and 1-year returns, annualized volatility, max drawdown, and where the price sits in its 52-week range. These are computed from about 13 months of daily prices, separately from the chart period. yfinance's `period="1y"` starts the day after exactly one year ago, so a true 1-year return needs a little more history. Volatility and drawdown still use only the last 12 months.
- **Key stats:** market cap, P/E, 52-week high/low, dividend yield, beta, volume, and the next earnings date. ETFs and crypto get their own stats instead, and things that don't apply (P/E or dividends for a coin, earnings dates for a fund) say "n/a for a cryptocurrency" / "n/a for an ETF" rather than N/A. The earnings-date and beta risk flags are left out for them too.
- **Risk flags:** rule-based checks with a clear WARNING / OK / NO DATA status and the actual number behind each one. Yellow boxes are used **only** for these risk warnings; the disclaimer and headlines use a neutral blue style:

  | Flag | Warning when | Constant in `risk.py` |
  |---|---|---|
  | Upcoming earnings | earnings within 14 days | `EARNINGS_WARN_DAYS` |
  | Volatility | annualized 1-year volatility > 40% | `HIGH_VOLATILITY_PCT` |
  | Beta | beta > 1.5 | `HIGH_BETA` |
  | Drawdown | price ≥ 20% below its 52-week high | `DRAWDOWN_WARN_PCT` |

- **Recent headlines:** shown as information (blue), not as a risk flag, with links. They are filtered so only headlines about the selected company are shown (see below).

- **AI research summary:** pick Beginner, Intermediate or Advanced in the sidebar. The summary comes from Claude (`claude-haiku-5-5`). Every claim has to cite a number from the data. The API is only called when you click the button (it never generates by itself, so visitors don't spend your credits). Complete summaries are cached for an hour, and the one on screen stays for the session, through tab clicks and quote refreshes; a note says when the page has newer data than the summary. A summary sends about 7,500 input tokens and allows up to 4,000 output tokens, like the chat (a complete one takes about 1,200: the model's hidden thinking is switched off because it could use up the whole limit).
- **Chat assistant:** ask questions about the selected stock. It gets the same data as the summary, including fundamentals, performance vs the index and analyst views. History resets when you change ticker, and only the last 8 messages are sent to the API.

- **Structured reply:** the summary is requested as JSON with the API's structured outputs (`summary.SCHEMA`), and `summary.parse` is deliberately forgiving: it strips code fences and extra text, accepts missing sections, and recovers the whole bullets from a reply that was cut off. Whatever is usable becomes cards, with a note about what's missing; the model writes the takeaway, Strengths, Risks and What to watch first, so hitting the length limit only costs descriptive sections (the page says so); a reply that can't be parsed at all is shown as plain text. Incomplete replies aren't cached.

### How headlines are filtered

Yahoo's news feed for a ticker includes a lot of loosely related stories. Yahoo also tags each story with "related tickers", but those tags are too broad to use on their own: for example, a Cathie Wood portfolio roundup gets tagged with TSLA, SHOP, AMD and 10 more. So `data.headline_is_relevant` keeps a headline only if **at least one** of these is true:

1. The **title mentions the company name**: whole words, case-insensitive, with legal suffixes like "Inc." or "Corporation" removed. "Royal Bank of Canada" also matches "Royal Bank".
2. The **title mentions the ticker symbol**: whole word, exact uppercase, with ".TO" dropped (`SHOP`, `RY`). One-letter symbols count only in parentheses, like "(F)".
3. Yahoo tags the story with **this ticker and no other ticker**.

Up to 8 relevant headlines are shown, with duplicates removed. If none pass, the newest 3 unfiltered headlines are shown with a **"General market news"** note instead of hiding everything. The AI gets exactly the same list, plus a `news_scope` field (`company` / `general_market` / `none`), and is told not to present general headlines as company news.

### Where fundamentals come from

On Streamlit Cloud, Yahoo blocks some requests from the shared server IPs. yfinance's `.info` (and Yahoo's quoteSummary behind it) needs a cookie + "crumb" and often comes back empty there, while the price chart keeps working. So `company_data.py` fills each field from the first **layer** that has it, and records which one did:

| # | Layer | What it gives | Label |
|---|---|---|---|
| 1 | yfinance `.info` (`data.load_info`; the quote falls back to Yahoo's chart endpoint if `.info` is empty) | everything, when it works | `yfinance info` / `Yahoo chart` |
| 2 | Yahoo **quoteSummary called directly** with `curl_cffi` impersonating Chrome: cookie from `fc.yahoo.com`, crumb from `/v1/test/getcrumb`, then `/v10/finance/quoteSummary` on query1, then query2 (a stale crumb is refreshed once). Modules: price, summaryDetail, defaultKeyStatistics, financialData, assetProfile, calendarEvents, recommendationTrend, fundProfile | the same numbers as `.info`, analyst data, earnings date, ETF/crypto stats | `Yahoo quoteSummary (direct)` |
| 3 | **Computed from Yahoo statements**: the fundamentals-timeseries endpoint called directly (no crumb needed, and every value carries its `currencyCode`), with yfinance's `get_income_stmt` / `get_balance_sheet` + `fast_info` as a fallback. **Computed from Yahoo price history**: dividends and weekly closes from the chart endpoint | market cap, P/E, P/S, P/B, margins, ROE, YoY growth, debt, cash, debt/equity, current ratio; dividend yield; beta | `computed from Yahoo statements` / `computed from Yahoo price history` |
| 4 | **SEC EDGAR** (US filers): ticker → CIK from `company_tickers.json` (cached 24 h), then `data.sec.gov/api/xbrl/companyfacts/CIK##########.json`, with the declared User-Agent SEC requires. The SIC description from the submissions endpoint fills a missing industry | the same computed fundamentals, plus industry | `computed from SEC filings` |

Later layers only run for fields the earlier ones left empty, so a normal local run makes no extra requests at all.

**How values are computed** (layers 3 and 4 share `company_data.compute_fundamentals`):
- TTM = the latest **4 consecutive quarters** (70–110 days apart, the latest no older than ~9 months), summed. Otherwise the value stays missing with the reason ("the last 4 reported quarters aren't consecutive").
- Market cap = price × shares outstanding. Trailing EPS = TTM net income ÷ shares; P/E = price ÷ EPS (missing if earnings were ≤ 0). P/S = market cap ÷ TTM revenue. P/B = market cap ÷ latest equity.
- Margins = TTM gross profit / operating income / net income ÷ TTM revenue. ROE = TTM net income ÷ latest equity.
- Growth = latest quarter vs the quarter 350–380 days earlier (missing if that quarter was ≤ 0).
- Debt/equity and current ratio from the latest balance sheet. Dividend yield = dividends paid in the past 365 days ÷ price. Beta = cov/var of 2 years of weekly returns vs the S&P 500 (or the TSX for `.TO`), needing ≥ 52 weeks.
- Forward P/E can't be computed (it needs analysts' estimates), so it says so.
- **SEC details:** 10-Ks only report the full year, so Q4 = fiscal year − the 9-month year-to-date figure. For each item the concept with the most recent data wins (companies switch between e.g. `Revenues` and `RevenueFromContractWithCustomer...`), and for a repeated period the most recently filed value wins (restatements). Cash = cash and equivalents + current marketable securities on the same date. Total debt = long-term debt (incl. current portion) + commercial paper / short-term borrowings; leases aren't included, so it can be lower than Yahoo's figure. Shares = `dei:EntityCommonStockSharesOutstanding`, summed over share classes from the same filing. The currency is the XBRL unit (`USD`). There's no sector in EDGAR, only the SIC industry description.
- A `.TO` ticker only uses SEC when the symbol list says the same company is also US-listed (`SHOP.TO` → `SHOP`). Otherwise the base symbol could be a different company (`T.TO` is Telus, `T` is AT&T).

**Currency:** statement money (debt, cash) is in the company's **reporting currency** (`financialCurrency` from Yahoo, the timeseries `currencyCode`, or the SEC unit). If none of them says, StockLens doesn't guess: the cards say "Currency not reported", the payload says `"(currency not reported)"`, and P/E, P/S and P/B are left out, because they'd mix the share price's currency with an unknown one. When the reporting currency differs from the share price's (SHOP.TO: USD statements, CAD price), those ratios convert the statements with the `{FROM}{TO}=X` rate from Yahoo's chart endpoint, and the source label shows the rate used. Yahoo's own P/S for SHOP.TO (~20) seems to skip that conversion; the computed one (~14) doesn't.

**Caching:** each layer caches only **successful** responses, for 1 hour (`st.cache_data`; exceptions aren't cached). `.info` results without a quote aren't cached either. A layer that failed is skipped for 2 minutes (`FAILURE_COOLDOWN_SECONDS`) so a blocked source isn't re-requested on every Streamlit rerun. After that it's tried again.

**Transparency:** the Fundamentals tab and the "Data sent to the AI" panel show a **Data sources** line per group (e.g. "Fundamentals: computed from Yahoo statements (13), missing (1)") and the status of every layer tried. The AI payload has the same `data_sources`, plus `computed_values` (how each computed value was made) and `missing_reasons`.

### How the AI stays grounded

- The model gets **only** the data StockLens fetched: price (with its currency and quote time), stats, computed metrics, company profile (sector, industry, a shortened business description), fundamentals, performance vs the benchmark index, the benchmark's P/E, analyst targets and rating counts, risk-flag results, earnings date and filtered headline titles. Missing values are sent as `null`, with a `missing_reasons` entry when the reason is known. `data_sources` says which layer each group came from.
- **Security type:** the payload has `security_type` (EQUITY, ETF, CRYPTOCURRENCY, ...). For anything but a stock, the company-only fields are left out, `type_specific_stats` holds what applies, and `TYPE_RULES` tells the model not to write "P/E not available"-style points for a coin or a fund.
- **Big money amounts** (market cap, total debt, total cash, an ETF's total assets, a coin's 24h volume) are sent as ready-made strings with their currency, like `"94.5B USD"`, and the model is told to keep that format.
- **Valuation comparisons** may only use data in the payload: the benchmark P/E (from an ETF that tracks the index: `SPY` for the S&P 500, `XIU.TO` for the TSX, because Yahoo has no P/E for an index) and the stock's own forward P/E. The company's *past* P/E isn't available from yfinance, so the model is told to say so rather than guess.
- **Financial companies:** the payload marks debt/equity and the current ratio as "not meaningful" and `FINANCIALS_RULE` tells the model not to judge by them.
- **Analyst targets and ratings** are reported only as third-party opinions. The payload keeps the two Yahoo sources apart (`price_targets_and_consensus` with `number_of_analysts_with_price_targets`, and `rating_breakdown_latest_month` with `total_ratings`). The model is told never to add the counts together or treat them as the same analysts. It must never adopt the opinions or turn them into its own target or recommendation.
- The summary and chat share the same rules (`GROUNDING_RULES`, `UNITS_RULES`, `HEADLINE_RULES`, `FINANCIALS_RULE`, `NO_DISCLAIMER_RULE` in `ai.py`):
  - Use only the data, and say *"not available in the data"* instead of guessing.
  - No outside benchmarks, such as market averages or "typical" levels. Comparisons must use values in the data, like the benchmark returns and P/E, the risk-flag thresholds or the 52-week range.
  - Money is written with the data's currency code (e.g. "220.12 CAD", "94.5B USD"), never "$". P/E, beta and percentages never get a currency sign.
  - Headlines are paraphrased closely, without added details (deals, partnerships, reasons).
  - No disclaimers: the app shows its own. As a backup, `ai.strip_trailing_disclaimer` removes a disclaimer paragraph the model adds at the end anyway.
- The chat may explain general concepts like P/E, but it must not state facts about the company or benchmark numbers from memory.
- Buy/sell/hold advice, price predictions and price targets are forbidden in the system prompt. There is also a **code-level safety net** (`ai.is_advice_request`): obvious questions like "Should I buy TSLA?" get a polite refusal immediately, without calling the API.
- The **"Data sent to the AI"** panel shows exactly what the model received, so you can fact-check every claim in its answers.

## Run it locally

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. Everything except the AI features works without an API key.

### Add your Anthropic API key (local)

Get a key from the [Anthropic Console](https://console.anthropic.com/). Then use **one** of these options:

1. **Environment variable**
   ```bash
   export ANTHROPIC_API_KEY="sk-ant-..."      # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
   streamlit run app.py
   ```
2. **Streamlit secrets file**
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   # edit .streamlit/secrets.toml and paste your key
   ```

`.streamlit/secrets.toml` and `.env` are in `.gitignore`. **Never commit a real key.** If you don't add a key, the app shows an "Add your API key" message and the rest of the dashboard still works.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub. Check that `.streamlit/secrets.toml` is **not** committed.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick the repo and branch, and set the main file to `app.py`.
3. Open **Advanced settings**, choose Python 3.12 or 3.13, and paste this into **Secrets**:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   (You can change it later in the app's **Settings → Secrets**.)
4. Deploy. Cloud installs `requirements.txt` automatically.

## Tests

The tests run offline: yfinance, the direct Yahoo/SEC calls and the Anthropic client are replaced with fakes, so they need no network and no API key, and they never spend credits. `tests/test_company_data.py` tests each fundamentals layer with realistic trimmed responses (`tests/company_fixtures.py`), including an Apple-shaped SEC companyfacts file.

```bash
pip install -r requirements-dev.txt
pytest
```

To also run the optional smoke test against real Yahoo Finance data:

```bash
STOCKLENS_LIVE=1 pytest tests/test_live.py
```

## Project structure

```
app.py                    entry point: page config, sidebar, search box, routing (Home vs Stock page)
views/common.py           navigation state (?ticker= in the URL), search box, disclaimer
views/home.py             Discover page: market snapshot, weekly movers, browse by group
views/stock.py            Stock page: price header, AI panel, tabs
views/ai_panel.py         AI summary (takeaway, tiles, cards), risk flags, data panel, chat
universe.py               loads assets/universe.csv, name/ticker search, Yahoo search fallback, browse groups
market.py                 parallel batch of closes, snapshot, weekly movers (+ stale filter), performance vs index
company_data.py           layered fundamentals: yfinance info -> direct quoteSummary -> statements/price history -> SEC
fundamentals.py           fundamentals + analyst views + ETF/crypto stats (unit conversion, meanings, sources, N/A)
formatting.py             number formatting helpers (all return "N/A" for missing values)
data.py                   per-ticker yfinance fetching (cached, with fallbacks), news filter, earnings date, metrics
risk.py                   rule-based risk flags + thresholds
summary.py                AI summary structure: sections, JSON schema, parser, tiles, starter questions
ai.py                     prompts, grounding rules, advice safety net, Claude API calls
assets/universe.csv       searchable symbol list (symbol, name, groups, sector, country, aliases)
scripts/build_universe.py rebuilds universe.csv from Wikipedia's index constituent lists
tests/                    pytest suite (fake yfinance + fake Claude client)
requirements.txt          runtime dependencies (used by Streamlit Cloud)
requirements-dev.txt      runtime + pytest
.streamlit/secrets.toml.example   template for your local API key
```

## Refreshing the symbol list

Index membership changes a few times a year. To rebuild `assets/universe.csv` from Wikipedia's constituent tables (S&P 500, S&P 100, Nasdaq-100, S&P/TSX 60), run:

```bash
pip install -r requirements-dev.txt      # includes lxml, needed by pandas.read_html
python scripts/build_universe.py
```

ETFs, crypto, indexes, aliases ("Google", "RBC", ...) and US listings of big Canadian companies are maintained by hand at the top of the script.

## Notes and limitations

- Data comes from Yahoo Finance via `yfinance`. It's unofficial, may be delayed, and can be rate-limited.
- yfinance's news feed sometimes includes general market stories that aren't really about the selected company.
- yfinance reports `dividendYield` already as a percentage (0.41 means 0.41%). Margins, ROE and growth come as fractions (0.25 = 25%) and are converted. `debtToEquity` comes as a percentage (150 = 1.5x) and is shown as a ratio.
- Some TSX companies report their financial statements in USD (e.g. Shopify). Total debt and cash are then shown in the reporting currency, and the Fundamentals tab says so. If the reporting currency is unknown, it says that instead of assuming the share price's currency.
- Revenue and earnings growth are Yahoo's *past* year-over-year changes (latest reported quarter vs the same quarter a year earlier), not forecasts. The payload keys (`..._last_quarter_yoy_pct`), a `growth_note` and the prompt all say so, and the model may not call them expected growth. Ratios sent to the AI are rounded to 2 decimals.
- Fundamentals don't apply to ETFs, indexes and crypto. The type comes from Yahoo (`quoteType`, or the chart's `instrumentType`) or the symbol list's group.
- Computed values (🧮) can differ a little from Yahoo's: e.g. Yahoo's total debt includes leases, so its debt/equity for AAPL is higher than the one computed from the statements' `TotalDebt`.
- SEC EDGAR only covers companies that file with the SEC, and only us-gaap / ifrs-full XBRL facts. Foreign filers that file annual reports only (20-F/40-F) have no quarters, so their TTM values stay missing.
- Weekly movers compare the latest close with the last close at least 7 calendar days earlier.
- **Unfinalized daily bars:** for a while after the US close, Yahoo's daily chart returns the day's bar with no Close. The official close is only in the chart metadata (`regularMarketPrice`). `data.fill_unfinalized_close` fills that one value in, only for the last bar and only for the quote's trading date, and never overwrites a real value. Otherwise US data (chart, returns, movers, performance) would be a day behind for hours. This is also why the batch uses per-symbol history requests instead of `yf.download`, which drops that metadata.
- If your Anthropic account runs out of API credits, the app shows a "Billing problem" message. Add credits in the Anthropic Console under Plans & Billing.
- Canadian stocks need the `.TO` suffix (e.g. `SHOP.TO`, `RY.TO`).
