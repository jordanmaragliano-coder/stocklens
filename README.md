# StockLens 📈

StockLens is a stock research dashboard built with Streamlit. Type a ticker, either a US stock like `AAPL` or a Canadian TSX stock like `SHOP.TO`, and it shows live market data. It also gives you an AI research summary and a chat assistant, both written for your experience level.

> ⚠️ **Disclaimer: educational use only, not financial advice.** StockLens summarizes public market data for learning purposes. It does not recommend buying, selling, or holding any security, and it does not predict prices. AI-generated text can contain mistakes. Always check the numbers and do your own research.

## Features

- **Price and chart:** current price, daily change, and an interactive closing-price chart (1mo, 3mo, 6mo, 1y, 5y) with a data table.
- **Key stats:** market cap, P/E, 52-week high/low, dividend yield, beta, volume, and the next earnings date.
- **Risk flags:** rule-based checks with a clear WARNING / OK / NO DATA status and the actual number behind each one. Yellow WARNING boxes are only used for real risk signals:

  | Flag | Warning when | Constant in `risk.py` |
  |---|---|---|
  | Upcoming earnings | earnings within 14 days | `EARNINGS_WARN_DAYS` |
  | Volatility | annualized 1-year volatility > 40% | `HIGH_VOLATILITY_PCT` |
  | Beta | beta > 1.5 | `HIGH_BETA` |
  | Drawdown | price ≥ 20% below its 52-week high | `DRAWDOWN_WARN_PCT` |

- **Recent headlines:** shown as information (blue), not as a risk flag, with links. They are filtered so only headlines about the selected company are shown (see below).

- **AI research summary:** pick Beginner, Intermediate or Advanced in the sidebar. The summary comes from Claude (`claude-haiku-5-5`). The API is only called when you click the button, and results are cached.
- **Chat assistant:** ask questions about the selected stock. History resets when you change ticker, and only the last 8 messages are sent to the API.

### How headlines are filtered

Yahoo's news feed for a ticker includes a lot of loosely related stories. Yahoo also tags each story with "related tickers", but those tags are too broad to use on their own: for example, a Cathie Wood portfolio roundup gets tagged with TSLA, SHOP, AMD and 10 more. So `data.headline_is_relevant` keeps a headline only if **at least one** of these is true:

1. The **title mentions the company name**: whole words, case-insensitive, with legal suffixes like "Inc." or "Corporation" removed. "Royal Bank of Canada" also matches "Royal Bank".
2. The **title mentions the ticker symbol**: whole word, exact uppercase, with ".TO" dropped (`SHOP`, `RY`). One-letter symbols count only in parentheses, like "(F)".
3. Yahoo tags the story with **this ticker and no other ticker**.

Up to 8 relevant headlines are shown, with duplicates removed. If none pass, the newest 3 unfiltered headlines are shown with a **"General market news"** note instead of hiding everything. The AI gets exactly the same list, plus a `news_scope` field (`company` / `general_market` / `none`), and is told not to present general headlines as company news.

### How the AI stays grounded

- The model gets **only** the data StockLens fetched: price, stats, computed metrics, earnings date and headline titles. Missing values are sent as `null`.
- The system prompt tells it to use only that data and to say *"not available in the data"* instead of guessing. It may explain general concepts like P/E, but it must not state facts about the company from memory.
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

The tests run offline: yfinance and the Anthropic client are replaced with fakes, so they need no network and no API key, and they never spend credits.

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
app.py                    Streamlit page (layout, chart, stats, flags, summary, chat)
data.py                   yfinance fetching (cached), news parsing + relevance filter, earnings date, metrics
risk.py                   rule-based risk flags + thresholds
ai.py                     prompts, grounding rules, advice safety net, Claude API calls
tests/                    pytest suite (fake yfinance + fake Claude client)
requirements.txt          runtime dependencies (used by Streamlit Cloud)
requirements-dev.txt      runtime + pytest
.streamlit/secrets.toml.example   template for your local API key
```

## Notes and limitations

- Data comes from Yahoo Finance via `yfinance`. It's unofficial, may be delayed, and can be rate-limited.
- yfinance's news feed sometimes includes general market stories that aren't really about the selected company.
- yfinance reports `dividendYield` already as a percentage (0.41 means 0.41%).
- Canadian stocks need the `.TO` suffix (e.g. `SHOP.TO`, `RY.TO`).
