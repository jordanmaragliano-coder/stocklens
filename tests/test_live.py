"""Optional smoke test against real Yahoo Finance. Run with: STOCKLENS_LIVE=1 pytest tests/test_live.py"""

import os

import pytest
from streamlit.testing.v1 import AppTest

from conftest import APP_PATH

pytestmark = pytest.mark.skipif(os.environ.get("STOCKLENS_LIVE") != "1", reason="set STOCKLENS_LIVE=1 to hit real yfinance")


@pytest.fixture(autouse=True)
def fake_yf():  # override the offline fixture: use the real yfinance here
    yield


@pytest.mark.parametrize("ticker,currency", [("AAPL", "USD"), ("SHOP.TO", "CAD")])
def test_live_ticker(no_key, ticker, currency):
    at = AppTest.from_file(APP_PATH, default_timeout=90)
    at.session_state["ticker"] = ticker
    at.run()
    assert not at.exception
    assert currency in {m.label: m.value for m in at.metric}["Latest price"]


def test_live_home(no_key):
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.exception
    assert "Discover" in [t.value for t in at.title]
