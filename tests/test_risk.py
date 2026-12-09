import datetime as dt

import risk

TODAY = dt.date(2026, 12, 9)


def test_earnings_thresholds():
    assert risk.earnings_flag(TODAY + dt.timedelta(days=risk.EARNINGS_WARN_DAYS), TODAY).status == risk.WARNING
    assert risk.earnings_flag(TODAY + dt.timedelta(days=risk.EARNINGS_WARN_DAYS + 1), TODAY).status == risk.OK
    assert risk.earnings_flag(TODAY, TODAY).status == risk.WARNING
    assert risk.earnings_flag(None, TODAY).status == risk.UNKNOWN  # missing data is never "ok"


def test_volatility_beta_drawdown_thresholds():
    assert risk.volatility_flag(risk.HIGH_VOLATILITY_PCT + 0.1).status == risk.WARNING
    assert risk.volatility_flag(risk.HIGH_VOLATILITY_PCT).status == risk.OK
    assert risk.volatility_flag(None).status == risk.UNKNOWN
    assert risk.beta_flag(2.68).status == risk.WARNING
    assert risk.beta_flag(1.07).status == risk.OK
    assert risk.beta_flag(float("nan")).status == risk.UNKNOWN
    assert risk.drawdown_flag(risk.DRAWDOWN_WARN_PCT).status == risk.WARNING
    assert risk.drawdown_flag(2.4).status == risk.OK
    assert risk.drawdown_flag(None).status == risk.UNKNOWN


def test_news_is_not_a_risk_flag():
    flags = risk.all_flags(next_earnings=TODAY, metrics={}, beta=1.0)
    assert [f.name for f in flags] == ["Upcoming earnings", "Volatility (1y)", "Beta", "Drawdown from 52-week high"]
    assert not hasattr(risk, "news_flag")


def test_reasons_contain_actual_numbers():
    assert "21.3%" in risk.volatility_flag(21.3).reason
    assert "2.68" in risk.beta_flag(2.68).reason
    assert "37.5%" in risk.drawdown_flag(37.5).reason
    assert "5 days away" in risk.earnings_flag(TODAY + dt.timedelta(days=5), TODAY).reason
