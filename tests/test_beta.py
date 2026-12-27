from datetime import date, timedelta

import numpy as np
import pytest

from valuation_agent import beta, history
from valuation_agent.history import Panel, build_panel, every_day
from valuation_agent.nse import CorporateAction

DAYS = [date(2026, 1, 1) + timedelta(days=k) for k in range(260)]
rng = np.random.default_rng(5)
MARKET = rng.normal(0, .01, 259)


def prices(returns, start=100.0):
    return start * np.cumprod(np.r_[1, 1 + returns])


def panel(**stocks):
    close = np.column_stack(list(stocks.values()))
    return Panel(DAYS, list(stocks), close, np.ones_like(close), prices(MARKET, 25000))


def test_is_covariance_over_variance_of_daily_percentage_returns():
    noise = rng.normal(0, .02, 259)
    found = beta.compute(panel(A=prices(1.4 * MARKET + noise), B=prices(-.5 * MARKET)), 1)
    r = 1.4 * MARKET + noise
    assert found["A"].beta == pytest.approx(np.cov(r, MARKET)[0, 1] / np.var(MARKET, ddof=1))
    assert found["A"].correlation == pytest.approx(np.corrcoef(r, MARKET)[0, 1]) and found["A"].days == 259
    assert found["B"].beta == pytest.approx(-.5) and found["B"].correlation == pytest.approx(-1)


def test_days_without_a_price_are_left_out_with_the_return_after_them():
    noise = rng.normal(0, .02, 259)
    c = prices(MARKET + noise)
    c[50] = np.nan
    keep = np.delete(np.arange(259), [49, 50])
    found = beta.compute(panel(A=c), 1)["A"]
    r = MARKET + noise
    assert found.days == 257 and found.beta == pytest.approx(np.cov(r[keep], MARKET[keep])[0, 1] / np.var(MARKET[keep], ddof=1))


def test_short_and_flat_histories_have_no_beta():
    c = prices(MARKET)
    c[:-beta.MIN_DAYS] = np.nan  # one return short
    assert beta.compute(panel(NEW=c, FLAT=np.full(260, 10.0)), 1) == {}


def test_window_is_one_to_five_years():
    for years in (0, 6):
        with pytest.raises(ValueError, match="1 to 5 years"):
            beta.daily_panel(None, years)


def test_daily_panel_adjusts_for_a_split_and_includes_sunday_sessions(monkeypatch):
    first, last = date(2026, 1, 29), date(2026, 2, 4)
    shut = {date(2026, 1, 31)}
    raw = {d: 1000.0 if d < date(2026, 2, 2) else 200.0 for d in every_day(first, last) if d not in shut}

    class NSE:
        today = last

        def trading_day(self, day):
            return last, [], []

    monkeypatch.setattr(history, "closes", lambda nse, d: d in raw and {"close": {"A": raw[d]}, "value": {"A": 1.0}, "nifty": 25000.0} or None)
    monkeypatch.setattr(history, "renames", lambda nse: [])
    monkeypatch.setattr(history, "market_actions", lambda nse, a, b: {"A": [CorporateAction(date(2026, 2, 2), "Face Value Split From Rs 10 To Rs 2")]})
    p = build_panel(NSE(), first, daily=True)
    assert date(2026, 2, 1) in p.dates and date(2026, 1, 31) not in p.dates  # Budget day was a Sunday
    assert p.close[:, 0].tolist() == [200.0] * 6
