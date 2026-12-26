from datetime import date, timedelta

import numpy as np
import pytest

from valuation_agent import forecast as F
from valuation_agent.history import Panel, sample_days
from valuation_agent.monthly import months_on
from valuation_agent.screen import last_half_year, read_balance_sheet

DAYS = sample_days(date(2015, 1, 2), date(2026, 6, 30))


def panel(seed=0, stocks=60, momentum=0.0):
    """Random walks; with `momentum`, a stock's hidden trend persists, so the past predicts the future."""
    rng = np.random.default_rng(seed)
    n = len(DAYS)
    market = rng.normal(.001, .015, n)
    trend = rng.normal(0, momentum, stocks)
    log = np.cumsum(market[:, None] + trend + rng.normal(0, .04, (n, stocks)), axis=0)
    return Panel(DAYS, [f"S{j}" for j in range(stocks)], 500 * np.exp(log), np.full((n, stocks), 5.0),
                 10000 * np.exp(np.cumsum(market)))


def test_features_do_not_see_the_future():
    p = panel()
    row = p.month_ends()[60]
    before, _ = F.features(p, row)
    p.close[row + 1:] *= 7
    p.index[row + 1:] *= 3
    after, _ = F.features(p, row)
    np.testing.assert_array_equal(before, after)


def test_backtest_trains_only_on_outcomes_known_at_the_time(monkeypatch):
    p = panel()
    data = F.months(p)
    seen = []
    monkeypatch.setattr(F, "fit", lambda known, i, kind: seen.append((len(known), i)) or F.new_model("ridge").fit(
        np.zeros((2, 10)), [0, 0]))
    F.walk_forward(p, data, "ridge", 2020)
    first_2020 = next(k for k, m in enumerate(data) if p.dates[m.row].year == 2020)
    for (count, i), h in zip(seen[:len(F.HORIZONS)], F.HORIZONS):
        assert count - 1 + h <= first_2020  # the last training outcome is dated no later than the first forecast


def test_an_unfinished_month_is_not_an_outcome():
    last = F.months(panel())[-1]
    assert np.isnan(last.future).all()


@pytest.mark.parametrize("momentum,skilled", [(0.0, False), (0.008, True)])
def test_backtest_finds_skill_only_where_there_is_some(momentum, skilled):
    f = F.train(panel(momentum=momentum), 2018, 2022)
    r = f.report["all"][-1]
    assert (r["rank_correlation"] > .3) == skilled
    assert .65 < r["coverage_80"] < .92
    out = f.forecast("S0")
    assert all(x["low"] < x["price"] < x["high"] for x in out)
    assert out[-1]["high"] / out[-1]["low"] > out[0]["high"] / out[0]["low"]


def test_short_history_is_refused():
    p = panel()
    p.close[:-20, 3] = np.nan
    f = F.train(p, 2018, 2022)
    with pytest.raises(ValueError, match="lacks a year"):
        f.forecast("S3")
    with pytest.raises(ValueError, match="lacks a year"):
        f.forecast("NOSUCH")


def test_months_on_keeps_to_the_calendar():
    assert months_on(date(2026, 12, 24), 1) == date(2027, 1, 24)
    assert months_on(date(2026, 8, 31), 6) == date(2027, 2, 28)


def test_last_half_year_waits_for_results():
    assert last_half_year(date(2026, 12, 24)) == date(2026, 9, 30)
    assert last_half_year(date(2026, 10, 20)) == date(2026, 3, 31)
    assert last_half_year(date(2026, 2, 1)) == date(2025, 9, 30)


def test_read_balance_sheet():
    text = """Level of rounding used in financial results | Lakhs
Total profit (loss) for period | 100.00 | 250.00
Paid-up equity share capital | 1,000.00 | 1,000.00
Face value of equity share capital | 10 | 10
Total equity attributable to owners of parent | 20,000.00
Borrowings, non-current | 0.00
1 | Lease Liabilities | 300.00
Borrowings, current | 150.00
1 | Lease liabilities | 50.00
"""
    b = read_balance_sheet(text)
    assert (b["borrowings"], b["equity"], b["leases"], b["half_year_profit"], b["capital"]) == pytest.approx(
        (1.5, 200, 3.5, 2.5, 10))
    with pytest.raises(ValueError, match="balance sheet"):
        read_balance_sheet("Level of rounding | Lakhs\nDeposits | 5.00")
