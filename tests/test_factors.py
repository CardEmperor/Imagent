from datetime import date

import numpy as np
import pytest

from valuation_agent import factors
from valuation_agent import forecast as F
from valuation_agent.factors import fits, portfolio_section, quality_tests, rank, suggest
from valuation_agent.history import Panel, sample_days

DAYS = sample_days(date(2019, 1, 4), date(2022, 6, 30))
N = len(DAYS)


def panel(drift, noise, value=5.0):
    rng = np.random.default_rng(2)
    log = np.cumsum(np.asarray(drift) + rng.normal(0, 1, (N, len(drift))) * np.asarray(noise), axis=0)
    return Panel(DAYS, [f"S{j}" for j in range(len(drift))], 100 * np.exp(log), np.broadcast_to(value, log.shape).copy(), np.linspace(10000, 12000, N))


def test_rank_is_the_share_of_others_beaten():
    assert rank(np.array([1.0, 3.0, 9.0]), np.array([1.0, 2, 3, 4])).tolist() == [0, 50, 100]


def test_scores_order_shares_by_return_and_calm():
    p = panel(np.linspace(0, .02, 20), np.full(20, .008))
    m = F.latest(p)
    momentum, _, liquid = factors.price_scores(p, m)
    assert len(m.stocks) == 20 and liquid.all() and np.corrcoef(momentum, np.arange(20))[0, 1] > .9
    p = panel(np.zeros(20), np.linspace(.01, .06, 20))
    m = F.latest(p)
    assert np.corrcoef(factors.price_scores(p, m)[1], -m.stocks)[0, 1] > .9


def test_thin_shares_are_scored_against_liquid_ones_but_not_counted_among_them():
    value = np.full(20, 5.0)
    value[:5] = .2
    _, _, liquid = factors.price_scores(p := panel(np.zeros(20), np.full(20, .03), value), F.latest(p))
    assert liquid.tolist() == [False] * 5 + [True] * 15


def test_value_uses_the_published_pe(monkeypatch):
    p = panel(np.zeros(4), np.full(4, .03))
    monkeypatch.setattr(factors, "price_earnings", lambda nse, day: {"S0": 5.0, "S1": 50.0, "S2": 20.0})
    s = factors.score_market(None, p, F.latest(p))
    assert (s["S0"]["value"], s["S2"]["value"], s["S1"]["value"], s["S3"]["value"]) == (67, 33, 0, None)


def test_quality():
    good = quality_tests({"profit": 20}, {"equity": 100, "borrowings": 10}, {"profit": 11}, {"profit": 9}, "company")
    assert [ok for *_, ok in good] == [True] * 3
    bad = quality_tests({"profit": 5}, {"equity": 100, "borrowings": 90}, {"profit": -1}, {"profit": -9}, "company")
    assert [ok for *_, ok in bad] == [False] * 3 and bad[2][1] == "still a loss"
    assert len(quality_tests({"profit": 20}, {"equity": 100}, {"profit": 1}, None, "bank")) == 1  # lenders borrow for a living
    assert quality_tests({"profit": 5}, {"equity": -10}, {}, None, "company") == [("Return on equity of at least 15%", "negative net worth", False)]


PASS, FAIL = [("a", "1", True), ("b", "1", True)], [("a", "1", True), ("b", "1", False)]


def scores(value=50, momentum=50, low_volatility=50):
    return {"value": value, "momentum": momentum, "low_volatility": low_volatility, "pe": 10.0}


def test_strategies_take_the_top_fifth_and_quality_needs_every_test():
    assert fits(scores(80, 79, 100), FAIL) == ["value", "low_volatility"]
    assert fits(scores(None), PASS) == ["quality"] and fits(scores(), PASS[:1]) == [] and fits(None, []) == []


def test_suggestions():
    text, rules = suggest("X", scores(90, 85), PASS)
    assert text == "X fits a value, momentum and quality strategy." and len(rules) == 3
    text, rules = suggest("X", scores(90, 10), FAIL)
    assert "weakest fifth (10 out of 100)" in text and rules[0].startswith("Wait before buying")
    text, rules = suggest("X", scores(50, 10), FAIL)
    assert "does not fit any" in text and "would not buy it now" in rules[0]
    assert "passes 1 of 2 tests" in suggest("X", None, FAIL)[0]
    assert suggest("X", None, []) == ("X has too short or thin a trading history for factor scores.", [])


def test_portfolio_tilt_and_misfits():
    s = portfolio_section([("A", .6, scores(90, 60), PASS), ("B", .3, scores(85, 50), FAIL), ("C", .1, scores(20, 5), FAIL), ("D", 0, None, [])], [])
    text = str(s.blocks)
    assert "leans most towards value, with an average score of 82" in text and "A, B already fit." in text
    assert "buy these today: C." in text and "nothing else: C." in text and "With 4 holdings" in text


def test_index_record_from_month_ends():
    class NSE:
        def indices(self, day):
            if day == date(2021, 12, 31):
                return None  # a holiday: the day before is used
            k = (day - date(2021, 1, 1)).days / 365.25
            return [{"Index Name": "Nifty 50", "Closing Index Value": str(100 * 1.1**k)},
                    {"Index Name": "NIFTY500 Value 50", "Closing Index Value": str(100 * 1.2**k)}]

    r = factors.index_record(NSE(), date(2023, 6, 30), years=2)
    assert [x["strategy"] for x in r] == ["Value", "Market"]  # indices without full history are left out
    assert r[0]["return"] == pytest.approx(.2, abs=.001) and r[0]["ahead"] == 1 and r[1]["ahead"] is None and r[0]["worst"] == 0


def test_rules_are_tested_without_looking_ahead_and_after_costs():
    p = panel(np.linspace(-.01, .01, 30), np.full(30, .02))
    months = F.months(p)
    r = factors.test_rules(p, months)
    assert r["momentum"]["return"] > r["every liquid share"]["return"]
    before = factors.price_scores(p, months[5])[0].copy()
    p.close[months[5].row + 1:] *= 9
    np.testing.assert_array_equal(before, factors.price_scores(p, months[5])[0])
    flat = panel(np.zeros(30), np.full(30, 1e-9))
    flat.close[:] = 100 * np.exp(np.cumsum(np.tile([[1e-6], [-1e-6]], (N, 1))[:N] * np.linspace(1, 3, 30), axis=0))
    assert factors.test_rules(flat, [m for m in F.months(p)])["every liquid share"]["return"] < 0  # only costs are left


def test_shipped_test_result_is_described():
    assert "Momentum returned" in factors.tested_note()
