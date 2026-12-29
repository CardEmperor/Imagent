import io
from datetime import date, timedelta

import numpy as np
import pytest

from valuation_agent import forecast as F
from valuation_agent import lab
from valuation_agent.history import Panel, sample_days
from valuation_agent.web import create_app

DAYS = [d for d in (date(2020, 1, 1) + timedelta(days=k) for k in range(1200)) if d.weekday() < 5]


def test_average_and_volatility():
    c = np.array([1.0, 2, 3, 4])
    np.testing.assert_allclose(lab.average(c, 2), [np.nan, 1.5, 2.5, 3.5])
    v = lab.volatility(c, 2)
    assert np.isnan(v[1]) and v[3] == pytest.approx(np.std([.5, 1 / 3], ddof=1) * 252**.5)


def test_rules_change_only_at_the_end_of_a_week_and_for_a_real_change():
    week = DAYS[3:13]  # Monday to Friday, twice
    assert week[0].weekday() == 0
    held = lab.weekly(week, np.array([1.0, 0, 0, 0, 0, 1, 1, 1, 1, 1]))
    assert np.isnan(held[:4]).all() and held[4:].tolist() == [0, 0, 0, 0, 0, 1]
    held = lab.weekly(week, np.array([.5] * 5 + [.55] * 5))
    assert held[-1] == .5


def test_a_decision_earns_nothing_from_the_days_it_was_made_on():
    close = np.full(10, 100.0)
    close[6:] = 200  # jumps on day 6
    held = np.zeros(10)
    held[5:] = 1  # decided on day 5's close, traded at day 6's
    assert lab.follow(DAYS[:10], close, held)[6] == pytest.approx(lab.CASH / 365)
    held[4:] = 1
    assert lab.follow(DAYS[:10], close, held)[6] == pytest.approx(1 - lab.INDEX_COST)


def test_borrowing_costs_interest_and_trading_costs_money():
    r = lab.follow(DAYS[:6], np.full(6, 100.0), np.full(6, 1.5), .10)
    assert r[2] == pytest.approx(-1.5 * lab.INDEX_COST - .5 * .10 / 365)
    assert r[3] == pytest.approx(-.5 * .10 * (DAYS[3] - DAYS[2]).days / 365)
    assert lab.borrowed(np.array([.1, -.6]), np.array([1 / 12, 1 / 12]), 2, .12).tolist() == pytest.approx([.19, -1])


def test_margin_call_point_leaves_a_quarter_of_the_position():
    fall = lab.fall_to_call(2)
    assert fall == pytest.approx(1 / 3) and (2 * (1 - fall) - 1) / (2 * (1 - fall)) == pytest.approx(lab.CALL)
    flat = np.full(len(DAYS), 100.0)
    assert lab.margin_calls(DAYS, flat, 2, 0, DAYS[0]) == {"called": 0, "lost": 0}
    crash = flat.copy()
    crash[250:] = 60
    r = lab.margin_calls(DAYS[:400], crash[:400], 2, 0, DAYS[0])
    assert r["called"] == 1 and r["lost"] == 1
    assert lab.margin_calls(DAYS[:400], crash[:400], 1.2, 0, DAYS[0])["called"] == 0


def test_futures_follow_one_contract_even_when_its_expiry_moves():
    days = [date(2025, 7, 31), date(2025, 8, 29), date(2025, 9, 30)]
    quotes = [{"prices": {"2025-08-28": 100, "2025-09-25": 101}}, {"prices": {"2025-09-30": 111.1, "2025-10-28": 112}}, {"prices": {"2025-10-28": 100.8}}]
    assert lab.futures_returns(days, quotes).tolist() == pytest.approx([.1, -.1])


def small_panel():
    dates = sample_days(date(2019, 1, 4), date(2022, 6, 30))
    n = len(dates)
    log = np.cumsum(np.linspace(-.01, .01, 12) + np.random.default_rng(1).normal(0, .009, (n, 12)), axis=0)
    return Panel(dates, [f"S{j}" for j in range(12)], 100 * np.exp(log), np.tile(np.arange(12, 0, -1.0), (n, 1)), np.linspace(10000, 12000, n))


def test_basket_takes_the_strongest_of_the_most_traded():
    p = small_panel()
    m = F.months(p)[-1]
    picks = lab.basket(p, m, picks=2, among=6)
    assert 5 in picks and max(picks) < 6  # 6 to 11 rose more but trade less
    assert max(lab.basket(p, m, picks=2, among=12)) > 9


def test_part_cash_and_costs_in_monthly_baskets():
    p = small_panel()
    p.close[:] = 100
    months = F.months(small_panel())[:3]
    nothing = lab.monthly_baskets(p, months, lambda m: (np.array([], int), 0.0))
    span = (p.dates[months[1].row] - p.dates[months[0].row]).days / 365
    assert nothing[0] == pytest.approx(lab.CASH * span)
    held = lab.monthly_baskets(p, months, lambda m: np.array([1, 2]))
    assert held.tolist() == pytest.approx([-lab.factors.COST, 0])  # bought once, then kept


def test_saved_test_is_whole_and_verdicts_follow_from_it():
    t = lab.Tested.load()
    assert set(t.returns) == set(lab.NAMES) and all(len(r) == len(t.days) - 1 for r in t.returns.values()) and t.lot > 0
    for k in lab.NAMES:
        t.verdict(k)
    t.returns["trend"] = t.returns["nifty"] + .01
    assert t.verdict("trend").startswith("Passed")
    t.returns["trend"] = t.returns["nifty"] / 10
    assert t.verdict("trend") == "Failed: less risk, but too little return for it"


P = {"average_40": 100.0, "volatility": .3, "worst_fall": -.4, "beta": 1.2}


def test_rules_for_a_share_and_a_portfolio():
    assert lab.rules_for(90, P) == {"hold": False, "gap": pytest.approx(-.1), "size": .5, "fall": -.4}
    text = str(lab.share_section("X", 90, P, None).blocks)
    assert "Stay out" in text and "10% below" in text and "Avoid" in text
    assert "under 40 weeks" in lab.share_section("NEW", 90, {**P, "average_40": None}, None).blocks[0]
    t = lab.Tested.load()
    t.lot = 50
    s = str(lab.portfolio_section([("X", .6, 90, P), ("Y", .4, 120, P)], P, 200_000, 25000, t).blocks)
    assert "would be out of X, 60% of the portfolio" in s and "too small to hedge" in s
    s = str(lab.portfolio_section([("Y", 1, 120, P)], P, 2_500_000, 25000, t).blocks)
    assert "about 2 contracts" in s and "keep them all" in s
    assert "lakh" not in str(lab.portfolio_section([("Y", 1, 120, P)], P, None, 25000, t).blocks)


NOW = {"day": "2026-12-28", "close": 25000.0, "average": 24000.0, "trend": True, "volatility": .15, "steady": 1.0, "basket": [(f"S{i}", 100.0) for i in range(4)]}


def test_lab_page_and_files():
    class Market:
        def rules(self):
            return NOW

    class Service:
        market, model, jobs = Market(), None, {}

    client = create_app(Service()).test_client()
    text = str(client.get("/api/lab?times=2&rate=11").get_json()["blocks"])
    assert "At 2 times" in text and "33% from where you bought" in text and "hold the Nifty 50" in text
    assert "Choose more than 1" in str(client.get("/api/lab?times=1").get_json())
    for bad in ("times=9", "times=x", "times=nan", "rate=90"):
        assert client.get(f"/api/lab?{bad}").status_code == 400
    for kind, start in (("pdf", b"%PDF"), ("docx", b"PK"), ("xlsx", b"PK")):
        assert client.get(f"/lab.{kind}?times=2&rate=11").data.startswith(start)
    import openpyxl
    assert openpyxl.load_workbook(io.BytesIO(client.get("/lab.xlsx").data)).sheetnames == ["Results", "Two halves", "Borrowing", "Today", "Method"]
    assert client.get("/lab.exe").status_code == 404
