import io
import json
import zipfile
from datetime import date

import numpy as np
import openpyxl
import pytest

from valuation_agent import performance, portfolio
from valuation_agent.history import sample_days
from valuation_agent.portfolio import PortfolioError, analyse, clean, points

DAYS = sample_days(date(2025, 7, 25), date(2026, 12, 24))
N = len(DAYS)
rng = np.random.default_rng(3)
NIFTY = 25000 * np.exp(np.cumsum(rng.normal(0, .015, N)))


def company(closes, name="Name Ltd", sector="Power", traded=1e9, **more):
    return {"beta": None, "factors": None, "quality": [], "name": name, "sector": sector, "traded": traded, "estimate": None, "forecast": None,
            "closes": [None if np.isnan(x) else float(x) for x in closes], **more}


def daily(x):
    return {"beta": x, "correlation": .9, "days": 245, "label": "1 year"}


NEW = np.where(np.arange(N) < N - 15, np.nan, 50.0)
SNAPSHOT = {"dates": [d.isoformat() for d in DAYS], "nifty": NIFTY.tolist(), "companies": {
    "INDEX": company(NIFTY / 100, beta=daily(1)), "DOUBLE": company(NIFTY**2 / NIFTY[-1]**2 * 200, sector="Healthcare", beta=daily(2)),
    "THIN": company(np.linspace(300, 100, N), sector="", traded=50_000), "NEW": company(NEW),
    "RATED": company(np.full(N, 100.0), estimate=60.0, forecast=[80, 101, 130])}}
PRICE = NIFTY[-1] / 100


def holding(symbol, quantity=None, cost=None):
    return {"symbol": symbol, "quantity": quantity, "cost": cost}


def test_measures_against_a_market_it_follows_exactly():
    p = performance.measure(DAYS, NIFTY**2, NIFTY)
    assert p["weekly_beta"] == pytest.approx(2) and p["beta"] is None
    year = p["returns"][-1]
    assert year["stock"] == pytest.approx((1 + year["nifty"]) ** 2 - 1)
    assert p["volatility"] == pytest.approx(2 * p["nifty_volatility"])


def test_period_starts_on_the_last_price_at_least_that_long_ago():
    closes = np.arange(1, N + 1, dtype=float)
    start = max(i for i, d in enumerate(DAYS) if (DAYS[-1] - d).days >= 30)
    assert performance.change(DAYS, closes, 1) == pytest.approx(N / (start + 1) - 1)
    assert performance.change(DAYS, NEW, 12) is None


def test_rsi_and_trend():
    assert performance.rsi(np.arange(1.0, 40)) == 100 and performance.rsi(np.arange(40.0, 1, -1)) == 0
    assert performance.rsi(np.ones(5)) is None
    up = performance.measure(DAYS, np.linspace(50, 100, N), NIFTY)
    assert performance.trend(up, 100).startswith("rising") and performance.trend(up, 10).startswith("mixed")
    short = performance.measure(DAYS, NEW, NIFTY)
    assert short["beta"] is None and performance.indicators(short, 50)  # still describes what it can
    assert "too little" in performance.verdict(performance.measure(DAYS, np.where(np.arange(N) < N - 1, np.nan, 5.0), NIFTY))


def test_repeated_holdings_are_added_at_the_average_cost():
    assert clean([holding("infy", 10, 100), holding("INFY ", 30, 200)]) == [("INFY", 40, 175)]
    assert clean([holding("INFY", 10, 100), holding("INFY", 30)]) == [("INFY", 40, None)]


@pytest.mark.parametrize("rows", [None, [], "INFY", [5], [{"symbol": ""}], [{"symbol": "X" * 30}], [holding("A", 0)], [holding("A", -1)],
                                  [holding("A", "5")], [holding("A", True)], [holding("A", float("nan"))], [holding("A", 1, 1e15)],
                                  [holding(f"S{i}") for i in range(101)]])
def test_bad_holdings_are_refused(rows):
    with pytest.raises(PortfolioError):
        clean(rows)


def test_totals_weights_and_history():
    p = analyse([holding("INDEX", 100, PRICE / 2), holding("RATED", 100, 200), holding("GONE", 5)], SNAPSHOT)
    assert p.value == pytest.approx(100 * PRICE + 10_000) and p.invested == pytest.approx(50 * PRICE + 20_000)
    assert p.unknown == ["GONE"] and sum(h.weight for h in p.holdings) == pytest.approx(1)
    year = next(i for i in range(N) if (DAYS[-1] - DAYS[i]).days <= 371)
    assert p.history[year] == pytest.approx(NIFTY[year] + 10_000) and np.isnan(p.history[year - 1])
    risk = {h.symbol: h.risk for h in p.holdings}
    assert risk["INDEX"] == pytest.approx(1) and risk["RATED"] == pytest.approx(0)
    text = " ".join(points(p))
    assert "GONE" in text and "RATED (-50%, needs +100% to recover)" in text and "₹60.00" in text


def test_missing_quantities_mean_equal_sizes():
    p = analyse([holding("INDEX", 10), holding("DOUBLE")], SNAPSHOT)
    assert p.equal and [h.weight for h in p.holdings] == pytest.approx([.5, .5]) and p.invested is None
    assert p.performance["beta"] == pytest.approx(1.5)
    assert p.performance["weekly_beta"] == pytest.approx(1.5, abs=.15)
    assert "about -15%" in " ".join(points(p))


def test_both_betas_are_shown_and_the_weekly_one_is_defined_in_a_footnote():
    p = analyse([holding("INDEX", 10), holding("RATED", 1)], SNAPSHOT)  # RATED has no daily beta
    assert p.performance["beta"] == pytest.approx(1)
    section = next(s for s in portfolio.sections(p) if s.title.startswith("Performance"))
    names = [row[0] for b in section.blocks if isinstance(b, portfolio.Table) for row in b.rows]
    assert "Beta, daily returns over 1 year" in names and "Weekly beta¹" in names
    assert section.blocks[-1].startswith("¹ Weekly beta") and "weekly closes over the past year" in section.blocks[-1]


def test_thin_trading_concentration_and_new_listings_are_pointed_out():
    p = analyse([holding("THIN", 1000), holding("NEW", 100), holding("RATED", 100)], SNAPSHOT)
    text = " ".join(points(p))
    assert "about 10 trading days" in text and "THIN is 87%" in text and "left out of the past performance: NEW" in text


def test_only_unknown_symbols_is_an_error():
    with pytest.raises(PortfolioError, match="Check the symbols"):
        analyse([holding("GONE", 1)], SNAPSHOT)


@pytest.mark.parametrize("rows", [[holding("INDEX", 10, 100), holding("DOUBLE", 5, 100), holding("RATED", 7, 90)], [holding("INDEX")],
                                  [holding("NEW", 10, 40)]])
def test_files_and_page(rows):
    p = analyse(rows, SNAPSHOT)
    make = {k: f(p) for k, f in portfolio.FORMATS.items()}.get
    assert {b["kind"] for b in json.loads(json.dumps(portfolio.for_page(p)))["blocks"]} >= {"text", "list", "table", "chart"}
    assert make("pdf").startswith(b"%PDF") and zipfile.ZipFile(io.BytesIO(make("docx")))
    data = make("xlsx")
    shown, live = (openpyxl.load_workbook(io.BytesIO(data), data_only=x)["Holdings"] for x in (True, False))
    total = f"H{len(rows) + 2}"
    assert shown[total].value == pytest.approx(p.value) and live[total].value.startswith("=SUM(")

