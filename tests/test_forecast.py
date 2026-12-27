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


def test_neural_training_hides_outcomes_after_the_cut(monkeypatch):
    p = panel()
    data = F.months(p)
    given = []
    monkeypatch.setattr(F.neural, "train", lambda examples, horizons, log: given.extend(examples) or [])
    cut = 70
    F.predictor(p, data[: cut + 1], data[cut].row, "neural")
    usable = [m for m in data[: cut + 1] if m.row >= F.neural.STEPS]
    assert len(given) == len(usable) - 1  # the month at the cut has no known outcome
    for m, (_, _, target, _) in zip(usable, given):
        k = next(i for i, x in enumerate(data) if x.row == m.row)
        assert np.isfinite(target).all(0).tolist() == [k + h <= cut for h in F.HORIZONS]


def test_neural_inputs_do_not_see_the_future():
    p = panel()
    m = F.months(p)[70]
    before = F.neural.inputs(p, m)
    p.close[m.row + 1:] *= 7
    p.index[m.row + 1:] *= 3
    p.value[m.row + 1:] *= 9
    for a, b in zip(before, F.neural.inputs(p, m)):
        np.testing.assert_array_equal(a, b)
    assert before[0].shape == (len(m.stocks), F.neural.STEPS, F.neural.CHANNELS)
    assert before[1].shape == (len(m.stocks), F.neural.STATICS)


def test_an_unfinished_month_is_not_an_outcome():
    last = F.months(panel())[-1]
    assert np.isnan(last.future).all()


@pytest.mark.parametrize("momentum,skilled", [(0.0, False), (0.008, True)])
def test_backtest_finds_skill_only_where_there_is_some(momentum, skilled):
    p = panel(momentum=momentum)
    data = F.months(p)
    _, unseen, _ = F.assess(p, data, F.walk_forward(p, data, "ridge", 2018), 2022)
    r = unseen["all"][-1]
    assert (r["rank_correlation"] > .3) == skilled
    assert .65 < r["coverage_80"] < .92


def test_pinball_is_lowest_at_the_true_quantile():
    x = np.random.default_rng(0).normal(size=20000)
    at = {q: F.pinball(x, np.full_like(x, q), .9) for q in (.8, 1.2816, 1.8)}
    assert min(at, key=at.get) == 1.2816


@pytest.fixture(scope="module")
def shipped():
    p = panel()
    p.close[:-20, 3] = np.nan
    f = F.SavedForecaster.load(p)
    assert f, "the trained model must be in the package"
    return f


def test_shipped_model_gives_ordered_widening_ranges(shipped):
    out = shipped.forecast("S0")
    assert [x["months"] for x in out] == list(F.HORIZONS)
    assert all(0 < x["low"] < x["price"] < x["high"] and 0 < x["chance_of_rise"] < 1 for x in out)
    assert out[-1]["high"] / out[-1]["low"] > out[0]["high"] / out[0]["low"]


def test_short_history_is_refused(shipped):
    for symbol in ("S3", "NOSUCH"):
        with pytest.raises(ValueError, match="lacks a year"):
            shipped.forecast(symbol)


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


def test_trained_network_learns_and_survives_export(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    monkeypatch.setattr(F.neural, "SEEDS", (0, 1))
    monkeypatch.setattr(F.neural, "EPOCHS", 30)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, F.neural.STEPS, F.neural.CHANNELS)).astype(np.float32)
    s = rng.normal(size=(3000, F.neural.STATICS)).astype(np.float32)
    noise = np.where(s[:, 1] > 0, 2.0, .5)
    y = np.column_stack([s[:, 0] + noise * rng.normal(size=3000)] * 6)
    y[::3, 5] = np.nan
    networks = F.neural.train([(x, s, y, np.ones(3000))], 6)
    centre, width = F.neural.predict(networks, x, s)
    assert np.corrcoef(centre[:, 0], s[:, 0])[0, 1] > .8
    assert np.median(width[s[:, 1] > .5, 0]) > 1.5 * np.median(width[s[:, 1] < -.5, 0])
    F.neural.export(networks, tmp_path / "n.onnx")
    for n in (1, 7):  # any number of stocks
        for a, b in zip(F.neural.Saved(tmp_path / "n.onnx").predict(x[:n], s[:n]), (centre, width)):
            np.testing.assert_allclose(a, b[:n], atol=1e-4)
