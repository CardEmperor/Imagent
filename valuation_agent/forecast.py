"""Monthly price forecasts learned from past NSE prices.

A stock's log return over the next h months is forecast as the market's long-run
drift plus the stock's return relative to the market. The relative part is learned
from every liquid NSE stock at once, dead ones included, from price history only.
The ranges come from the errors the model made on months it had not seen.
"""

from __future__ import annotations

import functools
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from . import neural
from .history import Panel

HORIZONS = (1, 2, 3, 4, 5, 6)
FEATURES = ("1-month return", "3-month return", "6-month return", "12-month return before last month",
            "volatility, 1 year", "volatility, 3 months", "below 52-week high", "above 52-week low",
            "beta", "traded value")
MIN_VALUE = 0.1  # median daily traded value, INR crore
NEAR_LOW = 1.05  # within 5% of the 52-week low


def last_seen(close: np.ndarray) -> np.ndarray:
    """Carry each price forward until the next one."""
    out = close.copy()
    for i in range(1, len(out)):
        gap = np.isnan(out[i])
        out[i, gap] = out[i - 1, gap]
    return out


def features(p: Panel, row: int) -> tuple[np.ndarray, np.ndarray]:
    """(stocks x FEATURES, usable) from prices up to and including `row`."""
    def back(days: int) -> int:
        target = p.dates[row].toordinal() - days
        return max(int(np.searchsorted([d.toordinal() for d in p.dates], target, side="right")) - 1, 0)

    year = p.close[back(365): row + 1]
    now = p.close[row]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns with no prices yet
        filled = last_seen(p.close[back(400): row + 1])
        offset = back(400)

        def past(days):
            return np.log(now / filled[back(days) - offset])

        weekly = np.diff(np.log(filled[back(365) - offset:]), axis=0)
        market = np.diff(np.log(p.index[back(365): row + 1]))
        m = market - market.mean()
        beta = (m[:, None] * (weekly - weekly.mean(0))).sum(0) / (m**2).sum()
        # Rows are mostly weekly, with month-ends between; scale by the actual number per year.
        per_year = len(weekly)
        x = np.column_stack([
            past(30), past(91), past(182), past(365) - past(30),
            weekly.std(0) * per_year**.5, weekly[-13:].std(0) * per_year**.5,
            np.log(now / np.fmax.reduce(year)), np.log(now / np.fmin.reduce(year)),
            beta, np.log(np.nanmedian(np.where(np.isnan(year), np.nan, p.value[back(365): row + 1])[-13:], axis=0) + .01)])
        traded = (~np.isnan(year)).mean(0) > .9
        value = np.nanmedian(p.value[back(91): row + 1], axis=0)
    usable = traded & np.isfinite(x).all(1) & (value >= MIN_VALUE) & (now >= 5) & (x[:, 4] > .05)
    return x, usable


def scaled(x: np.ndarray) -> np.ndarray:
    """Ranks within the month, -0.5 to 0.5, so that no single market regime sets the scale."""
    return (np.argsort(np.argsort(x, axis=0), axis=0) + .5) / len(x) - .5


@dataclass
class Month:
    """One forecast origin: every usable stock's features and what happened next."""

    row: int
    stocks: np.ndarray
    x: np.ndarray  # ranks
    raw: np.ndarray
    future: np.ndarray  # stocks x HORIZONS log returns, NaN when not known yet
    market: np.ndarray  # HORIZONS log returns of the Nifty 50


def months(p: Panel) -> list[Month]:
    ends = p.month_ends()
    filled = last_seen(p.close)  # a stock that stops trading is held at its last price
    out = []
    for k, row in enumerate(ends):
        if (p.dates[row] - p.dates[0]).days < 400:
            continue
        x, usable = features(p, row)
        stocks = np.flatnonzero(usable)
        future = np.full((len(stocks), len(HORIZONS)), np.nan)
        market = np.full(len(HORIZONS), np.nan)
        for i, h in enumerate(HORIZONS):
            # The last row can fall inside a month, so it does not complete a horizon.
            if k + h < len(ends) - 1:
                future[:, i] = np.log(filled[ends[k + h], stocks] / p.close[row, stocks])
                market[i] = np.log(p.index[ends[k + h]] / p.index[row])
        out.append(Month(row, stocks, scaled(x[stocks]), x[stocks], future, market))
    return out


def latest(p: Panel) -> Month:
    """The last date in the panel, whose outcomes are not known yet."""
    row = len(p.dates) - 1
    x, usable = features(p, row)
    stocks = np.flatnonzero(usable)
    return Month(row, stocks, scaled(x[stocks]), x[stocks], np.full((len(stocks), len(HORIZONS)), np.nan), np.full(len(HORIZONS), np.nan))


def new_model(kind: str):
    if kind == "ridge":
        return Ridge(alpha=1000)
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=.03, max_leaf_nodes=8,
                                         min_samples_leaf=500, l2_regularization=10, random_state=0)


def fit(train: list[Month], i: int, kind: str):
    """Learn horizon i's return relative to the market. Each month counts the same."""
    train = [m for m in train if np.isfinite(m.market[i])]
    x = np.concatenate([m.x for m in train])
    y = np.concatenate([m.future[:, i] - m.market[i] for m in train])
    w = np.concatenate([np.full(len(m.x), 1 / len(m.x)) for m in train])
    low, high = np.quantile(y, [.01, .99])
    return new_model(kind).fit(x, np.clip(y, low, high), sample_weight=w / w.mean())


def drift(p: Panel, row: int) -> float:
    """Nifty log return a month since the panel began: the only market view the model takes."""
    return float(np.log(p.index[row] / p.index[0]) / ((p.dates[row] - p.dates[0]).days / 30.4375))


@dataclass
class Backtest:
    """Forecasts for months the model had not seen, pooled by horizon."""

    kind: str
    rows: list[int] = field(default_factory=list)
    predicted: list[np.ndarray] = field(default_factory=list)  # relative return, stocks x horizons
    scale: list[np.ndarray] = field(default_factory=list)  # expected size of the error, stocks x horizons


def spreads(m: Month) -> np.ndarray:
    return np.column_stack([spread(m, i) for i in range(len(HORIZONS))])


def neural_examples(p: Panel, months_: list[Month]) -> list[tuple]:
    out = []
    for m in months_:
        if m.row < neural.STEPS:
            continue
        x, s = neural.inputs(p, m)
        target = (m.future - m.market) / spreads(m)
        out.append((x, s, target, np.full(len(x), 1000 / len(x))))
    return out


def predictor(p: Panel, known: list[Month], last: int, kind: str, log=lambda line: None):
    """A function from a Month to (relative return, scale), learned from outcomes dated up to row `last`."""
    if kind == "neural":
        ends = [m.row for m in known]
        clipped = []
        for k, m in enumerate(known):
            future = m.future.copy()
            for i, h in enumerate(HORIZONS):
                if k + h >= len(ends) or ends[k + h] > last:
                    future[:, i] = np.nan
            if np.isfinite(future).any():
                clipped.append(Month(m.row, m.stocks, m.x, m.raw, future, m.market))
        networks = neural.train(neural_examples(p, clipped), len(HORIZONS), log)

        def predict(m: Month):
            centre, width = neural.predict(networks, *neural.inputs(p, m))
            return centre * spreads(m), width * spreads(m)

        predict.networks = networks
        return predict
    models = [fit(known[: len(known) - h], i, kind) for i, h in enumerate(HORIZONS)]
    return lambda m: (np.column_stack([model.predict(m.x) for model in models]), spreads(m))


def walk_forward(p: Panel, data: list[Month], kind: str, first_year: int, log=lambda line: None) -> Backtest:
    """Refit every January on outcomes already known by then; forecast that year's months."""
    out = Backtest(kind)
    for year in range(first_year, p.dates[-1].year + 1):
        test = [k for k, m in enumerate(data) if p.dates[m.row].year == year]
        if not test:
            continue
        # Outcomes count as known if they fall on or before the first test origin.
        predict = predictor(p, data[: test[0] + 1], data[test[0]].row, kind)
        for k in test:
            relative, scale = predict(data[k])
            out.rows.append(k)
            out.predicted.append(relative)
            out.scale.append(scale)
        log(f"  {kind}: {year} done")
    return out


def slopes(p: Panel, data: list[Month], b: Backtest, use) -> np.ndarray:
    """How much of each forecast to believe: regression of outcome on forecast, kept in [0, 1]."""
    out = []
    for i in range(len(HORIZONS)):
        num = den = 0.0
        for k, f in zip(b.rows, b.predicted):
            m = data[k]
            if use(m) and np.isfinite(m.market[i]):
                g, y = f[:, i] - f[:, i].mean(), m.future[:, i] - m.market[i]
                num += (g * (y - y.mean())).mean()
                den += (g * g).mean()
        out.append(min(max(num / den, 0), 1) if den else 0)
    return np.array(out)


def combine(p: Panel, m: Month, relative: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """Forecast log returns, stocks x horizons."""
    centre = relative.mean(0)
    return drift(p, m.row) * np.array(HORIZONS) + centre + slope * (relative - centre)


def is_near_low(m: Month) -> np.ndarray:
    return m.raw[:, 7] <= np.log(NEAR_LOW)


def errors(p, data, b, slope, use, i) -> np.ndarray:
    """Columns: standardised error, forecast, actual, month, spread, near the low. For horizon i."""
    parts = []
    for k, f, scale in zip(b.rows, b.predicted, b.scale):
        m = data[k]
        if not use(m) or not np.isfinite(m.market[i]):
            continue
        forecast, s = combine(p, m, f, slope)[:, i], scale[:, i]
        parts.append(np.column_stack([(m.future[:, i] - forecast) / s, forecast, m.future[:, i],
                                      np.full(len(f), k), s, is_near_low(m)]))
    return np.concatenate(parts)


def bands(e: np.ndarray) -> dict[bool, np.ndarray]:
    """Standardised errors to draw ranges from. Stocks near their low get their own: they behave differently."""
    near = e[:, 5] > 0
    return {True: e[near, 0], False: e[~near, 0]}


def spread(m: Month, i: int) -> np.ndarray:
    vol = .5 * m.raw[:, 4] + .5 * m.raw[:, 5]
    return np.clip(vol, .15, 1.0) * (HORIZONS[i] / 12) ** .5


def pinball(actual: np.ndarray, quantile: np.ndarray, q: float) -> float:
    """The standard score for a published quantile; lower is better."""
    gap = actual - quantile
    return float(np.maximum(q * gap, (q - 1) * gap).mean())


def score(e: np.ndarray, band: dict[bool, np.ndarray], near_only: bool) -> dict:
    """The published forecast against 'the price stays where it is', on unseen months."""
    if near_only:
        e = e[e[:, 5] > 0]
    z, centre, actual, month, s, near = e.T
    low, mid, high = (np.where(near > 0, np.quantile(band[True], q), np.quantile(band[False], q))
                      for q in (.1, .5, .9))
    forecast = centre + s * mid
    ranks = [np.corrcoef(np.argsort(np.argsort(centre[month == k])), np.argsort(np.argsort(actual[month == k])))[0, 1]
             for k in np.unique(month) if (month == k).sum() >= 10 and np.ptp(centre[month == k]) > 0]
    return {"forecasts": len(e), "months": len(np.unique(month)),
            "typical_error": float(np.median(np.abs(np.expm1(actual - forecast)))),
            "typical_error_no_change": float(np.median(np.abs(np.expm1(actual)))),
            "rank_correlation": float(np.mean(ranks)),
            "rank_positive_months": float(np.mean(np.array(ranks) > 0)),
            "direction_right": float(np.mean((forecast > 0) == (actual > 0))),
            "rose": float(np.mean(actual > 0)),
            "coverage_80": float(np.mean((z >= low) & (z <= high))),
            "range_width": float(np.median(np.exp(centre + s * high) - np.exp(centre + s * low))),
            "loss": float(np.mean([pinball(actual, centre + s * b, q) for q, b in ((.1, low), (.5, mid), (.9, high))]))}


GRID = np.linspace(0, 1, 201)
MODEL_DIR = Path(__file__).parent / "trained"


@dataclass
class SavedForecaster:
    """The trained neural model applied to today's prices."""

    panel: Panel
    network: neural.Saved
    slope: np.ndarray
    residuals: list[dict[bool, np.ndarray]]  # quantiles at GRID, by horizon and nearness to the 52-week low
    drift: float  # Nifty log return a month
    report: dict

    @classmethod
    def load(cls, panel: Panel, folder: Path = MODEL_DIR) -> SavedForecaster | None:
        if not (folder / "network.onnx").exists():
            return None
        saved = json.loads((folder / "forecaster.json").read_text(encoding="utf-8"))
        return cls(panel, neural.Saved(folder / "network.onnx"), np.array(saved["slope"]),
                   [{True: np.array(b["near_low"]), False: np.array(b["other"])} for b in saved["residuals"]],
                   saved["drift"], saved["report"])

    @functools.cached_property
    def _now(self) -> tuple[Month, np.ndarray, np.ndarray]:
        m = latest(self.panel)
        centre, width = self.network.predict(*neural.inputs(self.panel, m))
        relative = centre * spreads(m)
        middle = relative.mean(0)
        return m, self.drift * np.array(HORIZONS) + middle + self.slope * (relative - middle), width * spreads(m)

    def forecast(self, symbol: str) -> list[dict]:
        """One entry per horizon, or ValueError when the history is too short or thin."""
        m, centre, scale = self._now
        j = self.panel.symbols.index(symbol) if symbol in self.panel.symbols else -1
        at = np.flatnonzero(m.stocks == j)
        if not len(at):
            raise ValueError(f"lacks a year of regular trading above ₹{MIN_VALUE:g} crore a day")
        at = at[0]
        price, near, out = self.panel.close[m.row, j], bool(is_near_low(m)[at]), []
        for i, h in enumerate(HORIZONS):
            path = centre[at, i] + scale[at, i] * self.residuals[i][near]
            low, mid, high = np.interp([.1, .5, .9], GRID, path)
            out.append({"months": h, "price": float(price * np.exp(mid)), "low": float(price * np.exp(low)),
                        "high": float(price * np.exp(high)), "chance_of_rise": float(1 - np.interp(0, path, GRID))})
        return out

    def describe(self) -> str:
        """What the test says about these forecasts, for readers of a report."""
        r = self.report["all"]
        inside = [x["coverage_80"] for x in r]
        better = np.mean([x["typical_error"] / x["typical_error_no_change"] for x in r]) < .99
        return (f"From a neural network trained on NSE prices to {self.report['trained_to']}. Tested on "
                f"{self.report['tested_from']} onwards, which it had not seen, prices ended inside the 80% range "
                f"{min(inside):.0%} to {max(inside):.0%} of the time. The central forecast was "
                + ("slightly more accurate than" if better else "no more accurate than")
                + " assuming the price stays the same, so use the range. The model sees prices only, not results or news.")


@dataclass
class Trained:
    """What training produces: the comparison of models, and the network to ship."""

    comparison: dict
    networks: list
    slope: np.ndarray
    residuals: list[dict[bool, np.ndarray]]
    drift: float
    report: dict

    def save(self, folder: Path = MODEL_DIR) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        neural.export(self.networks, folder / "network.onnx")
        (folder / "forecaster.json").write_text(json.dumps({
            "slope": self.slope.round(4).tolist(), "drift": round(self.drift, 6), "report": self.report,
            "comparison": self.comparison,
            "residuals": [{"near_low": np.quantile(b[True], GRID).round(4).tolist(),
                           "other": np.quantile(b[False], GRID).round(4).tolist()} for b in self.residuals]}, indent=1), encoding="utf-8")


def assess(p: Panel, data: list[Month], b: Backtest, split_year: int) -> tuple[dict, dict, np.ndarray]:
    """(scores before the split, scores after it, slopes). The bands and slopes use only the years before."""
    def before(m):
        # Outcomes up to six months on must also fall before the split.
        return p.dates[m.row].year < split_year - 1 or (
            p.dates[m.row].year == split_year - 1 and p.dates[m.row].month <= 6)

    def after(m):
        return p.dates[m.row].year >= split_year

    s = slopes(p, data, b, before)
    seen, unseen = {"all": [], "near_low": []}, {"all": [], "near_low": []}
    for i in range(len(HORIZONS)):
        past, future = errors(p, data, b, s, before, i), errors(p, data, b, s, after, i)
        band = bands(past)
        for name in seen:
            seen[name].append({"months_ahead": HORIZONS[i], **score(past, band, name == "near_low")})
            unseen[name].append({"months_ahead": HORIZONS[i], **score(future, band, name == "near_low")})
    return seen, unseen, s


def train(p: Panel, first_test_year: int, split_year: int, log=lambda line: None,
          backtests: dict[str, Backtest] | None = None) -> Trained:
    """Backtest every kind of model, then fit the neural one on everything known today."""
    data = months(p)
    comparison, tests = {}, dict(backtests or {})
    for kind in ("ridge", "trees", "neural"):
        if kind not in tests:
            log(f"backtesting {kind}")
            tests[kind] = walk_forward(p, data, kind, first_test_year, log)
        seen, unseen, _ = assess(p, data, tests[kind], split_year)
        comparison[kind] = {name: {k: round(float(np.mean([r[k] for r in scores["all"]])), 5)
                                   for k in ("loss", "range_width", "coverage_80", "rank_correlation", "typical_error")}
                            for name, scores in (("before_split", seen), ("after_split", unseen))}
    b = tests["neural"]
    _, unseen, _ = assess(p, data, b, split_year)
    slope = slopes(p, data, b, lambda m: True)
    residuals = [bands(errors(p, data, b, slope, lambda m: True, i)) for i in range(len(HORIZONS))]
    log("fitting the final network")
    networks = predictor(p, data, len(p.dates), "neural", log).networks
    rounded = {name: [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
               for name, rows in unseen.items()}
    report = {"model": "neural network", "tested_from": split_year, "first_test_year": first_test_year,
              "since": p.dates[0].year, "trained_to": p.dates[-1].isoformat(), **rounded}
    return Trained(comparison, networks, slope, residuals, drift(p, len(p.dates) - 1), report)
