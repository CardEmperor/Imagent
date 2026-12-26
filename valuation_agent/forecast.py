"""Monthly price forecasts learned from past NSE prices.

A stock's log return over the next h months is forecast as the market's long-run
drift plus the stock's return relative to the market. The relative part is learned
from every liquid NSE stock at once, dead ones included, from price history only.
The ranges come from the errors the model made on months it had not seen.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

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


def walk_forward(p: Panel, data: list[Month], kind: str, first_year: int) -> Backtest:
    """Refit every January on outcomes already known by then; forecast that year's months."""
    out = Backtest(kind)
    for year in range(first_year, p.dates[-1].year + 1):
        test = [k for k, m in enumerate(data) if p.dates[m.row].year == year]
        if not test:
            continue
        columns = []
        for i, h in enumerate(HORIZONS):
            known = data[: max(test[0] - h + 1, 0)]  # the outcome falls on or before the first test origin
            model = fit(known, i, kind)
            columns.append([model.predict(data[k].x) for k in test])
        for n, k in enumerate(test):
            out.rows.append(k)
            out.predicted.append(np.column_stack([c[n] for c in columns]))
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
    for k, f in zip(b.rows, b.predicted):
        m = data[k]
        if not use(m) or not np.isfinite(m.market[i]):
            continue
        forecast, s = combine(p, m, f, slope)[:, i], spread(m, i)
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
            "coverage_80": float(np.mean((z >= low) & (z <= high)))}


@dataclass
class Forecaster:
    panel: Panel
    data: list[Month]
    kind: str
    slope: np.ndarray
    residuals: list[dict[bool, np.ndarray]]  # see bands(), by horizon
    models: list
    report: dict

    def forecast(self, symbol: str) -> list[dict]:
        """One entry per horizon, or ValueError when the history is too short or thin."""
        m = self.data[-1]
        j = self.panel.symbols.index(symbol) if symbol in self.panel.symbols else -1
        at = np.flatnonzero(m.stocks == j)
        if not len(at):
            raise ValueError(f"lacks a year of regular trading above ₹{MIN_VALUE:g} crore a day")
        at = at[0]
        relative = np.column_stack([model.predict(m.x) for model in self.models])
        centre = combine(self.panel, m, relative, self.slope)[at]
        price, near, out = self.panel.close[m.row, j], bool(is_near_low(m)[at]), []
        for i, h in enumerate(HORIZONS):
            z, s = self.residuals[i][near], spread(m, i)[at]
            low, mid, high = centre[i] + s * np.quantile(z, [.1, .5, .9])
            out.append({"months": h, "price": price * np.exp(mid), "low": price * np.exp(low),
                        "high": price * np.exp(high), "chance_of_rise": float(np.mean(centre[i] + s * z > 0))})
        return out


def train(p: Panel, first_test_year: int, split_year: int, log=lambda line: None) -> Forecaster:
    """Pick the model on test years before `split_year`; report on the years from it, which it never saw."""
    data = months(p)

    def before(m):
        # Outcomes up to six months on must also fall before the split.
        return p.dates[m.row].year < split_year - 1 or (
            p.dates[m.row].year == split_year - 1 and p.dates[m.row].month <= 6)

    def after(m):
        return p.dates[m.row].year >= split_year

    tested = {}
    for kind in ("ridge", "trees"):
        log(f"backtesting {kind}")
        b = walk_forward(p, data, kind, first_test_year)
        s = slopes(p, data, b, before)
        error = np.mean([np.abs(e[:, 2] - e[:, 1]).mean() / np.abs(e[:, 2]).mean()
                         for e in (errors(p, data, b, s, before, i) for i in range(len(HORIZONS)))])
        tested[kind] = (error, b, s)
    kind = min(tested, key=lambda k: tested[k][0])
    _, b, s = tested[kind]
    report = {"model": kind, "chosen_on": f"{first_test_year} to mid-{split_year - 1}",
              "tested_from": split_year, "slope": s.round(3).tolist(), "all": [], "near_low": []}
    for i in range(len(HORIZONS)):
        band = bands(errors(p, data, b, s, before, i))
        unseen = errors(p, data, b, s, after, i)
        for name in ("all", "near_low"):
            report[name].append({"months_ahead": HORIZONS[i], **score(unseen, band, name == "near_low")})
    # The live forecast may use everything known today.
    s = slopes(p, data, b, lambda m: True)
    residuals = [bands(errors(p, data, b, s, lambda m: True, i)) for i in range(len(HORIZONS))]
    models = [fit(data[:-1], i, kind) for i in range(len(HORIZONS))]
    return Forecaster(p, data, kind, s, residuals, models, report)
