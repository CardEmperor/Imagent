"""How a share or a portfolio has moved against the Nifty 50. Needs only numpy."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

FOOTNOTE = ("¹ Weekly beta is the figure earlier versions of this report called beta: the covariance of the {what}'s weekly log returns with "
            "the Nifty 50's, divided by the variance of the Nifty 50's, from weekly closes over the past year adjusted for splits and "
            "bonuses. The valuation's discount rate used a weekly beta, pulled towards 1, until the daily beta replaced it.")
PERIODS = ((1, "1 month"), (3, "3 months"), (6, "6 months"), (12, "1 year"))


def weekly(dates: list[date]) -> list[int]:
    """Row of the last date in each week."""
    return [i for i, d in enumerate(dates)
            if i + 1 == len(dates) or dates[i + 1].isocalendar()[:2] != d.isocalendar()[:2]]


def change(dates: list[date], closes: np.ndarray, months: int) -> float | None:
    """Price change since the last date at least `months` ago, or None without prices that far back."""
    target = dates[-1] - timedelta(days=round(months * 30.4375))
    rows = [i for i, d in enumerate(dates) if d <= target]
    if not rows or np.isnan(closes[rows[-1]]) or np.isnan(closes[-1]):
        return None
    return float(closes[-1] / closes[rows[-1]] - 1)


def rsi(closes: np.ndarray, n: int = 14) -> float | None:
    """Relative strength index with Wilder's smoothing."""
    moves = np.diff(closes)
    if len(moves) < n:
        return None
    up, down = np.maximum(moves, 0), np.maximum(-moves, 0)
    a, b = up[:n].mean(), down[:n].mean()
    for u, d in zip(up[n:], down[n:]):
        a, b = (a * (n - 1) + u) / n, (b * (n - 1) + d) / n
    return float(100 * a / (a + b)) if a + b > 0 else 50.0


def measure(dates: list[date], closes, nifty, sector=None, daily=None) -> dict:
    """Returns against the indices, risk over the past year and trend. Values are None when history is too short.

    `daily` is the beta from daily returns (see beta.py), as {"beta", "correlation", "days", "label"}.
    """
    closes, nifty = np.asarray(closes, float), np.asarray(nifty, float)
    sector = None if sector is None else np.asarray(sector, float)
    out: dict = {"returns": []}
    for months, label in PERIODS:
        r = {"period": label, "stock": change(dates, closes, months), "nifty": change(dates, nifty, months),
             "sector": None if sector is None else change(dates, sector, months)}
        out["returns"].append(r)
    year = [i for i in weekly(dates) if dates[i] >= dates[-1] - timedelta(days=371)]
    c, m = closes[year], nifty[year]
    ok = ~np.isnan(c)
    c, m = c[ok], m[ok]
    out |= {k: (daily or {}).get(k) for k in ("beta", "correlation", "days", "label")}
    out |= dict.fromkeys(("weekly_beta", "volatility", "nifty_volatility", "worst_fall", "nifty_worst_fall", "rsi",
                          "average_10", "average_40", "high", "low"))
    out["weeks"] = len(c)
    if len(c) >= 26:
        a, b = np.diff(np.log(c)), np.diff(np.log(m))
        if a.std() > 0:
            out["weekly_beta"] = float(np.cov(a, b)[0, 1] / b.var(ddof=1))
        out["volatility"], out["nifty_volatility"] = (float(x.std(ddof=1) * 52**.5) for x in (a, b))
        out["worst_fall"], out["nifty_worst_fall"] = (float((x / np.maximum.accumulate(x) - 1).min()) for x in (c, m))
        out["rsi"] = rsi(c)
    if len(c) >= 10:
        out["average_10"] = float(c[-10:].mean())
        out["high"], out["low"] = float(c.max()), float(c.min())
    if len(c) >= 40:
        out["average_40"] = float(c[-40:].mean())
    return out


def trend(p: dict, price: float) -> str:
    """Where the price stands against its averages, in words."""
    short, long = p["average_10"], p["average_40"]
    if short is None or long is None:
        return "not enough history"
    if price > short > long:
        return "rising: above both averages, and the short one is above the long one"
    if price < short < long:
        return "falling: below both averages, and the short one is below the long one"
    return "mixed: " + ("above" if price > long else "below") + " the long average, " + (
        "above" if price > short else "below") + " the short one"


def indicators(p: dict, price: float, what: str = "share") -> list[tuple[str, str, str]]:
    """(name, value, what it means) for a table."""
    out = []
    if p["beta"] is not None:
        out.append((f"Beta, daily returns over {p['label']}", f"{p['beta']:.2f}", f"A 10% move in the Nifty 50 has come with a move of about {abs(p['beta']) * 10:.0f}% "
                    + ("the other way" if p["beta"] < 0 else "the same way") + " on average"))
        c = p["correlation"]
        if c is not None:
            out.append(("Correlation with the Nifty 50", f"{c:.2f}", "Follows the market closely" if c > .7 else
                        "Partly follows the market" if c > .4 else "Mostly moves for its own reasons"))
    if p["weekly_beta"] is not None:
        out.append(("Weekly beta¹", f"{p['weekly_beta']:.2f}", "The earlier measure; see the footnote"))
    if p["volatility"] is not None:
        out.append(("Volatility a year", f"{p['volatility']:.0%}", f"Nifty 50: {p['nifty_volatility']:.0%}"))
        out.append(("Largest fall in the past year", f"{p['worst_fall']:.0%}", f"Nifty 50: {p['nifty_worst_fall']:.0%}"))
    if p["average_10"] is not None:
        out.append(("Average of 10 weeks", f"{p['average_10']:,.2f}", f"The {what} is {price / p['average_10'] - 1:+.1%} from it"))
    if p["average_40"] is not None:
        out.append(("Average of 40 weeks", f"{p['average_40']:,.2f}", f"The {what} is {price / p['average_40'] - 1:+.1%} from it"))
        out.append(("Trend", trend(p, price).split(":")[0].capitalize(), trend(p, price).split(": ", 1)[-1].capitalize()))
    if p["rsi"] is not None:
        r = p["rsi"]
        out.append(("Relative strength index, 14 weeks", f"{r:.0f}", "Above 70: has risen fast" if r > 70 else
                    "Below 30: has fallen fast" if r < 30 else "Between 30 and 70: neither extreme"))
    if p["high"] is not None:
        span = p["high"] - p["low"]
        out.append(("Place in the past year's range", f"{(price - p['low']) / span:.0%}" if span > 0 else "n/a",
                    f"0% is the low of {p['low']:,.2f}, 100% the high of {p['high']:,.2f}, from weekly closes"))
    return out


def verdict(p: dict, name: str = "The share") -> str:
    """One sentence on the longest period available."""
    for r in reversed(p["returns"]):
        if r["stock"] is not None and r["nifty"] is not None:
            gap = r["stock"] - r["nifty"]
            how = "in line with" if abs(gap) < .01 else f"{abs(gap) * 100:.0f} percentage points {'better' if gap > 0 else 'worse'} than"
            return (f"{name} returned {r['stock']:+.0%} over {r['period'].replace('1 year', 'the past year')}, "
                    f"{how} the Nifty 50's {r['nifty']:+.0%}. Dividends are not included.")
    return f"{name} has too little price history to compare with the Nifty 50."


def footnote(p: dict, what: str = "share") -> str:
    return FOOTNOTE.format(what=what) if p["weekly_beta"] is not None else ""
