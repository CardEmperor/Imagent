"""Write up the low-debt screen and the monthly forecasts."""

from __future__ import annotations

import csv
import io
from calendar import monthrange
from datetime import date

from .forecast import HORIZONS, MIN_VALUE, SavedForecaster
from .output import DISCLAIMER, bullets, table
from .screen import Candidate


def months_on(day: date, months: int) -> date:
    year, month = divmod(day.month - 1 + months, 12)
    year, month = day.year + year, month + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


def rupees(x: float) -> str:
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.1f}" if x >= 100 else f"{x:,.2f}"


def predict(f: SavedForecaster, symbols: list[str]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    done, failed = {}, {}
    for s in symbols:
        try:
            done[s] = f.forecast(s)
        except ValueError as e:
            failed[s] = str(e)
    return done, failed


def to_csv(day: date, closes: dict[str, float], forecasts: dict[str, list[dict]]) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["symbol", "price_date", "close", "months_ahead", "forecast_date", "forecast", "low_80", "high_80",
                "chance_of_rise"])
    for s, rows in forecasts.items():
        for r in rows:
            w.writerow([s, day, closes[s], r["months"], months_on(day, r["months"]), round(r["price"], 2),
                        round(r["low"], 2), round(r["high"], 2), round(r["chance_of_rise"], 3)])
    return out.getvalue()


def forecast_section(day: date, closes: dict[str, float], forecasts: dict[str, list[dict]]) -> str:
    dates = [f"{months_on(day, h):%d %b %Y}" for h in HORIZONS]
    middle = [[s, rupees(closes[s])] + [rupees(r["price"]) for r in rows]
              for s, rows in forecasts.items()]
    ranges = [[s] + [f"{rupees(r['low'])} to {rupees(r['high'])}" for r in rows]
              for s, rows in forecasts.items()]
    return "\n\n".join([
        "### Central forecast (₹)", table(["Company", "Close"] + dates, middle),
        "### 80% range (₹)", table(["Company"] + dates, ranges)])


def accuracy_section(f: SavedForecaster) -> str:
    def rows(name):
        return [[f"{r['months_ahead']}", f"{r['typical_error']:.1%}", f"{r['typical_error_no_change']:.1%}",
                 f"{r['direction_right']:.0%}", f"{r['rose']:.0%}", f"{r['rank_correlation']:.2f}",
                 f"{r['coverage_80']:.0%}"] for r in f.report[name]]
    header = ["Months ahead", "Typical error", "Error if you assume no change", "Direction right", "Share that rose",
              "Rank correlation", "Inside 80% range"]
    last = f.report["all"][0]
    return "\n\n".join([
        f"The neural network was tested on months from {f.report['tested_from']}, refitted each January on what was "
        f"known by then ({last['forecasts']:,} one-month forecasts). The ranges were set on earlier years only.",
        "**Stocks within 5% of their 52-week low, like the ones above**", table(header, rows("near_low")),
        "**All NSE stocks with regular trading**", table(header, rows("all")),
        "Rank correlation is how well the model orders stocks from worst to best: 0 is chance, 1 is perfect."])


def verdict(f: SavedForecaster) -> str:
    """What the backtest says about the central forecasts, in a sentence."""
    r = f.report["near_low"]
    better = sum(x["typical_error"] < x["typical_error_no_change"] - .001 for x in r)
    if better > len(r) / 2:
        return "In testing, the central forecasts beat assuming no change at most horizons, by a small margin."
    worse = [str(x["months_ahead"]) for x in r if x["typical_error"] > x["typical_error_no_change"] + .001]
    text = "**In testing, the central forecasts were no more accurate than assuming the price stays where it is"
    text += f", and less accurate at {', '.join(worse)} months ahead.** " if worse else ".** "
    inside = [x["coverage_80"] for x in r]
    return text + ("Do not trade on them. The 80% ranges are the useful part: in testing, prices ended inside them "
                   f"{min(inside):.0%} to {max(inside):.0%} of the time.")


def report(day: date, end: date, matches: list[Candidate], unchecked: list[Candidate], within: float,
           max_debt: float, min_cap: float, f: SavedForecaster, forecasts: dict, failed: dict) -> str:
    screen = [[c.symbol, rupees(c.close), rupees(c.low), f"{c.above_low:.1%}", f"{c.close / c.high - 1:.0%}",
               "none" if c.borrowings < .005 else f"{c.borrowings:,.2f}", f"{c.debt_to_equity:.2%}",
               f"{c.leases:,.0f}", "n/a" if c.half_year_profit is None else f"{c.half_year_profit:,.0f}",
               f"{c.market_cap:,.0f}"] for c in matches]
    free = sum(c.borrowings < .005 for c in matches)
    parts = [
        f"# Low-debt NSE companies near their 52-week low: monthly forecasts from {day:%d %B %Y}",
        f"{len(matches)} companies closed within {within:.0%} of their 52-week low with borrowings under {max_debt:.0%} "
        f"of equity; {free} have none. {len(forecasts)} have enough price history to forecast.",
        verdict(f),
        "## Forecasts", forecast_section(day, {c.symbol: c.close for c in matches}, forecasts),
    ]
    if failed:
        parts += ["Not forecast:", bullets([f"{s}: {why}" for s, why in failed.items()])]
    parts += [
        "## The companies", f"₹ crore unless a price. Debt and equity are from results to {end:%d %B %Y}.",
        table(["Company", "Close (₹)", "52-week low (₹)", "Above low", "From high", "Borrowings", "Debt / equity",
               "Leases", "Half-year profit", "Market cap"], screen),
        "## How accurate is this?", accuracy_section(f),
        "## Method and limits", bullets([
            "The model sees past prices and traded value only: the last 64 weekly and month-end prices, returns over 1 to 12 months, volatility, distance from the "
            "52-week high and low, and beta. It knows nothing of results, news or valuation.",
            f"It learns from every NSE company trading over ₹{MIN_VALUE:g} crore a day since {f.report['since']}, including those since "
            "delisted, which are held at their last price.",
            "Prices are adjusted for splits and bonuses. The week of a demerger, rights issue or capital reduction is given "
            "the market's return. Dividends are excluded.",
            "Forecast errors are shared: in a market fall, most of these stocks would miss their range together.",
            f"Leases are not counted as borrowings, and show as 0 where a filing does not label them. Companies under ₹{min_cap:,.0f} crore, banks and lenders are left out. "
            f"{len(unchecked)} companies near their low could not be checked, because they filed no results for that date or "
            "use the banking format."]),
        f"_{DISCLAIMER}_"]
    return "\n\n".join(parts) + "\n"
