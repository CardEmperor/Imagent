"""Factor scores for a share, the factor strategy it fits, and how such strategies have done.

Value, momentum and low volatility are scored 0 to 100 against every liquid NSE share: 80 means it beats 80% of them.
Quality is a set of plain tests on the company's latest results, because there is no NSE-wide file of those figures.
"""

from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .history import Panel
from .nse import ARCHIVES, NSE, NSEError
from .rendering import Section, Table

LIQUID = 1.0  # median daily traded value, INR crore, for a share to be ranked against
TOP = 80  # a strategy buys the top fifth
COST = 0.004  # of the amount traded, each way: brokerage, taxes and the spread
NAMES = {"value": "Value", "momentum": "Momentum", "quality": "Quality", "low_volatility": "Low volatility"}
INDICES = (("Value", "NIFTY500 Value 50"), ("Momentum", "Nifty200 Momentum 30"), ("Quality", "NIFTY200 Quality 30"),
           ("Low volatility", "Nifty100 Low Volatility 30"), ("All four together", "NIFTY Alpha Quality Value Low-Volatility 30"),
           ("Market", "Nifty 50"))
TESTED = Path(__file__).parent / "trained" / "factors.json"


# ---- scores

def rank(x: np.ndarray, among: np.ndarray) -> np.ndarray:
    """Percentage of `among` that each x is above."""
    return 100 * np.searchsorted(np.sort(among), x, side="left") / max(len(among), 1)


def price_scores(p: Panel, month) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(momentum, low volatility, liquid) for a forecast.Month's stocks.

    Momentum follows NSE's recipe: the 6 and 12-month returns, each divided by volatility, averaged as ranks.
    """
    raw = month.raw
    liquid = np.nanmedian(p.value[max(month.row - 14, 0): month.row + 1][:, month.stocks], axis=0) >= LIQUID
    vol = raw[:, 4]
    half, year = raw[:, 2] / vol, (raw[:, 3] + raw[:, 0]) / vol
    both = rank(half, half[liquid]) + rank(year, year[liquid])
    return rank(both, both[liquid]), rank(-vol, -vol[liquid]), liquid


def price_earnings(nse: NSE, day: date) -> dict[str, float]:
    """NSE's published P/E for each share with a profit."""
    path = nse.dir / f"pe_{day:%Y%m%d}.csv"
    if not path.exists():
        r = nse._get(f"{ARCHIVES}/content/equities/peDetail/PE_{day:%d%m%y}.csv")
        if r.status_code != 200 or not r.text.startswith("SYMBOL"):
            return {}
        path.write_text(r.text, encoding="utf-8")
    out = {}
    for row in csv.reader(io.StringIO(path.read_text(encoding="utf-8"))):
        try:
            if float(row[1]) > 0:
                out[row[0].strip()] = float(row[1])
        except (IndexError, ValueError):
            pass
    return out


def score_market(nse: NSE, p: Panel, month) -> dict[str, dict]:
    momentum, calm, liquid = price_scores(p, month)
    symbols = [p.symbols[j] for j in month.stocks]
    pe = price_earnings(nse, p.dates[month.row])
    cheap = {s: 1 / pe[s] for s in symbols if s in pe}
    among = np.array([cheap[s] for s, ok in zip(symbols, liquid) if ok and s in cheap])
    return {s: {"momentum": round(float(momentum[i])), "low_volatility": round(float(calm[i])),
                "value": round(float(rank(np.array([cheap[s]]), among)[0])) if s in cheap else None, "pe": pe.get(s)}
            for i, s in enumerate(symbols)}


def quality_tests(year: dict, sheet: dict, now: dict, before: dict | None, kind: str) -> list[tuple[str, str, bool]]:
    """(test, result, passed), from the last twelve months, the balance sheet and the latest and year-ago half years."""
    out = []
    equity, profit = sheet.get("equity"), year.get("profit")
    if profit is not None:
        roe = profit / equity if equity and equity > 0 else None
        out.append(("Return on equity of at least 15%", "negative net worth" if roe is None else f"{roe:.0%}", roe is not None and roe >= .15))
    if kind == "company" and equity and equity > 0:
        debt = sheet.get("borrowings", 0) / equity
        out.append(("Borrowings of at most half of net worth", f"{debt:.0%} of net worth", debt <= .5))
    if before and "profit" in now and "profit" in before:
        a, b = before["profit"], now["profit"]
        out.append(("Profit higher than a year earlier", f"{b / a - 1:+.0%}" if a > 0 else "from a loss" if b > 0 else "still a loss",
                    b > max(a, 0)))
    return out


# ---- suggestion

def fits(scores: dict | None, tests: list) -> list[str]:
    s = scores or {}
    out = [k for k in ("value", "momentum") if (s.get(k) or 0) >= TOP]
    if len(tests) >= 2 and all(ok for *_, ok in tests):
        out.append("quality")
    if (s.get("low_volatility") or 0) >= TOP:
        out.append("low_volatility")
    return out


RULES = {
    "value": "Value: hold while its P/E stays among the cheapest fifth. Check after each half-year's results. Cheap shares can stay cheap for years.",
    "momentum": "Momentum: check once a month, and sell when the score drops below 80. The whole strategy depends on selling promptly.",
    "quality": "Quality: hold while it passes every test above. Check after each half-year's results.",
    "low_volatility": "Low volatility: check once a month, and sell when the score drops below 80.",
}


def suggest(symbol: str, scores: dict | None, tests: list) -> tuple[str, list[str]]:
    """(headline, rules to follow)."""
    if scores is None and not tests:
        return f"{symbol} has too short or thin a trading history for factor scores.", []
    if scores is None:
        passed = sum(ok for *_, ok in tests)
        return (f"{symbol} trades too little, or for too short a time, for value, momentum and volatility scores. On quality it passes "
                f"{passed} of {len(tests)} tests."), ["Factor strategies leave out thinly traded and newly listed shares, because they cannot be "
                                                     "bought and sold on schedule."]
    found, s = fits(scores, tests), scores
    momentum = s.get("momentum")
    names = " and ".join([", ".join(NAMES[k].lower() for k in found[:-1]), NAMES[found[-1]].lower()] if len(found) > 1
                         else [NAMES[k].lower() for k in found])
    falling = momentum is not None and momentum <= 20
    if not found:
        text = f"{symbol} does not fit any of the four factor strategies today."
        if falling:
            text += f" Its momentum is among the weakest fifth of shares ({momentum} out of 100), which is itself a reason such strategies avoid it."
        return text, [f"A factor investor would not buy it now. It would qualify with a score of {TOP} or more on value, momentum or low "
                      "volatility, or by passing every quality test."]
    text = f"{symbol} fits a {names} strategy."
    rules = [RULES[k] for k in found]
    if falling and "momentum" not in found:
        text += f" But its momentum is among the weakest fifth ({momentum} out of 100)."
        rules.insert(0, "Wait before buying: a share that is still falling often keeps falling. A common rule is to wait until its momentum score is above 50.")
    return text, rules


CAVEAT = ("Factor strategies work, when they do, across a basket of 30 to 50 shares. They say little about any single one. To follow a factor "
          "without picking shares, look for a low-cost index fund that tracks one of the NSE indices below.")


# ---- evidence

def index_record(nse: NSE, last: date, years: int = 5) -> list[dict]:
    """Return, risk and consistency of NSE's own factor indices, from month-end closes."""
    ends = [last]
    first_of_month = last.replace(day=1)
    for _ in range(12 * years):
        ends.append(first_of_month - timedelta(days=1))
        first_of_month = ends[-1].replace(day=1)

    def load(day: date) -> dict[str, float]:
        for back in range(8):  # a month can end on a holiday
            try:
                rows = nse.indices(day - timedelta(days=back))
            except NSEError:
                return {}
            if rows:
                out = {}
                for r in rows:
                    try:
                        out[r["Index Name"].lower()] = float(r["Closing Index Value"])
                    except (KeyError, ValueError):
                        pass
                return out
        return {}

    with ThreadPoolExecutor(4) as pool:
        months = list(pool.map(load, ends))[::-1]
    span = (last - ends[-1]).days / 365.25
    market = np.array([m.get("nifty 50", np.nan) for m in months])
    out = []
    for label, name in INDICES:
        v = np.array([m.get(name.lower(), np.nan) for m in months])
        if np.isnan(v).any() or np.isnan(market).any():
            continue
        ahead = v[12:] / v[:-12] > market[12:] / market[:-12]
        out.append({"strategy": label, "index": name, "return": float((v[-1] / v[0]) ** (1 / span) - 1),
                    "worst": float((v / np.maximum.accumulate(v) - 1).min()),
                    "ahead": None if label == "Market" else float(ahead.mean()), "years": years})
    return out


def test_rules(p: Panel, months: list) -> dict:
    """Buy the top fifth by score each month, in equal parts, and hold it for the month. Returns are after costs."""
    filled = p.close.copy()  # a share that stops trading is sold at its last price
    for i in range(1, len(filled)):
        gap = np.isnan(filled[i])
        filled[i, gap] = filled[i - 1, gap]
    span = (p.dates[months[-1].row] - p.dates[months[0].row]).days / 365.25
    out = {"from": p.dates[months[0].row].isoformat(), "to": p.dates[months[-1].row].isoformat(), "cost": COST}
    for name in ("every liquid share", "momentum", "low_volatility"):
        worth, held = [1.0], set()
        for now, later in zip(months[:-1], months[1:]):
            momentum, calm, liquid = price_scores(p, now)
            pick = liquid if name == "every liquid share" else liquid & ((momentum if name == "momentum" else calm) >= TOP)
            stocks = now.stocks[pick]
            growth = np.clip(filled[later.row, stocks] / p.close[now.row, stocks], 0, 3)
            new = len(set(stocks.tolist()) - held) / len(stocks)
            worth.append(worth[-1] * (growth.mean() - 2 * new * COST))
            held = set(stocks.tolist())
        w = np.array(worth)
        out[name] = {"return": round(float(w[-1] ** (1 / span) - 1), 4), "worst": round(float((w / np.maximum.accumulate(w) - 1).min()), 4)}
    return out


def tested_note() -> str:
    if not TESTED.exists():
        return ""
    t = json.loads(TESTED.read_text(encoding="utf-8"))
    a, m, c = t["every liquid share"], t["momentum"], t["low_volatility"]
    return (f"The scores above were tested on NSE prices from {t['from'][:4]} to {t['to'][:4]}, buying the top fifth each month after "
            f"{t['cost']:.1%} costs each way. Momentum returned {m['return']:.0%} a year with a largest fall of {m['worst']:.0%}, low volatility "
            f"{c['return']:.0%} and {c['worst']:.0%}, against {a['return']:.0%} and {a['worst']:.0%} for all liquid shares held equally. "
            "These baskets hold many smaller companies in equal parts, which are harder to trade than the larger ones in NSE's indices, so expect "
            "results nearer the table above. "
            "Value and quality could not be tested this way, because NSE's older files lack the figures.")


# ---- writing it up

def reading(score: int | None) -> str:
    if score is None:
        return "No score"
    return "Strong: top fifth" if score >= TOP else "Above average" if score >= 55 else "Average" if score >= 45 else \
        "Below average" if score > 20 else "Weak: bottom fifth"


def score_table(scores: dict | None, tests: list) -> Table:
    s = scores or {}
    pe = f", at a P/E of {s['pe']:.1f}" if s.get("pe") else ""
    rows = [["Value", "n/a" if s.get("value") is None else str(s["value"]),
             reading(s.get("value")) + (pe if s.get("value") is not None else ": loss-making, or NSE gives no P/E")],
            ["Momentum", "n/a" if s.get("momentum") is None else str(s["momentum"]), reading(s.get("momentum"))],
            ["Low volatility", "n/a" if s.get("low_volatility") is None else str(s["low_volatility"]), reading(s.get("low_volatility"))],
            ["Quality", f"{sum(ok for *_, ok in tests)} of {len(tests)}" if tests else "n/a",
             "; ".join(f"{'passes' if ok else 'fails'}: {name.lower()} ({result})" for name, result, ok in tests) or "Results not available"]]
    return Table(["Factor", "Score out of 100", "Reading"], rows, words=(2,))


def evidence_table(record: list[dict]) -> Table:
    return Table(["Strategy", "NSE index", "Return a year", "Largest fall", "Periods ahead of Nifty 50"], [
        [r["strategy"], r["index"], f"{r['return']:+.1%}", f"{r['worst']:.0%}", "" if r["ahead"] is None else f"{r['ahead']:.0%}"]
        for r in record], words=(1,))


def evidence_blocks(record: list[dict]) -> list:
    out = [CAVEAT]
    if record:
        best = max((r for r in record if r["strategy"] != "Market"), key=lambda r: r["return"], default=None)
        out += [f"How NSE's factor indices have done over the past {record[0]['years']} years, from month-end closes, without dividends or costs. \"Periods ahead\" is the "
                "share of 12-month periods in which the index beat the Nifty 50.", evidence_table(record)]
        if best:
            out.append(f"{best['strategy']} led over this period. Leadership changes, and the past winner is often not the next one.")
    if note := tested_note():
        out.append(note)
    return out


def section(symbol: str, scores: dict | None, tests: list, record: list[dict]) -> Section:
    text, rules = suggest(symbol, scores, tests)
    return Section("Factor strategy", [text] + ([score_table(scores, tests)] if scores or tests else [])
                   + ([rules] if rules else []) + evidence_blocks(record))


def portfolio_section(holdings: list[tuple[str, float, dict | None, list]], record: list[dict]) -> Section:
    """`holdings`: (symbol, weight, scores, quality tests)."""
    rows, by_factor, none, weak = [], {k: [] for k in NAMES}, [], []
    for symbol, _, s, tests in holdings:
        found = fits(s, tests)
        for k in found:
            by_factor[k].append(symbol)
        if not found and (s or tests):
            none.append(symbol)
        if s and s["momentum"] <= 20 and not found:
            weak.append(symbol)
        cells = [("n/a" if not s or s.get(k) is None else str(s[k])) for k in ("value", "momentum", "low_volatility")]
        rows.append([symbol, *cells, f"{sum(ok for *_, ok in tests)} of {len(tests)}" if tests else "n/a",
                     ", ".join(NAMES[k] for k in found) or ("none" if s or tests else "n/a")])
    mean = {}
    for k in ("value", "momentum", "low_volatility"):
        known = [(w, s[k]) for _, w, s, _ in holdings if s and s.get(k) is not None]
        if sum(w for w, _ in known) > .5:
            mean[k] = sum(w * x for w, x in known) / sum(w for w, _ in known)
    out: list = []
    if mean:
        lead = max(mean, key=mean.get)
        out.append((f"The portfolio leans most towards {NAMES[lead].lower()}, with an average score of {mean[lead]:.0f} out of 100."
                    if mean[lead] >= 60 else "The portfolio does not lean clearly towards any factor: "
                    + ", ".join(f"{NAMES[k].lower()} averages {x:.0f}" for k, x in mean.items()) + " out of 100, where 50 is the market."))
    out.append(Table(["Company", "Value", "Momentum", "Low volatility", "Quality tests", "Fits"], rows))
    steps = []
    counted = {k: v for k, v in by_factor.items() if v}
    if counted:
        k = max(counted, key=lambda x: (len(counted[x]), x == "value"))
        steps.append(f"The most natural strategy to build on is {NAMES[k].lower()}, which {', '.join(counted[k])} already "
                     f"fit{'s' if len(counted[k]) == 1 else ''}. {RULES[k]}")
    if none:
        steps.append(f"No strategy would buy these today: {', '.join(none)}. That is a reason to check why you hold them, not by itself a reason to sell.")
    if weak:
        steps.append(f"Weakest on momentum, and fitting nothing else: {', '.join(weak)}. A factor investor would replace these first.")
    if len(holdings) < 20:
        steps.append(f"With {len(holdings)} holding{'s' if len(holdings) != 1 else ''}, company news will outweigh any factor. A factor index fund "
                     "beside these shares spreads that risk.")
    return Section("Factor strategy", out + ([steps] if steps else []) + evidence_blocks(record))
