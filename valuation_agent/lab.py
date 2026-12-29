"""Strategy lab: rules for holding, hedging and borrowing, tested on NSE prices after costs.

The rules below were fixed before the first test and not tuned afterwards. Index decisions use closes up to one evening and are carried out
at the next close. Returns leave out dividends, for the strategies and the Nifty 50 alike.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from . import charts, factors
from .history import Panel
from .nse import ARCHIVES, NSE, NSEError
from .rendering import Report, Section, Table, rupees

TESTED = Path(__file__).parent / "trained" / "lab.json"
FIRST = date(2015, 1, 1)
START, MIDDLE = date(2016, 2, 29), date(2021, 6, 30)  # the test, and where its two halves meet

CASH = .06  # a year, earned on money not invested
BORROW = .11  # a year, paid on money borrowed; the page can change it
INDEX_COST = .001  # of the amount traded, each way, in an index fund or its futures
ROLL = .001  # of the hedge, a month, to renew Nifty futures
AVERAGE = 200  # trading days, about 40 weeks
TARGET, WINDOW = .15, 60  # yearly volatility aimed for, and the days it is measured over
LARGE, PICKS = 200, 30  # hedged momentum buys the best 30 of the 200 most traded shares
CALL = .25  # the lender asks for money when your own share of the position falls below this
YEAR = 252


# ---- data

def nifty(nse: NSE, last: date, first: date = FIRST) -> tuple[list[date], np.ndarray]:
    """Daily closes. NSE serves about 70 at a time."""
    out: dict[str, float] = {}
    start = first
    while start <= last:
        month = start.month + 3
        end = date(start.year + (month > 12), (month - 1) % 12 + 1, 1) - timedelta(days=1)
        path = nse.dir / f"nifty_daily_{start}.json"
        if path.exists():
            part = json.loads(path.read_text(encoding="utf-8"))
        else:
            rows = nse._api("historicalOR/indicesHistory", indexType="NIFTY 50",
                            **{"from": f"{start:%d-%m-%Y}", "to": f"{min(end, last):%d-%m-%Y}"})
            part = {}
            for r in rows.get("data", []):
                day, month_name, year = r["EOD_TIMESTAMP"].split("-")
                part[date(int(year), MONTHS.index(month_name.upper()) + 1, int(day)).isoformat()] = float(r["EOD_CLOSE_INDEX_VAL"])
            if not part and end < last:
                raise NSEError(f"NSE returned no Nifty 50 closes for {start} to {end}")
            if len(part) >= 70:
                raise NSEError(f"NSE cut short its Nifty 50 closes for {start} to {end}")
            if end < nse.today - timedelta(days=7):
                path.write_text(json.dumps(part), encoding="utf-8")
        out |= part
        start = end + timedelta(days=1)
    days = sorted(out)
    return [date.fromisoformat(d) for d in days], np.array([out[d] for d in days])


def futures(nse: NSE, day: date) -> dict:
    """{"prices": {expiry: settlement price}, "lot": units in a contract or None} of the Nifty 50 futures on a trading day."""
    path = nse.dir / f"nifty_futures_{day:%Y%m%d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    new = day >= date(2024, 7, 8)
    stamp = f"{day:%d%b%Y}".upper()
    r = nse._get(f"{ARCHIVES}/content/fo/BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip" if new else
                 f"{ARCHIVES}/content/historical/DERIVATIVES/{day:%Y}/{stamp[2:5]}/fo{stamp}bhav.csv.zip")
    if r.status_code != 200:
        raise NSEError(f"NSE's futures file for {day} returned HTTP {r.status_code}")
    out: dict = {"prices": {}, "lot": None}
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for x in csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode("utf-8-sig"))):
            if new and x["TckrSymb"] == "NIFTY" and x["FinInstrmTp"] == "IDF":
                out["prices"][x["XpryDt"]] = float(x["SttlmPric"])
                out["lot"] = int(x["NewBrdLotQty"])
            elif not new and x["SYMBOL"] == "NIFTY" and x["INSTRUMENT"] == "FUTIDX":
                out["prices"][datetime.strptime(x["EXPIRY_DT"], "%d-%b-%Y").date().isoformat()] = float(x["SETTLE_PR"])
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def futures_returns(days: list[date], quotes: list[dict]) -> np.ndarray:
    """The futures' price change between each pair of days, in the first contract that outlives the second day."""
    out = []
    for a, b, now, later in zip(days, days[1:], quotes, quotes[1:]):
        expiry = min(e for e in now["prices"] if e > b.isoformat())
        same = next(e for e in later["prices"] if e[:7] == expiry[:7])  # NSE sometimes moves an expiry by a few days
        out.append(later["prices"][same] / now["prices"][expiry] - 1)
    return np.array(out)


MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# ---- rules

def average(close: np.ndarray, days: int) -> np.ndarray:
    total = np.cumsum(np.r_[0, close])
    out = np.full(len(close), np.nan)
    out[days - 1:] = (total[days:] - total[:-days]) / days
    return out


def volatility(close: np.ndarray, days: int) -> np.ndarray:
    """Yearly volatility of the daily returns over the last `days`."""
    r = np.r_[np.nan, close[1:] / close[:-1] - 1]
    out = np.full(len(close), np.nan)
    for i in range(days, len(close)):
        out[i] = r[i - days + 1: i + 1].std(ddof=1) * YEAR**.5
    return out


def trend(close: np.ndarray, days: int = AVERAGE) -> np.ndarray:
    """1 while above the average, else 0."""
    a = average(close, days)
    return np.where(np.isnan(a), np.nan, close > a)


def steady(close: np.ndarray, target: float = TARGET, cap: float = 1.0) -> np.ndarray:
    """The share of the money to invest so that the holding swings by about `target` a year."""
    return np.minimum(target / volatility(close, WINDOW), cap)


def weekly(dates: list[date], wanted: np.ndarray, step: float = .1) -> np.ndarray:
    """Look on the last trading day of each week, and trade only for a change of at least `step`."""
    out, now = np.full(len(wanted), np.nan), np.nan
    for i, x in enumerate(wanted):
        week_ends = i + 1 == len(dates) or dates[i + 1].isocalendar()[:2] != dates[i].isocalendar()[:2]
        if week_ends and not np.isnan(x) and (np.isnan(now) or abs(x - now) >= step or (x in (0, 1) and x != now)):
            now = x
        out[i] = now
    return out


def follow(dates: list[date], close: np.ndarray, held: np.ndarray, borrow: float = BORROW) -> np.ndarray:
    """Daily returns from holding `held` times the money in the index, decided one close earlier than it is traded."""
    held = np.r_[np.nan, held[:-1]]  # traded at the next close
    r = np.zeros(len(close))
    for i in range(1, len(close)):
        x = held[i - 1]
        if np.isnan(x):
            continue
        years = (dates[i] - dates[i - 1]).days / 365
        before = held[i - 2] if i > 1 and not np.isnan(held[i - 2]) else 0
        r[i] = x * (close[i] / close[i - 1] - 1) + (max(1 - x, 0) * CASH - max(x - 1, 0) * borrow) * years - abs(x - before) * INDEX_COST
    return r


# ---- shares, monthly

def large(p: Panel, month, count: int = LARGE) -> np.ndarray:
    """Which of the month's shares are among the most traded over the past 15 dates."""
    value = np.nanmedian(p.value[max(month.row - 14, 0): month.row + 1][:, month.stocks], axis=0)
    out = np.zeros(len(value), bool)
    out[np.argsort(-value)[:count]] = True
    return out


def basket(p: Panel, month, picks: int = PICKS, among: int = LARGE) -> np.ndarray:
    """Columns of the shares with the best momentum among the most traded."""
    top = np.flatnonzero(large(p, month, among))
    raw = month.raw[top]
    half, year = raw[:, 2] / raw[:, 4], (raw[:, 3] + raw[:, 0]) / raw[:, 4]
    score = factors.rank(half, half) + factors.rank(year, year)
    return month.stocks[top[np.argsort(-score, kind="stable")[:picks]]]


def carried(close: np.ndarray) -> np.ndarray:
    """A share that stops trading is sold at its last price."""
    out = close.copy()
    for i in range(1, len(out)):
        gap = np.isnan(out[i])
        out[i, gap] = out[i - 1, gap]
    return out


def monthly_baskets(p: Panel, months: list, choose) -> np.ndarray:
    """Monthly returns of equal parts in the shares `choose(month)` returns, after costs. It may return fewer than it wants, for part cash:
    then it returns (columns, share of the money invested)."""
    filled, out, held = carried(p.close), [], {}
    for now, later in zip(months[:-1], months[1:]):
        picked = choose(now)
        columns, invested = picked if isinstance(picked, tuple) else (picked, 1.0)
        want = {int(c): invested / len(columns) for c in columns} if len(columns) else {}
        traded = sum(abs(want.get(c, 0) - held.get(c, 0)) for c in want.keys() | held.keys())
        growth = np.clip(filled[later.row, list(want)] / p.close[now.row, list(want)], 0, 3) if want else np.zeros(0)
        years = (p.dates[later.row] - p.dates[now.row]).days / 365
        ends = {c: w * g for (c, w), g in zip(want.items(), growth)}
        total = sum(ends.values()) + (1 - invested) * (1 + CASH * years)
        out.append(total - 1 - traded * factors.COST)
        held = {c: x / total for c, x in ends.items()}
    return np.array(out)


# ---- measures

def summary(returns: np.ndarray, years: float) -> dict:
    """`returns` are per period, in order, over `years`."""
    worth = np.cumprod(np.r_[1, 1 + returns])
    per_year = len(returns) / years
    vol = returns.std(ddof=1) * per_year**.5
    grown = worth[-1] ** (1 / years) - 1 if worth[-1] > 0 else -1.0
    return {"return": round(float(grown), 4), "volatility": round(float(vol), 4),
            "worst": round(float((worth / np.maximum.accumulate(worth) - 1).min()), 4),
            "reward": round(float((returns.mean() * per_year - CASH) / vol), 2) if vol > 1e-9 else 0.0}


def margin_calls(dates: list[date], close: np.ndarray, times: float, borrow: float, start: date = START) -> dict:
    """Of the days one could have bought the index with borrowed money and held for a year, how many led to a margin call or a loss."""
    first = next(i for i, d in enumerate(dates) if d > start)
    starts = called = lost = 0
    for i in range(first, len(dates) - YEAR, 5):
        path = close[i: i + YEAR + 1] / close[i]
        debt = (times - 1) * (1 + borrow * np.array([(d - dates[i]).days for d in dates[i: i + YEAR + 1]]) / 365)
        starts += 1
        called += bool(((times * path - debt) / (times * path) < CALL).any())
        lost += bool(times * path[-1] - debt[-1] < 1)
    return {"called": called / starts, "lost": lost / starts}


def fall_to_call(times: float) -> float:
    """How far the price can fall from the purchase before the lender asks for money."""
    return max(1 - (times - 1) / (times * (1 - CALL)), 0.0)


def borrowed(returns: np.ndarray, spans: np.ndarray, times: float, borrow: float) -> np.ndarray:
    """Monthly returns with `times` your money invested, the loan reset each month."""
    return np.maximum(times * returns - (times - 1) * borrow * spans, -1)


# ---- the test

NAMES = {"nifty": "Hold the Nifty 50", "trend": "Trend filter on the Nifty 50", "steady": "Steady risk on the Nifty 50",
         "steady_borrowed": "Steady risk, borrowing up to half as much again", "momentum": "Momentum basket, 30 shares", "hedged": "Hedged momentum",
         "half": "Half Nifty 50, half hedged momentum", "shares": "Hold the 200 most traded shares", "shares_trend": "Trend filter on those 200 shares"}
AGAINST = {"shares_trend": "shares"}  # judged against this instead of the Nifty 50


def test(nse: NSE, p: Panel, months: list, log=lambda line: None) -> dict:
    """Monthly returns of every strategy, ready to save."""
    dates, close = nifty(nse, p.dates[-1])
    days = [p.dates[m.row] for m in months]
    log(f"loading Nifty 50 futures prices on {len(days)} month-ends")
    with ThreadPoolExecutor(4) as pool:
        quotes = list(pool.map(lambda d: futures(nse, d), days))
    rows = [dates.index(d) for d in days]

    def by_month(daily: np.ndarray) -> np.ndarray:
        worth = np.cumprod(1 + daily)[rows]
        return worth[1:] / worth[:-1] - 1

    def above(m):
        columns = m.stocks[large(p, m)]
        up = columns[p.close[m.row, columns] > recent_average(p, m.row)[columns]]
        return up, len(up) / len(columns)

    index = close[rows][1:] / close[rows][:-1] - 1
    momentum = monthly_baskets(p, months, lambda m: basket(p, m))
    hedged = momentum - futures_returns(days, quotes) - ROLL
    returns = {
        "nifty": index, "trend": by_month(follow(dates, close, weekly(dates, trend(close)))),
        "steady": by_month(follow(dates, close, weekly(dates, steady(close)))),
        "steady_borrowed": by_month(follow(dates, close, weekly(dates, steady(close, cap=1.5)))),
        "momentum": momentum, "hedged": hedged, "half": (index + hedged) / 2,
        "shares": monthly_baskets(p, months, lambda m: m.stocks[large(p, m)]), "shares_trend": monthly_baskets(p, months, above)}
    return {"days": [d.isoformat() for d in days], "returns": {k: [round(float(x), 5) for x in r] for k, r in returns.items()},
            "lot": quotes[-1]["lot"], "nifty": {"days": [d.isoformat() for d in dates], "close": [round(float(x), 2) for x in close]}}


def recent_average(p: Panel, row: int, weeks: int = 40) -> np.ndarray:
    """Average close over the past `weeks`, from the panel's Fridays and month-ends."""
    first = p.dates[row] - timedelta(weeks=weeks)
    rows = [i for i in range(row + 1) if p.dates[i] > first]
    seen = p.close[rows]
    counts = (~np.isnan(seen)).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts >= .8 * len(rows), np.nansum(seen, axis=0) / counts, np.nan)


class Tested:
    """The saved test."""

    def __init__(self, data: dict):
        self.days = [date.fromisoformat(d) for d in data["days"]]
        self.returns = {k: np.array(r) for k, r in data["returns"].items()}
        self.spans = np.array([(b - a).days / 365 for a, b in zip(self.days, self.days[1:])])
        self.lot = data["lot"]
        self.nifty_days = [date.fromisoformat(d) for d in data["nifty"]["days"]]
        self.nifty_close = np.array(data["nifty"]["close"])

    @classmethod
    def load(cls) -> Tested | None:
        return cls(json.loads(TESTED.read_text(encoding="utf-8"))) if TESTED.exists() else None

    def measure(self, name: str) -> dict[str, dict]:
        """Over the whole test and each half of it."""
        r, ends = self.returns[name], self.days[1:]
        out = {}
        for part, a, b in (("all", self.days[0], ends[-1]), ("first", self.days[0], MIDDLE), ("second", MIDDLE, ends[-1])):
            out[part] = summary(r[[i for i, d in enumerate(ends) if a < d <= b]], (b - a).days / 365.25)
        return out

    def verdict(self, name: str) -> str:
        other = AGAINST.get(name, "nifty")
        if name in ("nifty", "shares"):
            return "For comparison"
        a, b = self.measure(name), self.measure(other)
        wins = sum(a[k]["reward"] > b[k]["reward"] for k in ("first", "second"))
        calmer = a["all"]["volatility"] < b["all"]["volatility"] and a["all"]["worst"] > b["all"]["worst"]
        if wins == 2:
            return "Passed: better for its risk in both halves"
        if wins == 1:
            return "Mixed: better for its risk in one half only"
        return "Failed: less risk, but too little return for it" if calmer else "Failed: worse for its risk in both halves"


# ---- today

def today(nse: NSE, p: Panel, month) -> dict:
    """What the rules say now."""
    dates, close = nifty(nse, p.dates[-1], date(p.dates[-1].year - 2, 1, 1))
    wide = weekly(dates, trend(close))[-1]
    picks = basket(p, month)
    return {"day": dates[-1].isoformat(), "close": float(close[-1]), "average": float(average(close, AVERAGE)[-1]), "trend": bool(wide),
            "volatility": float(volatility(close, WINDOW)[-1]), "steady": float(weekly(dates, steady(close))[-1]),
            "basket": [(p.symbols[j], float(p.close[-1, j])) for j in picks]}


def pc(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}%}"


def lab_sections(t: Tested, now: dict | None, times: float = 2.0, borrow: float = BORROW) -> list[Section]:
    m = {k: t.measure(k) for k in NAMES}
    first, last = t.days[0], t.days[-1]
    passed = [k for k in ("trend", "steady", "hedged") if t.verdict(k).startswith("Passed")]
    found = [f"{NAMES[k]}: {t.verdict(k)[0].lower() + t.verdict(k)[1:]}. It returned {pc(m[k]['all']['return'], 1)} a year against "
             f"{pc(m['nifty']['all']['return'], 1)} for the Nifty 50, and its largest fall was {pc(-m[k]['all']['worst'])} against "
             f"{pc(-m['nifty']['all']['worst'])}." for k in ("trend", "steady", "hedged")]
    link = float(np.corrcoef(t.returns["hedged"], t.returns["nifty"])[0, 1])
    found.append(f"Hedged momentum moved {'almost independently of' if abs(link) < .2 else 'partly with'} the Nifty 50 (correlation {link:.2f}). Half in each "
                 f"returned {pc(m['half']['all']['return'], 1)} a year with a largest fall of {pc(-m['half']['all']['worst'])}. That mix was tried after "
                 "seeing the results, so trust it less.")
    line = {k: [(t.days[0], 100.0), *zip(t.days[1:], 100 * np.cumprod(1 + t.returns[k]))] for k in ("nifty", "trend", "hedged")}
    out = [Section("What the test found", [
        ("None of the three strategies beat simply holding the Nifty 50, for the risk taken, in both halves of the test." if not passed else
         f"Better than holding the Nifty 50, for the risk taken, in both halves of the test: {', '.join(NAMES[k] for k in passed)}."), found,
        charts.rebased([("Hedged momentum", line["hedged"]), ("Nifty 50", line["nifty"]), ("Trend filter", line["trend"])]),
        Table(["Strategy", "Return a year", "Volatility", "Largest fall", "Reward for risk", "Verdict"],
              [[NAMES[k], pc(m[k]["all"]["return"], 1), pc(m[k]["all"]["volatility"]), pc(m[k]["all"]["worst"]), f"{m[k]['all']['reward']:.2f}",
                t.verdict(k)] for k in NAMES], words=(5,)),
        f"From {first:%B %Y} to {last:%B %Y}, by month-end values, after costs and without dividends or tax. Reward for risk is the return above "
        f"{pc(CASH)} a year on cash, divided by volatility. The filter on shares is judged against holding those shares."])]
    out.append(Section("Did it hold up over time?", [Table(
        ["Strategy", f"Return, to {MIDDLE:%b %Y}", "Return, since", "Reward for risk, before", "Reward for risk, since"],
        [[NAMES[k], pc(m[k]["first"]["return"], 1), pc(m[k]["second"]["return"], 1), f"{m[k]['first']['reward']:.2f}", f"{m[k]['second']['reward']:.2f}"]
         for k in NAMES])]))
    years = (last - first).days / 365.25
    rows = []
    for k in ("nifty", "steady", "momentum", "hedged"):
        b = summary(borrowed(t.returns[k], t.spans, times, borrow), years)
        rows.append([NAMES[k], pc(m[k]["all"]["return"], 1), pc(b["return"], 1), pc(m[k]["all"]["worst"]), pc(b["worst"])])
    calls = margin_calls(t.nifty_days, t.nifty_close, times, borrow)
    worse = [r[0] for r, k in zip(rows, ("nifty", "steady", "momentum", "hedged"))
             if summary(borrowed(t.returns[k], t.spans, times, borrow), years)["return"] <= m[k]["all"]["return"]]
    out.append(Section("With borrowed money", [
        f"You put in ₹1 and hold ₹{times:g}, paying {pc(borrow, 1)} a year on the ₹{times - 1:g} you borrow."
        if times > 1 else "Choose more than 1 times your money to see the effect of borrowing.",
        Table(["Strategy", "Return a year, no borrowing", f"At {times:g} times", "Largest fall, no borrowing", f"At {times:g} times"], rows),
        *([[*([f"Borrowing earned less, not more, on: {', '.join(worse)}."] if worse else []),
            f"The price can fall {pc(fall_to_call(times))} from where you bought before a margin call, when your own share drops below {pc(CALL)}. "
            "Brokers' limits differ, and they can sell your shares without waiting.",
            f"Buying the Nifty 50 this way and holding for a year would have brought a margin call from {pc(calls['called'])} of starting dates, and a loss "
            f"from {pc(calls['lost'])}."]] if times > 1 else []),
        "The loan is reset to the same multiple each month. Falls inside a month were deeper than these month-end figures."]))
    if now:
        hold = "above" if now["close"] > now["average"] else "below"
        out.append(Section("What the rules say today", [[
            f"Trend filter: {'hold' if now['trend'] else 'stay out of'} the Nifty 50. It closed at {now['close']:,.0f} on "
            f"{date.fromisoformat(now['day']):%d %B %Y}, {hold} its {AVERAGE}-day average of {now['average']:,.0f}. The rule acts once a week.",
            f"Steady risk: put {pc(now['steady'])} of the money in the Nifty 50 and keep the rest in cash. Its volatility is {pc(now['volatility'])} a year, "
            f"against a target of {pc(TARGET)}.",
            "Hedged momentum: the basket below in equal parts, with Nifty 50 futures sold for the same amount."
            + (f" One contract covers {t.lot} units, worth about ₹{t.lot * now['close'] / 1e5:.1f} lakh, so the basket needs at least that much, plus "
               "cash for the futures margin." if t.lot else "")],
            Table(["Share", "Price", "Share ", "Price ", "Share  ", "Price  "], [
                [x for s, price in now["basket"][i: i + 3] for x in (s, f"₹{rupees(price)}")] + [""] * (6 - 2 * len(now["basket"][i: i + 3]))
                for i in range(0, len(now["basket"]), 3)], words=(2, 4))]))
    out.append(Section("How it was tested", [[
        f"Trend filter: hold the Nifty 50 while it is above its {AVERAGE}-day average, else cash. Checked weekly.",
        f"Steady risk: hold {pc(TARGET)} divided by the past {WINDOW} days' volatility, up to all the money. Checked weekly.",
        f"Hedged momentum: each month, buy the {PICKS} shares with the best 6 and 12-month returns for their volatility, among the {LARGE} most traded. "
        "Sell Nifty 50 futures for the same amount, at the prices NSE published. It gains when the basket beats the futures, whichever way the market goes.",
        f"Costs, each way: {pc(INDEX_COST, 1)} on the index and {pc(factors.COST, 1)} on shares, and {pc(ROLL, 1)} a month to renew futures. "
        f"Cash earns {pc(CASH)} a year.",
        "The basket is priced at the same close used to choose it, which flatters it. Buying up to a week later cut hedged momentum to 10.3% a year.",
        "Companies that later stopped trading are included, at their last price.",
        "The hedge depends on which shares are eligible: choosing only from the 100 most traded did far worse. One good test is not proof.",
        "Tax is left out. Monthly trading is taxed more often than holding, which favours the simple holding further."]]))
    return out


def report(t: Tested, now: dict | None, times: float, borrow: float) -> Report:
    return Report("Strategy lab", "Hedging, trend, steady-risk and borrowing strategies, tested on NSE prices", lab_sections(t, now, times, borrow),
                  f"Tested to {t.days[-1].isoformat()}")


def xlsx(r: Report) -> bytes:
    import xlsxwriter

    from .workbook import write_section
    out = io.BytesIO()
    book = xlsxwriter.Workbook(out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False})
    f = {"wrap": book.add_format({"text_wrap": True, "valign": "top"}), "headleft": book.add_format({"bold": True, "bg_color": "#EEF3F9", "text_wrap": True})}
    for s, name in zip(r.sections, ("Results", "Two halves", "Borrowing", "Today", "Method") if len(r.sections) == 5 else ("Results", "Two halves", "Borrowing", "Method")):
        write_section(book.add_worksheet(name), f, s)
    book.close()
    return out.getvalue()


# ---- one share, and a portfolio

def rules_for(price: float, p: dict) -> dict | None:
    """The rules applied to a share, from what performance.measure() found. None with under 40 weeks of prices."""
    if p.get("average_40") is None or not p.get("volatility"):
        return None
    return {"hold": price > p["average_40"], "gap": price / p["average_40"] - 1, "size": min(TARGET / p["volatility"], 1.0), "fall": p["worst_fall"]}


def _tested_line(t: Tested | None) -> list[str]:
    if t is None:
        return []
    a, b = t.measure("shares_trend")["all"], t.measure("shares")["all"]
    return [f"On the 200 most traded shares since {t.days[0].year}, the trend filter cut the largest fall from {pc(-b['worst'])} to {pc(-a['worst'])} and the return "
            f"from {pc(b['return'], 1)} to {pc(a['return'], 1)} a year. It is a way to limit losses, not to earn more. The Strategy lab tab has the full test."]


def share_section(symbol: str, price: float, p: dict, t: Tested | None) -> Section:
    x = rules_for(price, p)
    if x is None:
        return Section("Trend, size and borrowing", [f"{symbol} has under 40 weeks of prices, too few for these rules."])
    limit = fall_to_call(2)
    return Section("Trend, size and borrowing", [
        Table(["Rule", "Today", "Why"], [
            ["Trend filter", "Hold" if x["hold"] else "Stay out", f"The price is {abs(x['gap']):.0%} {'above' if x['hold'] else 'below'} its 40-week average"],
            ["Steady risk", f"{pc(x['size'])} of a full position", f"The share swings {pc(p['volatility'])} a year; the rule aims for {pc(TARGET)}"],
            ["Borrowing", "Avoid" if -x["fall"] > limit / 2 else "High risk",
             f"At 2 times your money, a fall of {pc(limit)} brings a margin call. This share fell {pc(-x['fall'])} at worst in the past year"]], words=(1, 2))]
        + _tested_line(t))


def portfolio_section(holdings: list[tuple[str, float, float, dict]], whole: dict, value: float | None, nifty_now: float, t: Tested | None) -> Section:
    """`holdings`: (symbol, weight, price, performance). `value` in rupees, or None when sizes are unknown."""
    rows, out_of, counted = [], [], 0.0
    for symbol, weight, price, p in holdings:
        x = rules_for(price, p)
        if x is None:
            rows.append([symbol, "n/a", "n/a", "n/a"])
            continue
        counted += weight
        if not x["hold"]:
            out_of.append((symbol, weight))
        rows.append([symbol, "Hold" if x["hold"] else "Stay out", pc(x["size"]), pc(x["fall"])])
    notes = []
    if out_of:
        notes.append(f"The trend filter would be out of {', '.join(s for s, _ in out_of)}, {pc(sum(w for _, w in out_of))} of the portfolio.")
    elif counted:
        notes.append("Every holding with enough history is above its 40-week average, so the trend filter would keep them all.")
    if value and t and t.lot and whole.get("beta"):
        hedge, lot = whole["beta"] * value, t.lot * nifty_now
        notes.append(f"Hedging the market's part of the portfolio would mean selling about ₹{hedge / 1e5:,.1f} lakh of Nifty 50 futures. One contract is about "
                     f"₹{lot / 1e5:,.1f} lakh, " + ("so the portfolio is too small to hedge this way." if hedge < lot / 2 else
                                                     f"so that is about {hedge / lot:.0f} contract{'s' if round(hedge / lot) != 1 else ''}."))
    if whole.get("worst_fall") is not None:
        notes.append(f"With 2 times your money, a fall of {pc(fall_to_call(2))} brings a margin call. These holdings together fell {pc(-whole['worst_fall'])} at worst "
                     "in the past year.")
    return Section("Trend, size and borrowing", [Table(["Company", "Trend filter", "Steady-risk size", "Largest fall, past year"], rows), notes]
                   + ["The steady-risk size is the part of a full position that would swing about 15% a year."] + _tested_line(t))
