"""Companies with little or no debt that trade near their 52-week low."""

from __future__ import annotations

import csv
import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

from .financials import CRORE_PER_UNIT, parse_number
from .nse import ARCHIVES, NSE, NSEError, _date, _number, share_factor
from .reports import ReportError, ReportStore

UNITS = {"lakhs": "lakh", "crores": "crore", "millions": "million", "thousands": "thousand",
         "billions": "billion", "actual": "unit", "actuals": "unit"}


@dataclass
class Candidate:
    symbol: str
    name: str
    close: float
    low: float
    high: float
    above_low: float
    borrowings: float | None = None  # INR crore, like the rest
    leases: float | None = None
    equity: float | None = None
    half_year_profit: float | None = None
    market_cap: float | None = None
    basis: str = ""
    problem: str = ""

    @property
    def debt_to_equity(self) -> float | None:
        if self.borrowings is None or not self.equity or self.equity <= 0:
            return None
        return self.borrowings / self.equity


def near_low(nse: NSE, within: float) -> tuple[date, list[Candidate]]:
    """Mainboard companies whose close is within `within` of the 52-week low, that day's low included."""
    day, rows, _ = nse.trading_day(nse.today)
    prices = {(r["TckrSymb"], r["SctySrs"]): r for r in rows}
    path = nse.dir / f"52w_{day:%Y%m%d}.csv"
    if not path.exists():
        r = nse._get(f"{ARCHIVES}/content/CM_52_wk_High_low_{day:%d%m%Y}.csv")
        if r.status_code != 200:
            raise NSEError(f"NSE's 52-week file for {day} returned HTTP {r.status_code}")
        path.write_text(r.text, encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    out = []
    for r in csv.DictReader(io.StringIO(text[text.index('"SYMBOL"'):])):
        symbol, series = r["SYMBOL"].strip(), r["SERIES"].strip()
        row = prices.get((symbol, series))
        low, high = _number(r["Adjusted_52_Week_Low"]), _number(r["Adjusted_52_Week_High"])
        if series not in ("EQ", "BE", "BZ") or not row or not low or not high:
            continue
        if not row["ISIN"].startswith("INE"):  # INF is a fund
            continue
        close = float(row["ClsPric"])
        low = min(low, float(row["LwPric"]))  # the file stops at the previous day
        if close / low - 1 <= within:
            out.append(Candidate(symbol, row["FinInstrmNm"], close, low, high, close / low - 1))
    return day, out


def last_half_year(day: date) -> date:
    """The latest March or September whose results are due (45 days, 60 for the full year)."""
    for end, lag in ((date(day.year, 9, 30), 45), (date(day.year, 3, 31), 60), (date(day.year - 1, 9, 30), 45)):
        if (day - end).days >= lag:
            return end
    raise AssertionError


def filing_unit(text: str) -> str | None:
    """The unit of a results filing's figures; filings before mid-2025 give it with the currency."""
    m = (re.search(r"Level of rounding[^|\n]*\| *(\w+)", text)
         or re.search(r"presentation currency \| *INR *\(in (\w+)\)", text))
    return UNITS.get(m[1].lower()) if m else None


def read_balance_sheet(text: str) -> dict:
    """Debt, equity, profit and share capital from the text of an Ind AS results filing."""
    unit = filing_unit(text)
    if not unit:
        raise ValueError("the filing does not state its unit")

    def values(label: str) -> list[float]:
        out = []
        for x in re.findall(rf"^{label} \| ([^|\n]+)", text, re.M | re.I):
            try:
                out.append(parse_number(x) * CRORE_PER_UNIT[unit])
            except ValueError:
                pass
        return out

    borrowings = [values(f"Borrowings, {k}") for k in ("non-current", "current")]
    equity = values("Total equity attributable to owners of parent") or values("Total equity")
    if not any(borrowings) or not equity:
        raise ValueError("no Ind AS balance sheet (banks and lenders file another form)")
    profit = re.search(r"Total profit \(loss\) for period \| [^|\n]+\| *([^|\n]+)", text)
    face = re.search(r"Face value of equity share capital \| ([\d.]+)", text)
    capital = values("Paid-up equity share capital")
    return {"borrowings": sum(v[0] for v in borrowings if v), "equity": equity[0],
            "leases": sum(values(r"\d+ \| Lease liabilit\w+")),
            "half_year_profit": parse_number(profit[1]) * CRORE_PER_UNIT[unit] if profit else None,
            "capital": capital[0] if capital else None, "face": float(face[1]) if face else 0.0}


def current_face_values(nse: NSE) -> dict[str, float]:
    path = nse.dir / f"equity_list_{nse.today}.csv"
    if not path.exists():
        r = nse._get(f"{ARCHIVES}/content/equities/EQUITY_L.csv")
        if r.status_code != 200:
            raise NSEError(f"NSE's equity list returned HTTP {r.status_code}")
        path.write_text(r.text, encoding="utf-8")
    rows = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")), skipinitialspace=True)
    return {r["SYMBOL"].strip(): _number(r["FACE VALUE"]) or 0 for r in rows}


def add_debt(nse: NSE, store: ReportStore, c: Candidate, end: date, faces: dict[str, float]) -> Candidate:
    try:
        filings = [f for f in nse.result_filings(c.symbol) if f["url"] and _date(f["quarter_end"] or "") == end]
        filing = next((f for f in filings if f["basis"] == "Consolidated"), filings[0] if filings else None)
        if not filing:
            raise ValueError(f"no results filed for {end}")
        c.basis = filing["basis"]
        found = read_balance_sheet("\n".join(store.open(filing["url"], nse.session).pages))
        c.borrowings, c.leases, c.equity = found["borrowings"], found["leases"], found["equity"]
        c.half_year_profit = found["half_year_profit"]
        if found["capital"]:
            if found["face"]:
                shares = found["capital"] / found["face"] * share_factor(
                    nse.corporate_actions(c.symbol), end, nse.today)
            else:  # some filings leave the face value out
                shares = found["capital"] / faces[c.symbol]
            c.market_cap = shares * c.close
    except (NSEError, ReportError, ValueError, KeyError, ZeroDivisionError) as e:
        c.problem = str(e) or repr(e)
    return c


def low_debt_near_low(nse: NSE, store: ReportStore, within: float = .02, max_debt_to_equity: float = .01,
                      min_market_cap: float = 1000, log=lambda line: None):
    """(price date, balance-sheet date, matches with least debt first, companies that could not be checked)."""
    day, near = near_low(nse, within)
    end = last_half_year(day)
    log(f"{len(near)} companies are within {within:.0%} of their 52-week low; reading results to {end}")
    faces = current_face_values(nse)
    with ThreadPoolExecutor(4) as pool:
        checked = list(pool.map(lambda c: add_debt(nse, store, c, end, faces), near))
    matches = [c for c in checked if c.debt_to_equity is not None and c.debt_to_equity <= max_debt_to_equity
               and (c.market_cap or 0) >= min_market_cap]
    matches.sort(key=lambda c: (round(c.debt_to_equity, 5), -c.market_cap))
    return day, end, matches, [c for c in checked if c.problem]
