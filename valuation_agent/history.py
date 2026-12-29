"""Adjusted price history for every NSE stock, built from the daily bhavcopy files."""

from __future__ import annotations

import csv
import io
import json
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .nse import ARCHIVES, EQUITY_SERIES, NSE, CorporateAction, NSEError, _date, _number

# Events that move the price without a loss or gain to holders, and that no ratio in the text undoes.
UNADJUSTABLE = ("demerger", "arrangement", "spin", "rights", "reduction", "amalgamation")


@dataclass
class Panel:
    """Rows are dates, columns are symbols. Missing prices are NaN."""

    dates: list[date]
    symbols: list[str]
    close: np.ndarray  # adjusted for splits and bonuses, to the last date's share basis
    value: np.ndarray  # traded value that day, INR crore
    index: np.ndarray  # Nifty 50 close

    def column(self, symbol: str) -> int:
        return self.symbols.index(symbol)

    def month_ends(self) -> list[int]:
        """Row of the last date in each month; the final month may be incomplete."""
        return [i for i, d in enumerate(self.dates)
                if i + 1 == len(self.dates) or self.dates[i + 1].month != d.month]


def closes(nse: NSE, day: date) -> dict | None:
    """{"close": {symbol: price}, "value": {symbol: crore}, "nifty": x}, or None if NSE was shut."""
    path = nse.dir / f"closes_{day:%Y%m%d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if day >= date(2024, 7, 8):  # the CM-UDiFF common bhavcopy
        raw = nse.dir / f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv"
        had = raw.exists()
        rows, names = nse.equities(day), ("TckrSymb", "SctySrs", "ClsPric", "TtlTrfVal", "ISIN")
    else:
        name = f"cm{day:%d%b%Y}".upper().replace("CM", "cm", 1) + "bhav.csv"
        raw = nse.dir / name
        had = raw.exists()
        rows = nse._daily_file(f"{ARCHIVES}/content/historical/EQUITIES/{day:%Y}/{day:%b}".upper()
                               .replace("HTTPS://NSEARCHIVES.NSEINDIA.COM/CONTENT/HISTORICAL",
                                        f"{ARCHIVES}/content/historical") + f"/{name}.zip", name, day)
        names = ("SYMBOL", "SERIES", "CLOSE", "TOTTRDVAL", "ISIN")
    if not rows:
        out = None
    else:
        index = nse.indices(day)
        nifty = index and next((r for r in index if r["Index Name"].lower() in ("nifty 50", "cnx nifty")), None)
        if not nifty:
            out = None
        else:
            symbol, series, close, value, isin = names
            out = {"close": {}, "value": {}, "nifty": _number(nifty["Closing Index Value"])}
            for r in rows:
                # ISINs starting INF are funds.
                if r[series] in EQUITY_SERIES[:3] and r[isin][:3] != "INF" and _number(r[close]):
                    out["close"][r[symbol]] = float(r[close])
                    out["value"][r[symbol]] = round(float(r[value]) / 1e7, 4)
    if out or (nse.today - day).days > 7:
        path.write_text(json.dumps(out), encoding="utf-8")
        if not had and (nse.today - day).days > 10:  # what is needed is kept; years of whole files would fill the disk
            raw.unlink(missing_ok=True)
    return out


def sample_days(first: date, last: date) -> list[date]:
    """Fridays, the last calendar day of each month, and the last day."""
    days = {last}
    day = first
    while day <= last:
        if day.weekday() == 4 or (day + timedelta(days=1)).day == 1:
            days.add(day)
        day += timedelta(days=1)
    return sorted(days)


def every_day(first: date, last: date) -> list[date]:
    """Weekends too: NSE has traded on Sundays, for a Budget or at Diwali."""
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


def _load(nse: NSE, day: date) -> tuple[date, dict] | None:
    for back in range(8):
        d = day - timedelta(days=back)
        if d.weekday() < 5 and (data := closes(nse, d)):
            return d, data
    return None


def market_actions(nse: NSE, first: date, last: date) -> dict[str, list[CorporateAction]]:
    """Corporate actions of every company, by symbol."""
    out: dict[str, list[CorporateAction]] = {}
    for year in range(first.year, last.year + 1):
        start, end = max(first, date(year, 1, 1)), min(last, date(year, 12, 31))
        path = nse.dir / f"actions_all_{start}_{end}.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
        else:
            rows = nse._api("corporates-corporateActions", index="equities",
                            from_date=f"{start:%d-%m-%Y}", to_date=f"{end:%d-%m-%Y}")
            path.write_text(json.dumps(rows), encoding="utf-8")
        for r in rows:
            if (d := _date(r.get("exDate") or "")) and r.get("symbol"):
                out.setdefault(r["symbol"], []).append(CorporateAction(d, r.get("subject") or ""))
    return out


def renames(nse: NSE) -> list[tuple[date, str, str]]:
    """(date, old symbol, new symbol), oldest first."""
    path = nse.dir / f"symbolchange_{nse.today}.csv"
    if not path.exists():
        r = nse._get(f"{ARCHIVES}/content/equities/symbolchange.csv")
        if r.status_code != 200:
            raise NSEError(f"NSE's list of symbol changes returned HTTP {r.status_code}")
        path.write_text(r.content.decode("utf-8", "replace"), encoding="utf-8")
    out = []
    for row in list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))[1:]:
        if len(row) >= 4 and (d := _date(row[3])):
            out.append((d, row[1].strip(), row[2].strip()))
    return sorted(out)


def build_panel(nse: NSE, first: date, log=lambda line: None, daily: bool = False) -> Panel:
    """Prices since `first`: every trading day if `daily`, else Fridays and month-ends."""
    last, *_ = nse.trading_day(nse.today)
    days = every_day(first, last) if daily else sample_days(first, last)
    log(f"loading {len(days)} {'days' if daily else 'dates'} of NSE prices since {first} (cached after the first run)")

    def load(day: date) -> tuple[date, dict] | None:
        if not daily:
            return _load(nse, day)
        data = closes(nse, day)  # None on a holiday: the next return then spans it, for the share and the index alike
        return (day, data) if data else None

    with ThreadPoolExecutor(4) as pool:
        loaded = dict(x for x in pool.map(load, days) if x)
    dates = sorted(loaded)
    changes = renames(nse)
    actions = market_actions(nse, first, last)

    # File every price under the symbol the company uses now.
    current: dict[str, str] = {}
    for _, old, new in reversed(changes):
        current[old] = current.get(new, new)
    by_current: dict[str, list[CorporateAction]] = {}
    for symbol, items in actions.items():
        by_current.setdefault(current.get(symbol, symbol), []).extend(items)

    traded_now = set(loaded[dates[-1]]["close"])

    def name(symbol: str) -> str:
        # A symbol still trading under its own name was not renamed away for good.
        return symbol if symbol in traded_now else current.get(symbol, symbol)

    symbols = sorted({name(s) for d in dates for s in loaded[d]["close"]})
    at = {s: j for j, s in enumerate(symbols)}
    close = np.full((len(dates), len(symbols)), np.nan)
    value = np.zeros_like(close)
    for i, d in enumerate(dates):
        for s, x in loaded[d]["close"].items():
            close[i, at[name(s)]] = x
            value[i, at[name(s)]] = loaded[d]["value"][s]
    index = np.array([loaded[d]["nifty"] for d in dates])
    for symbol, j in at.items():
        seen = set()
        for a in by_current.get(symbol, []):
            k = bisect_right(dates, a.ex_date - timedelta(days=1))  # rows before the ex-date
            if (a.ex_date, a.purpose) in seen or not 0 < k < len(dates):
                continue
            seen.add((a.ex_date, a.purpose))
            if a.share_factor != 1:
                close[:k, j] /= a.share_factor
            elif any(w in a.purpose.lower() for w in UNADJUSTABLE):
                # Holders got something the price no longer includes. Give the interval the market's return.
                move = close[k, j] / close[k - 1, j] / (index[k] / index[k - 1])
                if move > 0:
                    close[:k, j] *= move
    return Panel(dates, symbols, close, value, index)
